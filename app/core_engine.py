"""
core_engine.py — PredictionEngine и фабрика с кэшем.

Синхронизировано с smartmonitor/hi.py (исследовательская версия).

Изменения относительно старой production-версии:
  1. HI v1: 100·exp(-score/ref99), ref99 = p99 первого батча нормальных данных.
     Убрана нелинейность через HI_ALPHA и ratio = score/threshold.
     Threshold из metadata теперь используется только для бинарной детекции,
     не для нормировки HI.
  2. HI v3 (EWMA): нормирует score на ref99, применяет EWMA, затем exp.
     Математически идентично smartmonitor.hi.compute_hi_v3.
  3. HI v2 (Mahalanobis): расстояние в пространстве остатков с регуляризацией.
     Кэш статистик хранится на экземпляре (lru_cache обеспечивает персистентность).
  4. iForest: нормировка через iforest_norm_factor (из metadata) или IQR-фолбэк.
     Применяется v1 (exp-нормировка с ref=norm_factor).
  5. Padding для LSTM: заполнение начала первым вычисленным значением.
  6. predict() во всех RUL-методах теперь принимает dates_history (опционально)
     для работы в реальном времени часах.
  7. get_rul принимает hi_history и timestamps из df для точного расчёта TTF.
"""

import numpy as np
import tensorflow as tf
import pandas as pd
import joblib
import json
from functools import lru_cache
from pathlib import Path

from config import (
    get_model_path,
    get_scaler_path,
    RUL_LOOKBACK,
    RUL_FORECAST_HORIZON,
    RUL_CONFIDENCE_THR,
    RUL_MAX_DISPLAY_HOURS,
)
from rul_models import get_rul_model


# ── Вспомогательные функции HI ────────────────────────────────────

def _ewma_numpy(arr: np.ndarray, span: int) -> np.ndarray:
    """EWMA-сглаживание через pandas (span задаётся в точках)."""
    return pd.Series(arr).ewm(span=max(span, 2), adjust=False).mean().values


def _hi_v1_exp(scores: np.ndarray, ref99: float) -> np.ndarray:
    """
    HI v1: прямая экспоненциальная нормировка.
    HI = clip(100 · exp(-score / ref99), 0, 100)
    """
    return np.clip(100.0 * np.exp(-scores / (ref99 + 1e-9)), 0.0, 100.0)


def _hi_v3_ewma_exp(scores: np.ndarray, ref99: float, span: int) -> np.ndarray:
    """
    HI v3: EWMA-нормированный HI.
    1. Нормируем score на ref99 → s_norm
    2. EWMA-сглаживание s_norm
    3. HI = clip(100 · exp(-ewma_norm), 0, 100)
    """
    s_norm = np.clip(scores / (ref99 + 1e-9), 0.0, None)
    return np.clip(100.0 * np.exp(-_ewma_numpy(s_norm, span)), 0.0, 100.0)


# ── PredictionEngine ──────────────────────────────────────────────

class PredictionEngine:
    def __init__(self, model_file: str, rul_method: str = "linear", hi_method: str = "v1"):
        """
        model_file — имя файла модели (относительно MODELS_DIR).
        rul_method — ключ из RUL_REGISTRY.
        hi_method  — 'v1' | 'v2' | 'v3'.
        """
        self.model    = None
        self.scaler   = None
        self.expected_cols: list = []

        # ── Дефолты (перезапишутся из метаданных) ────────────────
        self.model_type          = "lstm"
        self.window_size         = 24
        self.ewma_span           = 24
        self.failure_threshold   = 0.05   # порог для бинарной детекции
        self.meta_scaler: str | None    = None
        self.dataset_file: str | None   = None
        self.iforest_norm_factor: float | None = None

        self.hi_method = (hi_method or "v1").lower()

        # ── Кэш ref99 (v1 / v3) ──────────────────────────────────
        # Вычисляется однократно из первого батча, затем фиксируется.
        # Гарантирует, что нулевая точка HI всегда = нормальное поведение.
        self._ref99: float | None = None

        # ── Кэш Mahalanobis stats (v2) ────────────────────────────
        self._mahal_mu:             np.ndarray | None = None
        self._mahal_cov_inv:        np.ndarray | None = None
        self._mahal_md_p25:         float | None      = None
        self._mahal_excess_failure: float | None      = None

        # 1. Метаданные
        self._load_metadata(model_file)

        # 2. RUL-стратегия
        self.rul_strategy = get_rul_model(
            method_name    = rul_method,
            lookback       = RUL_LOOKBACK,
            forecast_step  = RUL_FORECAST_HORIZON,
            confidence_thr = RUL_CONFIDENCE_THR,
        )

        # 3. Скейлер
        final_scaler = self.meta_scaler
        if not final_scaler:
            final_scaler = f"scaler_{Path(model_file).stem}.joblib"
            print(f"[WARN] Scaler not in metadata. Trying fallback: {final_scaler}")

        # 4. Загрузка тяжёлых артефактов
        self._load_system(model_file, final_scaler)

    # ── Метаданные ────────────────────────────────────────────────
    def _load_metadata(self, model_file: str):
        _TYPE_MAP = {
            'lstm': 'lstm', 'rnn': 'lstm', 'gru': 'lstm', 'seq': 'lstm',
            'dense': 'dense',
            'pca':   'pca',
            'iforest': 'iforest', 'isolationforest': 'iforest',
        }
        try:
            m_path = get_model_path(model_file)
            candidates = [
                m_path.with_suffix('.meta.json'),
                m_path.parent / (m_path.name + '.meta.json'),
            ]
            meta_path = next((c for c in candidates if c.exists()), None)

            if meta_path:
                with open(meta_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)

                raw_type        = meta.get('model_type', 'lstm').lower()
                self.model_type = _TYPE_MAP.get(raw_type, raw_type)

                self.window_size         = int(meta.get('window_size', 24))
                self.ewma_span           = int(meta.get('ewma_span', 24))
                self.failure_threshold   = float(meta.get('threshold', 0.05))
                self.meta_scaler         = meta.get('scaler')
                self.dataset_file        = meta.get('dataset')
                self.iforest_norm_factor = meta.get('iforest_norm_factor')

                print(
                    f"[INFO] Metadata OK: {model_file} | "
                    f"type={self.model_type}, window={self.window_size}, "
                    f"ewma={self.ewma_span}, threshold={self.failure_threshold:.5f}, "
                    f"hi_method={self.hi_method}"
                )
            else:
                print(f"[WARN] No metadata found for {model_file}. Using defaults.")

        except Exception as e:
            print(f"[ERROR] Metadata load failed ({model_file}): {e}")

    # ── Загрузка модели и скейлера ────────────────────────────────
    def _load_system(self, model_file: str, scaler_file: str):
        if model_file:
            try:
                m_path = get_model_path(model_file)
                if not m_path.exists():
                    print(f"[CRITICAL] Model file missing: {m_path}")
                else:
                    ext = Path(model_file).suffix.lower()
                    if ext in ('.joblib', '.pkl'):
                        self.model = joblib.load(str(m_path))
                        if self.model_type not in ('pca', 'iforest', 'dense', 'lstm'):
                            if hasattr(self.model, 'score_samples'):
                                self.model_type = 'iforest'
                            elif hasattr(self.model, 'inverse_transform'):
                                self.model_type = 'pca'
                    else:
                        self.model = tf.keras.models.load_model(str(m_path), compile=False)
                        if self.model_type not in ('lstm', 'dense'):
                            try:
                                inp = self.model.input_shape
                                self.model_type = 'lstm' if len(inp) == 3 else 'dense'
                            except Exception:
                                pass
                    print(f"[INFO] Model loaded: {model_file} (type={self.model_type})")
            except Exception as e:
                print(f"[CRITICAL] Model load failed ({model_file}): {e}")
                self.model = None

        if scaler_file:
            s_path = get_scaler_path(scaler_file)
            if not s_path.exists():
                print(f"[CRITICAL] Scaler file missing: {s_path}")
                return
            try:
                self.scaler = joblib.load(s_path)
                if hasattr(self.scaler, 'feature_names_in_'):
                    self.expected_cols = list(self.scaler.feature_names_in_)
                else:
                    self.expected_cols = []
                    print("[WARN] Scaler has no feature_names_in_.")
            except Exception as e:
                print(f"[CRITICAL] Scaler load failed ({scaler_file}): {e}")
                self.scaler = None

    # ── Препроцессинг ──────────────────────────────────────────────
    def _preprocess(self, data: pd.DataFrame) -> np.ndarray:
        if self.scaler is None:
            raise ValueError("Scaler is not initialized.")
        if data is None or data.empty:
            return np.array([])

        df = data.copy()
        if self.expected_cols:
            for col in set(self.expected_cols) - set(df.columns):
                df[col] = np.nan
            df = df[self.expected_cols]
        df = df.ffill().fillna(0.0)
        return self.scaler.transform(df)

    # ── Получение или инициализация ref99 ─────────────────────────
    def _get_ref99(self, scores: np.ndarray) -> float:
        """
        ref99 = p99 скоров из первого батча.
        После первого вычисления кэшируется и не меняется.
        Гарантирует, что нормальные данные дают HI ≈ 100%.
        """
        if self._ref99 is None:
            self._ref99 = float(np.percentile(scores, 99)) + 1e-9
            print(f"[INFO] ref99 cached: {self._ref99:.6f} (n={len(scores)})")
        return self._ref99

    # ── iForest: нормировка скоров ────────────────────────────────
    def _iforest_to_scores(self, inverted: np.ndarray) -> np.ndarray:
        """
        Переводит inverted iForest scores в пространство,
        совместимое с exp-нормировкой HI v1.

        Если есть iforest_norm_factor из metadata — используем его напрямую.
        Иначе нормируем через IQR.
        """
        if self.iforest_norm_factor and self.iforest_norm_factor > 1e-8:
            return np.clip(inverted / self.iforest_norm_factor, 0.0, None)

        q25 = np.percentile(inverted, 25)
        q75 = np.percentile(inverted, 75)
        iqr = q75 - q25
        if iqr < 1e-8:
            return inverted
        return np.maximum(0.0, (inverted - q25) / iqr)

    # ══════════════════════════════════════════════════════════════
    # HI-методы
    # ══════════════════════════════════════════════════════════════

    def _compute_hi_v1(self, scores: np.ndarray) -> list:
        """
        HI v1 — прямая экспоненциальная нормировка без EWMA.
        HI = clip(100 · exp(-score / ref99), 0, 100)
        Идентично smartmonitor.hi.compute_hi_v1.
        """
        ref99  = self._get_ref99(scores)
        hi_arr = _hi_v1_exp(scores, ref99)
        return list(hi_arr)

    def _compute_hi_v3(self, scores: np.ndarray) -> list:
        """
        HI v3 — EWMA-нормированный HI.
        HI = clip(100 · exp(-EWMA(score / ref99)), 0, 100)
        Идентично smartmonitor.hi.compute_hi_v3.
        """
        ref99  = self._get_ref99(scores)
        hi_arr = _hi_v3_ewma_exp(scores, ref99, self.ewma_span)
        return list(hi_arr)

    def _compute_hi_v2_mahal(self, residuals: np.ndarray) -> list:
        """
        HI v2 — расстояние Махаланобиса в пространстве остатков.

        Совместимо с логикой smartmonitor.hi.mahalanobis_hi,
        но с кэшем статистик на экземпляре движка.

        Первый вызов: нужно ≥ 2·F + 5 точек; эталон = первая половина батча.
        Последующие вызовы: используют кэшированные μ, Σ⁻¹.
        Фолбэк на v3 при недостатке данных или вырожденной матрице.
        """
        N, F    = residuals.shape
        min_pts = 2 * F + 5

        if self._mahal_mu is None:
            if N < min_pts:
                print(f"[WARN] v2: батч мал ({N}<{min_pts}), фолбэк на v3")
                return self._compute_hi_v3(np.mean(np.square(residuals), axis=1))

            n_ref = max(N // 2, 2)
            ref   = residuals[:n_ref]
            mu    = ref.mean(axis=0)
            cov   = np.cov(ref.T) if F > 1 else np.array([[np.var(ref)]])
            eps   = np.trace(cov) / max(F, 1) * 1e-4
            cov_r = cov + eps * np.eye(F)

            try:
                cov_inv = np.linalg.inv(cov_r)
            except np.linalg.LinAlgError:
                print("[WARN] v2: вырожденная матрица, фолбэк на v3")
                return self._compute_hi_v3(np.mean(np.square(residuals), axis=1))

            # Базовые MD на эталоне
            diff_ref = ref - mu
            md_ref   = np.sqrt(np.clip(
                np.einsum('ij,jk,ik->i', diff_ref, cov_inv, diff_ref), 0.0, None
            ))
            md_p25     = float(np.percentile(md_ref, 25))
            # Порог отказа: √(F · threshold / tr_mean)
            tr_mean    = float(np.trace(cov) / max(F, 1))
            md_failure = float(np.sqrt(F * self.failure_threshold / max(tr_mean, 1e-9)))
            exc_fail   = max(md_failure - md_p25, md_p25 * 0.1, 1e-9)

            self._mahal_mu             = mu
            self._mahal_cov_inv        = cov_inv
            self._mahal_md_p25         = md_p25
            self._mahal_excess_failure = exc_fail
            print(
                f"[INFO] v2 Mahal stats cached: n_ref={n_ref}, "
                f"md_p25={md_p25:.4f}, exc_fail={exc_fail:.4f}"
            )

        # Вычисление MD для текущего батча
        diff      = residuals - self._mahal_mu
        md        = np.sqrt(np.clip(
            np.einsum('ij,jk,ik->i', diff, self._mahal_cov_inv, diff), 0.0, None
        ))
        excess_md = np.maximum(0.0, md - self._mahal_md_p25)

        # Нормируем на ref99 excess_failure и применяем exp
        ref99  = self._mahal_excess_failure
        hi_arr = _hi_v1_exp(excess_md, ref99)
        return list(hi_arr)

    # ── Основной инференс ─────────────────────────────────────────
    def calculate_hi_batch(self, df_data: pd.DataFrame):
        """
        Рассчитывает Health Index для всего переданного окна данных.

        Returns:
          full_hi  — list[float], длина = len(df_data), значения ∈ [0, 100]
          preds    — np.ndarray с выходами модели или None
        """
        if self.model is None or self.scaler is None:
            return [0.0] * len(df_data), None

        try:
            scaled = self._preprocess(df_data)
        except Exception as e:
            print(f"[ERROR] Preprocess failed: {e}")
            return [0.0] * len(df_data), None

        is_sequence = self.model_type in ('lstm', 'rnn', 'gru', 'seq')
        is_pca      = self.model_type == 'pca'
        is_iforest  = self.model_type == 'iforest'

        preds     = None
        scores    = None    # (N,) скоры реконструкции для v1/v3
        residuals = None    # (N, F) остатки для v2
        hi_vals   = None

        # ── Ветвление по архитектуре ─────────────────────────────
        if is_sequence:
            if len(scaled) < self.window_size:
                return [100.0] * len(df_data), None

            X = np.array([
                scaled[i: i + self.window_size]
                for i in range(len(scaled) - self.window_size + 1)
            ])
            preds     = self.model.predict(X, verbose=0)

            # Ошибка реконструкции последнего шага → (N_windows, F)
            res_last  = X[:, -1, :] - preds[:, -1, :]
            residuals = res_last
            scores    = np.mean(np.square(res_last), axis=1)   # MSE по признакам

        elif is_pca:
            X = scaled
            try:
                rec       = self.model.inverse_transform(self.model.transform(X))
                preds     = rec
                residuals = X - rec
                scores    = np.mean(np.square(residuals), axis=1)
            except Exception as e:
                print(f"[ERROR] PCA inference error: {e}")
                return [0.0] * len(df_data), None

        elif is_iforest:
            X = scaled
            try:
                raw_scores = self.model.score_samples(X)
                inverted   = np.maximum(0.0, -raw_scores)
                scores     = self._iforest_to_scores(inverted)
            except Exception as e:
                print(f"[ERROR] iForest inference error: {e}")
                return [0.0] * len(df_data), None

            # iForest: нет остатков → только v1 (v2/v3 требуют residuals)
            if self.hi_method in ('v2', 'v3'):
                print(f"[WARN] Метод {self.hi_method} недоступен для iForest, используется v1")
            hi_vals = self._compute_hi_v1(scores)

        else:
            # Dense AE
            X = scaled
            try:
                preds     = self.model.predict(X, verbose=0)
                residuals = X - preds
                scores    = np.mean(np.square(residuals), axis=1)
            except Exception as e:
                print(f"[ERROR] Dense AE inference error: {e}")
                return [0.0] * len(df_data), None

        # ── Маршрутизация на HI-метод ──────────────────────────────
        if hi_vals is None:
            hi_method = self.hi_method

            # v2 требует residuals (для PCA смысл есть, но без временно́й структуры)
            # v3 для iForest уже обработан выше
            if hi_method == 'v2' and residuals is not None:
                hi_vals = self._compute_hi_v2_mahal(residuals)
            elif hi_method == 'v3' and scores is not None:
                hi_vals = self._compute_hi_v3(scores)
            else:
                # v1 или фолбэк
                if hi_method not in ('v1',) and scores is None:
                    print(f"[WARN] scores=None, фолбэк на v1")
                hi_vals = self._compute_hi_v1(scores if scores is not None else
                                               np.zeros(len(df_data)))

        # ── Выравнивание длины (LSTM padding в начале) ────────────
        padding_len = len(df_data) - len(hi_vals)
        if padding_len > 0:
            full_hi = [float(hi_vals[0])] * padding_len + list(hi_vals)
        else:
            full_hi = list(hi_vals)

        return full_hi, preds

    # ── RUL ───────────────────────────────────────────────────────
    def get_rul(self, hi_history: list, timestamps=None) -> tuple:
        """
        Рассчитывает TTF и прогнозную кривую.

        Parameters
        ----------
        hi_history  : list[float] — история HI
        timestamps  : list[Timestamp] | None — временны́е метки для точного
                      расчёта в часах. Если None — 1 точка = 1 час (фолбэк).
        """
        ttf_hours, forecast_curve = self.rul_strategy.predict(hi_history, timestamps)

        if np.isnan(ttf_hours):
            return "Анализ...", []
        if np.isinf(ttf_hours) or ttf_hours > RUL_MAX_DISPLAY_HOURS:
            return f"> {RUL_MAX_DISPLAY_HOURS}", list(forecast_curve) if len(forecast_curve) > 0 else []

        rul_str = f"{int(ttf_hours)}" if ttf_hours >= 1.0 else "< 1"
        return rul_str, list(forecast_curve)

    # ── Диагностика ───────────────────────────────────────────────
    def get_diagnostics(self, row_data_raw: pd.DataFrame, pred_row_scaled: np.ndarray) -> pd.DataFrame:
        if self.scaler is None or not self.expected_cols:
            return pd.DataFrame()
        try:
            real_scaled = self._preprocess(row_data_raw).flatten()
            pred_scaled = pred_row_scaled.flatten()
            if len(real_scaled) != len(pred_scaled):
                return pd.DataFrame()
            errs = np.square(real_scaled - pred_scaled)
            return pd.DataFrame({'S': self.expected_cols, 'E': errs}).sort_values('E', ascending=False)
        except Exception:
            return pd.DataFrame()


# ── Фабрика с кэшем ───────────────────────────────────────────────
@lru_cache(maxsize=10)
def get_cached_engine(
    model_file: str,
    rul_method: str   = "linear",
    meta_mtime: float = 0.0,
    hi_method:  str   = "v1",
) -> PredictionEngine:
    """
    Возвращает закэшированный PredictionEngine.

    meta_mtime — mtime .meta.json → изменился файл = новый движок.
    hi_method  — входит в ключ кэша: разные методы = разные экземпляры.
    """
    print(f"[CACHE] Init engine: {model_file} | RUL: {rul_method} | HI: {hi_method}")
    return PredictionEngine(model_file, rul_method, hi_method)
