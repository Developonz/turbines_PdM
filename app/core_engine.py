"""
core_engine.py — PredictionEngine и фабрика с кэшем.

Ключевые изменения:
  1. Нелинейный HI: HI = 100·(1−ratio)^α вместо 100·(1−ratio).
  2. iForest: нормировка скоров через IQR или iforest_norm_factor.
  3. RUL: forecast_step=RUL_FORECAST_HORIZON, lookback=RUL_LOOKBACK.
  4. model_type поддерживает явные имена: pca, iforest, dense, lstm.
  5. Методы HI:
       v1 — MSE + EWMA (стандарт, все типы моделей).
       v2 — EWMA по вектору остатков, затем MSE (lstm/dense/pca).
       v3 — расстояние Махаланобиса (только lstm/dense AE).
     Для iForest всегда v1; для PCA v3 → фолбэк v1.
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
    HI_ALPHA,
    RUL_LOOKBACK,
    RUL_FORECAST_HORIZON,
    RUL_CONFIDENCE_THR,
    RUL_MAX_DISPLAY_HOURS,
)
from rul_models import get_rul_model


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
        self.failure_threshold   = 0.05
        self.meta_scaler: str | None    = None
        self.dataset_file: str | None   = None
        self.iforest_norm_factor: float | None = None

        self.hi_method = (hi_method or "v1").lower()

        # ── Кэш Mahalanobis stats (v3) ────────────────────────────
        # Вычисляются один раз из первого достаточного батча и больше
        # не меняются. Это гарантирует, что эталон (μ, Σ) остаётся
        # фиксированным независимо от того, откуда начинает оператор.
        self._mahal_mu:            np.ndarray | None = None
        self._mahal_cov_inv:       np.ndarray | None = None
        self._mahal_md_p25:        float | None      = None
        self._mahal_excess_failure: float | None     = None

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

                raw_type         = meta.get('model_type', 'lstm').lower()
                self.model_type  = _TYPE_MAP.get(raw_type, raw_type)

                self.window_size         = int(meta.get('window_size', 24))
                self.ewma_span           = int(meta.get('ewma_span', 24))
                self.failure_threshold   = float(meta.get('threshold', 0.05))
                self.meta_scaler         = meta.get('scaler')
                self.dataset_file        = meta.get('dataset')
                self.iforest_norm_factor = meta.get('iforest_norm_factor')

                print(
                    f"[INFO] Metadata OK: {model_file} | "
                    f"type={self.model_type}, window={self.window_size}, "
                    f"ewma={self.ewma_span}, threshold={self.failure_threshold}, "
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
                        # Duck-typing фолбэк если метаданных не было
                        if self.model_type not in ('pca', 'iforest', 'dense', 'lstm'):
                            if hasattr(self.model, 'score_samples'):
                                self.model_type = 'iforest'
                            elif hasattr(self.model, 'inverse_transform'):
                                self.model_type = 'pca'
                    else:
                        self.model = tf.keras.models.load_model(str(m_path), compile=False)
                        # Duck-typing фолбэк если метаданных не было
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

    # ── iForest: нормировка скоров ────────────────────────────────
    def _normalize_iforest(self, inverted: np.ndarray) -> np.ndarray:
        if self.iforest_norm_factor and self.iforest_norm_factor > 1e-8:
            return np.clip(
                inverted / self.iforest_norm_factor * self.failure_threshold,
                0.0, None
            )
        q25 = np.percentile(inverted, 25)
        q75 = np.percentile(inverted, 75)
        iqr = q75 - q25
        if iqr < 1e-8:
            return inverted
        return np.maximum(0.0, (inverted - q25) / iqr) * self.failure_threshold

    # ══════════════════════════════════════════════════════════════
    # HI-методы: принимают residuals [N, F], возвращают list[float]
    # ══════════════════════════════════════════════════════════════

    def _hi_from_residuals_v1(self, residuals: np.ndarray) -> list:
        """
        v1 — MSE по строкам → EWMA сглаживание → нелинейный HI.
        Стандартный метод для всех реконструирующих моделей.
        """
        mse_raw    = np.mean(np.square(residuals), axis=1)
        mse_smooth = pd.Series(mse_raw).ewm(span=self.ewma_span, adjust=True).mean().values
        thresh     = max(self.failure_threshold, 1e-9)
        ratio      = np.clip(mse_smooth / thresh, 0.0, 1.0)
        hi_arr     = 100.0 * np.power(1.0 - ratio, HI_ALPHA)
        return list(np.clip(hi_arr, 0.0, 100.0))

    def _apply_hi_v2_ewma(self, residuals: np.ndarray) -> list:
        """
        v2 — EWMA по каждому признаку вектора остатков, затем MSE.

        Преимущество перед v1: устраняет разовые выбросы по отдельным сенсорам,
        сохраняя чувствительность к устойчивым аномалиям.

        Порог масштабируется на 1/span, потому что для белого шума с дисперсией σ²:
          Var(EWMA_t) = σ² · α/(2−α) ≈ σ²/span  (α = 2/(span+1))
        Без масштабирования здоровые данные давали бы завышенный HI.
        """
        span     = max(self.ewma_span, 1)
        ewma_res = pd.DataFrame(residuals).ewm(span=span, adjust=True).mean().values
        mse_ewma = np.mean(np.square(ewma_res), axis=1)
        thresh   = max(self.failure_threshold / span, 1e-9)
        ratio    = np.clip(mse_ewma / thresh, 0.0, 1.0)
        hi_arr   = 100.0 * np.power(1.0 - ratio, HI_ALPHA)
        return list(np.clip(hi_arr, 0.0, 100.0))

    def _apply_hi_v3_mahal(self, residuals: np.ndarray) -> list:
        """
        v3 — расстояние Махаланобиса в пространстве остатков (только lstm/dense AE).

        Статистики эталона (μ, Σ⁻¹, базовый MD, порог отказа) вычисляются
        ОДИН РАЗ из первого достаточного батча и сохраняются на экземпляре
        движка. Поскольку движок живёт в lru_cache, они остаются
        фиксированными на всё время работы оператора — независимо от того,
        с какой позиции начинает проигрывание.

        Первый вызов:
          - Нужно ≥ 2·F + 5 точек в батче.
          - Эталон = первые N//2 строк (обычно здоровые данные из начала ряда).
          - Регуляризация Тихонова: Σ_reg = Σ + tr_mean·1e-4·I.

        Последующие вызовы:
          - Stats берутся из кэша, не пересчитываются.

        Фолбэк на v1:
          - Первый вызов с нехваткой данных или вырожденной матрицей.
          - Кэш остаётся None → фолбэк повторяется до первого успешного батча.
        """
        N, F    = residuals.shape
        min_pts = 2 * F + 5

        # ── Инициализация кэша (однократно) ──────────────────────
        if self._mahal_mu is None:
            if N < min_pts:
                print(f"[WARN] v3: первый батч мал ({N}<{min_pts}), фолбэк на v1")
                return self._hi_from_residuals_v1(residuals)

            n_ref = max(N // 2, 2)
            ref   = residuals[:n_ref]

            mu      = ref.mean(axis=0)
            cov     = np.cov(ref.T) if F > 1 else np.array([[np.var(ref)]])
            tr_mean = np.trace(cov) / max(F, 1)
            cov_reg = cov + tr_mean * 1e-4 * np.eye(F)

            try:
                cov_inv = np.linalg.inv(cov_reg)
            except np.linalg.LinAlgError:
                print("[WARN] v3: вырожденная матрица при инициализации, фолбэк на v1")
                return self._hi_from_residuals_v1(residuals)

            # Базовые MD на эталонном окне → 25-й перцентиль как «нулевая точка»
            diff_ref    = ref - mu
            md_ref      = np.sqrt(np.clip(
                np.einsum('ij,jk,ik->i', diff_ref, cov_inv, diff_ref), 0.0, None
            ))
            md_p25      = float(np.percentile(md_ref, 25))
            md_failure  = float(np.sqrt(F * self.failure_threshold / max(tr_mean, 1e-9)))
            exc_failure = max(md_failure - md_p25, md_p25 * 0.1, 1e-9)

            # Сохраняем в кэш экземпляра
            self._mahal_mu             = mu
            self._mahal_cov_inv        = cov_inv
            self._mahal_md_p25         = md_p25
            self._mahal_excess_failure = exc_failure
            print(
                f"[INFO] v3 Mahal stats cached: "
                f"n_ref={n_ref}, md_p25={md_p25:.4f}, "
                f"exc_failure={exc_failure:.4f}"
            )

        # ── Вычисление MD для всего батча ────────────────────────
        diff      = residuals - self._mahal_mu            # [N, F]
        md        = np.sqrt(np.clip(
            np.einsum('ij,jk,ik->i', diff, self._mahal_cov_inv, diff),
            0.0, None
        ))
        excess_md = np.maximum(0.0, md - self._mahal_md_p25)

        excess_smooth = (
            pd.Series(excess_md)
            .ewm(span=self.ewma_span, adjust=True)
            .mean()
            .values
        )

        ratio  = np.clip(excess_smooth / self._mahal_excess_failure, 0.0, 1.0)
        hi_arr = 100.0 * np.power(1.0 - ratio, HI_ALPHA)
        return list(np.clip(hi_arr, 0.0, 100.0))

    # ── Основной инференс ─────────────────────────────────────────
    def calculate_hi_batch(self, df_data: pd.DataFrame):
        """
        Рассчитывает Health Index для всего переданного окна данных.

        Возвращает:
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
        residuals = None      # [N, F] для v1/v2/v3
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
            residuals = X[:, -1, :] - preds[:, -1, :]   # [N_windows, F]

        elif is_pca:
            X = scaled
            try:
                rec       = self.model.inverse_transform(self.model.transform(X))
                preds     = rec
                residuals = X - rec
            except Exception as e:
                print(f"[ERROR] PCA inference error: {e}")
                return [0.0] * len(df_data), None

        elif is_iforest:
            X = scaled
            try:
                raw_scores = self.model.score_samples(X)
                inverted   = np.maximum(0.0, -raw_scores)
                mse_raw    = self._normalize_iforest(inverted)
            except Exception as e:
                print(f"[ERROR] iForest inference error: {e}")
                return [0.0] * len(df_data), None

            # iForest: скоры ≠ остатки → v2/v3 неприменимы, всегда v1
            if self.hi_method in ('v2', 'v3'):
                print(f"[WARN] Метод {self.hi_method} недоступен для iForest, используется v1")

            mse_smooth = pd.Series(mse_raw).ewm(span=self.ewma_span, adjust=True).mean().values
            thresh     = max(self.failure_threshold, 1e-9)
            ratio      = np.clip(mse_smooth / thresh, 0.0, 1.0)
            hi_arr     = 100.0 * np.power(1.0 - ratio, HI_ALPHA)
            hi_vals    = list(np.clip(hi_arr, 0.0, 100.0))

        else:
            # Keras Dense AE
            X = scaled
            try:
                preds     = self.model.predict(X, verbose=0)
                residuals = X - preds
            except Exception as e:
                print(f"[ERROR] Dense AE inference error: {e}")
                return [0.0] * len(df_data), None

        # ── Маршрутизация на HI-метод (для реконструирующих моделей) ──
        if residuals is not None and hi_vals is None:
            hi_method = self.hi_method

            # v3 недоступен для PCA: эталонное окно теряет смысл
            # без временно́й структуры остатков
            if hi_method == 'v3' and is_pca:
                print("[WARN] v3 недоступен для PCA, фолбэк на v1")
                hi_method = 'v1'

            if hi_method == 'v2':
                hi_vals = self._apply_hi_v2_ewma(residuals)
            elif hi_method == 'v3':
                hi_vals = self._apply_hi_v3_mahal(residuals)
            else:
                hi_vals = self._hi_from_residuals_v1(residuals)

        # ── Выравнивание длины (LSTM padding в начале) ────────────
        padding_len = len(df_data) - len(hi_vals)
        if padding_len > 0:
            full_hi = [hi_vals[0]] * padding_len + hi_vals
        else:
            full_hi = hi_vals

        return full_hi, preds

    # ── RUL ───────────────────────────────────────────────────────
    def get_rul(self, hi_history: list) -> tuple:
        ttf_hours, forecast_curve = self.rul_strategy.predict(hi_history)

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
