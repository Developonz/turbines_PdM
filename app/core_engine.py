"""
core_engine.py — PredictionEngine и фабрика с кэшем.

Ключевые изменения:
  1. Нелинейный HI: HI = 100·(1−ratio)^α вместо 100·(1−ratio).
     Кривая выпуклая: долго остаётся высокой, затем резко падает →
     RUL-методы видят чётко выраженный нелинейный тренд.
  2. iForest: нормировка скоров через IQR батча (или через iforest_norm_factor
     из метаданных, если задан).
  3. RUL инициализируется с forecast_step=RUL_FORECAST_HORIZON (240 ч),
     а не захардкоженным 12.
  4. lookback для RUL берётся из RUL_LOOKBACK (240), а не ewma_span*2.
  5. confidence_thr из RUL_CONFIDENCE_THR.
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
    def __init__(self, model_file: str, rul_method: str = "linear"):
        """
        model_file — имя файла модели (относительно MODELS_DIR).
        rul_method — ключ из RUL_REGISTRY.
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
        # 95-й перцентиль аномальных скоров на train-данных (для iForest).
        # Если задан в метаданных — используется для точной нормировки.
        self.iforest_norm_factor: float | None = None

        # 1. Метаданные
        self._load_metadata(model_file)

        # 2. RUL-стратегия (все параметры из config, не хардкод)
        self.rul_strategy = get_rul_model(
            method_name   = rul_method,
            lookback      = RUL_LOOKBACK,
            forecast_step = RUL_FORECAST_HORIZON,
            confidence_thr= RUL_CONFIDENCE_THR,
        )

        # 3. Скейлер: из метаданных или угадываем по имени файла модели
        final_scaler = self.meta_scaler
        if not final_scaler:
            final_scaler = f"scaler_{Path(model_file).stem}.joblib"
            print(f"[WARN] Scaler not in metadata. Trying fallback: {final_scaler}")

        # 4. Загрузка тяжёлых артефактов
        self._load_system(model_file, final_scaler)

    # ── Загрузка метаданных (sidecar .meta.json) ──────────────────
    def _load_metadata(self, model_file: str):
        try:
            m_path = get_model_path(model_file)
            candidates = [
                m_path.with_suffix('.meta.json'),              # model.meta.json
                m_path.parent / (m_path.name + '.meta.json'), # model.keras.meta.json
            ]
            meta_path = next((c for c in candidates if c.exists()), None)

            if meta_path:
                with open(meta_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)

                self.model_type          = meta.get('model_type', 'lstm').lower()
                self.window_size         = int(meta.get('window_size', 24))
                self.ewma_span           = int(meta.get('ewma_span', 24))
                self.failure_threshold   = float(meta.get('threshold', 0.05))
                self.meta_scaler         = meta.get('scaler')
                self.dataset_file        = meta.get('dataset')
                self.iforest_norm_factor = meta.get('iforest_norm_factor')  # опционально

                print(
                    f"[INFO] Metadata OK: {model_file} | "
                    f"type={self.model_type}, window={self.window_size}, "
                    f"ewma={self.ewma_span}, threshold={self.failure_threshold}"
                )
            else:
                print(f"[WARN] No metadata found for {model_file}. Using defaults.")

        except Exception as e:
            print(f"[ERROR] Metadata load failed ({model_file}): {e}")

    # ── Загрузка модели и скейлера ────────────────────────────────
    def _load_system(self, model_file: str, scaler_file: str):
        # Модель
        if model_file:
            try:
                m_path = get_model_path(model_file)
                if not m_path.exists():
                    print(f"[CRITICAL] Model file missing: {m_path}")
                else:
                    self.model = tf.keras.models.load_model(str(m_path), compile=False)
                    print(f"[INFO] Model loaded: {model_file}")
            except Exception as e:
                print(f"[CRITICAL] Model load failed ({model_file}): {e}")
                self.model = None

        # Скейлер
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
                    print(
                        "[WARN] Scaler has no feature_names_in_. "
                        "Fit scaler on DataFrame (not np.array) to enable sensor diagnostics."
                    )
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
            # Добиваем отсутствующие колонки NaN, берём нужные в правильном порядке
            for col in set(self.expected_cols) - set(df.columns):
                df[col] = np.nan
            df = df[self.expected_cols]

        # ffill — убираем пропуски без заглядывания в будущее; остаток → 0
        df = df.ffill().fillna(0.0)
        return self.scaler.transform(df)

    # ── iForest: нормировка скоров ────────────────────────────────
    def _normalize_iforest(self, inverted: np.ndarray) -> np.ndarray:
        """
        Приводит инвертированные iForest-скоры (≥ 0) к шкале, совместимой
        с MSE-порогом (failure_threshold).

        Приоритет:
          1. iforest_norm_factor из метаданных — самый точный способ.
             Значение = 95-й перцентиль скоров на НОРМАЛЬНЫХ train-данных.
             Добавьте в .meta.json: "iforest_norm_factor": <число>.
          2. Авто-оценка через IQR текущего батча.
             Работает нормально, если батч не целиком аномальный.

        После нормировки: «нормальный» скор → ~0, аномальный → > failure_threshold.
        """
        if self.iforest_norm_factor and self.iforest_norm_factor > 1e-8:
            # Точная нормировка: p95_train → failure_threshold
            return np.clip(
                inverted / self.iforest_norm_factor * self.failure_threshold,
                0.0, None
            )

        # Авто-нормировка через IQR
        q25 = np.percentile(inverted, 25)
        q75 = np.percentile(inverted, 75)
        iqr = q75 - q25

        if iqr < 1e-8:
            # Вырожденный случай: все скоры почти одинаковы
            return inverted

        # «Нормальный» = ниже q25; аномальный = q25 + k*IQR
        normalized = np.maximum(0.0, (inverted - q25) / iqr) * self.failure_threshold
        return normalized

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

        preds   = None
        mse_raw = np.zeros(len(scaled))

        # ── Ветвление по архитектуре ─────────────────────────────
        if self.model_type in ('lstm', 'rnn', 'gru', 'seq'):
            # Sequence-модели: 3D вход [Batch, Window, Features]
            if len(scaled) < self.window_size:
                return [100.0] * len(df_data), None

            X = np.array([
                scaled[i: i + self.window_size]
                for i in range(len(scaled) - self.window_size + 1)
            ])
            preds   = self.model.predict(X, verbose=0)
            # MSE по последнему шагу в окне
            mse_raw = np.mean(np.square(X[:, -1, :] - preds[:, -1, :]), axis=1)

        else:
            # Point-модели: 2D вход [Batch, Features]
            X = scaled
            try:
                if hasattr(self.model, 'inverse_transform'):
                    # PCA: реконструкция через латентное пространство
                    rec    = self.model.inverse_transform(self.model.transform(X))
                    preds  = rec
                    mse_raw = np.mean(np.square(X - rec), axis=1)

                elif hasattr(self.model, 'score_samples'):
                    # Isolation Forest: аномальность через score_samples
                    raw_scores = self.model.score_samples(X)
                    # score_samples: выше (менее отрицательный) = нормальнее.
                    # Инвертируем: выше → аномальнее.
                    inverted = np.maximum(0.0, -raw_scores)
                    mse_raw  = self._normalize_iforest(inverted)
                    preds    = None

                else:
                    # Keras Dense AE: реконструкция
                    preds   = self.model.predict(X, verbose=0)
                    mse_raw = np.mean(np.square(X - preds), axis=1)

            except Exception as e:
                print(f"[ERROR] Inference error: {e}")
                return [0.0] * len(df_data), None

        # ── Сглаживание EWMA ────────────────────────────────────
        mse_smooth = pd.Series(mse_raw).ewm(span=self.ewma_span, adjust=True).mean().values

        # ── Нелинейный Health Index ──────────────────────────────
        # Формула: HI = 100 · (1 − ratio)^α, ratio = mse / threshold ∈ [0, 1]
        #
        # При α = 0.5 (из config.HI_ALPHA) кривая выпуклая:
        #   - Лёгкая аномалия (ratio=0.25): HI = 86.6 %  (вместо 75 % при α=1)
        #   - Умеренная      (ratio=0.50): HI = 70.7 %  (вместо 50 %)
        #   - Тяжёлая        (ratio=0.75): HI = 50.0 %  (вместо 25 %)
        #   - Отказ          (ratio=1.00): HI =  0.0 %
        #
        # Это даёт RUL-методам хорошо выраженный нелинейный тренд.
        thresh = max(self.failure_threshold, 1e-9)
        ratio  = np.clip(mse_smooth / thresh, 0.0, 1.0)
        hi_arr = 100.0 * np.power(1.0 - ratio, HI_ALPHA)
        hi_vals = list(np.clip(hi_arr, 0.0, 100.0))

        # ── Выравнивание длины (LSTM padding в начале) ───────────
        padding_len = len(df_data) - len(hi_vals)
        if padding_len > 0:
            full_hi = [hi_vals[0]] * padding_len + hi_vals
        else:
            full_hi = hi_vals

        return full_hi, preds

    # ── RUL (делегируем в стратегию) ──────────────────────────────
    def get_rul(self, hi_history: list) -> tuple:
        """
        Возвращает (rul_str, forecast_curve_list).
        rul_str: строка для отображения ("150", "> 720", "Анализ...", "< 1").
        """
        ttf_hours, forecast_curve = self.rul_strategy.predict(hi_history)

        if np.isnan(ttf_hours):
            return "Анализ...", []
        if np.isinf(ttf_hours) or ttf_hours > RUL_MAX_DISPLAY_HOURS:
            return f"> {RUL_MAX_DISPLAY_HOURS}", list(forecast_curve) if len(forecast_curve) > 0 else []

        rul_str = f"{int(ttf_hours)}" if ttf_hours >= 1.0 else "< 1"
        return rul_str, list(forecast_curve)

    # ── Диагностика (локализация аномалии по сенсорам) ────────────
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
@lru_cache(maxsize=5)
def get_cached_engine(
    model_file: str,
    rul_method: str   = "linear",
    meta_mtime: float = 0.0,
) -> PredictionEngine:
    """
    Возвращает закэшированный PredictionEngine.

    meta_mtime — mtime файла .meta.json. Изменился файл → другой mtime →
    lru_cache создаёт новый движок вместо возврата старого из кэша.
    Передавайте os.path.getmtime(meta_path) при каждом вызове.
    """
    print(f"[CACHE] Init engine: {model_file} | RUL: {rul_method}")
    return PredictionEngine(model_file, rul_method)