import numpy as np
import tensorflow as tf
import pandas as pd
import joblib
from pathlib import Path

from config import (
    get_model_path,
    get_scaler_path,
    WINDOW_SIZE, CALIBRATION_MULT, EWMA_SPAN, 
    RUL_CONFIDENCE_THR, RUL_LOOKBACK, FORECAST_STEP
)

class PredictionEngine:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.failure_threshold = 1.0
        # Кеш имен колонок, чтобы не дергать скейлер каждый раз
        self.expected_cols = None

    def load_system(self, model_file: str, scaler_file: str):
        # 1. Загрузка модели
        if not model_file: return
        try:
            self.model = tf.keras.models.load_model(get_model_path(model_file))
            print(f"[INFO] Model loaded: {model_file}")
        except Exception as e:
            print(f"[CRITICAL] Model load failed: {e}")
            self.model = None

        # 2. Загрузка скейлера
        if not scaler_file:
            print("[CRITICAL] Scaler config missing")
            self.scaler = None
            return

        s_path = get_scaler_path(scaler_file)
        if not s_path.exists():
            print(f"[CRITICAL] Scaler file missing: {s_path}")
            self.scaler = None
            return

        try:
            self.scaler = joblib.load(s_path)
            print(f"[INFO] Scaler loaded: {scaler_file}")
            
            # Извлекаем ожидаемые колонки
            if hasattr(self.scaler, 'feature_names_in_'):
                self.expected_cols = list(self.scaler.feature_names_in_)
                print(f"[INFO] Scaler expects {len(self.expected_cols)} features: {self.expected_cols[:3]}...")
            else:
                self.expected_cols = None
                print("[WARN] Scaler has no feature names stored. Column order is CRITICAL.")
                
        except Exception as e:
            print(f"[CRITICAL] Scaler load failed: {e}")
            self.scaler = None

    def _preprocess(self, data):
        """
        Принимает DataFrame, выравнивает колонки под скейлер и трансформирует.
        """
        if self.scaler is None:
            raise ValueError("System not initialized")
            
        if data is None or len(data) == 0:
            return np.array([])

        # Если вдруг пришел Series (одна строка), делаем DataFrame
        if isinstance(data, pd.Series):
            data = data.to_frame().T

        # Если пришел Numpy (это плохо, но подстрахуемся), мы не можем проверить имена
        if isinstance(data, np.ndarray):
            # print("[WARN] Received Numpy array in preprocess. Feature names check skipped.")
            # Если 1D массив, решейпим
            if data.ndim == 1: data = data.reshape(1, -1)
            return self.scaler.transform(data)

        # === ГЛАВНАЯ ЛОГИКА: Выравнивание колонок ===
        if self.expected_cols:
            # Проверяем, есть ли все нужные колонки
            missing = set(self.expected_cols) - set(data.columns)
            if missing:
                print(f"[ERROR] Input data missing columns: {missing}")
                # Критичная ситуация. Можно либо падать, либо заполнять нулями.
                # Для продакшна лучше заполнить нулями, чтобы не крашить UI, но логгировать
                for c in missing:
                    data[c] = 0.0
            
            # Оставляем только нужные и в НУЖНОМ ПОРЯДКЕ
            data = data[self.expected_cols]
        
        return self.scaler.transform(data)

    def calibrate(self, df_data):
        """
        Калибровка. Принимает DataFrame.
        """
        if self.model is None or self.scaler is None: return 0.0

        try:
            # _preprocess вернет numpy array
            scaled_data = self._preprocess(df_data)
        except Exception as e:
            print(f"[ERROR] Calibration preprocess failed: {e}")
            return 0.0

        X = []
        if len(scaled_data) <= WINDOW_SIZE:
            self.failure_threshold = 0.05 
            return 0.0
            
        for i in range(len(scaled_data) - WINDOW_SIZE + 1):
            X.append(scaled_data[i : i + WINDOW_SIZE])
        
        if not X: return 0.0
        X_arr = np.array(X)
        
        preds = self.model.predict(X_arr, verbose=0)
        
        # MSE в масштабированном пространстве
        mse_raw = np.mean(np.power(X_arr[:, -1, :] - preds[:, -1, :], 2), axis=1)
        mse_smooth = pd.Series(mse_raw).ewm(span=EWMA_SPAN).mean().values
        
        # Порог = 99 перцентиль * множитель
        baseline_mse = np.percentile(mse_smooth, 99)
        self.failure_threshold = baseline_mse * CALIBRATION_MULT
        
        print(f"[INFO] Threshold calibrated: {self.failure_threshold:.6f} (Base: {baseline_mse:.6f})")
        return baseline_mse

    def calculate_hi_batch(self, df_data):
        """
        Инференс. Принимает DataFrame.
        """
        if self.model is None or self.scaler is None:
            return [0.0] * len(df_data), None

        try:
            scaled_data = self._preprocess(df_data)
        except Exception as e:
            print(f"[ERROR] Inference preprocess failed: {e}")
            return [0.0] * len(df_data), None

        if len(scaled_data) < WINDOW_SIZE:
            # Возвращаем 100%, пока накапливаем буфер
            return [100.0] * len(scaled_data), None

        X = []
        for i in range(len(scaled_data) - WINDOW_SIZE + 1):
            X.append(scaled_data[i : i + WINDOW_SIZE])
        
        X_arr = np.array(X)
        preds = self.model.predict(X_arr, verbose=0)
        
        # MSE
        mse_raw = np.mean(np.power(X_arr[:, -1, :] - preds[:, -1, :], 2), axis=1)
        mse_smooth = pd.Series(mse_raw).ewm(span=EWMA_SPAN, adjust=True).mean().values
        
        thresh = self.failure_threshold if self.failure_threshold > 1e-9 else 1.0
        
        # HI Calculation
        hi_vals = [max(0, min(100, 100 * (1 - (m / thresh)))) for m in mse_smooth]
        
        # Добиваем начало списка (так как окно съедает первые WINDOW_SIZE точек)
        # В реальном стриминге это обрабатывается буфером, здесь для UI просто дублируем первый HI
        padding = [hi_vals[0]] * (len(df_data) - len(hi_vals))
        full_hi = padding + hi_vals
        
        return full_hi, preds

    def get_rul(self, hi_history):
        # ... (Код RUL без изменений, он работает с простым списком float) ...
        if len(hi_history) < RUL_LOOKBACK: return "Анализ...", []
        curr = hi_history[-1]
        
        if curr > RUL_CONFIDENCE_THR: return "> 720 ч.", []
        
        y_s = np.array(hi_history[-RUL_LOOKBACK:])
        x_s = np.arange(len(y_s))
        
        try: slope, inter = np.polyfit(x_s, y_s, 1)
        except: return "Ошибка", []
        
        if slope >= -0.05:
            fx = np.arange(len(y_s), len(y_s) + FORECAST_STEP)
            return "> 720 ч.", slope * fx + inter
            
        time_to_0 = -curr / slope
        # Ограничим отображение 720 часами (месяц)
        rul_val = "> 720 ч." if time_to_0 > 720 else (f"{int(time_to_0)} ч." if time_to_0 >= 1 else "< 1 ч.")
        
        steps = min(int(time_to_0) + 5, FORECAST_STEP)
        fx = np.arange(len(y_s), len(y_s) + steps)
        return rul_val, np.maximum(slope * fx + inter, 0)

    def get_diagnostics(self, row_data_raw, pred_row_scaled, names):
        """
        row_data_raw: Series или DataFrame (1 строка) сырых данных
        pred_row_scaled: Numpy array (1 строка) предсказаний
        """
        if self.scaler is None: return pd.DataFrame()
        
        try:
            # Превращаем сырую строку в масштабированную
            # Обязательно передаем как DataFrame с именами!
            if isinstance(row_data_raw, pd.Series):
                row_data_raw = row_data_raw.to_frame().T
            
            real_scaled = self._preprocess(row_data_raw).flatten()
            pred_scaled = pred_row_scaled.flatten()
            
            if len(real_scaled) != len(pred_scaled):
                return pd.DataFrame()
                
            errs = np.power(real_scaled - pred_scaled, 2)
            
            # names берем из expected_cols, если есть, чтобы порядок совпадал
            col_names = self.expected_cols if self.expected_cols else names
            
            return pd.DataFrame({'S': col_names, 'E': errs}).sort_values('E', ascending=False)
            
        except Exception as e:
            print(f"[ERROR] Diagnostics failed: {e}")
            return pd.DataFrame()
        

    def get_expected_columns(self):
        """Возвращает список колонок, которые ждет скейлер"""
        return self.expected_cols if self.expected_cols else []