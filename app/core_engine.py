import numpy as np
import tensorflow as tf
import pandas as pd
import joblib
from functools import lru_cache

from config import get_model_path, get_scaler_path

class PredictionEngine:
    def __init__(self, model_file: str, scaler_file: str):
        """
        Инициализация движка под конкретную модель.
        Параметры инференса теперь принадлежат объекту, а не глобальному конфигу.
        """
        self.model = None
        self.scaler = None
        self.expected_cols = []
        
        # --- Гиперпараметры модели (Пока хардкод, в Этапе 2 будем брать из metadata.json) ---
        self.window_size = 24
        self.ewma_span = 24
        self.failure_threshold = 0.05  # Базовый порог из этапа обучения
        self.rul_lookback = 6
        self.rul_confidence_thr = 98.0
        self.forecast_step = 12

        self._load_system(model_file, scaler_file)

    def _load_system(self, model_file: str, scaler_file: str):
        if not model_file: return
        try:
            self.model = tf.keras.models.load_model(get_model_path(model_file))
            print(f"[INFO] Model loaded: {model_file}")
        except Exception as e:
            print(f"[CRITICAL] Model load failed: {e}")
            self.model = None

        if not scaler_file:
            print("[CRITICAL] Scaler config missing")
            return

        s_path = get_scaler_path(scaler_file)
        if not s_path.exists():
            print(f"[CRITICAL] Scaler file missing: {s_path}")
            return

        try:
            self.scaler = joblib.load(s_path)
            print(f"[INFO] Scaler loaded: {scaler_file}")
            
            if hasattr(self.scaler, 'feature_names_in_'):
                self.expected_cols = list(self.scaler.feature_names_in_)
            else:
                self.expected_cols = []
                print("[WARN] Scaler has no feature names stored. Relying on default extraction.")
                
        except Exception as e:
            print(f"[CRITICAL] Scaler load failed: {e}")
            self.scaler = None

    def _preprocess(self, data: pd.DataFrame) -> np.ndarray:
        """
        Принимает DataFrame, выравнивает колонки под скейлер и безопасно заполняет пропуски.
        """
        if self.scaler is None:
            raise ValueError("System not initialized")
            
        if data is None or data.empty:
            return np.array([])

        df = data.copy()

        # Выравнивание колонок
        if self.expected_cols:
            missing = set(self.expected_cols) - set(df.columns)
            if missing:
                # ВАЖНО: Вместо нулей ставим NaN, затем безопасно интерполируем
                for c in missing:
                    df[c] = np.nan
            
            # Оставляем только нужные колонки в правильном порядке
            df = df[self.expected_cols]
            
            # Безопасная импутация (заполнение пропусков)
            # ffill - берет предыдущее значение, bfill - следующее (если начало), fillna(0) - крайний фоллбэк
            df = df.ffill().bfill().fillna(0.0)
        
        return self.scaler.transform(df)

    def calculate_hi_batch(self, df_data: pd.DataFrame):
        """
        Инференс. Принимает DataFrame любой ширины (сам отфильтрует нужное).
        """
        if self.model is None or self.scaler is None:
            return [0.0] * len(df_data), None

        try:
            scaled_data = self._preprocess(df_data)
        except Exception as e:
            print(f"[ERROR] Inference preprocess failed: {e}")
            return [0.0] * len(df_data), None

        if len(scaled_data) < self.window_size:
            return [100.0] * len(scaled_data), None

        # Подготовка окон (батчей)
        X = np.array([scaled_data[i : i + self.window_size] 
                      for i in range(len(scaled_data) - self.window_size + 1)])
        
        preds = self.model.predict(X, verbose=0)
        
        # Расчет MSE
        mse_raw = np.mean(np.power(X[:, -1, :] - preds[:, -1, :], 2), axis=1)
        mse_smooth = pd.Series(mse_raw).ewm(span=self.ewma_span, adjust=True).mean().values
        
        thresh = max(self.failure_threshold, 1e-9)
        
        # Расчет Health Index (HI)
        hi_vals = [max(0, min(100, 100 * (1 - (m / thresh)))) for m in mse_smooth]
        
        # Добиваем начало списка
        padding = [hi_vals[0]] * (len(df_data) - len(hi_vals))
        full_hi = padding + hi_vals
        
        return full_hi, preds

    def get_rul(self, hi_history: list):
        """
        Экстраполяция остаточного ресурса.
        В Этапе 2 мы заменим эту логику на паттерн Strategy (выбор метода из админки).
        """
        if len(hi_history) < self.rul_lookback: 
            return "Анализ...", []
        
        curr = hi_history[-1]
        if curr > self.rul_confidence_thr: 
            return "> 720 ч.", []
        
        y_s = np.array(hi_history[-self.rul_lookback:])
        x_s = np.arange(len(y_s))
        
        try: 
            slope, inter = np.polyfit(x_s, y_s, 1)
        except: 
            return "Ошибка", []
        
        if slope >= -0.05:
            fx = np.arange(len(y_s), len(y_s) + self.forecast_step)
            return "> 720 ч.", slope * fx + inter
            
        time_to_0 = -curr / slope
        rul_val = "> 720 ч." if time_to_0 > 720 else (f"{int(time_to_0)} ч." if time_to_0 >= 1 else "< 1 ч.")
        
        steps = min(int(time_to_0) + 5, self.forecast_step)
        fx = np.arange(len(y_s), len(y_s) + steps)
        
        return rul_val, np.maximum(slope * fx + inter, 0)

    def get_diagnostics(self, row_data_raw: pd.DataFrame, pred_row_scaled: np.ndarray):
        """
        Возвращает DataFrame с ошибками (MSE) по каждому сенсору.
        """
        if self.scaler is None: return pd.DataFrame()
        
        try:
            real_scaled = self._preprocess(row_data_raw).flatten()
            pred_scaled = pred_row_scaled.flatten()
            
            if len(real_scaled) != len(pred_scaled):
                return pd.DataFrame()
                
            errs = np.power(real_scaled - pred_scaled, 2)
            col_names = self.expected_cols if self.expected_cols else [f"Sensor_{i}" for i in range(len(errs))]
            
            return pd.DataFrame({'S': col_names, 'E': errs}).sort_values('E', ascending=False)
            
        except Exception as e:
            print(f"[ERROR] Diagnostics failed: {e}")
            return pd.DataFrame()

# --- ФАБРИКА С КЭШИРОВАНИЕМ В ОПЕРАТИВНОЙ ПАМЯТИ ---
@lru_cache(maxsize=5)
def get_cached_engine(model_file: str, scaler_file: str) -> PredictionEngine:
    """
    Гарантирует, что модель (весящая сотни МБ) загрузится в оперативную память только 1 раз.
    """
    print(f"[CACHE] Initializing PredictionEngine for: {model_file} | {scaler_file}")
    return PredictionEngine(model_file, scaler_file)