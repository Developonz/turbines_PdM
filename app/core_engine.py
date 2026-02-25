import numpy as np
import tensorflow as tf
import pandas as pd
import joblib
import json
from functools import lru_cache
from pathlib import Path

from config import get_model_path, get_scaler_path
from rul_models import get_rul_model

class PredictionEngine:
    def __init__(self, model_file: str, rul_method: str = "linear"):
        """
        Инициализация движка.
        Аргумент scaler_file убран, так как скейлер теперь жестко привязан через metadata.
        """
        self.model = None
        self.scaler = None
        self.expected_cols = []
        
        # Дефолтные значения (перезапишутся из метаданных)
        self.model_type = "lstm"
        self.window_size = 24
        self.ewma_span = 24
        self.failure_threshold = 0.05
        self.meta_scaler = None
        self.dataset_file = None # Имя датасета для UI
        
        # 1. Загрузка метаданных (Sidecar pattern)
        # Выполняем ПЕРЕД инициализацией RUL, чтобы знать ewma_span
        self._load_metadata(model_file)
        
        # 2. Инициализация стратегии RUL
        # ИСПРАВЛЕНИЕ: динамический lookback, чтобы алгоритм не запаздывал за сглаживанием
        dynamic_lookback = max(self.ewma_span * 2, 12)
        
        self.rul_strategy = get_rul_model(
            method_name=rul_method,
            lookback=dynamic_lookback, 
            forecast_step=12, 
            confidence_thr=98.0
        )

        # 3. Определение имени скейлера
        # Приоритет: Metadata -> Fallback (scaler_{model_name}.joblib)
        final_scaler = self.meta_scaler
        if not final_scaler:
            # Пытаемся угадать имя, если метаданных нет
            final_scaler = f"scaler_{Path(model_file).stem}.joblib"
            print(f"[WARN] Scaler not in metadata. Trying fallback: {final_scaler}")

        # 4. Загрузка тяжелых артефактов (Модель + Скейлер)
        self._load_system(model_file, final_scaler)

    def _load_metadata(self, model_file: str):
        """Ищет файл model.meta.json рядом с файлом модели"""
        try:
            m_path = get_model_path(model_file)
            # Пробуем разные варианты имен метафайла
            candidates = [
                m_path.with_suffix('.meta.json'),       # model.meta.json
                m_path.parent / (m_path.name + ".meta.json") # model.keras.meta.json
            ]
            
            meta_path = None
            for c in candidates:
                if c.exists():
                    meta_path = c
                    break
            
            if meta_path:
                with open(meta_path, 'r') as f:
                    meta = json.load(f)
                
                self.model_type = meta.get('model_type', 'lstm').lower()
                self.window_size = meta.get('window_size', 24)
                self.ewma_span = meta.get('ewma_span', 24)
                self.failure_threshold = meta.get('threshold', 0.05)
                self.meta_scaler = meta.get('scaler')
                self.dataset_file = meta.get('dataset')
                
                print(f"[INFO] Metadata loaded for {model_file}: Type={self.model_type}, Dataset={self.dataset_file}")
            else:
                print(f"[WARN] No metadata found for {model_file}. Using defaults.")
                
        except Exception as e:
            print(f"[ERROR] Failed to load metadata: {e}")

    def _load_system(self, model_file: str, scaler_file: str):
        # 1. Загрузка модели
        if not model_file: return
        try:
            m_path = get_model_path(model_file)
            
            # Scikit-learn (Joblib)
            if model_file.endswith(('.joblib', '.pkl')):
                self.model = joblib.load(m_path)
            # Keras / Tensorflow
            else:
                self.model = tf.keras.models.load_model(m_path)
                
            print(f"[INFO] Model loaded: {model_file}")
        except Exception as e:
            print(f"[CRITICAL] Model load failed: {e}")
            self.model = None

        # 2. Загрузка скейлера
        if not scaler_file: return

        s_path = get_scaler_path(scaler_file)
        if not s_path.exists():
            print(f"[CRITICAL] Scaler file missing: {s_path}")
            return

        try:
            self.scaler = joblib.load(s_path)
            # Извлекаем имена колонок для валидации
            if hasattr(self.scaler, 'feature_names_in_'):
                self.expected_cols = list(self.scaler.feature_names_in_)
            else:
                self.expected_cols = []
                print("[WARN] Scaler has no feature names stored.")
        except Exception as e:
            print(f"[CRITICAL] Scaler load failed: {e}")
            self.scaler = None

    def _preprocess(self, data: pd.DataFrame) -> np.ndarray:
        if self.scaler is None: raise ValueError("System not initialized")
        if data is None or data.empty: return np.array([])

        df = data.copy()
        
        # Выравнивание колонок
        if self.expected_cols:
            missing = set(self.expected_cols) - set(df.columns)
            if missing:
                # Создаем пустые колонки с NaN
                for c in missing: df[c] = np.nan
            
            # Оставляем только нужные в правильном порядке
            df = df[self.expected_cols]
            
            # ИСПРАВЛЕНИЕ: Убран bfill(), чтобы избежать заглядывания в будущее (Data Leakage). 
            # Оставляем ffill() и добиваем нулями (нуль после скейлинга обычно означает среднее)
            df = df.ffill().fillna(0.0)
        
        return self.scaler.transform(df)

    def calculate_hi_batch(self, df_data: pd.DataFrame):
        """
        Универсальный инференс. Сам решает, нарезать окна или нет.
        """
        if self.model is None or self.scaler is None:
            return [0.0] * len(df_data), None

        try:
            scaled_data = self._preprocess(df_data)
        except Exception as e:
            print(f"[ERROR] Preprocess failed: {e}")
            return [0.0] * len(df_data), None

        preds = None
        mse_raw = np.zeros(len(scaled_data))

        # === ВЕТВЛЕНИЕ ПО ТИПУ МОДЕЛИ ===
        
        # ВАР 1: Sequence Models (LSTM, GRU, RNN) -> 3D Input [Batch, Window, Feat]
        if self.model_type in ['lstm', 'rnn', 'gru', 'seq']:
            if len(scaled_data) < self.window_size:
                return [100.0] * len(scaled_data), None

            # Sliding Window
            X = np.array([scaled_data[i : i + self.window_size] 
                          for i in range(len(scaled_data) - self.window_size + 1)])
            
            preds = self.model.predict(X, verbose=0)
            
            # MSE считается по последнему шагу времени в окне
            mse_raw = np.mean(np.power(X[:, -1, :] - preds[:, -1, :], 2), axis=1)

        # ВАР 2: Point Models (Dense AE, PCA, iForest) -> 2D Input [Batch, Feat]
        else:
            X = scaled_data
            
            # Scikit-learn модели
            if hasattr(self.model, 'predict') or hasattr(self.model, 'score_samples'):
                try:
                    # PCA (Reconstruction Error)
                    if hasattr(self.model, 'inverse_transform'):
                        latent = self.model.transform(X)
                        reconst = self.model.inverse_transform(latent)
                        preds = reconst
                        mse_raw = np.mean(np.power(X - preds, 2), axis=1)
                    
                    # ИСПРАВЛЕНИЕ: Isolation Forest (Anomaly Score)
                    elif hasattr(self.model, 'score_samples'):
                        scores = self.model.score_samples(X)
                        # score_samples: норма ~ 0.1, аномалия < 0.
                        # Инвертируем и отсекаем отрицательные: теперь аномалия > 0, норма = 0.
                        # Это позволяет использовать ту же математику порогов, что и для MSE.
                        mse_raw = np.maximum(0, -scores) 
                        preds = None # Нет реконструкции, это нормально
                    
                    # Keras Dense AE (Reconstruction Error)
                    else:
                        preds = self.model.predict(X, verbose=0)
                        mse_raw = np.mean(np.power(X - preds, 2), axis=1)

                except Exception as e:
                    print(f"[ERROR] Inference logic error: {e}")
                    return [0.0] * len(df_data), None
            else:
                 print("[ERROR] Unknown model interface")
                 return [0.0] * len(df_data), None

        # === ОБЩАЯ ЧАСТЬ (Сглаживание и HI) ===
        
        # Сглаживание ошибки (EWMA)
        mse_smooth = pd.Series(mse_raw).ewm(span=self.ewma_span, adjust=True).mean().values
        
        thresh = max(self.failure_threshold, 1e-9)
        
        # Конвертация MSE -> HI (0..100%)
        # Если MSE > threshold, HI начинает падать
        hi_vals = [max(0, min(100, 100 * (1 - (m / thresh)))) for m in mse_smooth]
        
        # Выравнивание длины (padding в начале)
        padding_len = len(df_data) - len(hi_vals)
        if padding_len > 0:
            full_hi = [hi_vals[0]] * padding_len + hi_vals
        else:
            full_hi = hi_vals
        
        return full_hi, preds

    def get_rul(self, hi_history: list):
        """Делегирование в rul_strategy"""
        ttf_hours, forecast_curve = self.rul_strategy.predict(hi_history)
        
        if np.isnan(ttf_hours): return "Анализ...", []
        if np.isinf(ttf_hours) or ttf_hours > 720: return "> 720", forecast_curve
        
        rul_val = f"{int(ttf_hours)}" if ttf_hours >= 1 else "< 1"
        return rul_val, forecast_curve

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
            col_names = self.expected_cols if self.expected_cols else [f"S_{i}" for i in range(len(errs))]
            
            return pd.DataFrame({'S': col_names, 'E': errs}).sort_values('E', ascending=False)
        except Exception: 
            return pd.DataFrame()

# --- ФАБРИКА С КЭШИРОВАНИЕМ ---
@lru_cache(maxsize=5)
def get_cached_engine(model_file: str, rul_method: str = "linear", meta_mtime: float = 0) -> PredictionEngine:
    """
    Аргумент meta_mtime позволяет сбрасывать кэш именно для этой модели, 
    если файл метаданных на диске изменился.
    """
    print(f"[CACHE] Переинициализация движка: {model_file} (Метод RUL: {rul_method})")
    return PredictionEngine(model_file, rul_method)