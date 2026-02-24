from abc import ABC, abstractmethod
import numpy as np
import warnings

class BaseRULModel(ABC):
    def __init__(self, lookback: int = 6, forecast_step: int = 12, confidence_thr: float = 98.0):
        self.lookback = lookback
        self.forecast_step = forecast_step
        self.confidence_thr = confidence_thr

    @abstractmethod
    def predict(self, hi_history: list) -> tuple[float, np.ndarray]:
        pass

class LinearRUL(BaseRULModel):
    def predict(self, hi_history: list) -> tuple[float, np.ndarray]:
        # 1. Проверка длины
        if len(hi_history) < self.lookback:
            return np.nan, np.array([])
            
        curr = hi_history[-1]
        
        # 2. Если HI хороший - RUL > 720
        if curr > self.confidence_thr:
            return np.inf, np.array([])
            
        y_s = np.array(hi_history[-self.lookback:])
        x_s = np.arange(len(y_s))
        
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', np.RankWarning)
                slope, inter = np.polyfit(x_s, y_s, 1)
        except:
            return np.nan, np.array([])

        # 3. Логика тренда
        # Если наклон положительный (растет) или очень мал (почти горизонт)
        if slope >= -0.01: 
            # Считаем, что деградации нет -> бесконечный ресурс
            fx = np.arange(len(y_s), len(y_s) + self.forecast_step)
            # Рисуем горизонтальную пунктирную линию
            forecast = np.full_like(fx, curr, dtype=float)
            return np.inf, forecast

        # 4. Расчет пересечения с нулем
        # 0 = slope * x + inter  =>  x_zero = -inter / slope
        # Нам нужно время относительно последней точки (которая имеет индекс len(y_s)-1)
        x_zero_global = -inter / slope
        time_to_failure = x_zero_global - (len(y_s) - 1)
        
        if time_to_failure < 0: time_to_failure = 0
        
        # Формируем линию
        steps = min(int(time_to_failure) + 5, self.forecast_step)
        fx = np.arange(len(y_s), len(y_s) + steps)
        forecast_curve = np.clip(slope * fx + inter, 0, 100)
        
        return float(time_to_failure), forecast_curve

class ExponentialRUL(BaseRULModel):
    # ... (Оставляем тот же код, что я давал в прошлом ответе) ...
    def predict(self, hi_history: list) -> tuple[float, np.ndarray]:
        if len(hi_history) < self.lookback: return np.nan, np.array([])
        curr = hi_history[-1]
        if curr > self.confidence_thr: return np.inf, np.array([])
        y_s = np.array(hi_history[-self.lookback:])
        y_s = np.clip(y_s, 1e-5, 100) 
        x_s = np.arange(len(y_s))
        try:
            b, ln_a = np.polyfit(x_s, np.log(y_s), 1)
        except: return np.nan, np.array([])
        if b >= -1e-5:
            fx = np.arange(len(y_s), len(y_s) + self.forecast_step)
            return np.inf, np.clip(np.exp(ln_a) * np.exp(b * fx), 0, 100)
        time_to_failure = (-ln_a) / b
        time_to_0 = time_to_failure - (len(y_s) - 1) 
        if time_to_0 < 0: time_to_0 = 0
        steps = min(int(time_to_0) + 5, self.forecast_step)
        fx = np.arange(len(y_s), len(y_s) + steps)
        forecast_curve = np.clip(np.exp(ln_a) * np.exp(b * fx), 0, 100)
        return float(time_to_0), forecast_curve

def get_rul_model(method_name: str, **kwargs) -> BaseRULModel:
    strategies = {"linear": LinearRUL, "exponential": ExponentialRUL}
    return strategies.get(method_name.lower(), LinearRUL)(**kwargs)