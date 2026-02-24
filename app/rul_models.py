# app/rul_models.py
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
        """
        Принимает историю Health Index.
        Возвращает:
        - time_to_failure (float): Часов до отказа (np.nan если мало данных, np.inf если всё ок).
        - forecast_curve (np.ndarray): Значения прогноза для графика.
        """
        pass

class LinearRUL(BaseRULModel):
    """Классическая линейная экстраполяция (как было раньше, но безопаснее)"""
    def predict(self, hi_history: list) -> tuple[float, np.ndarray]:
        if len(hi_history) < self.lookback:
            return np.nan, np.array([])
            
        curr = hi_history[-1]
        if curr > self.confidence_thr:
            return np.inf, np.array([])
            
        y_s = np.array(hi_history[-self.lookback:])
        x_s = np.arange(len(y_s))
        
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', np.RankWarning)
                slope, inter = np.polyfit(x_s, y_s, 1)
        except Exception:
            return np.nan, np.array([])

        # Если деградации нет (график ровный или растет)
        if slope >= -1e-5:
            fx = np.arange(len(y_s), len(y_s) + self.forecast_step)
            return np.inf, np.clip(slope * fx + inter, 0, 100)

        # Считаем точку пересечения с нулем
        time_to_0 = -curr / slope
        steps = min(int(time_to_0) + 5, self.forecast_step)
        fx = np.arange(len(y_s), len(y_s) + steps)
        forecast_curve = np.clip(slope * fx + inter, 0, 100)
        
        return float(time_to_0), forecast_curve

class ExponentialRUL(BaseRULModel):
    """
    Экспоненциальная экстраполяция (y = a * e^(b*x)). 
    Отлично подходит для ускоряющейся деградации подшипников/роторов.
    """
    def predict(self, hi_history: list) -> tuple[float, np.ndarray]:
        if len(hi_history) < self.lookback:
            return np.nan, np.array([])
            
        curr = hi_history[-1]
        if curr > self.confidence_thr:
            return np.inf, np.array([])
            
        y_s = np.array(hi_history[-self.lookback:])
        # Защита от логарифма нуля или отрицательных чисел
        y_s = np.clip(y_s, 1e-5, 100) 
        x_s = np.arange(len(y_s))
        
        try:
            # Линеаризуем экспоненту через натуральный логарифм: ln(y) = ln(a) + b*x
            b, ln_a = np.polyfit(x_s, np.log(y_s), 1)
        except Exception:
            return np.nan, np.array([])

        if b >= -1e-5:
            fx = np.arange(len(y_s), len(y_s) + self.forecast_step)
            return np.inf, np.clip(np.exp(ln_a) * np.exp(b * fx), 0, 100)

        # Решаем уравнение: a * e^(b*x) = 1 (Считаем HI=1% за отказ, т.к. ln(0) нельзя)
        # b*x = ln(1/a) => x = -ln(a)/b
        time_to_failure = (-ln_a) / b
        # Вычитаем текущий индекс, чтобы получить "осталось часов"
        time_to_0 = time_to_failure - (len(y_s) - 1) 
        
        if time_to_0 < 0: time_to_0 = 0
        
        steps = min(int(time_to_0) + 5, self.forecast_step)
        fx = np.arange(len(y_s), len(y_s) + steps)
        forecast_curve = np.clip(np.exp(ln_a) * np.exp(b * fx), 0, 100)
        
        return float(time_to_0), forecast_curve

# --- ФАБРИКА СТРАТЕГИЙ ---
def get_rul_model(method_name: str, **kwargs) -> BaseRULModel:
    """Возвращает нужный класс математики по строковому ключу"""
    strategies = {
        "linear": LinearRUL,
        "exponential": ExponentialRUL
    }
    model_class = strategies.get(method_name.lower(), LinearRUL)
    return model_class(**kwargs)