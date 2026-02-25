from abc import ABC, abstractmethod
import numpy as np
import warnings

# === Реестр моделей RUL ===
RUL_REGISTRY = {}

def register_rul(method_id: str, display_name: str):
    def wrapper(cls):
        RUL_REGISTRY[method_id] = {"class": cls, "label": display_name}
        return cls
    return wrapper

def get_available_rul_methods():
    return [{"label": info["label"], "value": code} for code, info in RUL_REGISTRY.items()]

# === Базовый класс ===
class BaseRULModel(ABC):
    def __init__(self, lookback: int = 48, forecast_step: int = 72, confidence_thr: float = 98.0):
        self.lookback = lookback
        self.forecast_step = forecast_step
        self.confidence_thr = confidence_thr

    @abstractmethod
    def predict(self, hi_history: list) -> tuple[float, np.ndarray]:
        pass

# === Имплементации ===

@register_rul("poly", "Полиномиальный (учет кривизны)")
class PolynomialRUL(BaseRULModel):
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
                warnings.simplefilter('ignore')
                a, b, c = np.polyfit(x_s, y_s, 2)
        except Exception:
            return np.nan, np.array([])

        # Производная в последней точке (направление графика прямо сейчас)
        current_slope = 2 * a * (len(y_s) - 1) + b

        # Если тренд идет вверх или строго ровно - ресурс бесконечен
        if current_slope >= -1e-4:
            return np.inf, np.full(self.forecast_step, curr)

        # Решаем квадратное уравнение a*t^2 + current_slope*t + curr = 0 (через Дискриминант)
        D = current_slope**2 - 4 * a * curr
        
        ttf = -1.0
        if D < 0:
            # Корней нет (график не коснется 0). Фолбэк на касательную прямую
            ttf = -curr / current_slope
        else:
            # Ищем минимальный положительный корень
            r1 = (-current_slope + np.sqrt(D)) / (2 * a) if a != 0 else -curr / current_slope
            r2 = (-current_slope - np.sqrt(D)) / (2 * a) if a != 0 else -curr / current_slope
            
            valid_roots = [r for r in (r1, r2) if r > 0]
            ttf = min(valid_roots) if valid_roots else -curr / current_slope

        # Защита от "мусорных" значений (NaN, Infinity, отрицательное время)
        if np.isnan(ttf) or np.isinf(ttf) or ttf < 0:
            ttf = 0.0

        steps = min(int(ttf) + 5, self.forecast_step)
        t_arr = np.arange(1, steps + 1)
        
        # Отрисовка параболы, выходящей строго из последней точки
        forecast_curve = np.clip(curr + current_slope * t_arr + a * (t_arr**2), 0, 100)
        
        return float(ttf), forecast_curve

@register_rul("linear", "Линейный тренд")
class LinearRUL(BaseRULModel):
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
                warnings.simplefilter('ignore')
                slope, inter = np.polyfit(x_s, y_s, 1)
        except Exception:
            return np.nan, np.array([])

        if slope >= -1e-4: 
            return np.inf, np.full(self.forecast_step, curr)

        ttf = -curr / slope
        if np.isnan(ttf) or np.isinf(ttf) or ttf < 0:
            ttf = 0.0
        
        steps = min(int(ttf) + 5, self.forecast_step)
        fx_relative = np.arange(1, steps + 1)
        forecast_curve = np.clip(curr + slope * fx_relative, 0, 100)
        
        return float(ttf), forecast_curve

@register_rul("exponential", "Экспоненциальный")
class ExponentialRUL(BaseRULModel):
    def predict(self, hi_history: list) -> tuple[float, np.ndarray]:
        if len(hi_history) < self.lookback: 
            return np.nan, np.array([])
            
        curr = hi_history[-1]
        if curr > self.confidence_thr: 
            return np.inf, np.array([])
        
        y_s = np.array(hi_history[-self.lookback:])
        y_s = np.clip(y_s, 1e-5, 100) 
        x_s = np.arange(len(y_s))
        
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                b, ln_a = np.polyfit(x_s, np.log(y_s), 1)
        except Exception:
            return np.nan, np.array([])
        
        if b >= -1e-5:
            return np.inf, np.full(self.forecast_step, curr)
        
        target = 1.0 
        if curr <= target:
            return 0.0, np.array([curr])
            
        ttf = np.log(target / curr) / b
        if np.isnan(ttf) or np.isinf(ttf) or ttf < 0:
            ttf = 0.0
        
        steps = min(int(ttf) + 5, self.forecast_step)
        t_arr = np.arange(1, steps + 1)
        forecast_curve = np.clip(curr * np.exp(b * t_arr), 0, 100)
        
        return float(ttf), forecast_curve

def get_rul_model(method_name: str, **kwargs) -> BaseRULModel:
    info = RUL_REGISTRY.get(method_name.lower())
    if not info: info = RUL_REGISTRY["linear"]
    return info["class"](**kwargs)