"""
rul_models.py — Стратегии расчёта Remaining Useful Life (RUL).

Все методы:
  • получают на вход list[float] значений HI (0–100 %) в хронологическом порядке
  • возвращают (ttf_hours, forecast_curve):
      - ttf_hours:      float  — часов до RUL_FAILURE_THR
                        np.nan — мало данных
                        np.inf — агрегат здоров / восстанавливается
      - forecast_curve: np.ndarray длиной ≤ forecast_step, начиная с t+1

Ключевые исправления:
  1. _is_recovering — проверяет локальный тренд последних N точек.
     Если HI растёт (восстановление) → всегда inf, независимо от формы
     всей параболы/кривой. Устраняет ситуацию "RUL=8ч при растущем прогнозе".

  2. PolynomialRUL: убран `sqrt(max(D, 0))`.
     D < 0 означает, что минимум параболы лежит выше failure_thr →
     кривая никогда не достигает отказа → TTF = inf.
     Старый код форсировал D=0 и находил фиктивный корень.

  3. _get_declining_window — берём только фазу деградации (после последнего
     "здорового" значения), игнорируя плато HI ≈ 100 %.

  4. TTF считается до RUL_FAILURE_THR (не до нуля).

  5. forecast_step = RUL_FORECAST_HORIZON (240 ч), не 12.
"""

from abc import ABC, abstractmethod
import numpy as np
import warnings
from config import (
    RUL_LOOKBACK,
    RUL_FORECAST_HORIZON,
    RUL_CONFIDENCE_THR,
    RUL_FAILURE_THR,
)

# ── Реестр ────────────────────────────────────────────────────────
RUL_REGISTRY: dict = {}


def register_rul(method_id: str, display_name: str):
    def wrapper(cls):
        RUL_REGISTRY[method_id] = {"class": cls, "label": display_name}
        return cls
    return wrapper


def get_available_rul_methods() -> list:
    return [{"label": info["label"], "value": code} for code, info in RUL_REGISTRY.items()]


# ── Базовый класс ─────────────────────────────────────────────────
class BaseRULModel(ABC):
    def __init__(
        self,
        lookback: int         = RUL_LOOKBACK,
        forecast_step: int    = RUL_FORECAST_HORIZON,
        confidence_thr: float = RUL_CONFIDENCE_THR,
    ):
        self.lookback       = lookback
        self.forecast_step  = forecast_step
        self.confidence_thr = confidence_thr
        self.failure_thr    = RUL_FAILURE_THR

    def _get_declining_window(
        self,
        hi_array:   np.ndarray,
        stable_thr: float = 95.0,
        min_points: int   = 12,
    ) -> np.ndarray:
        """
        Возвращает только фазу деградации: всё после последней «здоровой» точки
        (HI ≥ stable_thr). Убирает плато в начале истории, которое тянет slope → 0.
        """
        arr      = hi_array[-self.lookback:]
        high_idx = np.where(arr >= stable_thr)[0]
        if len(high_idx) > 0:
            segment = arr[high_idx[-1]:]
            if len(segment) >= min_points:
                return segment
        return arr

    def _is_recovering(self, declining_window: np.ndarray, recent_n: int = 12) -> bool:
        """
        Возвращает True, если текущий локальный тренд — восстановление (рост HI).

        Проверяет наклон линейной регрессии по последним recent_n точкам
        declining_window. Если slope > порога → оборудование восстанавливается
        → RUL = inf, прогноз не имеет смысла.

        Почему это необходимо:
          Без этой проверки параболический/экспоненциальный фит по всему
          declining_window может иметь отрицательный суммарный slope
          (общая деградация больше восстановления), но в последних точках
          HI растёт. В итоге TTF = маленькое число, а forecast идёт вверх —
          явное противоречие.

        recent_n = 12 часов — достаточно, чтобы отфильтровать шум,
        но достаточно коротко, чтобы поймать реальное начало восстановления.
        """
        n      = min(recent_n, len(declining_window))
        recent = declining_window[-n:]
        if len(recent) < 3:
            return False
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            slope, _ = np.polyfit(np.arange(len(recent), dtype=float), recent, 1)
        # Порог 0.05 %/ч: игнорируем флуктуации < 0.05 %/ч, считаем их шумом
        return float(slope) > 0.05

    @abstractmethod
    def predict(self, hi_history: list) -> tuple:
        pass


# ── Линейный ─────────────────────────────────────────────────────
@register_rul("linear", "Линейный тренд")
class LinearRUL(BaseRULModel):
    """
    Прямая по фазе деградации. Базовый метод и фолбэк для ансамбля.
    """
    def predict(self, hi_history: list) -> tuple:
        arr  = np.array(hi_history, dtype=float)
        curr = arr[-1]

        if len(arr) < 4:
            return np.nan, np.array([])
        if curr > self.confidence_thr:
            return np.inf, np.array([])
        if curr <= self.failure_thr:
            return 0.0, np.zeros(self.forecast_step)

        y_s = self._get_declining_window(arr)

        # Локальный тренд восходящий → восстановление → inf
        if self._is_recovering(y_s):
            return np.inf, np.full(self.forecast_step, curr)

        x_s = np.arange(len(y_s), dtype=float)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                slope, _ = np.polyfit(x_s, y_s, 1)
        except Exception:
            return np.nan, np.array([])

        if slope >= -1e-4:
            return np.inf, np.full(self.forecast_step, curr)

        ttf = (self.failure_thr - curr) / slope
        if not np.isfinite(ttf) or ttf < 0:
            ttf = 0.0

        t_arr    = np.arange(1.0, self.forecast_step + 1.0)
        forecast = np.clip(curr + slope * t_arr, 0.0, 100.0)
        return float(ttf), forecast


# ── Полиномиальный ────────────────────────────────────────────────
@register_rul("poly", "Полиномиальный (учёт кривизны)")
class PolynomialRUL(BaseRULModel):
    """
    Парабола по фазе деградации. Учитывает ускорение/замедление деградации.

    Исправления:
      • _is_recovering — ранний выход при восстановлении.
      • D < 0 больше не форсируется в 0. D < 0 при a > 0 означает, что
        минимум параболы выше failure_thr — кривая никогда не достигнет отказа
        → TTF = inf (не фиктивный корень через sqrt(max(D,0))).
    """
    def predict(self, hi_history: list) -> tuple:
        arr  = np.array(hi_history, dtype=float)
        curr = arr[-1]

        if len(arr) < 6:
            return np.nan, np.array([])
        if curr > self.confidence_thr:
            return np.inf, np.array([])
        if curr <= self.failure_thr:
            return 0.0, np.zeros(self.forecast_step)

        y_s = self._get_declining_window(arr)

        # Локальный тренд восходящий → восстановление → inf
        if self._is_recovering(y_s):
            return np.inf, np.full(self.forecast_step, curr)

        x_s = np.arange(len(y_s), dtype=float)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                a, b, c = np.polyfit(x_s, y_s, 2)
        except Exception:
            return np.nan, np.array([])

        t_last    = float(len(y_s) - 1)
        slope_now = 2.0 * a * t_last + b

        if slope_now >= -1e-4:
            return np.inf, np.full(self.forecast_step, curr)

        # Решаем: curr + slope_now·t + a·t² = failure_thr
        # → a·t² + slope_now·t + (curr − failure_thr) = 0
        delta = curr - self.failure_thr   # > 0 (curr выше порога отказа)
        D     = slope_now**2 - 4.0 * a * delta

        if a > 0 and D < 0:
            # Минимум параболы выше failure_thr — кривая никогда не достигнет отказа.
            # Старый код: sqrt(max(D,0)) → D=0 → фиктивный корень → "8 ч при росте".
            # Правильно: TTF = inf.
            t_arr    = np.arange(1.0, self.forecast_step + 1.0)
            forecast = np.clip(curr + slope_now * t_arr + a * t_arr**2, 0.0, 100.0)
            return np.inf, forecast

        if D < 0:
            # a < 0, D < 0: нисходящая парабола без реального корня выше curr —
            # теоретически не должно случаться при curr > failure_thr, но на всякий случай
            ttf = -delta / slope_now
        else:
            sqrt_D = np.sqrt(D)
            if a != 0:
                r1 = (-slope_now + sqrt_D) / (2.0 * a)
                r2 = (-slope_now - sqrt_D) / (2.0 * a)
                valid = [r for r in (r1, r2) if r > 0]
                ttf   = float(min(valid)) if valid else -delta / slope_now
            else:
                ttf = -delta / slope_now

        if not np.isfinite(ttf) or ttf < 0:
            ttf = 0.0

        t_arr    = np.arange(1.0, self.forecast_step + 1.0)
        forecast = np.clip(curr + slope_now * t_arr + a * t_arr**2, 0.0, 100.0)
        return float(ttf), forecast


# ── Экспоненциальный ──────────────────────────────────────────────
@register_rul("exponential", "Экспоненциальный распад")
class ExponentialRUL(BaseRULModel):
    """
    HI(t) ≈ A · exp(b · t). Линеаризуется через log(HI) = ln(A) + b·t.
    Anchor: смещаем кривую на невязку в точке t_last.
    """
    def predict(self, hi_history: list) -> tuple:
        arr  = np.array(hi_history, dtype=float)
        curr = arr[-1]

        if len(arr) < 4:
            return np.nan, np.array([])
        if curr > self.confidence_thr:
            return np.inf, np.array([])
        if curr <= self.failure_thr:
            return 0.0, np.zeros(self.forecast_step)

        y_s = self._get_declining_window(arr)

        if self._is_recovering(y_s):
            return np.inf, np.full(self.forecast_step, curr)

        y_c = np.clip(y_s, 1e-3, 100.0)
        x_s = np.arange(len(y_c), dtype=float)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                b, ln_a = np.polyfit(x_s, np.log(y_c), 1)
        except Exception:
            return np.nan, np.array([])

        if b >= -1e-5:
            return np.inf, np.full(self.forecast_step, curr)

        A             = np.exp(ln_a)
        t_last        = float(len(y_s) - 1)
        model_at_last = A * np.exp(b * t_last)
        residual      = curr - model_at_last

        ttf = np.log(self.failure_thr / max(curr, 1e-3)) / b
        if not np.isfinite(ttf) or ttf < 0:
            ttf = 0.0

        t_arr    = np.arange(1.0, self.forecast_step + 1.0)
        forecast = np.clip(A * np.exp(b * (t_last + t_arr)) + residual, 0.0, 100.0)
        return float(ttf), forecast


# ── Степенной закон деградации ────────────────────────────────────
@register_rul("weibull", "Степенной закон (ускоряющийся износ)")
class PowerLawRUL(BaseRULModel):
    """
    HI(t) = HI_start − A · t^β.
    При β > 1 — ускоряющаяся деградация (выраженный изгиб).
    Anchor: смещение на невязку в точке t_last.
    """
    def predict(self, hi_history: list) -> tuple:
        arr  = np.array(hi_history, dtype=float)
        curr = arr[-1]

        if len(arr) < 6:
            return np.nan, np.array([])
        if curr > self.confidence_thr:
            return np.inf, np.array([])
        if curr <= self.failure_thr:
            return 0.0, np.zeros(self.forecast_step)

        y_s      = self._get_declining_window(arr)

        if self._is_recovering(y_s):
            return np.inf, np.full(self.forecast_step, curr)

        n        = len(y_s)
        hi_start = float(y_s[0])

        if hi_start <= curr + 0.5:
            return np.inf, np.full(self.forecast_step, curr)

        t_vals = np.arange(1.0, float(n + 1))
        deltas = hi_start - y_s

        mask = deltas > 0.5
        if mask.sum() < 3:
            return np.inf, np.full(self.forecast_step, curr)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                beta, log_A = np.polyfit(np.log(t_vals[mask]), np.log(deltas[mask]), 1)
            A = np.exp(log_A)
        except Exception:
            return np.nan, np.array([])

        if beta <= 0 or A <= 0 or not np.isfinite(beta) or not np.isfinite(A):
            return np.nan, np.array([])

        t_last       = float(n)
        target_delta = hi_start - self.failure_thr
        if target_delta <= 0:
            return 0.0, np.zeros(self.forecast_step)

        power_val = target_delta / A
        if power_val <= 0:
            return 0.0, np.zeros(self.forecast_step)

        t_at_failure = power_val ** (1.0 / beta)
        ttf          = t_at_failure - t_last
        if not np.isfinite(ttf) or ttf < 0:
            ttf = 0.0

        t_future     = t_last + np.arange(1.0, self.forecast_step + 1.0)
        forecast_raw = hi_start - A * np.power(t_future, beta)

        model_at_last = hi_start - A * (t_last ** beta)
        residual      = curr - model_at_last
        forecast      = np.clip(forecast_raw + residual, 0.0, 100.0)
        return float(ttf), forecast


# ── Ансамбль ─────────────────────────────────────────────────────
@register_rul("ensemble", "Ансамбль (медиана методов)")
class EnsembleRUL(BaseRULModel):
    """
    Poly + Exp + PowerLaw → медиана TTF.
    Прогноз от метода с TTF ближайшим к медиане.
    Фолбэк на Linear если все три вернули nan/inf.

    Примечание: np.inf фильтруется из results (isfinite == False).
    Если все методы видят восстановление и возвращают inf → results пуст →
    fallback на Linear → Linear тоже видит _is_recovering → inf.
    Итог: корректное inf при восстановлении на всех методах.
    """
    def __init__(
        self,
        lookback: int         = RUL_LOOKBACK,
        forecast_step: int    = RUL_FORECAST_HORIZON,
        confidence_thr: float = RUL_CONFIDENCE_THR,
    ):
        super().__init__(lookback, forecast_step, confidence_thr)
        kw = dict(lookback=lookback, forecast_step=forecast_step, confidence_thr=confidence_thr)
        self._strategies = [PolynomialRUL(**kw), ExponentialRUL(**kw), PowerLawRUL(**kw)]
        self._fallback   = LinearRUL(**kw)

    def predict(self, hi_history: list) -> tuple:
        arr  = np.array(hi_history, dtype=float)
        curr = arr[-1]
        if curr > self.confidence_thr:
            return np.inf, np.array([])

        results = []
        for s in self._strategies:
            ttf, curve = s.predict(hi_history)
            if np.isfinite(ttf) and not np.isnan(ttf):
                results.append((float(ttf), curve))

        if not results:
            return self._fallback.predict(hi_history)

        median_ttf = float(np.median([r[0] for r in results]))
        best_curve = min(results, key=lambda r: abs(r[0] - median_ttf))[1]
        return median_ttf, best_curve


# ── Фабрика ───────────────────────────────────────────────────────
def get_rul_model(method_name: str, **kwargs) -> BaseRULModel:
    key  = (method_name or "linear").lower().strip()
    info = RUL_REGISTRY.get(key) or RUL_REGISTRY.get("linear")
    return info["class"](**kwargs)