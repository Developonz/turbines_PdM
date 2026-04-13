"""
rul_models.py — Стратегии расчёта Remaining Useful Life (RUL).

Синхронизировано с smartmonitor/rul.py (исследовательская версия).

Ключевые изменения относительно старой версии:
  1. _rul_declining_window работает в ЧАСАХ (не в точках) — корректно
     при любом временно́м шаге данных. Принимает t_h (часы от начала).
  2. _is_recovering проверяет slope по последним recent_h ЧАСАМ,
     не по recent_n точкам — устойчиво к разным частотам дискретизации.
  3. _forecast_horizon: динамический горизонт = 30% длины сегмента деградации
     (мин. 6 ч, макс. forecast_step).
  4. PolynomialRUL: D < 0 при a > 0 → inf (не фиктивный корень через sqrt).
  5. ExponentialRUL: TTF с учётом residual (anchor в t_last).
  6. PowerLawRUL: residual-anchor, axis сдвинут на +1 от начала сегмента.
  7. EnsembleRUL: медиана Poly+Exp+PowerLaw, фолбэк на Linear.
  8. Добавлен EnsembleLinPolyRUL (Linear+Poly) — надёжен при коротком окне.
  9. TTF капается на _TTF_CAP = forecast_step * 10 → возвращается inf.
 10. Все методы принимают (hi_history, dates_history=None):
     если dates_history передан → работа в реальном времени (часах),
     иначе фолбэк: 1 точка = 1 час (как в старой версии).

API остался прежним: predict(hi_history) → (ttf_hours, forecast_curve).
"""

from abc import ABC, abstractmethod
import numpy as np
import warnings
from typing import Optional

from config import (
    RUL_LOOKBACK,
    RUL_FORECAST_HORIZON,
    RUL_CONFIDENCE_THR,
    RUL_FAILURE_THR,
)

# Maximum sane TTF: beyond this → treat as inf (no real degradation trend)
_TTF_CAP_MULTIPLIER = 10


# ── Реестр ────────────────────────────────────────────────────────
RUL_REGISTRY: dict = {}


def register_rul(method_id: str, display_name: str):
    def wrapper(cls):
        RUL_REGISTRY[method_id] = {"class": cls, "label": display_name}
        return cls
    return wrapper


def get_available_rul_methods() -> list:
    return [{"label": info["label"], "value": code} for code, info in RUL_REGISTRY.items()]


# ── Вспомогательные утилиты ──────────────────────────────────────
def _to_hours(dates_history) -> np.ndarray:
    """Преобразует список Timestamp в часы от первой точки."""
    t0 = dates_history[0]
    return np.array(
        [(t - t0).total_seconds() / 3600.0 for t in dates_history],
        dtype=float,
    )


def _make_t_h(hi_array: np.ndarray, dates_history=None) -> np.ndarray:
    """
    Возвращает временну́ю ось в часах.
    Если dates_history не передан — 1 точка = 1 час (фолбэк).
    """
    if dates_history is not None and len(dates_history) == len(hi_array):
        return _to_hours(dates_history)
    return np.arange(len(hi_array), dtype=float)


def _rul_declining_window(
    hi_arr: np.ndarray,
    t_h: np.ndarray,
    stable_thr: float,
    lookback_h: float,
    min_duration_h: float = 8.0,
) -> tuple:
    """
    Выделяет сегмент деградации в часовом пространстве.

    Берёт lookback_h часов от конца, затем ищет последнюю точку ≥ stable_thr
    как начало сегмента. Если сегмент короче min_duration_h — возвращает
    весь lookback-окно.

    Returns (seg_hi, seg_t) в исходных единицах.
    """
    t_max       = t_h[-1]
    window_mask = (t_h >= t_max - lookback_h)
    arr         = hi_arr[window_mask]
    t_w         = t_h[window_mask]

    idx = np.where(arr >= stable_thr)[0]
    if len(idx) > 0:
        seg_hi = arr[idx[-1]:]
        seg_t  = t_w[idx[-1]:]
        if len(seg_t) > 1 and float(seg_t[-1] - seg_t[0]) >= min_duration_h:
            return seg_hi, seg_t

    return arr, t_w


def _forecast_horizon(seg_t: np.ndarray, max_h: float) -> float:
    """Динамический горизонт = 30% длины сегмента. Мин. 6 ч, макс. max_h."""
    duration = float(seg_t[-1] - seg_t[0]) if len(seg_t) > 1 else 0.0
    return float(np.clip(duration * 0.30, 6.0, max_h))


def _is_recovering(
    seg_hi: np.ndarray,
    seg_t: np.ndarray,
    warn_thr: float,
    recent_h: float = 12.0,
    slope_thr: float = 0.30,
) -> bool:
    """
    True если HI растёт в последние recent_h часов.
    В зоне тревоги (HI < warn_thr) всегда считаем деградацию активной.
    """
    if len(seg_hi) < 3:
        return False
    if seg_hi[-1] < warn_thr:
        return False  # в зоне тревоги — TTF считаем всегда
    t_max  = seg_t[-1]
    mask   = seg_t >= t_max - recent_h
    recent = seg_hi[mask]
    t_rec  = seg_t[mask]
    if len(recent) < 3:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        slope, _ = np.polyfit(t_rec - t_rec[0], recent, 1)
    return float(slope) > slope_thr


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
        self._ttf_cap       = forecast_step * _TTF_CAP_MULTIPLIER

    @abstractmethod
    def predict(self, hi_history: list, dates_history=None) -> tuple:
        """
        Returns (ttf_hours, forecast_curve).
        ttf_hours:      float | np.inf | 0.0 | np.nan
        forecast_curve: np.ndarray, значения HI на forecast_step шагов вперёд
        """


# ── Линейный ─────────────────────────────────────────────────────
@register_rul("linear", "Линейный тренд")
class LinearRUL(BaseRULModel):
    """Прямая по фазе деградации. Базовый метод и фолбэк для ансамбля."""

    def predict(self, hi_history: list, dates_history=None) -> tuple:
        hi   = np.array(hi_history, dtype=float)
        t_h  = _make_t_h(hi, dates_history)
        curr = hi[-1]

        if len(hi) < 4:
            return np.nan, np.array([])
        if curr > self.confidence_thr:
            return np.inf, np.array([])
        if curr <= self.failure_thr:
            return 0.0, np.zeros(self.forecast_step)

        seg_hi, seg_t = _rul_declining_window(
            hi, t_h, self.confidence_thr, float(self.lookback)
        )

        if _is_recovering(seg_hi, seg_t, self.confidence_thr):
            return np.inf, np.full(self.forecast_step, curr)

        x_s = seg_t - seg_t[0]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                slope, _ = np.polyfit(x_s, seg_hi, 1)
        except Exception:
            return np.nan, np.array([])

        if slope >= -1e-4:
            return np.inf, np.full(self.forecast_step, curr)

        ttf = max(0.0, (self.failure_thr - curr) / slope)
        if not np.isfinite(ttf) or ttf > self._ttf_cap:
            return np.inf, np.array([])

        horizon  = _forecast_horizon(seg_t, float(self.forecast_step))
        fc_t     = np.linspace(0, horizon, max(int(horizon), 2))
        forecast = np.clip(curr + slope * fc_t, 0.0, 100.0)
        return float(ttf), forecast


# ── Полиномиальный ────────────────────────────────────────────────
@register_rul("poly", "Полиномиальный (учёт кривизны)")
class PolynomialRUL(BaseRULModel):
    """
    Парабола 2-й степени по фазе деградации.

    Исправление: D < 0 при a > 0 → парабола выше failure_thr → TTF = inf.
    Старый код через sqrt(max(D,0)) давал фиктивный корень.
    """

    def predict(self, hi_history: list, dates_history=None) -> tuple:
        hi   = np.array(hi_history, dtype=float)
        t_h  = _make_t_h(hi, dates_history)
        curr = hi[-1]

        if len(hi) < 6:
            return np.nan, np.array([])
        if curr > self.confidence_thr:
            return np.inf, np.array([])
        if curr <= self.failure_thr:
            return 0.0, np.zeros(self.forecast_step)

        seg_hi, seg_t = _rul_declining_window(
            hi, t_h, self.confidence_thr, float(self.lookback)
        )

        if _is_recovering(seg_hi, seg_t, self.confidence_thr):
            return np.inf, np.full(self.forecast_step, curr)

        x_s    = seg_t - seg_t[0]
        t_last = float(x_s[-1])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                a, b, _ = np.polyfit(x_s, seg_hi, 2)
        except Exception:
            return np.nan, np.array([])

        slope_now = 2.0 * a * t_last + b
        if slope_now >= -1e-4:
            return np.inf, np.full(self.forecast_step, curr)

        horizon  = _forecast_horizon(seg_t, float(self.forecast_step))
        fc_t     = np.linspace(0, horizon, max(int(horizon), 2))
        forecast = np.clip(curr + slope_now * fc_t + a * fc_t ** 2, 0.0, 100.0)

        delta = curr - self.failure_thr   # > 0
        D     = slope_now ** 2 - 4.0 * a * delta

        if a > 0 and D < 0:
            # Минимум параболы выше failure_thr — никогда не достигнет отказа
            return np.inf, forecast

        if D < 0:
            ttf = max(0.0, -delta / slope_now)
        else:
            sqrt_D = np.sqrt(D)
            if a != 0:
                r1 = (-slope_now + sqrt_D) / (2.0 * a)
                r2 = (-slope_now - sqrt_D) / (2.0 * a)
                valid = [r for r in (r1, r2) if r > 0]
                ttf   = float(min(valid)) if valid else max(0.0, -delta / slope_now)
            else:
                ttf = max(0.0, -delta / slope_now)

        ttf = float(max(0.0, ttf) if np.isfinite(ttf) else 0.0)
        if ttf > self._ttf_cap:
            return np.inf, np.array([])
        return ttf, forecast


# ── Экспоненциальный ──────────────────────────────────────────────
@register_rul("exponential", "Экспоненциальный распад")
class ExponentialRUL(BaseRULModel):
    """
    HI(t) ≈ A·exp(b·t) + residual.

    TTF считается с учётом residual (anchor в t_last) для непрерывной
    стыковки кривой прогноза с текущим HI.
    """

    def predict(self, hi_history: list, dates_history=None) -> tuple:
        hi   = np.array(hi_history, dtype=float)
        t_h  = _make_t_h(hi, dates_history)
        curr = hi[-1]

        if len(hi) < 4:
            return np.nan, np.array([])
        if curr > self.confidence_thr:
            return np.inf, np.array([])
        if curr <= self.failure_thr:
            return 0.0, np.zeros(self.forecast_step)

        seg_hi, seg_t = _rul_declining_window(
            hi, t_h, self.confidence_thr, float(self.lookback)
        )

        if _is_recovering(seg_hi, seg_t, self.confidence_thr):
            return np.inf, np.full(self.forecast_step, curr)

        x_s = seg_t - seg_t[0]
        y_c = np.clip(seg_hi, 1e-3, 100.0)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                b, ln_a = np.polyfit(x_s, np.log(y_c), 1)
        except Exception:
            return np.nan, np.array([])

        if b >= -1e-5:
            return np.inf, np.full(self.forecast_step, curr)

        A        = np.exp(ln_a)
        t_last   = float(x_s[-1])
        residual = curr - A * np.exp(b * t_last)

        # TTF с учётом residual
        rhs = self.failure_thr - residual
        if rhs <= 0 or A <= 0:
            ttf = 0.0
        else:
            arg = rhs / (A * np.exp(b * t_last))
            ttf = max(0.0, np.log(arg) / b) if arg > 0 else 0.0

        if not np.isfinite(ttf):
            ttf = 0.0
        if ttf > self._ttf_cap:
            return np.inf, np.array([])

        horizon  = _forecast_horizon(seg_t, float(self.forecast_step))
        fc_t     = np.linspace(0, horizon, max(int(horizon), 2))
        forecast = np.clip(A * np.exp(b * (t_last + fc_t)) + residual, 0.0, 100.0)
        return float(ttf), forecast


# ── Степенной закон деградации ────────────────────────────────────
@register_rul("weibull", "Степенной закон (ускоряющийся износ)")
class PowerLawRUL(BaseRULModel):
    """
    HI(t) = HI_start − A · t^β  (Weibull-подобный).
    При β > 1 — ускоряющаяся деградация.
    Anchor: residual в t_last для непрерывного прогноза.
    """

    def predict(self, hi_history: list, dates_history=None) -> tuple:
        hi   = np.array(hi_history, dtype=float)
        t_h  = _make_t_h(hi, dates_history)
        curr = hi[-1]

        if len(hi) < 6:
            return np.nan, np.array([])
        if curr > self.confidence_thr:
            return np.inf, np.array([])
        if curr <= self.failure_thr:
            return 0.0, np.zeros(self.forecast_step)

        seg_hi, seg_t = _rul_declining_window(
            hi, t_h, self.confidence_thr, float(self.lookback)
        )

        if _is_recovering(seg_hi, seg_t, self.confidence_thr):
            return np.inf, np.full(self.forecast_step, curr)

        hi_start = float(seg_hi[0])
        if hi_start <= curr + 0.5:
            return np.inf, np.full(self.forecast_step, curr)

        x_s    = seg_t - seg_t[0] + 1.0  # сдвиг → начинаем с t=1
        deltas = hi_start - seg_hi
        mask   = deltas > 0.5
        if mask.sum() < 3:
            return np.inf, np.full(self.forecast_step, curr)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                beta, log_A = np.polyfit(np.log(x_s[mask]), np.log(deltas[mask]), 1)
            A = np.exp(log_A)
        except Exception:
            return np.nan, np.array([])

        if beta <= 0 or A <= 0 or not np.isfinite(beta) or not np.isfinite(A):
            return np.nan, np.array([])

        t_last   = float(x_s[-1])
        residual = curr - (hi_start - A * (t_last ** beta))
        target   = hi_start - self.failure_thr
        if target <= 0:
            return 0.0, np.zeros(self.forecast_step)

        ttf_abs = (target / A) ** (1.0 / beta)
        ttf     = max(0.0, ttf_abs - t_last)

        if not np.isfinite(ttf) or ttf > self._ttf_cap:
            return np.inf, np.array([])

        horizon  = _forecast_horizon(seg_t, float(self.forecast_step))
        fc_t     = np.linspace(0, horizon, max(int(horizon), 2))
        forecast = np.clip(
            hi_start - A * np.power(t_last + fc_t, beta) + residual, 0.0, 100.0
        )
        return float(ttf), forecast


# ── Ансамбль Poly+Exp+PowerLaw ────────────────────────────────────
@register_rul("ensemble", "Ансамбль (медиана методов)")
class EnsembleRUL(BaseRULModel):
    """
    Poly + Exp + PowerLaw → медиана TTF.
    Прогноз берётся от метода с TTF ближайшим к медиане.
    Фолбэк на Linear если все три вернули nan/inf.

    При восстановлении все три видят _is_recovering → пустые results
    → Linear тоже видит → корректный inf.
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

    def predict(self, hi_history: list, dates_history=None) -> tuple:
        hi   = np.array(hi_history, dtype=float)
        curr = hi[-1] if len(hi) > 0 else 100.0
        if curr > self.confidence_thr:
            return np.inf, np.array([])

        results = []
        for s in self._strategies:
            ttf, curve = s.predict(hi_history, dates_history)
            if np.isfinite(ttf) and not np.isnan(ttf):
                results.append((float(ttf), curve))

        if not results:
            return self._fallback.predict(hi_history, dates_history)

        median_ttf = float(np.median([r[0] for r in results]))
        best_curve = min(results, key=lambda r: abs(r[0] - median_ttf))[1]
        return median_ttf, best_curve


# ── Ансамбль Linear+Poly (надёжен при коротком окне) ─────────────
@register_rul("ensemble_linpoly", "Ансамбль Линейный+Поли (надёжный)")
class EnsembleLinPolyRUL(BaseRULModel):
    """
    Linear + Polynomial → медиана TTF.
    Более надёжен чем полный ансамбль при коротком окне деградации,
    когда Exp и PowerLaw не успевают набрать достаточно точек.
    """

    def __init__(
        self,
        lookback: int         = RUL_LOOKBACK,
        forecast_step: int    = RUL_FORECAST_HORIZON,
        confidence_thr: float = RUL_CONFIDENCE_THR,
    ):
        super().__init__(lookback, forecast_step, confidence_thr)
        kw = dict(lookback=lookback, forecast_step=forecast_step, confidence_thr=confidence_thr)
        self._linear = LinearRUL(**kw)
        self._poly   = PolynomialRUL(**kw)

    def predict(self, hi_history: list, dates_history=None) -> tuple:
        results = []
        for s in (self._linear, self._poly):
            ttf, curve = s.predict(hi_history, dates_history)
            if np.isfinite(ttf) and not np.isnan(ttf):
                results.append((float(ttf), curve))

        if not results:
            return np.inf, np.array([])
        if len(results) == 1:
            return results[0]

        median_ttf = float(np.median([r[0] for r in results]))
        best_curve = min(results, key=lambda r: abs(r[0] - median_ttf))[1]
        return median_ttf, best_curve


# ── Фабрика ───────────────────────────────────────────────────────
def get_rul_model(method_name: str, **kwargs) -> BaseRULModel:
    key  = (method_name or "linear").lower().strip()
    info = RUL_REGISTRY.get(key) or RUL_REGISTRY.get("linear")
    return info["class"](**kwargs)
