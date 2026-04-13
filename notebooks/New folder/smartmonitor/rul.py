# =============================================================================
#  smartmonitor/rul.py
#  Методы прогнозирования остаточного ресурса (RUL / TTF).
#
#  API каждой функции:
#      rul_fn(hi_history, dates_history) -> (ttf_h, fc_hi, fc_t_rel)
#
#      hi_history    : list/array HI (%), от старых к новым
#      dates_history : list/array Timestamp, совпадает по длине с hi_history
#
#      ttf_h    : float, TTF в часах
#                 np.inf  — нет деградации / восстановление
#                 0.0     — уже за порогом отказа
#                 np.nan  — не удалось вычислить
#      fc_hi    : np.ndarray, прогнозный HI (%)
#      fc_t_rel : np.ndarray, времена прогноза в часах от момента snapshot
# =============================================================================

from __future__ import annotations

import warnings as _w

import numpy as np
import pandas as pd

# Импортируем дефолтные пороги из конфига;
# вызывающий код может переопределить через параметры функций
from config.settings import (
    RUL_FAILURE_THR,
    RUL_LOOKBACK_H,
    RUL_FORECAST_H,
    RUL_CONFIDENCE_THR,
    HI_WARN_THR,
)


# ---------------------------------------------------------------------------
# Вспомогательные утилиты
# ---------------------------------------------------------------------------

# Maximum sane TTF: beyond this the model has found no real degradation trend.
# Treat as inf (no failure within forecast horizon) instead of polluting metrics.
_TTF_CAP = RUL_FORECAST_H * 10   # e.g. 720h for default 72h horizon


def _to_hours(dates_history) -> np.ndarray:
    """Преобразует последовательность Timestamp в часы от первой точки."""
    t0 = dates_history[0]
    return np.array(
        [(t - t0).total_seconds() / 3600.0 for t in dates_history],
        dtype=float,
    )


def _rul_declining_window(
    hi_arr: np.ndarray,
    t_h: np.ndarray,
    stable_thr: float = RUL_CONFIDENCE_THR,
    lookback_h: float = RUL_LOOKBACK_H,
    min_duration_h: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Выделяет сегмент деградации: от последней точки >= stable_thr до конца.

    Работает в часах (не в точках) — корректно при любом шаге данных.

    Returns (seg_hi, seg_t) в исходных координатах.
    Если сегмент деградации < min_duration_h — возвращает весь lookback-window.
    """
    t_max       = t_h[-1]
    window_mask = (t_h >= t_max - lookback_h)
    arr         = hi_arr[window_mask]
    t_w         = t_h[window_mask]

    idx = np.where(arr >= stable_thr)[0]
    if len(idx) > 0:
        seg_hi = arr[idx[-1]:]
        seg_t  = t_w[idx[-1]:]
        if float(seg_t[-1] - seg_t[0]) >= min_duration_h:
            return seg_hi, seg_t

    return arr, t_w


def _forecast_horizon(seg_t: np.ndarray, max_h: float = RUL_FORECAST_H) -> float:
    """
    Динамический горизонт прогноза = 30% от длины сегмента деградации.
    Минимум 6 ч, максимум max_h.
    """
    duration = float(seg_t[-1] - seg_t[0]) if len(seg_t) > 1 else 0.0
    return float(np.clip(duration * 0.30, 6.0, max_h))


def _is_recovering(
    w: np.ndarray,
    t_w: np.ndarray,
    warn_thr: float = HI_WARN_THR,
    recent_h: float = 12.0,
    slope_thr: float = 0.30,
) -> bool:
    """
    True если HI растёт в последние recent_h часов.
    В зоне тревоги (HI < warn_thr) всегда считаем деградацию.
    """
    if len(w) < 3:
        return False
    if w[-1] < warn_thr:
        return False  # в зоне тревоги — TTF считаем всегда
    t_max  = t_w[-1]
    recent = w[t_w >= t_max - recent_h]
    if len(recent) < 3:
        return False
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        slope, _ = np.polyfit(np.arange(len(recent), dtype=float), recent, 1)
    return float(slope) > slope_thr


# ---------------------------------------------------------------------------
# RUL-методы
# ---------------------------------------------------------------------------

def rul_linear(
    hi_history,
    dates_history,
    failure_thr: float = RUL_FAILURE_THR,
    confidence_thr: float = RUL_CONFIDENCE_THR,
    lookback_h: float = RUL_LOOKBACK_H,
    forecast_h: float = RUL_FORECAST_H,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Линейный тренд фазы деградации."""
    hi   = np.array(hi_history, dtype=float)
    t_h  = _to_hours(dates_history)
    curr = hi[-1]

    if len(hi) < 4 or curr > confidence_thr:
        return np.inf, np.array([]), np.array([])
    if curr <= failure_thr:
        return 0.0, np.array([]), np.array([])

    seg_hi, seg_t = _rul_declining_window(hi, t_h, confidence_thr, lookback_h)
    if _is_recovering(seg_hi, seg_t):
        return np.inf, np.array([]), np.array([])

    x_s = seg_t - seg_t[0]
    try:
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            slope, _ = np.polyfit(x_s, seg_hi, 1)
    except Exception:
        return float("nan"), np.array([]), np.array([])

    if slope >= -1e-4:
        return np.inf, np.array([]), np.array([])

    ttf     = max(0.0, (failure_thr - curr) / slope)
    if not np.isfinite(ttf) or ttf > _TTF_CAP:
        return np.inf, np.array([]), np.array([])
    horizon = _forecast_horizon(seg_t, forecast_h)
    fc_t    = np.linspace(0, horizon, max(int(horizon), 2))
    fc_hi   = np.clip(curr + slope * fc_t, 0.0, 100.0)
    return float(ttf), fc_hi, fc_t


def rul_polynomial(
    hi_history,
    dates_history,
    failure_thr: float = RUL_FAILURE_THR,
    confidence_thr: float = RUL_CONFIDENCE_THR,
    lookback_h: float = RUL_LOOKBACK_H,
    forecast_h: float = RUL_FORECAST_H,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Полиномиальный тренд 2-й степени."""
    hi   = np.array(hi_history, dtype=float)
    t_h  = _to_hours(dates_history)
    curr = hi[-1]

    if len(hi) < 6 or curr > confidence_thr:
        return np.inf, np.array([]), np.array([])
    if curr <= failure_thr:
        return 0.0, np.array([]), np.array([])

    seg_hi, seg_t = _rul_declining_window(hi, t_h, confidence_thr, lookback_h)
    if _is_recovering(seg_hi, seg_t):
        return np.inf, np.array([]), np.array([])

    x_s    = seg_t - seg_t[0]
    t_last = float(x_s[-1])
    try:
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            a2, b2, _ = np.polyfit(x_s, seg_hi, 2)
    except Exception:
        return float("nan"), np.array([]), np.array([])

    slope_now = 2.0 * a2 * t_last + b2
    if slope_now >= -1e-4:
        return np.inf, np.array([]), np.array([])

    delta   = curr - failure_thr
    D       = slope_now ** 2 - 4.0 * a2 * delta
    horizon = _forecast_horizon(seg_t, forecast_h)
    fc_t    = np.linspace(0, horizon, max(int(horizon), 2))
    fc_hi   = np.clip(curr + slope_now * fc_t + a2 * fc_t ** 2, 0.0, 100.0)

    if a2 > 0 and D < 0:
        return np.inf, fc_hi, fc_t
    if D < 0:
        ttf = max(0.0, -delta / slope_now)
    else:
        sqrt_D = np.sqrt(D)
        r1 = (-slope_now + sqrt_D) / (2.0 * a2) if a2 != 0 else -delta / slope_now
        r2 = (-slope_now - sqrt_D) / (2.0 * a2) if a2 != 0 else -delta / slope_now
        valid = [r for r in (r1, r2) if r > 0]
        ttf   = float(min(valid)) if valid else max(0.0, -delta / slope_now)

    ttf = float(max(0.0, ttf) if np.isfinite(ttf) else 0.0)
    if ttf > _TTF_CAP:
        return np.inf, np.array([]), np.array([])
    return ttf, fc_hi, fc_t


def rul_exponential(
    hi_history,
    dates_history,
    failure_thr: float = RUL_FAILURE_THR,
    confidence_thr: float = RUL_CONFIDENCE_THR,
    lookback_h: float = RUL_LOOKBACK_H,
    forecast_h: float = RUL_FORECAST_H,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Экспоненциальный тренд: HI ~ A*exp(b*t) + residual.

    TTF считается с учётом residual для непрерывной стыковки кривой.
    """
    hi   = np.array(hi_history, dtype=float)
    t_h  = _to_hours(dates_history)
    curr = hi[-1]

    if len(hi) < 4 or curr > confidence_thr:
        return np.inf, np.array([]), np.array([])
    if curr <= failure_thr:
        return 0.0, np.array([]), np.array([])

    seg_hi, seg_t = _rul_declining_window(hi, t_h, confidence_thr, lookback_h)
    if _is_recovering(seg_hi, seg_t):
        return np.inf, np.array([]), np.array([])

    x_s = seg_t - seg_t[0]
    y_c = np.clip(seg_hi, 1e-3, 100.0)
    try:
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            b, ln_a = np.polyfit(x_s, np.log(y_c), 1)
    except Exception:
        return float("nan"), np.array([]), np.array([])

    if b >= -1e-5:
        return np.inf, np.array([]), np.array([])

    A        = np.exp(ln_a)
    t_last   = float(x_s[-1])
    residual = curr - A * np.exp(b * t_last)

    rhs = failure_thr - residual
    if rhs <= 0 or A <= 0:
        ttf = 0.0
    else:
        arg = rhs / (A * np.exp(b * t_last))
        ttf = max(0.0, np.log(arg) / b) if arg > 0 else 0.0

    if not np.isfinite(ttf):
        ttf = 0.0

    if ttf > _TTF_CAP:
        return np.inf, np.array([]), np.array([])
    horizon = _forecast_horizon(seg_t, forecast_h)
    fc_t    = np.linspace(0, horizon, max(int(horizon), 2))
    fc_hi   = np.clip(A * np.exp(b * (t_last + fc_t)) + residual, 0.0, 100.0)
    return float(ttf), fc_hi, fc_t


def rul_powerlaw(
    hi_history,
    dates_history,
    failure_thr: float = RUL_FAILURE_THR,
    confidence_thr: float = RUL_CONFIDENCE_THR,
    lookback_h: float = RUL_LOOKBACK_H,
    forecast_h: float = RUL_FORECAST_H,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Power law деградация: HI = hi_start - A * t^beta (Weibull-подобный)."""
    hi   = np.array(hi_history, dtype=float)
    t_h  = _to_hours(dates_history)
    curr = hi[-1]

    if len(hi) < 6 or curr > confidence_thr:
        return np.inf, np.array([]), np.array([])
    if curr <= failure_thr:
        return 0.0, np.array([]), np.array([])

    seg_hi, seg_t = _rul_declining_window(hi, t_h, confidence_thr, lookback_h)
    if _is_recovering(seg_hi, seg_t):
        return np.inf, np.array([]), np.array([])

    hi_start = float(seg_hi[0])
    if hi_start <= curr + 0.5:
        return np.inf, np.array([]), np.array([])

    x_s    = seg_t - seg_t[0] + 1.0  # сдвиг чтобы начать с t=1
    deltas = hi_start - seg_hi
    mask   = deltas > 0.5
    if mask.sum() < 3:
        return np.inf, np.array([]), np.array([])

    try:
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            beta, log_A = np.polyfit(np.log(x_s[mask]), np.log(deltas[mask]), 1)
            A = np.exp(log_A)
    except Exception:
        return float("nan"), np.array([]), np.array([])

    if beta <= 0 or A <= 0 or not np.isfinite(beta) or not np.isfinite(A):
        return float("nan"), np.array([]), np.array([])

    t_last   = float(x_s[-1])
    residual = curr - (hi_start - A * (t_last ** beta))
    target   = hi_start - failure_thr
    if target <= 0:
        return 0.0, np.array([]), np.array([])

    ttf_abs = (target / A) ** (1.0 / beta)
    ttf     = max(0.0, ttf_abs - t_last)

    if not np.isfinite(ttf) or ttf > _TTF_CAP:
        return np.inf, np.array([]), np.array([])

    horizon = _forecast_horizon(seg_t, forecast_h)
    fc_t    = np.linspace(0, horizon, max(int(horizon), 2))
    fc_hi   = np.clip(
        hi_start - A * np.power(t_last + fc_t, beta) + residual, 0.0, 100.0
    )
    return float(ttf), fc_hi, fc_t


def rul_ensemble(
    hi_history,
    dates_history,
    **kwargs,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Ensemble: медиана TTF из трёх нелинейных методов (poly + exp + power)."""
    results = []
    for fn in (rul_polynomial, rul_exponential, rul_powerlaw):
        ttf, fc_hi, fc_t = fn(hi_history, dates_history, **kwargs)
        if np.isfinite(ttf) and not np.isnan(ttf):
            results.append((float(ttf), fc_hi, fc_t))

    if not results:
        return rul_linear(hi_history, dates_history, **kwargs)

    med  = float(np.median([r[0] for r in results]))
    best = min(results, key=lambda r: abs(r[0] - med))
    return med, best[1], best[2]


def rul_ensemble_linpoly(
    hi_history,
    dates_history,
    **kwargs,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    LinPoly ensemble: медиана Linear + Polynomial TTF.
    Надёжно работает при коротком окне деградации.
    """
    results = []
    for fn in (rul_linear, rul_polynomial):
        ttf, fc_hi, fc_t = fn(hi_history, dates_history, **kwargs)
        if np.isfinite(ttf) and not np.isnan(ttf):
            results.append((float(ttf), fc_hi, fc_t))

    if not results:
        return np.inf, np.array([]), np.array([])
    if len(results) == 1:
        return results[0]

    med  = float(np.median([r[0] for r in results]))
    best = min(results, key=lambda r: abs(r[0] - med))
    return med, best[1], best[2]


# ---------------------------------------------------------------------------
# Реестр методов и цвета для визуализации
# ---------------------------------------------------------------------------

RUL_METHODS: dict = {
    "Linear":      rul_linear,
    "Polynomial":  rul_polynomial,
    "Exponential": rul_exponential,
    "PowerLaw":    rul_powerlaw,
    "Ensemble":    rul_ensemble,
    "Ens.LinPoly": rul_ensemble_linpoly,
}

METHOD_COLORS_RUL: dict = {
    "Linear":      "#1f77b4",
    "Polynomial":  "#2ca02c",
    "Exponential": "#ff7f0e",
    "PowerLaw":    "#9467bd",
    "Ensemble":    "#d62728",
    "Ens.LinPoly": "#17becf",
}
