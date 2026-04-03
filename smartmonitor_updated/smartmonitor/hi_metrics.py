# =============================================================================
#  smartmonitor/hi_metrics.py
#  Метрики качества Health Index (PHM-стандарт).
#
#  Все функции — чистые: принимают numpy-массивы, возвращают float.
#  Зависят только от smartmonitor/hi.py (find_last_stable_crossing).
# =============================================================================

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional

from .hi import find_last_stable_crossing


# ---------------------------------------------------------------------------
# Атомарные метрики
# ---------------------------------------------------------------------------

def false_alarm_rate(hi_full: np.ndarray, y_full: np.ndarray, warn_thr: float) -> float:
    """
    FAR — доля нормальных точек ниже порога предупреждения.
    Идеал: < 0.05
    """
    normal_mask = (y_full == 0)
    if normal_mask.sum() == 0:
        return float("nan")
    return float((hi_full[normal_mask] < warn_thr).mean())


def dynamic_range(
    hi_normal: np.ndarray,
    hi_anomaly: np.ndarray,
) -> tuple[float, float]:
    """
    Separation и Dynamic Range между нормальными и аномальными точками.

    Returns
    -------
    spread     : p95(normal) - p5(anomaly)   — идеал ≈ 100
    separation : Cohen's d                   — идеал > 2
    """
    if len(hi_normal) == 0 or len(hi_anomaly) == 0:
        return float("nan"), float("nan")

    spread     = float(np.percentile(hi_normal, 95) - np.percentile(hi_anomaly, 5))
    mu_n, mu_a = hi_normal.mean(), hi_anomaly.mean()
    std_p      = np.sqrt((hi_normal.var() + hi_anomaly.var()) / 2 + 1e-9)
    separation = float((mu_n - mu_a) / std_p)
    return spread, separation


def monotonicity(hi: np.ndarray) -> float:
    """
    Монотонность [-1..+1]. Для убывающего HI идеал → +1.
    """
    d = np.diff(hi)
    return float((np.sum(d < 0) - np.sum(d > 0)) / max(len(d), 1))


def trendability(hi: np.ndarray) -> float:
    """
    Трендабельность [-1..+1]. Убывающий тренд → +1 (Spearman с инверсией знака).
    """
    from scipy.stats import spearmanr
    if len(hi) < 3:
        return float("nan")
    corr, _ = spearmanr(np.arange(len(hi)), hi)
    return float(-corr)


def prognosability(hi_at_failure_list: list) -> float:
    """
    Прогнозируемость [0..1] — стабильность HI в момент отказа.
    Малый разброс → ≈ 1.
    """
    arr = np.array(hi_at_failure_list, dtype=float)
    if len(arr) == 0:
        return float("nan")
    return float(np.exp(-np.std(arr) / (np.mean(arr) + 1e-9)))


# ---------------------------------------------------------------------------
# Сводная оценка HI
# ---------------------------------------------------------------------------

def evaluate_hi(
    hi_full: np.ndarray,
    dates_full,
    y_full: np.ndarray,
    events_list: list,
    warn_thr: float = 80.0,
    mono_lookback_h: float = 48.0,
    lead_buffer_h: float = 15.0,
    lead_min_consec: int = 3,
    gap_thr_ns: Optional[int] = None,
    prev_event_times=None,
) -> dict:
    """
    Сводные метрики HI по всем событиям в events_list.

    Parameters
    ----------
    hi_full          : массив HI по всему датасету (len = len(dates_full))
    dates_full       : DatetimeIndex всего датасета
    y_full           : бинарные метки (0=норма, 1=авария)
    events_list      : список событий; каждое событие — массив индексов строк df_raw
    warn_thr         : порог предупреждения (%)
    mono_lookback_h  : окно (ч) для монотонности/трендабельности до начала события
    lead_buffer_h    : буфер после предыдущего события (ч) — начало поиска T_warn
    lead_min_consec  : минимум точек подряд ниже порога
    gap_thr_ns       : порог разрыва данных (нс); None — не проверять
    prev_event_times : список Timestamp конца предыдущих событий (по индексу события).
                       None → левая граница = начало датасета.

    Returns
    -------
    dict с ключами: false_alarm_rate, dynamic_range, separation,
                    monotonicity_mean, trendability_mean,
                    lead_time_median_h, lead_time_coverage,
                    prognosability, hi_at_failure_mean
    """
    dates_idx   = pd.DatetimeIndex(dates_full)
    normal_mask = (y_full == 0)

    far         = false_alarm_rate(hi_full, y_full, warn_thr)
    hi_norm     = hi_full[y_full == 0]
    hi_anom     = hi_full[y_full == 1]
    spread, sep = dynamic_range(hi_norm, hi_anom)

    mono_list, trend_list, lead_list, hi_fail = [], [], [], []

    for ev_i, ev in enumerate(events_list):
        if len(ev) == 0:
            continue

        # Начало события — первый индекс (привязка к dates_full через ev)
        # ev содержит целочисленные индексы строк — берём дату через dates_idx
        t_start = dates_idx[ev[0]]

        # Монотонность / трендабельность (окно перед событием)
        pre_mask = (
            (dates_idx < t_start) &
            (dates_idx >= t_start - pd.Timedelta(hours=mono_lookback_h))
        )
        pre_hi = hi_full[pre_mask]
        if len(pre_hi) >= 5:
            mono_list.append(monotonicity(pre_hi))
            trend_list.append(trendability(pre_hi))

        # Левая граница поиска T_warn
        if prev_event_times is not None and ev_i < len(prev_event_times):
            left_bound = prev_event_times[ev_i] + pd.Timedelta(hours=lead_buffer_h)
        else:
            left_bound = dates_idx[0]

        # Lead Time
        lt_mask = (dates_idx >= left_bound) & (dates_idx < t_start)
        lt_hi   = hi_full[lt_mask]
        lt_dt   = dates_idx[lt_mask]

        if len(lt_hi) >= 3:
            idx_below, _ = find_last_stable_crossing(
                lt_hi, lt_dt, warn_thr, lead_min_consec, gap_thr_ns
            )
            if idx_below is not None:
                lt = (t_start - lt_dt[idx_below]).total_seconds() / 3600
                lead_list.append(float(lt))

        # HI в момент начала аварии
        idx = int(np.searchsorted(dates_idx, t_start))
        if idx < len(hi_full):
            hi_fail.append(float(hi_full[idx]))

    return {
        "false_alarm_rate":   far,
        "dynamic_range":      spread,
        "separation":         sep,
        "monotonicity_mean":  float(np.mean(mono_list))  if mono_list  else float("nan"),
        "trendability_mean":  float(np.mean(trend_list)) if trend_list else float("nan"),
        "lead_time_median_h": float(np.median(lead_list)) if lead_list else float("nan"),
        "lead_time_coverage": len(lead_list) / max(len(events_list), 1),
        "prognosability":     prognosability(hi_fail),
        "hi_at_failure_mean": float(np.mean(hi_fail))    if hi_fail    else float("nan"),
    }


# ---------------------------------------------------------------------------
# Словарь идеальных значений (для таблицы сравнения в ноутбуке)
# ---------------------------------------------------------------------------

HI_METRICS_IDEAL: dict = {
    "FAR ↓":         ("<0.05", lambda v: v < 0.05),
    "Dyn.Range ↑":   (">50",   lambda v: v > 50),
    "Separation ↑":  (">2.0",  lambda v: v > 2.0),
    "Mono ↑":        (">0.6",  lambda v: v > 0.6),
    "Trend ↑":       (">0.7",  lambda v: v > 0.7),
    "LeadTime(h) ↑": (">4",    lambda v: v > 4),
    "Coverage ↑":    (">0.8",  lambda v: v > 0.8),
    "Prognost ↑":    (">0.7",  lambda v: v > 0.7),
    "HI@fail ↓":     ("<50",   lambda v: v < 50),
}

# Маппинг внутренних ключей → отображаемые имена для pd.DataFrame
HI_METRICS_RENAME: dict = {
    "false_alarm_rate":   "FAR ↓",
    "dynamic_range":      "Dyn.Range ↑",
    "separation":         "Separation ↑",
    "monotonicity_mean":  "Mono ↑",
    "trendability_mean":  "Trend ↑",
    "lead_time_median_h": "LeadTime(h) ↑",
    "lead_time_coverage": "Coverage ↑",
    "prognosability":     "Prognost ↑",
    "hi_at_failure_mean": "HI@fail ↓",
}
