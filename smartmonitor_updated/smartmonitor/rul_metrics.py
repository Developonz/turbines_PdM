# =============================================================================
#  smartmonitor/rul_metrics.py
#  Метрики качества прогнозов RUL.
#
#  Чистые функции: принимают списки/массивы TTF, возвращают float / dict.
# =============================================================================

from __future__ import annotations

import numpy as np
from typing import Optional


# ---------------------------------------------------------------------------
# Атомарные метрики
# ---------------------------------------------------------------------------

def mae(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Mean Absolute Error (ч)."""
    e = np.abs(np.asarray(predicted, float) - np.asarray(actual, float))
    return float(np.mean(e)) if len(e) > 0 else float("nan")


def median_ae(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Median Absolute Error (ч) — устойчива к выбросам."""
    e = np.abs(np.asarray(predicted, float) - np.asarray(actual, float))
    return float(np.median(e)) if len(e) > 0 else float("nan")


def rmse(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Root Mean Squared Error (ч) — штрафует большие ошибки."""
    e = np.asarray(predicted, float) - np.asarray(actual, float)
    return float(np.sqrt(np.mean(e ** 2))) if len(e) > 0 else float("nan")


def mape(predicted: np.ndarray, actual: np.ndarray) -> float:
    """
    Mean Absolute Percentage Error (%).
    Точки с actual == 0 пропускаются.
    """
    p, a = np.asarray(predicted, float), np.asarray(actual, float)
    mask = a > 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs(p[mask] - a[mask]) / a[mask]) * 100)


def asymmetric_score(predicted: np.ndarray, actual: np.ndarray) -> float:
    """
    Asymmetric Scoring (NASA C-MAPSS style).

    e = TTF_predicted - TTF_actual
    e < 0 (ранний прогноз, запас):  score += exp(-e/13) - 1   — штраф мал
    e > 0 (поздний прогноз, опасно): score += exp(+e/10) - 1  — штраф велик

    Меньше = лучше. Всегда >= 0.
    """
    errors = np.asarray(predicted, float) - np.asarray(actual, float)
    scores = np.where(
        errors < 0,
        np.exp(-errors / 13.0) - 1,
        np.exp(errors  / 10.0) - 1,
    )
    return float(np.mean(scores)) if len(scores) > 0 else float("nan")


# ---------------------------------------------------------------------------
# Сводная оценка набора прогнозов
# ---------------------------------------------------------------------------

def evaluate_rul_method(
    predicted_ttf: list[float],
    actual_ttf: list[float],
    inf_count: int = 0,
    over_horizon_count: int = 0,
    total_events: int = 0,
    forecast_h: float = 72.0,
) -> dict:
    """
    Сводные метрики одного RUL-метода.

    Parameters
    ----------
    predicted_ttf       : конечные прогнозы TTF (без inf и nan)
    actual_ttf          : соответствующие реальные TTF
    inf_count           : количество inf-прогнозов (нет деградации)
    over_horizon_count  : количество прогнозов > forecast_h
    total_events        : всего событий (для расчёта %)
    forecast_h          : горизонт прогноза (ч)

    Returns
    -------
    dict с ключами: n, mae, median_ae, rmse, mape, asymmetric_score,
                    pct_inf, pct_over_horizon
    """
    p = np.array(predicted_ttf, dtype=float)
    a = np.array(actual_ttf,    dtype=float)
    n = max(total_events, 1)

    return {
        "n":                  len(p),
        "mae":                mae(p, a),
        "median_ae":          median_ae(p, a),
        "rmse":               rmse(p, a),
        "mape":               mape(p, a),
        "asymmetric_score":   asymmetric_score(p, a),
        "pct_inf":            100.0 * inf_count / n,
        "pct_over_horizon":   100.0 * over_horizon_count / n,
    }


def collect_rul_errors(
    rul_methods: dict,
    all_hi: dict,
    test_events: list,
    df_raw_index,
    find_hi_warn_crossings_fn,
    lookback_h: float = 240.0,
    forecast_h: float = 72.0,
) -> dict[str, dict]:
    """
    Собирает ошибки прогнозов TTF для всех методов по всем событиям.

    Parameters
    ----------
    rul_methods              : {name: callable} из smartmonitor/rul.py
    all_hi                   : словарь all_hi из ноутбука
    test_events              : список событий (массивы индексов строк)
    df_raw_index             : DatetimeIndex df_raw (для получения t_start)
    find_hi_warn_crossings_fn: функция из ноутбука (зависит от DATA_GAPS)
    lookback_h               : окно истории для RUL-функций
    forecast_h               : горизонт прогноза

    Returns
    -------
    {method_name: {"errs": [...], "signed": [...], "acts": [...],
                   "inf": int, "over": int, "tot": int}}
    """
    import pandas as pd

    errors: dict = {
        mn: {"errs": [], "signed": [], "acts": [], "inf": 0, "over": 0, "tot": 0}
        for mn in rul_methods
    }

    for mname in all_hi:
        # Выбираем лучший доступный вариант HI
        for vk in ("v1", "v3", "v2"):
            if vk in all_hi[mname]["full"]:
                hi_r  = all_hi[mname]["full"][vk]
                dts_r = pd.DatetimeIndex(all_hi[mname]["full"]["dates"])
                break
        else:
            continue

        for ev in test_events:
            if len(ev) == 0:
                continue

            t_s  = df_raw_index[ev[0]]
            cr   = find_hi_warn_crossings_fn(hi_r, dts_r, [ev])
            info = cr[0] if cr else None
            t_snap = (
                info["t_warn"]
                if info and info.get("t_warn") is not None
                else t_s - pd.Timedelta(hours=24)
            )

            h_mask = (
                (dts_r >= t_snap - pd.Timedelta(hours=lookback_h)) &
                (dts_r <= t_snap)
            )
            h_hi  = hi_r[h_mask]
            h_dts = dts_r[h_mask]

            if len(h_hi) < 6:
                continue

            act = (t_s - t_snap).total_seconds() / 3600
            if act <= 0:
                continue

            for mn, fn in rul_methods.items():
                ttf, _, _ = fn(list(h_hi), list(h_dts))
                errors[mn]["tot"] += 1

                if not np.isfinite(ttf) or np.isnan(ttf):
                    errors[mn]["inf"] += 1
                else:
                    if ttf > forecast_h:
                        errors[mn]["over"] += 1
                    signed = ttf - act
                    errors[mn]["errs"].append(abs(signed))
                    errors[mn]["signed"].append(signed)
                    errors[mn]["acts"].append(act)

    return errors


# ---------------------------------------------------------------------------
# Словарь идеальных значений (для таблицы в ноутбуке)
# ---------------------------------------------------------------------------

RUL_METRICS_IDEAL: dict = {
    "MAE,h":    ("<24h",  lambda v: v < 24),
    "MedAE,h":  ("<12h",  lambda v: v < 12),
    "RMSE,h":   ("<36h",  lambda v: v < 36),
    "MAPE,%":   ("<30%",  lambda v: v < 30),
    "AsymS":    ("<5",    lambda v: v < 5),
    "%inf":     ("<20%",  lambda v: v < 20),
}

RUL_METRICS_RENAME: dict = {
    "mae":               "MAE,h",
    "median_ae":         "MedAE,h",
    "rmse":              "RMSE,h",
    "mape":              "MAPE,%",
    "asymmetric_score":  "AsymS",
    "pct_inf":           "%inf",
    "pct_over_horizon":  "%>hor",
}
