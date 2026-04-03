# =============================================================================
#  smartmonitor/hi.py
#  Методы вычисления Health Index (HI).
#
#  Все функции принимают numpy-массивы / pandas-совместимые типы,
#  не зависят от глобальных переменных ноутбука.
#  Параметры со значениями по умолчанию соответствуют config/settings.py.
# =============================================================================

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional


# ---------------------------------------------------------------------------
# Базовые вычислительные примитивы
# ---------------------------------------------------------------------------

def ewma(arr: np.ndarray, span: int) -> np.ndarray:
    """EWMA-сглаживание. span задаётся в точках (не в часах)."""
    return pd.Series(arr).ewm(span=span, adjust=False).mean().values


def compute_hi_v1(
    scores_full: np.ndarray,
    scores_train_ref: np.ndarray,
    span: int,
) -> np.ndarray:
    """
    HI v1 — прямая экспоненциальная нормировка без EWMA.

    ref = p99 тренировочных скоров.
    HI = clip(100 * exp(-score / ref), 0, 100)
    """
    ref99  = float(np.percentile(scores_train_ref, 99))
    return np.clip(100.0 * np.exp(-scores_full / (ref99 + 1e-9)), 0.0, 100.0)


def compute_hi_v3(
    scores_full: np.ndarray,
    scores_train_ref: np.ndarray,
    span: int,
) -> np.ndarray:
    """
    HI v3 — EWMA-нормированный HI (метод из статьи).

    Нормирует скор на p99 train, применяет EWMA, затем экспоненту.
    При шаге != 1 ч: передавай span = max(2, round(EWMA_SPAN_H * 60 / STEP_MIN)).
    """
    ref99  = float(np.percentile(scores_train_ref, 99))
    s_norm = np.clip(scores_full / (ref99 + 1e-9), 0.0, None)
    return np.clip(100.0 * np.exp(-ewma(s_norm, span)), 0.0, 100.0)


def mahalanobis_hi(
    Z_train: np.ndarray,
    Z_query: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    HI v2 — расстояние Махаланобиса в латентном пространстве автоэнкодера.

    Parameters
    ----------
    Z_train : (N_tr, d)  латентные векторы нормальных train-данных
    Z_query : (N_q,  d)  латентные векторы запросных данных

    Returns
    -------
    hi_v2   : (N_q,)  Health Index v2, [0..100]
    mu      : центр распределения (d,)
    cov_inv : обратная матрица ковариации (d, d)
    """
    mu  = Z_train.mean(axis=0)
    cov = np.cov(Z_train.T) + eps * np.eye(Z_train.shape[1])

    if cov.ndim == 0:
        cov = np.array([[float(cov)]])

    try:
        cov_inv = np.linalg.pinv(cov)
    except Exception:
        cov_inv = np.eye(cov.shape[0])

    diff    = Z_query - mu                                       # (N_q, d)
    d2      = np.einsum("ij,jk,ik->i", diff, cov_inv, diff)     # (N_q,)
    d       = np.sqrt(np.clip(d2, 0.0, None))

    # Нормируем на p99 тренировочных расстояний
    d_train = np.sqrt(np.clip(
        np.einsum("ij,jk,ik->i", Z_train - mu, cov_inv, Z_train - mu),
        0.0, None,
    ))
    ref99   = float(np.percentile(d_train, 99)) + 1e-9
    d_norm  = d / ref99

    hi_v2   = np.clip(100.0 * np.exp(-d_norm), 0.0, 100.0)
    return hi_v2, mu, cov_inv


# ---------------------------------------------------------------------------
# Поиск пересечений порога (утилиты Lead Time)
# ---------------------------------------------------------------------------

def find_last_stable_crossing(
    hi_arr: np.ndarray,
    dates_arr,
    warn_thr: float,
    min_consec: int = 3,
    gap_thr_ns: Optional[int] = None,
) -> tuple[Optional[int], str]:
    """
    Последнее нисходящее пересечение warn_thr с проверкой устойчивости.

    Три гарантии:
    1. Берётся ПОСЛЕДНЕЕ пересечение — финальный вход в зону тревоги.
    2. Устойчивость: требуется min_consec точек подряд ниже порога.
    3. Разрывы данных: пересечение через разрыв > gap_thr_ns не засчитывается.

    Parameters
    ----------
    hi_arr    : массив значений HI
    dates_arr : массив datetime-меток (совпадает по длине с hi_arr)
    warn_thr  : порог предупреждения (%)
    min_consec: минимум точек подряд ниже порога
    gap_thr_ns: порог разрыва в наносекундах; None — разрывы не проверяются

    Returns
    -------
    (idx_below, status)
        idx_below : индекс первой точки ниже порога (или None)
        status    : 'early' | 'never_above' | 'missed' | 'no_data'
    """
    n = len(hi_arr)
    if n < 3:
        return None, "no_data"

    # Временны́е скачки (нс) между соседними точками
    if gap_thr_ns is not None:
        dts_ns = np.array([
            int((dates_arr[i + 1] - dates_arr[i]).total_seconds() * 1e9)
            for i in range(n - 1)
        ])
    else:
        dts_ns = np.zeros(n - 1, dtype=np.int64)

    # Нисходящие пересечения: hi[i] >= warn, hi[i+1] < warn
    cross_candidates = np.where(
        (hi_arr[1:] < warn_thr) & (hi_arr[:-1] >= warn_thr)
    )[0]

    valid_crossings = []
    for c in cross_candidates:
        if gap_thr_ns is not None and dts_ns[c] > gap_thr_ns:
            continue  # пересечение через разрыв — не считается
        end    = min(c + 1 + min_consec, n)
        stable = True
        for j in range(c + 1, end):
            if hi_arr[j] >= warn_thr:
                stable = False
                break
            if gap_thr_ns is not None and j > c + 1 and dts_ns[j - 1] > gap_thr_ns:
                stable = False
                break
        if stable:
            valid_crossings.append(c + 1)

    if valid_crossings:
        return valid_crossings[-1], "early"

    if np.all(hi_arr < warn_thr):
        return 0, "never_above"

    return None, "missed"
