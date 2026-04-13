# =============================================================================
#  smartmonitor/anomaly_metrics.py
#  Метрики детекции аномалий: порог, AUC-ROC, AUC-PR, F1, F2.
#  Чистые функции — нет глобальных зависимостей, нет side-эффектов.
# =============================================================================

from __future__ import annotations

import numpy as np
from typing import Optional

from sklearn.metrics import (
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
)


def get_threshold_on_val(
    y_val: np.ndarray,
    scores_val: np.ndarray,
    beta: float = 2.0,
) -> float:
    """
    Оптимальный порог F-beta на валидационных данных.

    Если в y_val только один класс — возвращает медиану scores.
    Порог вычисляется на VAL, применяется на TEST — не смешивать.
    """
    if len(np.unique(y_val)) < 2:
        return float(np.median(scores_val))

    prec, rec, thr = precision_recall_curve(y_val, scores_val)
    b2 = beta ** 2
    fb = (1 + b2) * prec * rec / (b2 * prec + rec + 1e-10)
    idx = int(np.argmax(fb))
    return float(thr[idx]) if idx < len(thr) else float(np.median(scores_val))


def get_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    thr: Optional[float] = None,
    beta: float = 2.0,
) -> dict:
    """
    AUC-ROC, AUC-PR (= Average Precision), F1, F-beta.

    Parameters
    ----------
    thr : если задан — используется как фиксированный порог (вычислен на VAL).
          если None — находит оптимальный порог по F-beta на переданных данных.

    Returns
    -------
    dict с ключами: auc_roc, auc_pr, best_f1, best_f2, best_thr_f2
    """
    if len(np.unique(y_true)) < 2:
        return dict(
            auc_roc=0.0, auc_pr=0.0,
            best_f1=0.0, best_f2=0.0,
            best_thr_f2=float(np.median(scores)),
        )

    auc_roc = float(roc_auc_score(y_true, scores))
    auc_pr  = float(average_precision_score(y_true, scores))
    b2      = beta ** 2

    if thr is None:
        prec, rec, thr_arr = precision_recall_curve(y_true, scores)
        fb_all = (1 + b2) * prec * rec / (b2 * prec + rec + 1e-10)
        f1_all = 2 * prec * rec / (prec + rec + 1e-10)
        idx_fb = int(np.argmax(fb_all))
        idx_f1 = int(np.argmax(f1_all))
        thr    = float(thr_arr[idx_fb]) if idx_fb < len(thr_arr) else float(np.median(scores))
        best_f1 = float(f1_all[idx_f1])
        best_f2 = float(fb_all[idx_fb])
    else:
        y_pred  = (scores >= thr).astype(int)
        p       = precision_score(y_true, y_pred, zero_division=0)
        r       = recall_score(y_true, y_pred, zero_division=0)
        best_f1 = float(f1_score(y_true, y_pred, zero_division=0))
        best_f2 = float((1 + b2) * p * r / (b2 * p + r + 1e-10))

    return dict(
        auc_roc=auc_roc,
        auc_pr=auc_pr,
        best_f1=best_f1,
        best_f2=best_f2,
        best_thr_f2=float(thr),
    )


def f2_and_aucpr(
    y_true: np.ndarray,
    scores: np.ndarray,
    beta: float = 2.0,
) -> tuple[float, float, float]:
    """
    Быстрая оценка для HPO: (F-beta, AUC-PR, AUC-ROC).

    Возвращает (0, 0, 0) если один класс.
    """
    if len(np.unique(y_true)) < 2:
        return 0.0, 0.0, 0.0

    b2      = beta ** 2
    p, r, _ = precision_recall_curve(y_true, scores)
    best_fb = float(np.max((1 + b2) * p * r / (b2 * p + r + 1e-10)))
    auc_pr  = float(average_precision_score(y_true, scores))
    auc_roc = float(roc_auc_score(y_true, scores))
    return best_fb, auc_pr, auc_roc
