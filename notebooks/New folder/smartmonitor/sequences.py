# =============================================================================
#  smartmonitor/sequences.py
#  Нарезка временных рядов в LSTM-окна и вычисление аномального скора.
# =============================================================================

from __future__ import annotations

import numpy as np
from typing import Optional, Union


def create_sequences_contiguous(
    X: np.ndarray,
    window_size: int,
    timestamps_ns: np.ndarray,
    max_gap_ns: int,
    y: Optional[np.ndarray] = None,
) -> Union[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """
    Нарезает непрерывные LSTM-окна, пропуская разрывы > max_gap_ns.

    Parameters
    ----------
    X             : (N, F) масштабированные признаки
    window_size   : длина окна в точках
    timestamps_ns : временны́е метки строк X в наносекундах
    max_gap_ns    : максимальный допустимый разрыв внутри окна (нс)
    y             : (N,) метки строк; если передан — возвращается вместе с X

    Returns
    -------
    sequences              : (M, T, F)  если y is None
    (sequences, labels)    : (M, T, F), (M,)  если y задан
        labels — метка последнего шага окна (sequence-level)
    """
    gap_at = np.zeros(len(X), dtype=bool)
    if len(timestamps_ns) > 1:
        gap_at[1:] = np.diff(timestamps_ns) > max_gap_ns

    Xs, ys = [], []
    for i in range(len(X) - window_size + 1):
        if np.any(gap_at[i + 1 : i + window_size]):
            continue
        Xs.append(X[i : i + window_size])
        if y is not None:
            ys.append(y[i + window_size - 1])

    if not Xs:
        empty = np.empty((0, window_size, X.shape[1]), dtype=X.dtype)
        return (empty, np.array([], dtype=float)) if y is not None else empty

    return (np.array(Xs), np.array(ys)) if y is not None else np.array(Xs)


def get_seq_timestamps(
    timestamps_ns: np.ndarray,
    window_size: int,
    max_gap_ns: int,
) -> np.ndarray:
    """
    Временна́я метка (нс) последнего шага каждого окна.

    Возвращает массив int64 той же длины, что и
    create_sequences_contiguous без y.
    """
    gap_at = np.zeros(len(timestamps_ns), dtype=bool)
    if len(timestamps_ns) > 1:
        gap_at[1:] = np.diff(timestamps_ns) > max_gap_ns

    ts_out = [
        timestamps_ns[i + window_size - 1]
        for i in range(len(timestamps_ns) - window_size + 1)
        if not np.any(gap_at[i + 1 : i + window_size])
    ]
    return np.array(ts_out, dtype=np.int64)


def lstm_score(
    seq: np.ndarray,
    pred: np.ndarray,
    loss_fn: str,
    score_window: str = "all_steps",
) -> np.ndarray:
    """
    Аномальный скор LSTM-автоэнкодера.

    Parameters
    ----------
    seq          : (N, T, F) исходные окна
    pred         : (N, T, F) реконструкция модели
    loss_fn      : 'mse' или 'mae'
    score_window : 'all_steps' — средняя ошибка по всем шагам окна
                   'last_step' — ошибка только по последнему шагу

    Returns
    -------
    scores : (N,) аномальный скор на окно
    """
    if score_window == "last_step":
        err = seq[:, -1, :] - pred[:, -1, :]
    else:
        err = seq - pred  # (N, T, F)

    axes = tuple(range(1, err.ndim))
    if loss_fn == "mse":
        return np.mean(np.square(err), axis=axes)
    return np.mean(np.abs(err), axis=axes)
