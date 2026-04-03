# =============================================================================
#  smartmonitor/model_builders.py
#  Построители Keras-моделей и утилиты сохранения/загрузки.
# =============================================================================

from __future__ import annotations

import os
import json
from typing import Optional

import numpy as np
import joblib

from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (
    Dense, LSTM, RepeatVector, TimeDistributed,
    Input, Dropout,
)
from tensorflow.keras.optimizers import Adam


# ---------------------------------------------------------------------------
# Построители архитектур
# ---------------------------------------------------------------------------

def build_dense_ae(
    input_dim: int,
    architecture: str = "medium",
    bottleneck: int = 8,
    activation: str = "relu",
) -> Model:
    """
    Dense Autoencoder.

    Bottleneck активация = linear (не relu — иначе коллапс латентного пространства).

    Parameters
    ----------
    architecture : 'shallow' | 'medium' | 'deep' | 'ultra_deep'
    bottleneck   : размер бутылочного горлышка
    """
    layers_map = {
        "shallow":    [32],
        "medium":     [64, 32],
        "deep":       [128, 64, 32],
        "ultra_deep": [256, 128, 64, 32],
    }
    enc = layers_map.get(architecture, [64, 32])
    inp = x = Input(shape=(input_dim,))
    for u in enc:
        x = Dense(u, activation=activation)(x)
    x = Dense(bottleneck, activation="linear")(x)  # bottleneck = linear
    for u in reversed(enc):
        x = Dense(u, activation=activation)(x)
    return Model(inp, Dense(input_dim, activation="linear")(x))


def build_lstm_ae(
    window_size: int,
    input_dim: int,
    units: int = 64,
    dropout: float = 0.1,
) -> Sequential:
    """
    LSTM Autoencoder: Encoder → RepeatVector → Decoder.
    """
    return Sequential([
        Input(shape=(window_size, input_dim)),
        LSTM(units, return_sequences=True),
        Dropout(dropout),
        LSTM(units // 2, return_sequences=False),
        RepeatVector(window_size),
        LSTM(units // 2, return_sequences=True),
        LSTM(units, return_sequences=True),
        Dropout(dropout),
        TimeDistributed(Dense(input_dim)),
    ])


def build_encoder(model: Model, mtype: str = "dense") -> Optional[Model]:
    """
    Извлекает энкодер из обученного автоэнкодера.

    Стратегия:
    - dense: ищем слой Dense с минимальным числом units (боттлнек)
    - lstm:  берём выход перед RepeatVector (скрытое состояние)

    Returns None при неудаче — вызывающий код должен проверять.
    """
    import tensorflow as tf

    try:
        layers = model.layers

        if mtype == "dense":
            dense_layers = [(i, l) for i, l in enumerate(layers) if hasattr(l, "units")]
            if not dense_layers:
                return None
            bottleneck_idx = min(dense_layers, key=lambda x: x[1].units)[0]
            return tf.keras.Model(
                inputs=model.input,
                outputs=model.layers[bottleneck_idx].output,
                name="encoder_dense",
            )

        elif mtype == "lstm":
            # Sequential может не иметь model.input до первого вызова
            if not model.built or not model.inputs:
                try:
                    in_shape = None
                    for l in layers:
                        if hasattr(l, "input_spec") and l.input_spec:
                            specs = l.input_spec if isinstance(l.input_spec, list) else [l.input_spec]
                            if specs and hasattr(specs[0], "shape"):
                                in_shape = tuple(d if d is not None else 1 for d in specs[0].shape)
                            break
                    if in_shape is None:
                        raise ValueError("Не удалось определить форму входа")
                    dummy = np.zeros((1,) + in_shape, dtype=np.float32)
                    _ = model(dummy, training=False)
                except Exception as e:
                    print(f"  [build_encoder] не удалось построить модель: {e}")
                    return None

            try:
                model_inputs = model.inputs
            except Exception:
                return None

            # Берём выход перед RepeatVector
            for i, l in enumerate(layers):
                if "repeat_vector" in l.name.lower():
                    return tf.keras.Model(
                        inputs=model_inputs,
                        outputs=model.layers[i - 1].output,
                        name="encoder_lstm",
                    )
            # Fallback: первый LSTM-слой
            for i, l in enumerate(layers):
                if "lstm" in l.name.lower():
                    return tf.keras.Model(
                        inputs=model_inputs,
                        outputs=l.output,
                        name="encoder_lstm_fallback",
                    )

        return None

    except Exception as e:
        print(f"  [build_encoder] ошибка: {e}")
        return None


# ---------------------------------------------------------------------------
# Сохранение и загрузка
# ---------------------------------------------------------------------------

def _jsonify(obj):
    """Рекурсивно приводит numpy-типы к стандартным Python для json.dump."""
    if isinstance(obj, np.integer):    return int(obj)
    if isinstance(obj, np.floating):   return float(obj)
    if isinstance(obj, np.ndarray):    return obj.tolist()
    if isinstance(obj, dict):          return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [_jsonify(v) for v in obj]
    return obj


MODEL_META_DEFAULTS: dict = {
    "PCA":     {"model_type": "pca",     "window_size": 1,  "ewma_span": 12},
    "iForest": {"model_type": "iforest", "window_size": 1,  "ewma_span": 12},
    "DenseAE": {"model_type": "dense",   "window_size": 1,  "ewma_span": 12},
    "LSTM_AE": {"model_type": "lstm",    "window_size": 24, "ewma_span": 24},
}


def save_best_models(
    out_dir: str,
    best_models: dict,
    best_scalers: dict,
    feature_cols: list[str],
    iforest_norm_factors: Optional[dict] = None,
    window_size: int = 24,
) -> None:
    """
    Сохраняет модели, скейлеры и метаданные в out_dir.

    Структура на диске:
        {mname}_model.keras / .joblib
        scaler_{mname}.joblib
        {mname}_model.keras.meta.json / .joblib.meta.json
        results.json  — сводная таблица метрик
        model_meta.json  — для загрузки в analysis-ноутбуке
    """
    os.makedirs(out_dir, exist_ok=True)
    nf = iforest_norm_factors or {}

    # Сводная таблица метрик
    with open(f"{out_dir}/results.json", "w", encoding="utf-8") as f:
        json.dump(
            _jsonify({n: d["metrics"] for n, d in best_models.items()}),
            f, indent=2, ensure_ascii=False,
        )

    meta_all = {}

    for mname, data in best_models.items():
        thr = data["metrics"]["best_thr_f2"]
        ext = ".keras" if "AE" in mname else ".joblib"
        path = f"{out_dir}/{mname}_model{ext}"

        if ext == ".keras":
            data["model"].save(path)
        else:
            joblib.dump(data["model"], path)

        sc_name = data.get("scaler_name", "")
        if sc_name and sc_name in best_scalers:
            joblib.dump(best_scalers[sc_name], f"{out_dir}/scaler_{mname}.joblib")

        defaults = MODEL_META_DEFAULTS.get(mname, MODEL_META_DEFAULTS["DenseAE"]).copy()
        if mname == "LSTM_AE":
            defaults["window_size"] = window_size

        meta = {
            **defaults,
            "threshold":    float(thr),
            "score_mode":   data.get("score_mode", "mse"),
            "scaler":       f"scaler_{mname}.joblib",
            "scaler_name":  sc_name,
            "config":       data.get("config", ""),
            "val_f2":       float(data.get("val_f2", 0.0)),
            "val_thr":      float(data.get("val_thr", 0.0)),
            "metrics":      _jsonify(data.get("metrics", {})),
            "dataset":      "TG4_processed.parquet",
            "feature_cols": list(feature_cols),
        }
        if mname == "LSTM_AE" and "score_window" in data:
            meta["score_window"] = data["score_window"]
        if mname in nf:
            meta["iforest_norm_factor"] = float(nf[mname])

        with open(f"{path}.meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        meta_all[mname] = meta
        print(f"  ✓ {mname:<10} → {path}  thr={thr:.5f}")

    # Единый файл метаданных для analysis-ноутбука
    with open(f"{out_dir}/model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_all, f, indent=2, ensure_ascii=False)

    print(f"\n✓ model_meta.json сохранён → {out_dir}/model_meta.json")
