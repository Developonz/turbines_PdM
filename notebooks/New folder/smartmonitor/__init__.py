# =============================================================================
#  smartmonitor/__init__.py
#  Публичный API библиотеки.
# =============================================================================

# Метрики детекции аномалий
from .anomaly_metrics import (
    get_threshold_on_val,
    get_metrics,
    f2_and_aucpr,
)

# Работа с последовательностями
from .sequences import (
    create_sequences_contiguous,
    get_seq_timestamps,
    lstm_score,
)

# Построители моделей
from .model_builders import (
    build_dense_ae,
    build_lstm_ae,
    build_encoder,
    save_best_models,
)

# Методы Health Index
from .hi import (
    ewma,
    compute_hi_v1,
    compute_hi_v3,
    mahalanobis_hi,
    find_last_stable_crossing,
)

# Метрики качества HI
from .hi_metrics import (
    false_alarm_rate,
    dynamic_range,
    monotonicity,
    trendability,
    prognosability,
    evaluate_hi,
    HI_METRICS_IDEAL,
    HI_METRICS_RENAME,
)

# Методы RUL
from .rul import (
    rul_linear,
    rul_polynomial,
    rul_exponential,
    rul_powerlaw,
    rul_ensemble,
    rul_ensemble_linpoly,
    RUL_METHODS,
    METHOD_COLORS_RUL,
)

# Метрики качества RUL
from .rul_metrics import (
    mae,
    median_ae,
    rmse,
    mape,
    asymmetric_score,
    evaluate_rul_method,
    collect_rul_errors,
    RUL_METRICS_IDEAL,
    RUL_METRICS_RENAME,
)
