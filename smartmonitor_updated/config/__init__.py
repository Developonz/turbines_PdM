# config/__init__.py  — реэкспорт для совместимости с production-кодом
from .settings import (
    # Paths
    BASE_DIR, MODELS_DIR, DATA_DIR, CONFIG_FILE,
    get_model_path, get_scaler_path, get_dataset_path,
    # Auth
    SECRET_KEY, PWD_HASH,
    # HI
    HI_ALPHA, HI_CRITICAL_THR, HI_WARNING_THR,
    HI_WARN_THR, HI_CRIT_THR,
    # RUL
    RUL_FAILURE_THR, RUL_LOOKBACK, RUL_FORECAST_HORIZON,
    RUL_CONFIDENCE_THR, RUL_MAX_DISPLAY_HOURS,
    # UI
    GRAPH_WINDOW_POINTS,
    COLOR_HI, COLOR_RUL, COLOR_BG, COLOR_GRID,
    COLOR_ZONE_ACCIDENT, COLOR_ZONE_PLANNED,
    # Admin
    load_admin_config, save_admin_config,
)
