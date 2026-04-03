# =============================================================================
#  config/settings.py — все магические числа проекта SmartMonitor
#
#  Используется и в исследовательских ноутбуках, и в production-приложении.
#  Импорт в ноутбуке: from config.settings import *
#  Импорт в приложении: from config import ...
# =============================================================================

import os
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Воспроизводимость -------------------------------------------------------
SEED = 42

# --- Пути (production) -------------------------------------------------------
BASE_DIR    = Path(__file__).parent.parent
MODELS_DIR  = BASE_DIR / 'models'
DATA_DIR    = BASE_DIR / 'data'
CONFIG_FILE = BASE_DIR / 'admin_map.json'

SECRET_KEY = os.getenv('DASH_SECRET_KEY', 'dev-secret-key-change-in-prod')
PWD_HASH   = os.getenv('ADMIN_PWD_HASH')

# --- Пути (исследовательские ноутбуки) ----------------------------------------
OUTPUT_DIR     = "datasets_ready"
OUTPUT_PARQUET = f"{OUTPUT_DIR}/TG4_processed.parquet"
MODELS_DIR_NB  = "models_v4"          # alias для ноутбуков (не переопределяет Path выше)

# --- Временные ряды ----------------------------------------------------------
WINDOW_SIZE      = 24    # длина LSTM-окна (точек)
LSTM_MAX_GAP_MIN = 180   # максимальный разрыв внутри окна (минут)
EVENT_GAP_H      = 2.0   # разрыв между аномалиями для разбивки на события (ч)
DATA_GAP_THR_FACTOR = 6  # разрыв данных = N × типичный шаг; вычисляется в ноутбуке

# --- Метрики детекции аномалий -----------------------------------------------
BETA = 2  # F-beta: F2 акцентирует recall над precision

# --- Сплит -------------------------------------------------------------------
TRAIN_FRAC      = 0.70   # доля Is_Train_Ready строк для обучения
VAL_FRAC        = 0.15   # доля для валидации
# test = остаток (0.15)

VAL_ANOM_FRAC   = 0.30   # доля аварийных событий → val (остаток → test)
ANOM_ONSET_FRAC = 0.10   # доля строк события включаемых как "onset" в mixed

# --- Скейлеры ----------------------------------------------------------------
SCALER_NAMES = ["MinMax", "Standard", "Robust"]

# --- HPO: общие --------------------------------------------------------------
QUICK_TEST = True   # True → 3 комбинации для DenseAE и LSTM (быстрая проверка)
LOSS_GRID  = ["mse", "mae"]

# --- HPO: PCA ----------------------------------------------------------------
PCA_N_STEP = 2   # шаг перебора числа компонент: range(2, INPUT_DIM, PCA_N_STEP)

# --- HPO: Isolation Forest ---------------------------------------------------
IFOREST_N_EST_GRID  = [50, 100, 200]
IFOREST_MSAMP_GRID  = ["auto", 0.5]

# --- HPO: DenseAE ------------------------------------------------------------
DENSE_ARCH_GRID       = ["shallow", "medium", "deep"]
DENSE_BOTTLENECK_GRID = [4, 8, 16]
DENSE_ACT_GRID        = ["relu", "tanh"]
DENSE_EPOCHS          = 50
DENSE_PATIENCE        = 7
DENSE_LR              = 5e-4
DENSE_BATCH           = 64

# --- HPO: LSTM_AE ------------------------------------------------------------
LSTM_UNITS_GRID      = [32, 64, 128]
LSTM_DROPOUT_GRID    = [0.0, 0.1]
LSTM_SCORE_WIN_GRID  = ["last_step", "all_steps"]
LSTM_EPOCHS          = 30
LSTM_PATIENCE        = 5
LSTM_LR              = 1e-3
LSTM_BATCH           = 64

# --- Health Index ------------------------------------------------------------
EWMA_SPAN_H    = 24    # желаемое EWMA-сглаживание в часах
                       # EWMA_SPAN (в точках) вычисляется в ноутбуке:
                       #   max(2, round(EWMA_SPAN_H * 60 / STEP_MIN))
HI_WARN_THR    = 80    # % — порог предупреждения
HI_CRIT_THR    = 30    # % — критический порог

# Aliases для production-приложения (обратная совместимость)
HI_WARNING_THR:  float = float(HI_WARN_THR)
HI_CRITICAL_THR: float = float(HI_CRIT_THR)

# Нелинейность HI в production: HI = 100·(1−ratio)^α
#   α = 1.0  → линейная деградация
#   α < 1.0  → выпуклая: долго высокая, резко падает
#   α > 1.0  → вогнутая: быстро падает, потом медленно
# Рекомендуется 0.4–0.6 для типичных износовых отказов.
# В ноутбуках НЕ используется — там прямой exp(-score/ref).
HI_ALPHA: float = 0.5

# Автоматический расчёт порогов по нормальным данным (ноутбуки)
AUTO_THRESHOLDS = False
WARN_PCT        = 10   # перцентиль нормальных данных → WARN (при AUTO_THRESHOLDS=True)
CRIT_PCT        = 2    # перцентиль нормальных данных → CRIT

# --- Lead Time ---------------------------------------------------------------
LEAD_BUFFER_H   = 15   # ч — буфер от конца предыдущего события (операционный цикл)
LEAD_MIN_CONSEC = 3    # точек подряд ниже порога для подтверждения пересечения
# GAP_THR_NS вычисляется в ноутбуке: int(3 * STEP_MIN * 60e9)

LEAD_LOOKBACK_H   = 240  # ч — окно отображения в таблицах Lead Time
CONTEXT_BEFORE_H  = 4    # ч — контекст на графике до первого предупреждения

# --- RUL ---------------------------------------------------------------------
RUL_FAILURE_THR    = 20.0   # % — порог отказа (TTF=0 когда HI опускается сюда)
RUL_LOOKBACK_H     = 240    # ч — история для фитинга тренда (ноутбуки)
RUL_FORECAST_H     = 72     # ч — максимальный горизонт прогноза (ноутбуки)
RUL_CONFIDENCE_THR = 85.0   # % — выше этого HI считается здоровым, TTF не считаем

# Aliases для production-приложения
RUL_LOOKBACK: int          = 8        # точек для lookback в app (короткий окно для стриминга)
RUL_FORECAST_HORIZON: int  = 36       # горизонт прогноза в app (часов)
RUL_MAX_DISPLAY_HOURS: int = 48       # выше → показываем "> N ч."

SNAPSHOT_OFFSETS_H = (0, -12, +6)  # смещения снэпшотов от T_warn (часов)

# --- Визуализация (production) -----------------------------------------------
COLOR_HI            = '#00d2be'
COLOR_RUL           = '#f0ad4e'
COLOR_BG            = '#272b30'
COLOR_GRID          = '#444444'
COLOR_ZONE_ACCIDENT = 'rgba(217, 83, 79, 0.2)'
COLOR_ZONE_PLANNED  = 'rgba(240, 173, 78, 0.15)'

GRAPH_WINDOW_POINTS: int = 72  # точек на основном графике оператора

# --- Визуализация (ноутбуки) -------------------------------------------------
PALETTE = {
    "train": "#1f77b4",
    "val":   "#2ca02c",
    "test":  "#ff7f0e",
    "anom":  "#d62728",
    "norm":  "#2ca02c",
    "ppr":   "#9467bd",
}
MODEL_COLORS = {
    "PCA":     "#1f77b4",
    "iForest": "#ff7f0e",
    "DenseAE": "#2ca02c",
    "LSTM_AE": "#d62728",
}
HI_COLORS = {
    "v1": "#00d2be",
    "v2": "#ff6b6b",
    "v3": "#ffd700",
}

TOP_N = 15  # топ-N каналов в локализации аномалий


# --- Утилиты (production) ----------------------------------------------------
def get_model_path(filename: str) -> Path:   return MODELS_DIR / filename
def get_scaler_path(filename: str) -> Path:  return MODELS_DIR / filename
def get_dataset_path(filename: str) -> Path: return DATA_DIR / filename


def load_admin_config() -> dict:
    if not CONFIG_FILE.exists():
        return {}
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"[ERROR] Config load failed: {e}")
        return {}


def save_admin_config(config: dict) -> bool:
    """Возвращает True при успехе, False при ошибке записи."""
    try:
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        print(f"[ERROR] Config save failed: {e}")
        return False
