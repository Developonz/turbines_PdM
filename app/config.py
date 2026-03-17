import os
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

SECRET_KEY = os.getenv('DASH_SECRET_KEY', 'dev-secret-key-change-in-prod')
PWD_HASH   = os.getenv('ADMIN_PWD_HASH')

BASE_DIR    = Path(__file__).parent.parent
MODELS_DIR  = BASE_DIR / 'models'
DATA_DIR    = BASE_DIR / 'data'
CONFIG_FILE = BASE_DIR / 'admin_map.json'

# ── Цвета визуализации ────────────────────────────────────────────
COLOR_HI           = '#00d2be'
COLOR_RUL          = '#f0ad4e'
COLOR_BG           = '#272b30'
COLOR_GRID         = '#444444'
COLOR_ZONE_ACCIDENT = 'rgba(217, 83, 79, 0.2)'
COLOR_ZONE_PLANNED  = 'rgba(240, 173, 78, 0.15)'

# ── Health Index ──────────────────────────────────────────────────
# Степень нелинейности HI: HI = 100 · (1 − ratio)^α
#   α = 1.0  → линейная деградация (как было раньше)
#   α < 1.0  → выпуклая: долго остаётся высокой, затем резко падает
#   α > 1.0  → вогнутая: быстро падает в начале, потом медленно
# Рекомендуется 0.4–0.6 для типичных износовых отказов.
HI_ALPHA: float = 0.5

# Порог отображения статуса оператора (не влияет на RUL-расчёт)
HI_CRITICAL_THR: float = 30.0   # < этого → "КРИТИЧЕСКИ"
HI_WARNING_THR:  float = 80.0   # < этого → "ПРЕДУПРЕЖДЕНИЕ"

# ── RUL ───────────────────────────────────────────────────────────
# Кол-во часов истории HI, используемых RUL-моделями для тренда.
# При включённом _get_declining_window адаптивно выбирается фаза деградации.
RUL_LOOKBACK: int = 8

# Горизонт прогноза RUL (часов). Длина отрисовываемой кривой на графике.
RUL_FORECAST_HORIZON: int = 36

# HI выше этого → агрегат "стабильно здоров", RUL = ∞, кривая не строится.
RUL_CONFIDENCE_THR: float = 98.0

# HI ниже этого → отказ. TTF рассчитывается до этого уровня, не до нуля.
RUL_FAILURE_THR: float = 20.0

# Если RUL > этого числа → показываем "> N ч." вместо точного значения.
RUL_MAX_DISPLAY_HOURS: int = 48

# ── Инференс ──────────────────────────────────────────────────────
# ── UI ────────────────────────────────────────────────────────────
# Количество точек, видимых на основном графике (ширина «окна» оператора).
GRAPH_WINDOW_POINTS: int = 72


# ── Утилиты ───────────────────────────────────────────────────────
def get_model_path(filename: str) -> Path:  return MODELS_DIR / filename
def get_scaler_path(filename: str) -> Path: return MODELS_DIR / filename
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