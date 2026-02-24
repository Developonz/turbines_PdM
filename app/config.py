import os
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

SECRET_KEY = os.getenv('DASH_SECRET_KEY', 'dev-secret-key-change-in-prod')
PWD_HASH = os.getenv('ADMIN_PWD_HASH')

BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / 'models'
DATA_DIR = BASE_DIR / 'data'
CONFIG_FILE = BASE_DIR / 'admin_map.json'

# --- ВИЗУАЛИЗАЦИЯ (Цвета и стили) ---
COLOR_HI = '#00d2be'
COLOR_RUL = '#f0ad4e'
COLOR_BG = "#272b30"
COLOR_GRID = "#444444"
COLOR_ZONE_ACCIDENT = "rgba(217, 83, 79, 0.2)"
COLOR_ZONE_PLANNED = "rgba(240, 173, 78, 0.15)"

def get_model_path(filename: str) -> Path: return MODELS_DIR / filename
def get_scaler_path(filename: str) -> Path: return MODELS_DIR / filename
def get_dataset_path(filename: str) -> Path: return DATA_DIR / filename

def load_admin_config():
    if not CONFIG_FILE.exists():
        return {}
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"[ERROR] Config load failed: {e}")
        return {}

def save_admin_config(config):
    try:
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        return False