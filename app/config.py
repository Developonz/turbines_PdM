import os
import json
from pathlib import Path
from dotenv import load_dotenv

# Загрузка переменных окружения
load_dotenv()

# --- БЕЗОПАСНОСТЬ И АВТОРИЗАЦИЯ ---
SECRET_KEY = os.getenv('DASH_SECRET_KEY', 'dev-secret-key-change-in-prod')
PWD_HASH = os.getenv('ADMIN_PWD_HASH')  # <--- Вот эта переменная, которой не хватало

# --- ПУТИ К ФАЙЛАМ ---
# Используем pathlib для надежности путей
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / 'models'
DATA_DIR = BASE_DIR / 'data'
CONFIG_FILE = BASE_DIR / 'admin_map.json'

# --- ПАРАМЕТРЫ АЛГОРИТМОВ (CORE ENGINE) ---
WINDOW_SIZE = 24            # Размер окна LSTM (seq_len)

# Параметры RUL (Time-to-Failure)
EWMA_SPAN = 24              # Сглаживание MSE (Exponential Weighted Moving Average)
CALIBRATION_MULT = 10.0     # Множитель порога: Threshold = Baseline_MSE * 10
RUL_LOOKBACK = 6            # Сколько часов назад смотреть для расчета тренда (Linear Slope)
RUL_CONFIDENCE_THR = 98.0   # Порог HI, выше которого RUL считается "Стабильным" (> 720ч)
FORECAST_STEP = 12          # Горизонт отрисовки прогноза на графике (часов)

# --- ВИЗУАЛИЗАЦИЯ (Цвета и стили) ---
COLOR_HI = '#00d2be'
COLOR_RUL = '#f0ad4e'
COLOR_BG = "#272b30"
COLOR_GRID = "#444444"
COLOR_ZONE_ACCIDENT = "rgba(217, 83, 79, 0.2)"
COLOR_ZONE_PLANNED = "rgba(240, 173, 78, 0.15)"

# --- ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ПУТЕЙ ---
def get_model_path(filename: str) -> Path:
    """Возвращает полный путь к файлу модели"""
    return MODELS_DIR / filename

def get_scaler_path(filename: str) -> Path:
    """Возвращает полный путь к файлу скейлера"""
    return MODELS_DIR / filename

def get_dataset_path(filename: str) -> Path:
    """Возвращает полный путь к датасету"""
    return DATA_DIR / filename

# --- ФУНКЦИИ КОНФИГУРАЦИИ ---
def load_admin_config():
    """Загрузка конфигурации оборудования с защитой от сбоев"""
    # Дефолтная конфигурация на случай отсутствия файла
    default_config = {
        "KA-1": {
            "name": "Котлоагрегат №1", 
            "model": "lstm_ae_ka1_v3.keras", 
            "scaler": "scaler_lstm_ae_ka1_v3.joblib",
            "dataset": "dataset_KA-1_cleaned.parquet", 
            "enabled": True
        },
        "TG-4": {
            "name": "Турбоагрегат №4", 
            "model": "lstm_ae_tg4_v5.keras", 
            "scaler": "scaler_LSTM_AE.joblib",
            "dataset": "TG4_test_full.parquet", 
            "enabled": True
        }
    }
    
    if not CONFIG_FILE.exists():
        save_admin_config(default_config)
        return default_config

    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"[ERROR] Config load failed: {e}")
        return default_config

def save_admin_config(config):
    """Сохранение конфигурации в JSON"""
    try:
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        print(f"[ERROR] Save config failed: {e}")
        return False