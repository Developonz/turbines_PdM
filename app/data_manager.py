import pandas as pd
import numpy as np
from pathlib import Path
from config import get_dataset_path

class DataManager:
    def __init__(self):
        self.df = None
        self.sensor_cols = [] # Будет заполняться извне на основе требований модели

    def load_dataset(self, file_name):
        path = get_dataset_path(file_name)
        if not path.exists():
            print(f"[ERROR] Dataset not found: {path}")
            return None

        # Читаем паркет
        df = pd.read_parquet(path)
        
        # 1. ФИКС ДАТЫ: Явно указываем формат или dayfirst=True
        # Для формата "23.02.2019 00:00" подходит dayfirst=True
        try:
            df['TimeValue'] = pd.to_datetime(df['TimeValue'], dayfirst=True)
        except Exception:
            # Fallback, если формат другой
            df['TimeValue'] = pd.to_datetime(df['TimeValue'])
            
        self.df = df.sort_values('TimeValue').reset_index(drop=True)
        
        # Мы НЕ определяем sensor_cols здесь. 
        # Это сделает operator_app, спросив у engine, что ему нужно.
        return self.df

    def get_index_by_time(self, date_str):
        if self.df is None: return 0
        try:
            # Тут тоже фиксим парсинг
            target = pd.to_datetime(date_str, dayfirst=True)
            # Ищем ближайший индекс
            idx_list = np.where(self.df['TimeValue'] >= target)[0]
            return int(idx_list[0]) if len(idx_list) > 0 else 0
        except: 
            return 0