import pandas as pd
from functools import lru_cache
from config import get_dataset_path

@lru_cache(maxsize=10)
def load_cached_dataset(file_name: str) -> pd.DataFrame:
    """
    Загружает датасет в память 1 раз и кэширует его. 
    Возвращает DataFrame. LRU кэш гарантирует, что 10 последних файлов висят в RAM.
    """
    path = get_dataset_path(file_name)
    if not path.exists():
        raise FileNotFoundError(f"[ERROR] Dataset not found: {path}")

    print(f"[CACHE] Reading parquet file to RAM: {file_name}")
    df = pd.read_parquet(path)
    
    try:
        df['TimeValue'] = pd.to_datetime(df['TimeValue'], dayfirst=True)
    except Exception:
        df['TimeValue'] = pd.to_datetime(df['TimeValue'])
        
    return df.sort_values('TimeValue').reset_index(drop=True)

def get_index_by_time(df: pd.DataFrame, date_str: str) -> int:
    """Чистая функция: ищет индекс без привязки к состоянию"""
    if df is None or df.empty: return 0
    try:
        target = pd.to_datetime(date_str, dayfirst=True)
        # Быстрый поиск индекса в отсортированном DataFrame
        idx_list = df.index[df['TimeValue'] >= target].tolist()
        return int(idx_list[0]) if idx_list else 0
    except: 
        return 0