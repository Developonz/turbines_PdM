"""
data_manager.py — загрузка и кэширование датасетов.

ВАЖНО о кэше:
  load_cached_dataset возвращает ОДИН И ТОТ ЖЕ объект DataFrame (mutable).
  Вызывающий код НЕ ДОЛЖЕН изменять его напрямую (df['col']=..., df.drop(...)).
  Безопасные операции: df.iloc[...], df.loc[...] — они возвращают view/копию,
  не затрагивая кэшированный объект.
"""

import pandas as pd
from functools import lru_cache
from config import get_dataset_path


@lru_cache(maxsize=10)
def load_cached_dataset(file_name: str) -> pd.DataFrame:
    """
    Загружает parquet-датасет в RAM один раз, кэширует через LRU.

    Параметр:
      file_name — имя файла относительно DATA_DIR (например "TG4_processed.parquet").

    Возвращает DataFrame, отсортированный по TimeValue (asc), с int-индексом.
    """
    path = get_dataset_path(file_name)
    if not path.exists():
        raise FileNotFoundError(f"[ERROR] Dataset not found: {path}")

    print(f"[CACHE] Reading parquet → RAM: {file_name}")
    df = pd.read_parquet(path)

    # Надёжный парсинг дат: сначала пробуем dayfirst, фолбэк — авто
    try:
        df['TimeValue'] = pd.to_datetime(df['TimeValue'], dayfirst=True)
    except Exception:
        df['TimeValue'] = pd.to_datetime(df['TimeValue'])

    return df.sort_values('TimeValue').reset_index(drop=True)


def get_index_by_time(df: pd.DataFrame, date_str: str) -> int:
    """
    Возвращает индекс первой строки с TimeValue ≥ date_str.
    При любой ошибке возвращает 0.
    """
    if df is None or df.empty:
        return 0
    try:
        target   = pd.to_datetime(date_str, dayfirst=True)
        idx_list = df.index[df['TimeValue'] >= target].tolist()
        return int(idx_list[0]) if idx_list else 0
    except Exception:
        return 0
