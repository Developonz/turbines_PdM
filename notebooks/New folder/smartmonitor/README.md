# SmartMonitor — структура проекта

## Структура

```
smart_monitor/
│
├── config/
│   └── settings.py          # Все константы проекта (пороги, сетки HPO, пути)
│
├── smartmonitor/            # Переиспользуемая библиотека
│   ├── anomaly_metrics.py   # get_metrics, get_threshold_on_val, f2_and_aucpr
│   ├── sequences.py         # create_sequences_contiguous, lstm_score
│   ├── model_builders.py    # build_dense_ae, build_lstm_ae, save_best_models
│   ├── hi.py                # compute_hi_v1/v3, mahalanobis_hi, find_last_stable_crossing
│   ├── hi_metrics.py        # monotonicity, trendability, prognosability, evaluate_hi
│   ├── rul.py               # rul_linear/poly/exp/powerlaw/ensemble + RUL_METHODS
│   └── rul_metrics.py       # mae, rmse, asymmetric_score, evaluate_rul_method
│
├── train.ipynb              # Обучение: данные → HPO → сохранение моделей
└── analysis.ipynb           # Анализ: загрузка моделей → HI → RUL → отчёт
```

## Принцип разделения

**`train.ipynb`** — запускается редко:
- Загрузка данных, сплит (train/val/test)
- Масштабирование
- HPO: PCA, iForest, DenseAE, LSTM_AE
- Сохранение через `save_best_models(...)` → `models_v4/model_meta.json`

**`analysis.ipynb`** — основная исследовательская работа:
- Загрузка сохранённых моделей из `models_v4/`
- Вычисление HI (v1, v2, v3) и Lead Time
- RUL-прогнозирование и сравнение методов
- Локализация аномалий
- Итоговые таблицы

## Импорт в ноутбуке

```python
# В первой ячейке
import sys; sys.path.insert(0, '..')   # если ноутбук лежит в подпапке

from config.settings import *
from smartmonitor import (
    get_metrics, get_threshold_on_val, f2_and_aucpr,
    create_sequences_contiguous, get_seq_timestamps, lstm_score,
    build_dense_ae, build_lstm_ae, build_encoder, save_best_models,
    compute_hi_v1, compute_hi_v3, mahalanobis_hi, find_last_stable_crossing,
    evaluate_hi, HI_METRICS_IDEAL, HI_METRICS_RENAME,
    RUL_METHODS, METHOD_COLORS_RUL,
    evaluate_rul_method, collect_rul_errors, RUL_METRICS_IDEAL,
)
```

## Что осталось в ноутбуке (намеренно)

| Что | Почему |
|-----|--------|
| `find_hi_warn_crossings`, `get_search_left_bound` | Зависят от `DATA_GAPS`, `df_raw` — данные проекта |
| `compute_lead_time` | Зависит от структуры `best_models`, `SCALED_FULL` |
| `evaluate_hi` (вызов) | Требует `test_events`, `DATA_GAPS` — контекст эксперимента |
| HPO-циклы | Эксперимент |
| Вся визуализация | Всегда под конкретный датасет |
| `_build_score_map_lstm` | Завязан на глобальные `SCALED_FULL`, `TS_FULL_NS` |

## Добавление нового RUL-метода

```python
# В rul.py
def rul_my_method(hi_history, dates_history, **kwargs):
    # ... твоя логика ...
    return ttf_h, fc_hi, fc_t_rel

# Зарегистрировать:
RUL_METHODS["MyMethod"] = rul_my_method
METHOD_COLORS_RUL["MyMethod"] = "#aabbcc"
```

После этого метод автоматически появится в таблице сравнения и на графиках.
