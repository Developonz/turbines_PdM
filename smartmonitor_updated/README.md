# SmartMonitor — структура проекта

## Структура

```
smart_monitor/
│
├── config/
│   ├── __init__.py          # реэкспорт для production-приложения
│   └── settings.py          # ВСЕ константы (ноутбуки + приложение объединены)
│
├── smartmonitor/            # Переиспользуемая библиотека (исследования)
│   ├── anomaly_metrics.py   # get_metrics, get_threshold_on_val, f2_and_aucpr
│   ├── sequences.py         # create_sequences_contiguous, lstm_score
│   ├── model_builders.py    # build_dense_ae, build_lstm_ae, save_best_models
│   ├── hi.py                # compute_hi_v1/v3, mahalanobis_hi, find_last_stable_crossing
│   ├── hi_metrics.py        # monotonicity, trendability, prognosability, evaluate_hi
│   ├── rul.py               # rul_linear/poly/exp/powerlaw/ensemble + RUL_METHODS
│   └── rul_metrics.py       # mae, rmse, asymmetric_score, evaluate_rul_method
│
├── app/                     # Production Dash-приложение
│   ├── core_engine.py       # PredictionEngine — инференс HI и RUL
│   ├── rul_models.py        # RUL-стратегии (классовая архитектура для production)
│   ├── operator_app.py      # UI оператора
│   ├── admin_app.py         # UI администратора
│   ├── visuals.py           # Plotly-графики
│   ├── data_manager.py      # Загрузка и кэш датасетов
│   └── components.py        # Dash-компоненты
│
├── train.ipynb              # Обучение: данные → HPO → сохранение моделей
└── analysis.ipynb           # Анализ: загрузка моделей → HI → RUL → отчёт
```

## Ключевые изменения (синхронизация исследований → production)

### HI-методы (core_engine.py ↔ hi.py)

| Метод | Старый production | Новый production | Ноутбук (hi.py) |
|-------|------------------|-----------------|-----------------|
| v1 | `100·(1−score/thr)^α` | `100·exp(-score/ref99)` | `100·exp(-score/ref99)` |
| v3 | EWMA вектора остатков | `100·exp(-EWMA(score/ref99))` | `100·exp(-EWMA(score/ref99))` |
| v2 | Mahalanobis (кэш на экземпляре) | Mahalanobis (кэш на экземпляре) | `mahalanobis_hi()` |

**ref99** вычисляется однократно из первого батча и кэшируется — нормальные данные дают HI ≈ 100%.  
**HI_ALPHA** удалён (нелинейность (1-ratio)^α заменена на exp-нормировку).

### RUL-методы (rul_models.py ↔ rul.py)

| Аспект | Старый | Новый |
|--------|--------|-------|
| Временна́я ось | 1 точка = 1 час | Реальные часы (через `dates_history`) |
| `_get_declining_window` | По точкам | По **часам** от конца (корректен при любом шаге) |
| `_is_recovering` | По last N точкам | По last `recent_h` **часам**, slope в %/ч |
| `_forecast_horizon` | `forecast_step` (фикс) | 30% длины сегмента (мин 6 ч, макс forecast_step) |
| PolynomialRUL D<0, a>0 | `sqrt(max(D,0))` → фиктивный корень | → `inf` (парабола выше failure_thr) |
| ExponentialRUL TTF | `log(failure_thr/curr)/b` | С residual (anchor в t_last) |
| PowerLawRUL | Без anchor | С residual (anchor в t_last) |
| TTF cap | Нет | `forecast_step × 10` → inf |
| Новые методы | — | `ensemble_linpoly` (Linear+Poly, надёжен при коротком окне) |

### config/settings.py

Объединены `config/settings.py` (production) и `config/settings.py` (ноутбуки):
- Все HI/RUL-константы в одном месте
- Aliases: `HI_WARNING_THR = HI_WARN_THR`, `RUL_LOOKBACK` vs `RUL_LOOKBACK_H`
- Утилиты `load_admin_config`, `save_admin_config`, `get_model_path` и т.д.

### visuals.py

Добавлены пороги `HI_WARNING_THR` и `HI_CRITICAL_THR` на основной график.

## Принцип разделения

**`train.ipynb`** — запускается редко:
- Загрузка данных, сплит (train/val/test)
- Масштабирование, HPO: PCA, iForest, DenseAE, LSTM_AE
- Сохранение через `save_best_models(...)` → `models_v4/model_meta.json`

**`analysis.ipynb`** — основная исследовательская работа:
- Загрузка сохранённых моделей
- Вычисление HI (v1, v2, v3) и Lead Time
- RUL-прогнозирование и сравнение методов
- Итоговые таблицы

**`app/`** — production-приложение для оператора:
- Загружает модели из `models/`, данные из `data/`
- Использует те же HI и RUL алгоритмы, что и ноутбуки
- HI ref99 кэшируется из первого батча данных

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

## Добавление нового RUL-метода

### В исследовательских ноутбуках (smartmonitor/rul.py):
```python
def rul_my_method(hi_history, dates_history, **kwargs):
    ttf_h, fc_hi, fc_t_rel = ...
    return ttf_h, fc_hi, fc_t_rel

RUL_METHODS["MyMethod"] = rul_my_method
METHOD_COLORS_RUL["MyMethod"] = "#aabbcc"
```

### В production-приложении (app/rul_models.py):
```python
@register_rul("my_method", "Мой метод")
class MyMethodRUL(BaseRULModel):
    def predict(self, hi_history: list, dates_history=None) -> tuple:
        t_h = _make_t_h(np.array(hi_history), dates_history)
        # ... твоя логика с часовой осью ...
        return float(ttf), forecast_curve
```

После этого метод автоматически появится в Admin UI и в таблице сравнения.

## Соответствие HI-методов между ноутбуком и production

| `hi_method` в admin | Функция в hi.py | Математика |
|---------------------|----------------|------------|
| `v1` | `compute_hi_v1` | `100·exp(-score/ref99)` |
| `v3` | `compute_hi_v3` | `100·exp(-EWMA(score/ref99))` |
| `v2` | `mahalanobis_hi` | Mahalanobis distance + exp-нормировка |
