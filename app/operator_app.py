import dash
from dash import dcc, html, Input, Output, State, callback_context, no_update
import dash_bootstrap_components as dbc
import pandas as pd
import os
import logging
import traceback
from pathlib import Path

# Импорты внутренних модулей
from config import load_admin_config, get_model_path
from data_manager import load_cached_dataset, get_index_by_time
from core_engine import get_cached_engine
from components import info_card
import visuals

# --- Инициализация приложения ---
external_stylesheets = [
    dbc.themes.SLATE, 
    "https://use.fontawesome.com/releases/v5.15.4/css/all.css",
    "https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;700&display=swap"
]

app = dash.Dash(__name__, external_stylesheets=external_stylesheets)
app.title = "SmartMonitor Operator"

app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            html, body { height: 100%; margin: 0; overflow: hidden; background-color: #272b30; font-family: 'Roboto', sans-serif; }
            #react-entry-point { height: 100%; }
            .app-container { display: flex; flex-direction: column; height: 100vh; padding: 10px; box-sizing: border-box; }
            .fixed-h { flex-shrink: 0; }
            .charts-container { flex-grow: 1; display: flex; flex-direction: column; min-height: 0; margin-bottom: 10px; }
            .graph-card { height: 100%; display: flex; flex-direction: column; border: none; background-color: #32383e; }
            .graph-card .card-body { flex-grow: 1; padding: 0; position: relative; overflow: hidden; }
            .scroll-y-container { overflow-y: auto !important; overflow-x: hidden !important; height: 100%; }
            .scroll-y-container::-webkit-scrollbar { width: 4px; }
            .scroll-y-container::-webkit-scrollbar-thumb { background: #495057; border-radius: 10px; }
            .stealth-input { background: transparent; border: none; color: #17a2b8; font-family: monospace; font-weight: bold; font-size: 1.1rem; width: 220px; text-align: right; cursor: text; transition: 0.3s; }
            .stealth-input:focus { background: #212529; outline: none; text-align: center; border-bottom: 1px solid #17a2b8; border-radius: 4px; }
        </style>
    </head>
    <body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body>
</html>
'''

# --- Элементы интерфейса ---

header = dbc.Card(
    dbc.CardBody([
        dbc.Row([
            dbc.Col([
                html.Div([
                    html.I(className="fas fa-industry me-2 text-muted"),
                    dcc.Dropdown(
                        id='agg-sel',
                        placeholder="Загрузка оборудования...",
                        clearable=False,
                        style={'width': '300px', 'color': '#000'}
                    )
                ], className="d-flex align-items-center")
            ], width=6),
            dbc.Col([
                html.Div([
                    html.Span("СИСТЕМНОЕ ВРЕМЯ:", className="text-muted small me-2"),
                    dcc.Input(id='time-input', type='text', className="stealth-input", debounce=True),
                    dbc.Button(html.I(className="fas fa-sync-alt"), id="btn-init", color="link", className="text-info ms-2", title="Применить время")
                ], className="d-flex align-items-center justify-content-end")
            ], width=6)
        ], className="align-items-center")
    ], className="py-2 px-3"), className="header-card shadow-sm mb-2 fixed-h"
)

kpi_row = dbc.Row([
    dbc.Col(info_card("Health Index", "hi-val", "%", "info"), width=3),
    dbc.Col(info_card("RUL (Ост. ресурс)", "rul-val", "ч.", "warning"), width=3),
    dbc.Col(info_card("Текущий статус", "stat-val", None, "success"), width=6),
], className="mb-2 fixed-h")

graphs_row = html.Div([
    dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardHeader([html.I(className="fas fa-chart-line me-2"), "Динамика состояния"], className="py-1 text-white bg-transparent border-bottom border-secondary small fw-bold"),
            dbc.CardBody(dcc.Graph(id='g-main', style={'height': '100%', 'width': '100%'}, config={'displayModeBar': False, 'responsive': True}))
        ], className="graph-card shadow-sm"), width=8, className="h-100 pe-1"),
        dbc.Col(dbc.Card([
            dbc.CardHeader([html.I(className="fas fa-stethoscope me-2"), "Локализация"], className="py-1 text-white bg-transparent border-bottom border-secondary small fw-bold"),
            dbc.CardBody(html.Div([dcc.Graph(id='g-diag', config={'displayModeBar': False, 'responsive': False}, style={'width': '100%'})], className="scroll-y-container"))
        ], className="graph-card shadow-sm"), width=4, className="h-100 ps-1")
    ], className="g-0 h-100")
], className="charts-container")

player = dbc.Card(
    dbc.CardBody([
        dbc.Row([
            dbc.Col(
                dbc.ButtonGroup([
                    dbc.Button(html.I(className="fas fa-step-backward"), id="b-prev", outline=True, color="secondary"),
                    dbc.Button([html.I(className="fas fa-play", id="play-icon"), " СТАРТ"], id="b-toggle", color="success", style={"minWidth": "140px"}),
                    dbc.Button(html.I(className="fas fa-step-forward"), id="b-next", outline=True, color="secondary"),
                ], className="w-100"), width=4, className="mx-auto"
            )
        ])
    ], className="py-2"), className="shadow fixed-h bg-dark border-top border-secondary"
)

app.layout = html.Div([
    dcc.Location(id='url', refresh=False),
    
    # Хранилища данных (LocalStorage выживает после F5)
    dcc.Store(id='idx-store', storage_type='local', data=0),
    dcc.Store(id='selected-agg-store', storage_type='local'), 
    dcc.Store(id='is-playing', data=False),
    
    dcc.Interval(id='timer', interval=1000, disabled=True),
    
    header, kpi_row, graphs_row, player
], className="app-container")


# --- Служебная функция для получения mtime метаданных ---
def get_meta_mtime(model_name):
    try:
        path = get_model_path(model_name).with_suffix('.meta.json')
        return os.path.getmtime(path) if path.exists() else 0
    except: return 0


# --- CALLBACKS ---

# 1. Загрузка списка агрегатов и восстановление выбора (F5)
@app.callback(
    [Output('agg-sel', 'options'), Output('agg-sel', 'value')],
    Input('url', 'pathname'), 
    State('selected-agg-store', 'data')
)
def sync_on_load(path, saved_agg):
    conf = load_admin_config()
    opts = [{'label': v.get('name', k), 'value': k, 'disabled': not v.get('enabled', True)} for k, v in conf.items()]
    # Восстанавливаем сохраненный агрегат или берем первый доступный
    val = saved_agg if saved_agg in conf else (opts[0]['value'] if opts else None)
    return opts, val

# 2. Сохранение выбора агрегата
@app.callback(Output('selected-agg-store', 'data'), Input('agg-sel', 'value'))
def save_agg(val): return val

# 3. Управление временем и инициализация (Кнопка "Sync" или смена агрегата)
@app.callback(
    [Output('idx-store', 'data', allow_duplicate=True),
     Output('is-playing', 'data', allow_duplicate=True),
     Output('timer', 'disabled', allow_duplicate=True),
     Output('b-toggle', 'children', allow_duplicate=True),
     Output('b-toggle', 'color', allow_duplicate=True)],
    [Input('btn-init', 'n_clicks'), Input('agg-sel', 'value')],
    [State('time-input', 'value'), State('idx-store', 'data')],
    prevent_initial_call=True
)
def handle_init_logic(n_clicks, agg_code, time_str, current_idx):
    if not agg_code: return no_update
    ctx = callback_context
    trigger = ctx.triggered[0]['prop_id'].split('.')[0]
    
    conf = load_admin_config().get(agg_code)
    if not conf: return no_update

    try:
        # Узнаем какой датасет нужен этой модели
        mtime = get_meta_mtime(conf['model'])
        engine = get_cached_engine(conf['model'], conf.get('rul_method', 'linear'), meta_mtime=mtime)
        df = load_cached_dataset(engine.dataset_file)
    except: return no_update

    # Если нажали "Применить время"
    if trigger == 'btn-init':
        new_idx = get_index_by_time(df, time_str)
        return new_idx, False, True, [html.I(className="fas fa-play"), " СТАРТ"], "success"
    
    # Если просто сменили агрегат (или загрузка страницы) - валидируем текущий индекс
    safe_idx = min(current_idx if current_idx else 0, len(df)-1)
    return safe_idx, False, True, [html.I(className="fas fa-play"), " СТАРТ"], "success"

# 4. Плеер (Старт/Стоп/Шаги)
@app.callback(
    [Output('idx-store', 'data'), Output('is-playing', 'data'), Output('timer', 'disabled'),
     Output('b-toggle', 'children'), Output('b-toggle', 'color')],
    [Input('timer', 'n_intervals'), Input('b-toggle', 'n_clicks'),
     Input('b-next', 'n_clicks'), Input('b-prev', 'n_clicks')],
    [State('idx-store', 'data'), State('is-playing', 'data'), State('agg-sel', 'value')]
)
def player_logic(n, n_tgl, n_nxt, n_prv, idx, is_playing, agg_code):
    if not agg_code: return no_update
    ctx = callback_context
    trig = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None

    if trig == 'b-toggle':
        new_play = not is_playing
        icon = [html.I(className="fas fa-pause" if new_play else "fas fa-play"), " ПАУЗА" if new_play else " ПРОДОЛЖИТЬ"]
        return idx, new_play, not new_play, icon, "warning" if new_play else "success"

    # Ограничение индекса по датасету
    conf = load_admin_config().get(agg_code)
    try:
        mtime = get_meta_mtime(conf['model'])
        engine = get_cached_engine(conf['model'], conf.get('rul_method', 'linear'), meta_mtime=mtime)
        df = load_cached_dataset(engine.dataset_file)
        max_idx = len(df) - 1
    except: max_idx = idx

    if trig in ['timer', 'b-next']:
        return min(max_idx, idx + 1), is_playing, not is_playing, no_update, no_update
    if trig == 'b-prev':
        return max(0, idx - 1), is_playing, not is_playing, no_update, no_update
    
    return no_update

# 5. Главный цикл отрисовки (Обновление графиков и KPI)
@app.callback(
    [Output('g-main', 'figure'), Output('g-diag', 'figure'), Output('g-diag', 'style'), 
     Output('hi-val', 'children'), Output('hi-val', 'className'),
     Output('rul-val', 'children'), Output('rul-val', 'className'),
     Output('stat-val', 'children'), Output('stat-val', 'className'),
     Output('time-input', 'value')],
    [Input('idx-store', 'data')],
    [State('agg-sel', 'value')]
)
def update_ui(idx, agg_code):
    if not agg_code or idx is None: return [no_update] * 10
    
    conf = load_admin_config().get(agg_code)
    if not conf: return [no_update] * 10
    
    try:
        # 1. Получаем mtime для автоматического сброса кэша при изменении .meta.json
        mtime = get_meta_mtime(conf['model'])
        
        # 2. Получаем движок и данные
        engine = get_cached_engine(conf['model'], conf.get('rul_method', 'linear'), meta_mtime=mtime)
        df = load_cached_dataset(engine.dataset_file)
        
        # 3. Подготовка окон
        lookback = engine.window_size + engine.ewma_span + 50
        v_df = df.iloc[max(0, idx - 72) : idx + 1] # 72 точки на графике
        model_input_df = df.iloc[max(0, idx - lookback) : idx + 1]
        
        hi_now, rul_str, forecast_y, preds = 100, "---", [], None
        full_hi = [100.0] * len(v_df)

        # 4. Расчеты
        if len(model_input_df) >= engine.window_size:
            all_hi_values, preds = engine.calculate_hi_batch(model_input_df)
            
            # Синхронизация HI с текущим окном графика
            overlap = len(v_df)
            full_hi = all_hi_values[-overlap:] if len(all_hi_values) >= overlap else all_hi_values
            hi_now = full_hi[-1]
            
            # Прогноз RUL
            rul_str, forecast_y = engine.get_rul(all_hi_values)

        # 5. Диагностика (локализация ошибки)
        # ИСПРАВЛЕНИЕ: Теперь корректно пропускаем модели без предикта (iForest)
        diag_df = pd.DataFrame()
        if preds is not None:
            last_row_real = model_input_df.iloc[[-1]]
            # Учитываем разную размерность выходов (LSTM vs Dense)
            last_pred = preds[-1, -1, :] if preds.ndim == 3 else preds[-1].flatten()
            diag_df = engine.get_diagnostics(last_row_real, last_pred)

        # 6. Статусы и визуализация
        st_text, st_c = ("КРИТИЧЕСКИ", "text-danger") if hi_now < 30 else (("ПРЕДУПРЕЖДЕНИЕ", "text-warning") if hi_now < 80 else ("НОРМА", "text-success"))
        
        curr_time_obj = v_df.iloc[-1]['TimeValue']
        curr_time_str = curr_time_obj.strftime("%d.%m.%Y %H:%M")

        fig_main = visuals.create_main_graph(v_df, full_hi, forecast_y, curr_time=curr_time_obj)
        fig_diag, h_diag = visuals.create_diag_graph(diag_df)

        return (
            fig_main, fig_diag, {'height': f'{h_diag}px', 'width': '100%'},
            f"{hi_now:.0f}", f"text-{st_c.split('-')[1]} mb-0",
            str(rul_str), f"{'text-warning' if 'ч.' in str(rul_str) else 'text-white'} mb-0",
            st_text, f"{st_c} mb-0",
            curr_time_str
        )
    except Exception as e:
        # ИСПРАВЛЕНИЕ: Логируем подробности, чтобы приложение не "умирало молча"
        logging.error(f"[CRITICAL UI ERROR] {e}")
        logging.error(traceback.format_exc())
        return [no_update] * 10

if __name__ == '__main__':
    app.run(debug=True, port=8050)