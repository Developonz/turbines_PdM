import os
import dash
import logging
import traceback
import pandas as pd
from dash import dcc, html, Input, Output, State, callback_context, no_update
import dash_bootstrap_components as dbc
from pathlib import Path

from config import (
    load_admin_config,
    get_model_path,
    GRAPH_WINDOW_POINTS,
    RUL_LOOKBACK,
    HI_CRITICAL_THR,
    HI_WARNING_THR,
    RUL_MAX_DISPLAY_HOURS,
)
from data_manager import load_cached_dataset, get_index_by_time
from core_engine import get_cached_engine
from components import info_card
import visuals

# ── Приложение ────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.SLATE,
        "https://use.fontawesome.com/releases/v5.15.4/css/all.css",
        "https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;700&display=swap",
    ],
)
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

# ── Элементы интерфейса ───────────────────────────────────────────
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
                        style={'width': '300px', 'color': '#000'},
                    ),
                ], className="d-flex align-items-center"),
            ], width=6),
            dbc.Col([
                html.Div([
                    html.Span("СИСТЕМНОЕ ВРЕМЯ:", className="text-muted small me-2"),
                    dcc.Input(id='time-input', type='text', className="stealth-input", debounce=True),
                    dbc.Button(html.I(className="fas fa-sync-alt"), id="btn-init",
                               color="link", className="text-info ms-2", title="Применить время"),
                ], className="d-flex align-items-center justify-content-end"),
            ], width=6),
        ], className="align-items-center"),
    ], className="py-2 px-3"),
    className="header-card shadow-sm mb-2 fixed-h",
)

kpi_row = dbc.Row([
    dbc.Col(info_card("Health Index",    "hi-val",  "%",   "info"),    width=3),
    dbc.Col(info_card("RUL (Ост. ресурс)", "rul-val", "ч.", "warning"), width=3),
    dbc.Col(info_card("Текущий статус", "stat-val",  None, "success"), width=6),
], className="mb-2 fixed-h")

graphs_row = html.Div([
    dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardHeader(
                [html.I(className="fas fa-chart-line me-2"), "Динамика состояния"],
                className="py-1 text-white bg-transparent border-bottom border-secondary small fw-bold",
            ),
            dbc.CardBody(dcc.Graph(
                id='g-main',
                style={'height': '100%', 'width': '100%'},
                config={'displayModeBar': False, 'responsive': True},
            )),
        ], className="graph-card shadow-sm"), width=8, className="h-100 pe-1"),

        dbc.Col(dbc.Card([
            dbc.CardHeader(
                [html.I(className="fas fa-stethoscope me-2"), "Локализация"],
                className="py-1 text-white bg-transparent border-bottom border-secondary small fw-bold",
            ),
            dbc.CardBody(html.Div(
                [dcc.Graph(id='g-diag', config={'displayModeBar': False, 'responsive': False},
                           style={'width': '100%'})],
                className="scroll-y-container",
            )),
        ], className="graph-card shadow-sm"), width=4, className="h-100 ps-1"),
    ], className="g-0 h-100"),
], className="charts-container")

player = dbc.Card(
    dbc.CardBody([
        dbc.Row([
            dbc.Col(
                dbc.ButtonGroup([
                    dbc.Button(html.I(className="fas fa-step-backward"), id="b-prev",
                               outline=True, color="secondary"),
                    dbc.Button([html.I(className="fas fa-play", id="play-icon"), " СТАРТ"],
                               id="b-toggle", color="success", style={"minWidth": "140px"}),
                    dbc.Button(html.I(className="fas fa-step-forward"), id="b-next",
                               outline=True, color="secondary"),
                ], className="w-100"),
                width=4, className="mx-auto",
            ),
        ]),
    ], className="py-2"),
    className="shadow fixed-h bg-dark border-top border-secondary",
)

app.layout = html.Div([
    dcc.Location(id='url', refresh=False),

    # LocalStorage: переживает F5
    dcc.Store(id='idx-store',          storage_type='local', data=0),
    dcc.Store(id='selected-agg-store', storage_type='local'),
    dcc.Store(id='is-playing',         data=False),

    dcc.Interval(id='timer', interval=1000, disabled=True),

    header, kpi_row, graphs_row, player,
], className="app-container")


# ── Служебная функция ────────────────────────────────────────────
def get_meta_mtime(model_name: str) -> float:
    """Возвращает mtime файла .meta.json; при ошибке — 0."""
    try:
        path = get_model_path(model_name).with_suffix('.meta.json')
        return os.path.getmtime(path) if path.exists() else 0.0
    except Exception:
        return 0.0


# ── Callbacks ─────────────────────────────────────────────────────

# 1. Загрузка списка агрегатов + восстановление выбора после F5
@app.callback(
    [Output('agg-sel', 'options'), Output('agg-sel', 'value')],
    Input('url', 'pathname'),
    State('selected-agg-store', 'data'),
)
def sync_on_load(path, saved_agg):
    conf = load_admin_config()
    opts = [
        {'label': v.get('name', k), 'value': k, 'disabled': not v.get('enabled', True)}
        for k, v in conf.items()
    ]
    val = saved_agg if saved_agg in conf else (opts[0]['value'] if opts else None)
    return opts, val


# 2. Сохранение выбранного агрегата
@app.callback(
    Output('selected-agg-store', 'data'),
    Input('agg-sel', 'value'),
)
def save_agg(val):
    return val


# 3. Управление временем / смена агрегата
@app.callback(
    [Output('idx-store',  'data',     allow_duplicate=True),
     Output('is-playing', 'data',     allow_duplicate=True),
     Output('timer',      'disabled', allow_duplicate=True),
     Output('b-toggle',   'children', allow_duplicate=True),
     Output('b-toggle',   'color',    allow_duplicate=True)],
    [Input('btn-init', 'n_clicks'), Input('agg-sel', 'value')],
    [State('time-input', 'value'),  State('idx-store', 'data')],
    prevent_initial_call=True,
)
def handle_init_logic(n_clicks, agg_code, time_str, current_idx):
    if not agg_code:
        return no_update

    ctx     = callback_context
    trigger = ctx.triggered[0]['prop_id'].split('.')[0]
    conf    = load_admin_config().get(agg_code)
    if not conf:
        return no_update

    try:
        mtime  = get_meta_mtime(conf['model'])
        engine = get_cached_engine(conf['model'], conf.get('rul_method', 'linear'), meta_mtime=mtime)
        df     = load_cached_dataset(engine.dataset_file)
    except Exception:
        return no_update

    stop_icon = [html.I(className="fas fa-play"), " СТАРТ"]

    if trigger == 'btn-init':
        new_idx = get_index_by_time(df, time_str)
        return new_idx, False, True, stop_icon, "success"

    # Смена агрегата или загрузка страницы — валидируем текущий индекс
    safe_idx = min(current_idx if current_idx else 0, len(df) - 1)
    return safe_idx, False, True, stop_icon, "success"


# 4. Плеер (Старт/Стоп/Шаги/Таймер)
@app.callback(
    [Output('idx-store',  'data'),
     Output('is-playing', 'data'),
     Output('timer',      'disabled'),
     Output('b-toggle',   'children'),
     Output('b-toggle',   'color')],
    [Input('timer',    'n_intervals'),
     Input('b-toggle', 'n_clicks'),
     Input('b-next',   'n_clicks'),
     Input('b-prev',   'n_clicks')],
    [State('idx-store',  'data'),
     State('is-playing', 'data'),
     State('agg-sel',    'value')],
)
def player_logic(n, n_tgl, n_nxt, n_prv, idx, is_playing, agg_code):
    if not agg_code:
        return no_update

    ctx  = callback_context
    trig = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None

    if trig == 'b-toggle':
        new_play = not is_playing
        icon = ([html.I(className="fas fa-pause"), " ПАУЗА"]
                if new_play else
                [html.I(className="fas fa-play"), " ПРОДОЛЖИТЬ"])
        return idx, new_play, not new_play, icon, "warning" if new_play else "success"

    # Определяем max_idx для безопасного ограничения
    conf = load_admin_config().get(agg_code, {})
    try:
        mtime   = get_meta_mtime(conf['model'])
        engine  = get_cached_engine(conf['model'], conf.get('rul_method', 'linear'), meta_mtime=mtime)
        df      = load_cached_dataset(engine.dataset_file)
        max_idx = len(df) - 1
    except Exception:
        max_idx = idx

    if trig in ('timer', 'b-next'):
        return min(max_idx, idx + 1), is_playing, not is_playing, no_update, no_update
    if trig == 'b-prev':
        return max(0, idx - 1), is_playing, not is_playing, no_update, no_update

    return no_update


# 5. Главный цикл отрисовки
@app.callback(
    [Output('g-main',   'figure'),
     Output('g-diag',   'figure'),
     Output('g-diag',   'style'),
     Output('hi-val',   'children'),
     Output('hi-val',   'className'),
     Output('rul-val',  'children'),
     Output('rul-val',  'className'),
     Output('stat-val', 'children'),
     Output('stat-val', 'className'),
     Output('time-input', 'value')],
    [Input('idx-store', 'data')],
    [State('agg-sel', 'value')],
)
def update_ui(idx, agg_code):
    if not agg_code or idx is None:
        return [no_update] * 10

    conf = load_admin_config().get(agg_code)
    if not conf:
        return [no_update] * 10

    try:
        # 1. Движок и датасет
        mtime  = get_meta_mtime(conf['model'])
        engine = get_cached_engine(conf['model'], conf.get('rul_method', 'linear'), meta_mtime=mtime)
        df     = load_cached_dataset(engine.dataset_file)

        # model_lookback должен покрыть две независимые цели:
        #   1. GRAPH_WINDOW_POINTS точек HI для отображения на графике
        #   2. RUL_LOOKBACK точек HI для расчёта тренда деградации
        #
        # Берём max() из двух целей — тот, кто требует больше истории.
        # Плюс window_size + ewma_span: это "стоимость" LSTM-окна и
        # разогрева EWMA — они не дают полезного HI, а лишь "прогревают"
        # модель перед первой надёжной точкой.
        #
        # Итог: model_input_df всегда длиннее и v_df, и RUL_LOOKBACK —
        # никаких костылей, никаких дополнительных констант.
        model_lookback = (
            engine.window_size
            + engine.ewma_span
            + max(RUL_LOOKBACK, GRAPH_WINDOW_POINTS)
        )
        v_df           = df.iloc[max(0, idx - GRAPH_WINDOW_POINTS) : idx + 1]
        model_input_df = df.iloc[max(0, idx - model_lookback) : idx + 1]

        hi_now, rul_str, forecast_y, preds = 100.0, "---", [], None
        full_hi = [100.0] * len(v_df)

        # 3. Расчёт HI и RUL
        if len(model_input_df) >= engine.window_size:
            all_hi, preds = engine.calculate_hi_batch(model_input_df)

            # Синхронизируем HI с видимым окном графика
            overlap = len(v_df)
            full_hi = all_hi[-overlap:] if len(all_hi) >= overlap else all_hi
            hi_now  = float(full_hi[-1])

            rul_str, forecast_y = engine.get_rul(all_hi)

        # 4. Диагностика (не работает для iForest — preds=None)
        diag_df = pd.DataFrame()
        if preds is not None:
            last_row_real = model_input_df.iloc[[-1]]
            last_pred     = preds[-1, -1, :] if preds.ndim == 3 else preds[-1].flatten()
            diag_df       = engine.get_diagnostics(last_row_real, last_pred)

        # 5. Статус
        if hi_now < HI_CRITICAL_THR:
            st_text, st_c = "КРИТИЧЕСКИ",   "text-danger"
        elif hi_now < HI_WARNING_THR:
            st_text, st_c = "ПРЕДУПРЕЖДЕНИЕ", "text-warning"
        else:
            st_text, st_c = "НОРМА",         "text-success"

        # 6. Цвет RUL: жёлтый, если есть числовое значение (деградация идёт)
        rul_is_numeric = str(rul_str) not in ("---", "Анализ...", f"> {RUL_MAX_DISPLAY_HOURS}")
        rul_color_cls  = "text-warning" if rul_is_numeric else "text-white"

        curr_time_str = v_df.iloc[-1]['TimeValue'].strftime("%d.%m.%Y %H:%M")

        fig_main           = visuals.create_main_graph(v_df, full_hi, forecast_y)
        fig_diag, h_diag   = visuals.create_diag_graph(diag_df)

        return (
            fig_main,
            fig_diag,
            {'height': f'{h_diag}px', 'width': '100%'},
            f"{hi_now:.0f}",          f"text-info mb-0",
            str(rul_str),             f"{rul_color_cls} mb-0",
            st_text,                  f"{st_c} mb-0",
            curr_time_str,
        )

    except Exception as e:
        logging.error(f"[CRITICAL UI ERROR] {e}\n{traceback.format_exc()}")
        return [no_update] * 10


if __name__ == '__main__':
    app.run(debug=True, port=8050)