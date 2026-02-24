import dash
from dash import dcc, html, Input, Output, State, callback_context, no_update
import dash_bootstrap_components as dbc
import pandas as pd

from config import load_admin_config
from data_manager import load_cached_dataset, get_index_by_time
from core_engine import get_cached_engine
from components import info_card
import visuals

# Стили и иконки
external_stylesheets = [
    dbc.themes.SLATE, 
    "https://use.fontawesome.com/releases/v5.15.4/css/all.css",
    "https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;700&display=swap"
]

app = dash.Dash(__name__, external_stylesheets=external_stylesheets)
app.title = "SmartMonitor Operator"

# --- CSS СТИЛИ (Без изменений) ---
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            html, body {
                height: 100%;
                margin: 0;
                overflow: hidden; 
                background-color: #272b30;
                font-family: 'Roboto', sans-serif;
            }
            #react-entry-point { height: 100%; }
            
            .app-container { display: flex; flex-direction: column; height: 100vh; padding: 10px; box-sizing: border-box; }
            .fixed-h { flex-shrink: 0; }
            .charts-container { flex-grow: 1; display: flex; flex-direction: column; min-height: 0; margin-bottom: 10px; }
            .graph-card { height: 100%; display: flex; flex-direction: column; border: none; background-color: #32383e; }
            .graph-card .card-body { flex-grow: 1; padding: 0; position: relative; overflow: hidden; }
            
            .scroll-y-container { overflow-y: auto !important; overflow-x: hidden !important; height: 100%; }
            .scroll-y-container::-webkit-scrollbar { width: 4px; }
            .scroll-y-container::-webkit-scrollbar-thumb { background: #495057; border-radius: 10px; }

            .stealth-input {
                background: transparent; border: none; color: #17a2b8; font-family: monospace;
                font-weight: bold; font-size: 1.1rem; width: 200px; text-align: right; cursor: text; transition: 0.3s;
            }
            .stealth-input:focus {
                background: #212529; outline: none; text-align: center; border-bottom: 1px solid #17a2b8; border-radius: 4px;
            }
        </style>
    </head>
    <body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body>
</html>
'''

# --- КОМПОНЕНТЫ ЛЕЙАУТА ---
header = dbc.Card(
    dbc.CardBody([
        dbc.Row([
            dbc.Col([
                html.Div([
                    html.I(className="fas fa-industry me-2 text-muted"),
                    html.Div([
                        dcc.Dropdown(
                            id='agg-sel', options=[], placeholder="Выберите оборудование...",
                            clearable=False, style={'width': '300px', 'color': '#000'}
                        )
                    ], id='agg-sel-wrapper', style={'cursor': 'pointer'})
                ], className="d-flex align-items-center")
            ], width=6),
            dbc.Col([
                html.Div([
                    html.Span("СИСТЕМНОЕ ВРЕМЯ:", className="text-muted small me-2"),
                    dcc.Input(id='time-input', type='text', value="23.02.2019 00:00", className="stealth-input", debounce=True),
                    dbc.Button(html.I(className="fas fa-sync-alt"), id="btn-init", color="link", className="text-info ms-2", title="Применить время")
                ], className="d-flex align-items-center justify-content-end")
            ], width=6)
        ], className="align-items-center")
    ], className="py-2 px-3"),
    className="header-card shadow-sm mb-2 fixed-h"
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
                ], className="w-100"), 
                width=4, className="mx-auto"
            )
        ])
    ], className="py-2"),
    className="shadow fixed-h bg-dark border-top border-secondary"
)

app.layout = html.Div([
    dcc.Location(id='url', refresh=False),
    dcc.Store(id='idx-store', data=48),
    dcc.Store(id='is-playing', data=False),
    dcc.Interval(id='timer', interval=1000, disabled=True),
    header, kpi_row, graphs_row, player
], className="app-container")

# --- CALLBACKS ---

@app.callback(
    Output('agg-sel', 'options'),
    [Input('url', 'pathname'), Input('agg-sel-wrapper', 'n_clicks')]
)
def update_agg_options(path, n_clicks):
    conf = load_admin_config()
    return [{'label': v.get('name', k), 'value': k, 'disabled': not v.get('enabled', True)} for k, v in conf.items()]

@app.callback(
    [Output('idx-store', 'data', allow_duplicate=True),
     Output('is-playing', 'data', allow_duplicate=True),
     Output('timer', 'disabled', allow_duplicate=True),
     Output('b-toggle', 'children', allow_duplicate=True),
     Output('b-toggle', 'color', allow_duplicate=True)],
    Input('btn-init', 'n_clicks'),
    [State('agg-sel', 'value'), State('time-input', 'value')],
    prevent_initial_call=True
)
def initialize_simulation(n, agg_code, time_str):
    if not agg_code: return no_update
    conf = load_admin_config().get(agg_code)
    if not conf or not conf.get('dataset'): return no_update

    # Загружаем датасет из кэша для получения стартового индекса
    try:
        df = load_cached_dataset(conf['dataset'])
        start_idx = get_index_by_time(df, time_str)
    except Exception as e:
        print(f"[ERROR] Failed to init simulation: {e}")
        return no_update

    return start_idx, False, True, [html.I(className="fas fa-play"), " СТАРТ"], "success"

@app.callback(
    [Output('idx-store', 'data'), Output('is-playing', 'data'), Output('timer', 'disabled'),
     Output('b-toggle', 'children'), Output('b-toggle', 'color')],
    [Input('timer', 'n_intervals'), Input('b-toggle', 'n_clicks'),
     Input('b-next', 'n_clicks'), Input('b-prev', 'n_clicks')],
    [State('idx-store', 'data'), State('is-playing', 'data'), State('agg-sel', 'value')]
)
def player_control(n_timer, n_toggle, n_next, n_prev, idx, is_playing, agg_code):
    ctx = callback_context
    if not ctx.triggered or not agg_code: return no_update
    trig = ctx.triggered[0]['prop_id'].split('.')[0]
    
    # Узнаем максимальный индекс для текущего агрегата
    conf = load_admin_config().get(agg_code)
    max_idx = idx
    if conf and conf.get('dataset'):
        try:
            df = load_cached_dataset(conf['dataset'])
            max_idx = len(df) - 1
        except: pass

    if trig == 'b-toggle':
        ns = not is_playing
        icon = [html.I(className="fas fa-pause" if ns else "fas fa-play"), " ПАУЗА" if ns else " ПРОДОЛЖИТЬ"]
        return idx, ns, not ns, icon, "warning" if ns else "success"

    if trig in ['timer', 'b-next']:
        return min(max_idx, idx + 1), is_playing, not is_playing, no_update, no_update
        
    if trig == 'b-prev':
        return max(0, idx - 1), is_playing, not is_playing, no_update, no_update
        
    return no_update

@app.callback(
    [Output('g-main', 'figure'), Output('g-diag', 'figure'), Output('g-diag', 'style'), 
     Output('hi-val', 'children'), Output('hi-val', 'className'),
     Output('rul-val', 'children'), Output('rul-val', 'className'),
     Output('stat-val', 'children'), Output('stat-val', 'className'),
     Output('time-input', 'value')],
    [Input('idx-store', 'data'), Input('time-input', 'n_blur')],
    [State('agg-sel', 'value')] # ДОБАВЛЕНО: Теперь коллбэк знает, какой агрегат выбран
)
def update_dashboard(idx, blur_event, agg_code):
    if not agg_code: return [no_update] * 10
    
    conf = load_admin_config().get(agg_code)
    if not conf: return [no_update] * 10
    
    try:
        # ЗАПРАШИВАЕМ ИЗ КЭША
        df = load_cached_dataset(conf['dataset'])
        engine = get_cached_engine(
            conf['model'], 
            conf.get('scaler', ''), 
            conf.get('rul_method', 'linear')  
        )
    except Exception as e:
        print(f"[ERROR] Engine/Data load failed in update_dashboard: {e}")
        return [no_update] * 10

    if df is None or df.empty: return [no_update] * 10

    # Вырезаем нужные куски данных
    v_df = df.iloc[max(0, idx - 72) : idx + 1]
    
    # Динамический lookback зависит от окна модели + сглаживания + буфер
    lookback = engine.window_size + engine.ewma_span + 50 
    model_input_df = df.iloc[max(0, idx - lookback) : idx + 1]
    
    hi_now, rul, forecast_y, preds = 100, "---", [], None
    full_hi = [100.0] * len(v_df)

    if len(model_input_df) >= engine.window_size:
        try:
            # Передаем весь кусок датасета, движок сам отфильтрует нужные колонки
            all_hi_values, preds = engine.calculate_hi_batch(model_input_df)
            
            overlap = len(v_df)
            full_hi = all_hi_values[-overlap:] if len(all_hi_values) >= overlap else all_hi_values
            hi_now = full_hi[-1]
            rul, forecast_y = engine.get_rul(all_hi_values) 
        except Exception as e:
            print(f"Update error: {e}")

    # Диагностика (ошибки сенсоров)
    diag_df = pd.DataFrame()
    if preds is not None and preds.shape[0] > 0:
        last_row_real = model_input_df.iloc[[-1]] 
        last_pred = preds[-1, -1, :] 
        diag_df = engine.get_diagnostics(last_row_real, last_pred)

    # Статусы и цвета
    st_text, st_c = ("КРИТИЧЕСКИ", "text-danger") if hi_now < 30 else (("ПРЕДУПРЕЖДЕНИЕ", "text-warning") if hi_now < 80 else ("НОРМА", "text-success"))
    
    fig_main = visuals.create_main_graph(v_df, full_hi, forecast_y, curr_time=v_df.iloc[-1]['TimeValue'])
    fig_diag, h_diag = visuals.create_diag_graph(diag_df)
    
    curr_time_str = v_df.iloc[-1]['TimeValue'].strftime("%d.%m.%Y %H:%M")

    return (
        fig_main, 
        fig_diag, {'height': f'{h_diag}px', 'width': '100%'},
        f"{hi_now:.0f}", f"text-{st_c.split('-')[1]} mb-0",
        str(rul), f"{'text-warning' if 'ч.' in str(rul) else 'text-white'} mb-0",
        st_text, f"{st_c} mb-0",
        curr_time_str
    ) 

if __name__ == '__main__':
    app.run(debug=True, port=8050)