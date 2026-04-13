import dash
from dash import dcc, html, Input, Output, State, ALL, callback_context, no_update
import dash_bootstrap_components as dbc
import os
import json
from werkzeug.security import check_password_hash

from config import MODELS_DIR, load_admin_config, save_admin_config, PWD_HASH, SECRET_KEY
from rul_models import get_available_rul_methods


app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.SLATE,
        "https://use.fontawesome.com/releases/v5.15.4/css/all.css",
    ],
    suppress_callback_exceptions=True,
)
app.title = "SmartMonitor Admin"
app.server.secret_key = SECRET_KEY

app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            body { background-color: #272b30; }
            .admin-card { background-color: #32383e; border: 1px solid #444; border-radius: 8px; }
            .Select-control { background-color: #212529 !important; border-color: #495057 !important; height: 34px !important; }
            .Select-value-label { color: white !important; line-height: 32px !important; }
            .Select-placeholder { line-height: 32px !important; }
            .Select-menu-outer { background-color: #212529 !important; border: 1px solid #495057 !important; z-index: 1000 !important; }
            .col-id { width: 60px; color: #00d2be !important; font-weight: bold; }
            .col-name { width: auto; }
            .col-model { width: 230px; }
            .col-rul { width: 280px; }
            .col-hi { width: 260px; }
            .col-on { width: 50px; text-align: center; }
            .col-action { width: 50px; text-align: center; }
            .form-check-input:checked { background-color: #00d2be !important; border-color: #00d2be !important; }
            .switch-col { display: flex; justify-content: center; align-items: center; height: 34px; }
            .btn-icon { width: 34px; height: 34px; display: flex; align-items: center; justify-content: center; padding: 0; margin: 0 auto; }
            .form-control-sm { background-color: #212529 !important; color: white !important; border-color: #495057 !important; height: 34px !important; }
            th { font-size: 0.75rem; color: #888; text-transform: uppercase; letter-spacing: 1px; padding: 12px 8px !important; border-bottom: 1px solid #444 !important; }
            td { vertical-align: middle !important; padding: 8px !important; border-bottom: 1px solid #3d4348 !important; }
            .login-box { max-width: 400px; width: 100%; margin-top: 15vh; }
            .login-input { background-color: #212529 !important; color: white !important; border-color: #495057 !important; }
            .fade-in { animation: fadeIn 0.4s ease-out; }
            @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
        </style>
    </head>
    <body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body>
</html>
'''

# ── Список RUL-методов ────────────────────────────────────────────
RUL_OPTIONS = get_available_rul_methods()
_RUL_LABEL_MAP: dict = {opt["value"]: opt["label"] for opt in RUL_OPTIONS}

# ── Список HI-методов ─────────────────────────────────────────────
# v1: exp(-score/ref99)              — прямая нормировка, стабильно
# v3: exp(-EWMA(score/ref99))        — сглаженная, рекомендуется для шумных данных
# v2: Mahalanobis в пространстве остатков — учитывает корреляцию признаков
HI_METHOD_OPTIONS = [
    {"label": "v1: Exp-нормировка (по умолчанию)",    "value": "v1"},
    {"label": "v3: EWMA + Exp (сглаженная)",           "value": "v3"},
    {"label": "v2: Расстояние Махаланобиса",           "value": "v2"},
]
_HI_LABEL_MAP: dict = {opt["value"]: opt["label"] for opt in HI_METHOD_OPTIONS}


# ── Таблица конфигурации ──────────────────────────────────────────
def render_table():
    conf   = load_admin_config()
    models = sorted([
        f for f in os.listdir(MODELS_DIR)
        if f.endswith(('.keras', '.h5', '.joblib', '.pkl'))
        and not f.startswith('scaler_')
    ])

    rows = []
    for code, info in conf.items():
        rows.append(html.Tr([
            html.Td(html.B(code, style={'color': '#00d2be'}), className="col-id"),
            html.Td(
                dbc.Input(value=info.get('name', ''), id={'type': 'ed-name', 'index': code}, size="sm"),
                className="col-name"
            ),
            html.Td(
                dcc.Dropdown(options=models, value=info.get('model'),
                             id={'type': 'ed-model', 'index': code}, clearable=True),
                className="col-model"
            ),
            html.Td(
                dcc.Dropdown(options=RUL_OPTIONS, value=info.get('rul_method', 'linear'),
                             id={'type': 'ed-rul', 'index': code}, clearable=False),
                className="col-rul"
            ),
            html.Td(
                dcc.Dropdown(
                    options=HI_METHOD_OPTIONS,
                    value=info.get('hi_method', 'v1'),
                    id={'type': 'ed-hi', 'index': code},
                    clearable=False,
                ),
                className="col-hi"
            ),
            html.Td(
                html.Div(
                    dbc.Checklist(
                        options=[{"label": "", "value": 1}],
                        value=[1] if info.get('enabled') else [],
                        id={'type': 'ed-on', 'index': code},
                        switch=True,
                    ),
                    className="switch-col"
                ),
                className="col-on"
            ),
            html.Td(
                dbc.Button(html.I(className="fas fa-trash-alt"),
                           color="danger", size="sm", className="btn-icon",
                           id={'type': 'btn-del', 'index': code}),
                className="col-action"
            ),
        ]))

    return dbc.Table(
        [
            html.Thead(html.Tr([
                html.Th("ID",         className="col-id"),
                html.Th("Агрегат",   className="col-name"),
                html.Th("Модель",    className="col-model"),
                html.Th("Метод RUL", className="col-rul"),
                html.Th("Метод HI",  className="col-hi"),
                html.Th("Вкл",       className="col-on"),
                html.Th("",          className="col-action"),
            ])),
            html.Tbody(rows),
            html.Tfoot(html.Tr([
                html.Td(dbc.Input(id="add-id",   placeholder="ID",       size="sm"), className="col-id"),
                html.Td(dbc.Input(id="add-name", placeholder="Название", size="sm"), className="col-name"),
                html.Td(dcc.Dropdown(id="add-model", options=models, placeholder="Модель..."),         className="col-model"),
                html.Td(dcc.Dropdown(id="add-rul",   options=RUL_OPTIONS,       value="linear", clearable=False), className="col-rul"),
                html.Td(dcc.Dropdown(id="add-hi",    options=HI_METHOD_OPTIONS, value="v1",    clearable=False), className="col-hi"),
                html.Td(
                    html.Div(
                        dbc.Checklist(options=[{"label": "", "value": 1}], value=[1],
                                      id="add-on", switch=True),
                        className="switch-col"
                    ),
                    className="col-on"
                ),
                html.Td(
                    dbc.Button(html.I(className="fas fa-plus"), color="success",
                               id="btn-add", size="sm", className="btn-icon"),
                    className="col-action"
                ),
            ])),
        ],
        hover=True, borderless=True, className="align-middle mb-0"
    )


# ── Layout ────────────────────────────────────────────────────────
app.layout = html.Div([
    dcc.Store(id='auth-state', storage_type='session', data=False),

    html.Div(id='login-wrapper', children=[
        dbc.Container([
            dbc.Row(dbc.Col(
                html.Div([
                    dbc.Card([
                        dbc.CardHeader(html.H5("Авторизация", className="text-center mb-0 text-info")),
                        dbc.CardBody([
                            dbc.Input(id="pwd-input", type="password", placeholder="Пароль",
                                      className="mb-3 login-input"),
                            dbc.Button("Войти", id="login-btn", color="info",
                                       className="w-100 fw-bold shadow-sm"),
                            html.Div(id="login-err", className="mt-3 small text-center fw-bold"),
                        ]),
                    ], className="admin-card shadow-lg p-3"),
                ], className="login-box mx-auto")
            )),
        ], fluid=True),
    ], style={'display': 'block'}),

    html.Div(id='admin-wrapper', children=[
        dbc.Container([
            dbc.Card([
                dbc.CardHeader(html.Div([
                    html.Span(
                        [html.I(className="fas fa-tools me-2 text-info"), "Конфигурация"],
                        className="text-white fw-bold"
                    ),
                    dbc.Button(
                        [html.I(className="fas fa-sign-out-alt me-1"), "Выход"],
                        id="logout-btn", size="sm", color="link",
                        className="text-muted text-decoration-none float-end"
                    ),
                ])),
                dbc.CardBody([
                    html.Div(id="table-container"),
                    dbc.Button("СОХРАНИТЬ ИЗМЕНЕНИЯ", id="btn-save",
                               color="primary", className="w-100 mt-4 py-2 fw-bold shadow-sm"),
                    html.Div(id="alert-out", className="mt-3"),
                ]),
            ], className="admin-card shadow-lg mt-5 fade-in"),
        ], style={'maxWidth': '1650px'}),
    ], style={'display': 'none'}),
])


# ── Callbacks ─────────────────────────────────────────────────────

@app.callback(
    [Output('auth-state', 'data'),
     Output('login-err', 'children'),
     Output('pwd-input', 'value')],
    [Input('login-btn', 'n_clicks'), Input('pwd-input', 'n_submit')],
    [State('pwd-input', 'value')],
    prevent_initial_call=True,
)
def handle_login(n1, n2, pwd):
    if not PWD_HASH:
        return False, html.Span("Ошибка .env", style={"color": "#d9534f"}), no_update
    if check_password_hash(PWD_HASH, pwd or ""):
        return True, "", no_update
    return no_update, html.Span("Неверный пароль", style={"color": "#d9534f"}), ""


@app.callback(
    [Output('login-wrapper', 'style'),
     Output('admin-wrapper', 'style'),
     Output('table-container', 'children')],
    [Input('auth-state', 'data')],
)
def toggle_view(is_auth):
    if is_auth:
        return {'display': 'none'}, {'display': 'block'}, render_table()
    return {'display': 'block'}, {'display': 'none'}, no_update


@app.callback(
    Output('auth-state', 'data', allow_duplicate=True),
    Input('logout-btn', 'n_clicks'),
    prevent_initial_call=True,
)
def handle_logout(n):
    return False


@app.callback(
    [Output("table-container", "children", allow_duplicate=True),
     Output("alert-out", "children")],
    Input("btn-save", "n_clicks"),
    [State({'type': 'ed-name',  'index': ALL}, 'value'),
     State({'type': 'ed-model', 'index': ALL}, 'value'),
     State({'type': 'ed-rul',   'index': ALL}, 'value'),
     State({'type': 'ed-hi',    'index': ALL}, 'value'),
     State({'type': 'ed-on',    'index': ALL}, 'value'),
     State({'type': 'ed-name',  'index': ALL}, 'id')],
    prevent_initial_call=True,
)
def save_all(n, names, models, ruls, his, ons, ids):
    if not n:
        return no_update, no_update

    new_conf = {}
    for i, id_obj in enumerate(ids):
        code      = id_obj['index']
        rul_value = ruls[i] or 'linear'
        hi_value  = his[i]  or 'v1'
        new_conf[code] = {
            "name":             names[i],
            "model":            models[i],
            "rul_method":       rul_value,
            "rul_method_label": _RUL_LABEL_MAP.get(rul_value, rul_value),
            "hi_method":        hi_value,
            "hi_method_label":  _HI_LABEL_MAP.get(hi_value, hi_value),
            "enabled":          1 in ons[i],
        }

    success = save_admin_config(new_conf)
    alert   = (dbc.Alert("Сохранено", color="success", duration=2000)
               if success else
               dbc.Alert("Ошибка записи конфига!", color="danger", duration=5000))

    return render_table(), alert


@app.callback(
    Output("table-container", "children", allow_duplicate=True),
    Input("btn-add", "n_clicks"),
    [State("add-id",    "value"),
     State("add-name",  "value"),
     State("add-model", "value"),
     State("add-rul",   "value"),
     State("add-hi",    "value"),
     State("add-on",    "value")],
    prevent_initial_call=True,
)
def add_entry(n, nid, nname, nmod, nrul, nhi, non):
    if not nid or not n:
        return no_update

    conf      = load_admin_config()
    rul_value = nrul or 'linear'
    hi_value  = nhi  or 'v1'
    conf[nid] = {
        "name":             nname or nid,
        "model":            nmod,
        "rul_method":       rul_value,
        "rul_method_label": _RUL_LABEL_MAP.get(rul_value, rul_value),
        "hi_method":        hi_value,
        "hi_method_label":  _HI_LABEL_MAP.get(hi_value, hi_value),
        "enabled":          1 in non,
    }
    save_admin_config(conf)
    return render_table()


@app.callback(
    Output("table-container", "children", allow_duplicate=True),
    Input({'type': 'btn-del', 'index': ALL}, 'n_clicks'),
    prevent_initial_call=True,
)
def delete_entry(ns):
    ctx = callback_context
    if not any(ns):
        return no_update

    trig = json.loads(ctx.triggered[0]['prop_id'].split('.')[0])
    conf = load_admin_config()
    if trig['index'] in conf:
        del conf[trig['index']]
        save_admin_config(conf)
    return render_table()


if __name__ == '__main__':
    app.run(debug=True, port=8051)
