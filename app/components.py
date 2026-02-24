import dash_bootstrap_components as dbc
from dash import html

def info_card(title, value_id, unit=None, color="primary", icon=None):
    """
    Карточка KPI с цветной полосой слева.
    """
    return dbc.Card([
        dbc.CardBody([
            html.H6(title, className="text-uppercase text-muted small mb-2"),
            # ИСПРАВЛЕНО: html.Div вместо html.div
            html.Div([
                html.H2(id=value_id, children="--", className=f"text-{color} mb-0", style={'fontWeight': '600'}),
                html.Small(unit, className="text-muted ms-2") if unit else None
            ], className="d-flex align-items-baseline"),
        ])
    ], className=f"shadow-sm border-start border-{color} border-5 mb-3", style={"background": "#32383e"})

def control_panel_header(title):
    return html.H5(title, className="text-white border-bottom pb-2 mb-3", style={"borderColor": "#444"})