import plotly.graph_objects as go
import pandas as pd
from config import COLOR_HI, COLOR_RUL, COLOR_GRID, COLOR_ZONE_ACCIDENT, COLOR_ZONE_PLANNED

def get_empty_layout():
    return dict(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=40, r=20, t=30, b=30),
        autosize=True,
        font=dict(family="Roboto, sans-serif", size=12, color="#aaa"),
        xaxis=dict(showgrid=True, gridcolor=COLOR_GRID, zeroline=False),
        yaxis=dict(showgrid=True, gridcolor=COLOR_GRID, zeroline=False)
    )

def create_main_graph(df_view, hi_values, forecast_y=None, curr_time=None):
    if df_view is None or df_view.empty:
        return go.Figure(layout=get_empty_layout())

    fig = go.Figure()
    
    # 1. Зоны состояний (ФОН)
    if 'State' in df_view.columns:
        try:
            dt = df_view['TimeValue'].iloc[1] - df_view['TimeValue'].iloc[0]
            width_ms = dt.total_seconds() * 1000
        except:
            width_ms = 300000 

        # State 1: Авария (Красный) - УБРАЛИ ЧЕРНЫЕ КРАЯ
        fig.add_trace(go.Bar(
            x=df_view['TimeValue'], 
            y=[100 if s == 1 else 0 for s in df_view['State']],
            marker=dict(color=COLOR_ZONE_ACCIDENT, line_width=0), # <--- ВОТ ИСПРАВЛЕНИЕ
            width=width_ms, 
            name="Авария", hoverinfo="skip", opacity=1.0
        ))
        
        # State 2: Плановый ремонт (Желтый) - УБРАЛИ ЧЕРНЫЕ КРАЯ
        fig.add_trace(go.Bar(
            x=df_view['TimeValue'], 
            y=[100 if s == 2 else 0 for s in df_view['State']],
            marker=dict(color=COLOR_ZONE_PLANNED, line_width=0), # <--- ВОТ ИСПРАВЛЕНИЕ
            width=width_ms,
            name="ППР", hoverinfo="skip", opacity=1.0
        ))

    # 2. График HI
    fig.add_trace(go.Scatter(
        x=df_view['TimeValue'], y=hi_values, 
        name="Health Index", 
        line=dict(color=COLOR_HI, width=3),
        fill='tozeroy', fillcolor='rgba(0, 210, 190, 0.05)'
    ))
    
    # 3. RUL
    if forecast_y is not None and len(forecast_y) > 0:
        last_time = df_view['TimeValue'].iloc[-1]
        fx = pd.date_range(start=last_time, periods=len(forecast_y), freq='h')
        fig.add_trace(go.Scatter(x=fx, y=forecast_y, name="RUL Forecast", 
                                 line=dict(color=COLOR_RUL, dash='dot', width=2), hoverinfo='skip'))

    # 4. Пороги
    fig.add_hline(y=20, line_dash="dash", line_color="#d9534f")
    fig.add_hline(y=98, line_dash="dot", line_color="gray", opacity=0.5)

    layout = get_empty_layout()
    layout['yaxis'].update(range=[-5, 110], title="Health Index (%)")
    layout['legend'] = dict(orientation="h", y=1.1, x=0)
    layout['barmode'] = 'overlay'
    
    fig.update_layout(layout)
    return fig

# create_diag_graph оставляем без изменений, он был нормальный
def create_diag_graph(df_diag):
    # (Код из предыдущего сообщения)
    if df_diag is None or df_diag.empty: return go.Figure(layout=get_empty_layout()), 400
    df_plot = df_diag.groupby('S', as_index=False)['E'].sum().sort_values('E', ascending=False)
    num_sensors = len(df_plot)
    row_height = 28 
    calculated_height = max(350, num_sensors * row_height + 50)
    MAX_LABEL_LEN = 20
    df_plot['S_short'] = df_plot['S'].apply(lambda x: (str(x)[:MAX_LABEL_LEN-3] + '...') if len(str(x)) > MAX_LABEL_LEN else str(x))
    y_indices = list(range(num_sensors))
    fig = go.Figure(go.Bar(
        x=df_plot['E'], y=y_indices, orientation='h',
        marker=dict(color='#00d2be'), customdata=df_plot['S'],
        hovertemplate="<b>%{customdata}</b><br>Error: %{x:.4f}<extra></extra>", width=0.7,
    ))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        autosize=False, height=calculated_height, margin=dict(l=10, r=20, t=10, b=10),
        showlegend=False, xaxis=dict(visible=False),
        yaxis=dict(tickmode='array', tickvals=y_indices, ticktext=df_plot['S_short'],
            range=[-0.6, num_sensors - 0.4], autorange="reversed", fixedrange=True,
            showgrid=False, zeroline=False, tickfont=dict(size=11, color="white"), side='left'),
        bargap=0.15, 
    )
    return fig, calculated_height