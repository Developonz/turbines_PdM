"""
visuals.py — функции построения графиков Plotly.

Изменения:
  1. Добавлена горизонтальная линия HI_WARNING_THR (порог предупреждения).
  2. Исправление разрыва HI → прогноз: препендируем текущий HI как якорную
     точку (forecast[0] = t+1, а не t).
  3. Пороги из config, не хардкод.
"""

import plotly.graph_objects as go
import pandas as pd
from config import (
    COLOR_HI,
    COLOR_RUL,
    COLOR_GRID,
    COLOR_ZONE_ACCIDENT,
    COLOR_ZONE_PLANNED,
    RUL_FAILURE_THR,
    RUL_CONFIDENCE_THR,
    HI_WARNING_THR,
    HI_CRITICAL_THR,
)


def get_empty_layout() -> dict:
    return dict(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=40, r=20, t=30, b=30),
        autosize=True,
        font=dict(family="Roboto, sans-serif", size=12, color="#aaa"),
        xaxis=dict(showgrid=True, gridcolor=COLOR_GRID, zeroline=False),
        yaxis=dict(showgrid=True, gridcolor=COLOR_GRID, zeroline=False),
    )


def create_main_graph(
    df_view,
    hi_values,
    forecast_y=None,
    curr_time=None,   # сохранено для обратной совместимости
) -> go.Figure:
    if df_view is None or df_view.empty:
        return go.Figure(layout=get_empty_layout())

    fig = go.Figure()

    # 1. Зоны состояний (фон)
    if 'State' in df_view.columns:
        try:
            dt       = df_view['TimeValue'].iloc[1] - df_view['TimeValue'].iloc[0]
            width_ms = dt.total_seconds() * 1000
        except Exception:
            width_ms = 300_000

        fig.add_trace(go.Bar(
            x=df_view['TimeValue'],
            y=[100 if s == 1 else 0 for s in df_view['State']],
            marker=dict(color=COLOR_ZONE_ACCIDENT, line_width=0),
            width=width_ms,
            name="Авария", hoverinfo="skip", opacity=1.0,
        ))
        fig.add_trace(go.Bar(
            x=df_view['TimeValue'],
            y=[100 if s == 2 else 0 for s in df_view['State']],
            marker=dict(color=COLOR_ZONE_PLANNED, line_width=0),
            width=width_ms,
            name="ППР", hoverinfo="skip", opacity=1.0,
        ))

    # 2. Health Index
    fig.add_trace(go.Scatter(
        x=df_view['TimeValue'],
        y=hi_values,
        name="Health Index",
        line=dict(color=COLOR_HI, width=3),
        fill='tozeroy',
        fillcolor='rgba(0, 210, 190, 0.05)',
    ))

    # 3. Прогнозная кривая RUL
    # Препендируем текущий HI как якорную точку на t=last_time,
    # чтобы кривая прогноза начиналась точно там, где заканчивается HI.
    if forecast_y is not None and len(forecast_y) > 0:
        last_time = df_view['TimeValue'].iloc[-1]
        hi_anchor = float(hi_values[-1]) if hi_values else 100.0

        anchor_y = [hi_anchor] + list(forecast_y)
        fx = pd.date_range(start=last_time, periods=len(anchor_y), freq='h')

        fig.add_trace(go.Scatter(
            x=fx,
            y=anchor_y,
            name="RUL Forecast",
            line=dict(color=COLOR_RUL, dash='dot', width=2),
            hoverinfo='skip',
        ))

    # 4. Пороги
    fig.add_hline(
        y=RUL_FAILURE_THR,
        line_dash="dash",
        line_color="#d9534f",
        annotation_text=f"Отказ ({RUL_FAILURE_THR:.0f}%)",
        annotation_position="bottom right",
        annotation_font_color="#d9534f",
    )
    fig.add_hline(
        y=HI_CRITICAL_THR,
        line_dash="dash",
        line_color="#ff6b6b",
        opacity=0.6,
        annotation_text=f"Критично ({HI_CRITICAL_THR:.0f}%)",
        annotation_position="bottom right",
        annotation_font_color="#ff6b6b",
    )
    fig.add_hline(
        y=HI_WARNING_THR,
        line_dash="dot",
        line_color="#f0ad4e",
        opacity=0.7,
        annotation_text=f"Предупреждение ({HI_WARNING_THR:.0f}%)",
        annotation_position="top right",
        annotation_font_color="#f0ad4e",
    )
    fig.add_hline(
        y=RUL_CONFIDENCE_THR,
        line_dash="dot",
        line_color="gray",
        opacity=0.4,
        annotation_text=f"Норма ({RUL_CONFIDENCE_THR:.0f}%)",
        annotation_position="top right",
        annotation_font_color="gray",
    )

    layout = get_empty_layout()
    layout['yaxis'].update(range=[-5, 110], title="Health Index (%)")
    layout['legend'] = dict(orientation="h", y=1.1, x=0)
    layout['barmode'] = 'overlay'
    fig.update_layout(layout)

    return fig


def create_diag_graph(df_diag) -> tuple:
    if df_diag is None or df_diag.empty:
        return go.Figure(layout=get_empty_layout()), 400

    df_plot     = df_diag.groupby('S', as_index=False)['E'].sum().sort_values('E', ascending=False)
    num_sensors = len(df_plot)
    calc_height = max(350, num_sensors * 28 + 50)

    MAX_LABEL_LEN = 20
    df_plot['S_short'] = df_plot['S'].apply(
        lambda x: (str(x)[:MAX_LABEL_LEN - 3] + '...') if len(str(x)) > MAX_LABEL_LEN else str(x)
    )
    y_indices = list(range(num_sensors))

    fig = go.Figure(go.Bar(
        x=df_plot['E'],
        y=y_indices,
        orientation='h',
        marker=dict(color='#00d2be'),
        customdata=df_plot['S'],
        hovertemplate="<b>%{customdata}</b><br>Error: %{x:.4f}<extra></extra>",
        width=0.7,
    ))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        autosize=False,
        height=calc_height,
        margin=dict(l=10, r=20, t=10, b=10),
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(
            tickmode='array', tickvals=y_indices, ticktext=df_plot['S_short'],
            range=[-0.6, num_sensors - 0.4], autorange="reversed",
            fixedrange=True, showgrid=False, zeroline=False,
            tickfont=dict(size=11, color="white"), side='left',
        ),
        bargap=0.15,
    )
    return fig, calc_height
