"""
chart_generator.py
Generates interactive Plotly charts from structured financial data.
Called after a QUANTITATIVE or HYBRID route returns chart_data.
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from storage.structured_store import (
    get_metric_timeseries,
    get_multi_metric_snapshot,
    get_available_metrics,
    METRIC_LABELS
)

# ─── Color Theme ──────────────────────────────────────────────────────────────

COLORS = {
    "primary":    "#00D4FF",   # Cyan
    "secondary":  "#7B2FBE",   # Purple
    "accent":     "#FF6B6B",   # Coral
    "positive":   "#00C896",   # Green
    "negative":   "#FF4757",   # Red
    "neutral":    "#A8B2D8",   # Soft blue-grey
    "background": "#0D1117",   # Dark background
    "surface":    "#161B22",   # Card surface
    "border":     "#30363D",   # Border
    "text":       "#E6EDF3",   # Primary text
    "text_dim":   "#8B949E",   # Dimmed text
}

PLOTLY_LAYOUT = dict(
    paper_bgcolor = COLORS["background"],
    plot_bgcolor  = COLORS["surface"],
    font          = dict(color=COLORS["text"], family="Inter, sans-serif"),
    margin        = dict(l=60, r=30, t=60, b=60),
    xaxis         = dict(
        gridcolor     = COLORS["border"],
        linecolor     = COLORS["border"],
        tickcolor     = COLORS["border"],
        tickfont      = dict(color=COLORS["text_dim"]),
    ),
    yaxis         = dict(
        gridcolor     = COLORS["border"],
        linecolor     = COLORS["border"],
        tickcolor     = COLORS["border"],
        tickfont      = dict(color=COLORS["text_dim"]),
    ),
    legend        = dict(
        bgcolor     = COLORS["surface"],
        bordercolor = COLORS["border"],
        borderwidth = 1,
        font        = dict(color=COLORS["text_dim"])
    )
)


def _apply_layout(fig, title: str, y_label: str = "") -> go.Figure:
    """Apply consistent dark theme layout to any figure."""
    layout = dict(**PLOTLY_LAYOUT)
    layout["title"] = dict(
        text     = title,
        font     = dict(size=16, color=COLORS["text"]),
        x        = 0.02,
        xanchor  = "left"
    )
    if y_label:
        layout["yaxis"]["title"] = dict(text=y_label, font=dict(color=COLORS["text_dim"]))

    fig.update_layout(**layout)
    return fig


# ─── Chart Types ──────────────────────────────────────────────────────────────

def line_chart(ticker: str, metric_name: str) -> go.Figure | None:
    """
    Line chart for a metric over time.
    Best for: revenue, net income, gross profit, EPS trends.
    """
    df = get_metric_timeseries(ticker, metric_name)
    if df.empty or len(df) < 2:
        return None

    label = METRIC_LABELS.get(metric_name, metric_name)

    # Color line based on trend
    is_positive = df["value"].iloc[-1] >= df["value"].iloc[0]
    line_color  = COLORS["positive"] if is_positive else COLORS["negative"]

    fig = go.Figure()

    # Shaded area under line
    fig.add_trace(go.Scatter(
        x          = df["period"],
        y          = df["value"],
        mode       = "lines",
        fill       = "tozeroy",
        fillcolor  = line_color.replace(")", ", 0.1)").replace("rgb", "rgba") if "rgb" in line_color else f"rgba(0, 200, 150, 0.08)",
        line       = dict(color=line_color, width=2.5),
        name       = label,
        hovertemplate = "<b>%{x}</b><br>" + label + ": %{y:,.2f}<extra></extra>"
    ))

    # Highlight data points
    fig.add_trace(go.Scatter(
        x          = df["period"],
        y          = df["value"],
        mode       = "markers",
        marker     = dict(color=line_color, size=8, line=dict(color=COLORS["background"], width=2)),
        showlegend = False,
        hovertemplate = "<b>%{x}</b><br>" + label + ": %{y:,.2f}<extra></extra>"
    ))

    title = f"{ticker} — {label}"
    return _apply_layout(fig, title, label)


def bar_chart(ticker: str, metric_name: str) -> go.Figure | None:
    """
    Bar chart for a metric over time.
    Best for: revenue by quarter, R&D expense, operating income.
    """
    df = get_metric_timeseries(ticker, metric_name)
    if df.empty:
        return None

    label = METRIC_LABELS.get(metric_name, metric_name)

    # Color bars by value relative to mean
    mean_val = df["value"].mean()
    colors   = [COLORS["positive"] if v >= mean_val else COLORS["accent"] for v in df["value"]]

    fig = go.Figure(go.Bar(
        x             = df["period"],
        y             = df["value"],
        marker_color  = colors,
        marker_line   = dict(color=COLORS["border"], width=1),
        name          = label,
        hovertemplate = "<b>%{x}</b><br>" + label + ": %{y:,.2f}<extra></extra>"
    ))

    title = f"{ticker} — {label} by Period"
    return _apply_layout(fig, title, label)


def multi_metric_bar(ticker: str, metrics: list[str] = None) -> go.Figure | None:
    """
    Grouped bar chart comparing multiple metrics at their latest values.
    Best for: dashboard snapshot view.
    """
    snapshot = get_multi_metric_snapshot(ticker, metrics)
    if snapshot.empty:
        return None

    # Filter to reasonable display metrics (exclude ratios/EPS for scale)
    display_metrics = snapshot[~snapshot["metric_name"].isin(
        ["eps_basic", "eps_diluted", "gross_margin_pct"]
    )]

    if display_metrics.empty:
        return None

    fig = go.Figure(go.Bar(
        x             = display_metrics["label"],
        y             = display_metrics["value"],
        marker_color  = COLORS["primary"],
        marker_line   = dict(color=COLORS["border"], width=1),
        hovertemplate = "<b>%{x}</b><br>Value: $%{y:,.0f}M<extra></extra>"
    ))

    fig.update_layout(xaxis_tickangle=-30)
    title = f"{ticker} — Latest Financial Snapshot ({snapshot['period'].iloc[0]})"
    return _apply_layout(fig, title, "$ Millions")


def eps_chart(ticker: str) -> go.Figure | None:
    """
    Dual-line chart for Basic vs Diluted EPS.
    """
    df_basic   = get_metric_timeseries(ticker, "eps_basic")
    df_diluted = get_metric_timeseries(ticker, "eps_diluted")

    if df_basic.empty and df_diluted.empty:
        return None

    fig = go.Figure()

    if not df_diluted.empty:
        fig.add_trace(go.Scatter(
            x          = df_diluted["period"],
            y          = df_diluted["value"],
            mode       = "lines+markers",
            name       = "EPS Diluted",
            line       = dict(color=COLORS["primary"], width=2.5),
            marker     = dict(size=7),
            hovertemplate = "<b>%{x}</b><br>EPS Diluted: $%{y:.2f}<extra></extra>"
        ))

    if not df_basic.empty:
        fig.add_trace(go.Scatter(
            x          = df_basic["period"],
            y          = df_basic["value"],
            mode       = "lines+markers",
            name       = "EPS Basic",
            line       = dict(color=COLORS["secondary"], width=2, dash="dot"),
            marker     = dict(size=7),
            hovertemplate = "<b>%{x}</b><br>EPS Basic: $%{y:.2f}<extra></extra>"
        ))

    return _apply_layout(fig, f"{ticker} — Earnings Per Share (EPS)", "EPS ($)")


def revenue_breakdown_chart(ticker: str) -> go.Figure | None:
    """
    Stacked bar showing Products vs Services revenue split.
    """
    df_products = get_metric_timeseries(ticker, "products_revenue")
    df_services = get_metric_timeseries(ticker, "services_revenue")

    if df_products.empty and df_services.empty:
        return None

    fig = go.Figure()

    if not df_products.empty:
        fig.add_trace(go.Bar(
            x             = df_products["period"],
            y             = df_products["value"],
            name          = "Products",
            marker_color  = COLORS["primary"],
            hovertemplate = "<b>%{x}</b><br>Products: $%{y:,.0f}M<extra></extra>"
        ))

    if not df_services.empty:
        fig.add_trace(go.Bar(
            x             = df_services["period"],
            y             = df_services["value"],
            name          = "Services",
            marker_color  = COLORS["secondary"],
            hovertemplate = "<b>%{x}</b><br>Services: $%{y:,.0f}M<extra></extra>"
        ))

    fig.update_layout(barmode="stack")
    return _apply_layout(fig, f"{ticker} — Revenue Breakdown: Products vs Services", "$ Millions")


# ─── Smart Chart Selector ─────────────────────────────────────────────────────

def generate_chart(ticker: str, metric_name: str) -> go.Figure | None:
    """
    Smart chart selector — picks the best chart type for each metric.

    Args:
        ticker: e.g. 'AAPL'
        metric_name: e.g. 'revenue', 'eps_diluted'

    Returns:
        Plotly Figure or None if no data
    """
    if metric_name in ("eps_basic", "eps_diluted"):
        return eps_chart(ticker)

    if metric_name in ("products_revenue", "services_revenue"):
        return revenue_breakdown_chart(ticker)

    if metric_name in ("revenue", "gross_profit", "net_income", "operating_income"):
        return line_chart(ticker, metric_name)

    if metric_name in ("rd_expense", "cash_and_equivalents", "total_assets"):
        return bar_chart(ticker, metric_name)

    # Default to line chart
    return line_chart(ticker, metric_name)


def generate_dashboard(ticker: str) -> list[go.Figure]:
    """
    Generate a full set of charts for a company dashboard.
    Returns list of figures — used by the Gradio UI.
    """
    charts = []
    available = get_available_metrics(ticker)

    chart_order = [
        "revenue", "net_income", "gross_profit",
        "eps_diluted", "products_revenue", "rd_expense",
        "cash_and_equivalents", "total_assets"
    ]

    for metric in chart_order:
        if metric in available:
            fig = generate_chart(ticker, metric)
            if fig:
                charts.append(fig)

    return charts


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os

    print("── Generating Charts for AAPL ──")

    # Test individual charts
    charts_to_test = [
        ("revenue",      "line"),
        ("net_income",   "line"),
        ("eps_diluted",  "eps"),
        ("rd_expense",   "bar"),
        ("products_revenue", "breakdown"),
    ]

    os.makedirs("data/charts", exist_ok=True)

    for metric, chart_type in charts_to_test:
        fig = generate_chart("AAPL", metric)
        if fig:
            path = f"data/charts/AAPL_{metric}.html"
            fig.write_html(path)
            print(f"  ✓ Saved: {path}")
        else:
            print(f"  ✗ No data for: {metric}")

    # Test dashboard
    print("\n── Generating Full Dashboard ──")
    dashboard_charts = generate_dashboard("AAPL")
    print(f"  Generated {len(dashboard_charts)} dashboard charts")
