"""
structured_store.py
Clean query interface for the SQLite financials database.
Used by the router and chart generator to fetch structured numeric data.
"""

import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("data/financials.db")

# ─── Human-readable metric labels for UI display ─────────────────────────────

METRIC_LABELS = {
    "revenue":              "Total Revenue ($ Millions)",
    "gross_profit":         "Gross Profit ($ Millions)",
    "gross_margin_pct":     "Gross Margin (%)",
    "operating_income":     "Operating Income ($ Millions)",
    "net_income":           "Net Income ($ Millions)",
    "eps_basic":            "EPS Basic ($)",
    "eps_diluted":          "EPS Diluted ($)",
    "rd_expense":           "R&D Expense ($ Millions)",
    "cash_and_equivalents": "Cash & Equivalents ($ Millions)",
    "total_assets":         "Total Assets ($ Millions)",
    "total_debt":           "Total Debt ($ Millions)",
    "services_revenue":     "Services Revenue ($ Millions)",
    "products_revenue":     "Products Revenue ($ Millions)",
}

# Metrics where values should be small (ratios, per-share) — not in millions
RATIO_METRICS = {"gross_margin_pct", "eps_basic", "eps_diluted"}

# Reasonable value ranges for sanity filtering
# Helps remove regex extraction errors (e.g. $8M revenue is clearly wrong for Apple)
SANITY_RANGES = {
    "revenue":              (10_000, 1_000_000),     # $10B to $1T
    "gross_profit":         (5_000,  500_000),
    "gross_margin_pct":     (10,     90),             # 10% to 90%
    "operating_income":     (1_000,  500_000),
    "net_income":           (1_000,  500_000),
    "eps_basic":            (0.01,   50),             # $0.01 to $50
    "eps_diluted":          (0.01,   50),
    "rd_expense":           (100,    100_000),
    "cash_and_equivalents": (100,    500_000),
    "total_assets":         (10_000, 2_000_000),
    "services_revenue":     (1_000,  200_000),
    "products_revenue":     (10_000, 500_000),
}


def _connect():
    """Get a SQLite connection with row factory."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def get_metric_timeseries(ticker: str, metric_name: str) -> pd.DataFrame:
    """
    Get a clean time series DataFrame for a specific metric.
    Applies sanity filtering to remove bad regex extractions.

    Args:
        ticker: e.g. 'AAPL'
        metric_name: e.g. 'revenue', 'eps_diluted'

    Returns:
        DataFrame with columns: [filing_date, fiscal_year, fiscal_quarter, form_type, value, label]
        Sorted by filing_date ascending. Empty DataFrame if no data.
    """
    if not DB_PATH.exists():
        print("[STRUCTURED] Database not found. Run extractor first.")
        return pd.DataFrame()

    conn = _connect()
    query = """
        SELECT filing_date, fiscal_year, fiscal_quarter, form_type, value
        FROM financials
        WHERE ticker = ? AND metric_name = ?
        ORDER BY filing_date ASC
    """
    df = pd.read_sql_query(query, conn, params=(ticker.upper(), metric_name))
    conn.close()

    if df.empty:
        return df

    # Apply sanity range filter
    if metric_name in SANITY_RANGES:
        low, high = SANITY_RANGES[metric_name]
        before = len(df)
        df = df[(df["value"] >= low) & (df["value"] <= high)]
        removed = before - len(df)
        if removed > 0:
            print(f"[STRUCTURED] Filtered {removed} outlier(s) from {metric_name}")

    # Add human-readable label
    df["label"] = METRIC_LABELS.get(metric_name, metric_name)

    # Add display period (e.g. "FY2024" or "Q1 2025")
    df["period"] = df.apply(
        lambda r: f"FY{r['fiscal_year']}" if r['fiscal_quarter'] == 'FY'
                  else f"{r['fiscal_quarter']} FY{r['fiscal_year']}",
        axis=1
    )

    return df.reset_index(drop=True)


def get_multi_metric_snapshot(ticker: str, metrics: list[str] = None) -> pd.DataFrame:
    """
    Get the latest available value for multiple metrics — snapshot view.
    Useful for a company dashboard.

    Args:
        ticker: e.g. 'AAPL'
        metrics: List of metric names. If None, returns all available.

    Returns:
        DataFrame with columns: [metric_name, label, value, filing_date, period]
    """
    if not DB_PATH.exists():
        return pd.DataFrame()

    conn = _connect()

    if metrics:
        placeholders = ','.join('?' * len(metrics))
        query = f"""
            SELECT metric_name, value, filing_date, fiscal_year, fiscal_quarter
            FROM financials
            WHERE ticker = ? AND metric_name IN ({placeholders})
            GROUP BY metric_name
            HAVING filing_date = MAX(filing_date)
            ORDER BY metric_name
        """
        df = pd.read_sql_query(query, conn, params=[ticker.upper()] + metrics)
    else:
        query = """
            SELECT metric_name, value, filing_date, fiscal_year, fiscal_quarter
            FROM financials
            WHERE ticker = ?
            GROUP BY metric_name
            HAVING filing_date = MAX(filing_date)
            ORDER BY metric_name
        """
        df = pd.read_sql_query(query, conn, params=(ticker.upper(),))

    conn.close()

    if df.empty:
        return df

    df["label"] = df["metric_name"].map(METRIC_LABELS).fillna(df["metric_name"])
    df["period"] = df.apply(
        lambda r: f"FY{r['fiscal_year']}" if r['fiscal_quarter'] == 'FY'
                  else f"{r['fiscal_quarter']} FY{r['fiscal_year']}",
        axis=1
    )

    return df.reset_index(drop=True)


def get_available_metrics(ticker: str) -> list[str]:
    """Return all metric names available for a ticker."""
    if not DB_PATH.exists():
        return []
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT DISTINCT metric_name FROM financials WHERE ticker = ? ORDER BY metric_name",
        (ticker.upper(),)
    )
    metrics = [row[0] for row in cursor.fetchall()]
    conn.close()
    return metrics


def get_available_tickers() -> list[str]:
    """Return all tickers that have been ingested."""
    if not DB_PATH.exists():
        return []
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT ticker FROM financials ORDER BY ticker")
    tickers = [row[0] for row in cursor.fetchall()]
    conn.close()
    return tickers


def detect_metric_from_question(question: str) -> str | None:
    """
    Map a natural language question to a metric name.
    Simple keyword matching — the router uses this.

    Args:
        question: User's natural language question

    Returns:
        metric_name string or None if no match
    """
    q = question.lower()

    keyword_map = {
        "revenue":              ["revenue", "sales", "net sales", "top line"],
        "gross_profit":         ["gross profit"],
        "gross_margin_pct":     ["gross margin", "margin percentage", "margin %"],
        "operating_income":     ["operating income", "operating profit", "ebit"],
        "net_income":           ["net income", "net profit", "bottom line", "profit"],
        "eps_diluted":          ["eps", "earnings per share", "diluted eps"],
        "eps_basic":            ["basic eps", "basic earnings per share"],
        "rd_expense":           ["r&d", "research and development", "research & development"],
        "cash_and_equivalents": ["cash", "cash equivalents", "liquidity"],
        "total_assets":         ["total assets", "assets"],
        "services_revenue":     ["services revenue", "services", "service revenue"],
        "products_revenue":     ["products revenue", "product revenue", "hardware revenue"],
    }

    for metric, keywords in keyword_map.items():
        for kw in keywords:
            if kw in q:
                return metric

    return None


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("── Available Tickers ──")
    tickers = get_available_tickers()
    print(f"  {tickers}")

    print("\n── Available Metrics for AAPL ──")
    metrics = get_available_metrics("AAPL")
    for m in metrics:
        print(f"  {m}")

    print("\n── EPS Diluted Time Series ──")
    df = get_metric_timeseries("AAPL", "eps_diluted")
    if not df.empty:
        print(df[["period", "filing_date", "value", "label"]].to_string(index=False))
    else:
        print("  No data found.")

    print("\n── Latest Snapshot (all metrics) ──")
    snapshot = get_multi_metric_snapshot("AAPL")
    if not snapshot.empty:
        print(snapshot[["label", "value", "period"]].to_string(index=False))

    print("\n── Metric Detection Test ──")
    test_questions = [
        "How did Apple's gross margin trend over 3 years?",
        "Show me revenue growth",
        "What was the EPS last quarter?",
        "How much did Apple spend on R&D?",
    ]
    for q in test_questions:
        detected = detect_metric_from_question(q)
        print(f"  Q: {q}")
        print(f"  → Detected metric: {detected}\n")
