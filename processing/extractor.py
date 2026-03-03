"""
extractor.py
Extracts key financial metrics from filing sections and stores them in SQLite.
This powers quantitative queries and chart generation.
"""

import re
import sqlite3
from pathlib import Path
from ingestion.pdf_parser import FilingSection

DB_PATH = Path("data/financials.db")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


# ─── Regex patterns to extract financial figures ──────────────────────────────
# SEC filings report numbers in millions/billions — we normalize to millions

METRIC_PATTERNS = {
    "revenue": [
        r"net\s+(?:sales|revenue)[^\d\n]{0,40}?\$?\s*([\d,]+)",
        r"total\s+net\s+sales[^\d\n]{0,40}?\$?\s*([\d,]+)",
    ],
    "gross_margin_pct": [
        r"gross\s+margin\s+percentage[^\d\n]{0,40}?([\d\.]+)\s*%",
        r"gross\s+margin[^\d\n]{0,30}?([\d\.]+)%",
    ],
    "gross_profit": [
        r"gross\s+(?:margin|profit)[^\d\n]{0,40}?\$?\s*([\d,]+)",
    ],
    "operating_income": [
        r"operating\s+income[^\d\n]{0,40}?\$?\s*([\d,]+)",
        r"income\s+from\s+operations[^\d\n]{0,40}?\$?\s*([\d,]+)",
    ],
    "net_income": [
        r"net\s+income[^\d\n]{0,40}?\$?\s*([\d,]+)",
    ],
    "eps_basic": [
        r"basic\s+(?:earnings|net income)\s+per\s+share[^\d\n]{0,40}?\$?\s*([\d\.]+)",
        r"earnings\s+per\s+share[,\s]*basic[^\d\n]{0,40}?\$?\s*([\d\.]+)",
    ],
    "eps_diluted": [
        r"diluted\s+(?:earnings|net income)\s+per\s+share[^\d\n]{0,40}?\$?\s*([\d\.]+)",
        r"earnings\s+per\s+share[,\s]*diluted[^\d\n]{0,40}?\$?\s*([\d\.]+)",
    ],
    "rd_expense": [
        r"research\s+(?:and|&)\s+development[^\d\n]{0,40}?\$?\s*([\d,]+)",
    ],
    "cash_and_equivalents": [
        r"cash\s+(?:and\s+)?(?:cash\s+)?equivalents[^\d\n]{0,40}?\$?\s*([\d,]+)",
    ],
    "total_assets": [
        r"total\s+assets[^\d\n]{0,40}?\$?\s*([\d,]+)",
    ],
    "total_debt": [
        r"total\s+(?:long.term\s+)?debt[^\d\n]{0,40}?\$?\s*([\d,]+)",
    ],
    "services_revenue": [
        r"services[^\d\n]{0,40}?\$?\s*([\d,]+)",
    ],
    "products_revenue": [
        r"products[^\d\n]{0,40}?\$?\s*([\d,]+)",
    ],
}

# Sections most likely to contain clean financial numbers
PRIORITY_SECTIONS = {
    "MD&A", "Financial Statements", "Income Statement",
    "Balance Sheet", "Earnings Per Share", "Segment Information", "Liquidity"
}


def parse_number(raw: str) -> float | None:
    """Convert extracted string like '394,328' to float 394328.0"""
    try:
        cleaned = raw.replace(',', '').replace('$', '').strip()
        return float(cleaned)
    except (ValueError, AttributeError):
        return None


def extract_metrics_from_text(text: str) -> dict[str, float]:
    """
    Run all regex patterns against section text.
    Returns dict of {metric_name: value}.
    Takes the first confident match per metric.
    """
    text_lower = text.lower()
    results = {}

    for metric, patterns in METRIC_PATTERNS.items():
        for pattern in patterns:
            matches = re.findall(pattern, text_lower)
            if matches:
                # Take the first match and parse it
                value = parse_number(matches[0])
                if value and value > 0:
                    results[metric] = value
                    break  # First good match wins

    return results


def init_database():
    """Create the SQLite database and financials table if they don't exist."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS financials (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker          TEXT NOT NULL,
            form_type       TEXT NOT NULL,
            filing_date     TEXT NOT NULL,
            fiscal_year     INTEGER,
            fiscal_quarter  TEXT,
            metric_name     TEXT NOT NULL,
            value           REAL NOT NULL,
            unit            TEXT DEFAULT 'millions_usd',
            section_source  TEXT,
            source_file     TEXT,
            created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(ticker, filing_date, metric_name)
        )
    """)

    conn.commit()
    conn.close()
    print(f"[EXTRACTOR] Database initialized at: {DB_PATH}")


def infer_fiscal_period(filing_date: str, form_type: str) -> tuple[int, str]:
    """
    Infer fiscal year and quarter from filing date.
    Apple's fiscal year ends in September/October.
    """
    try:
        year = int(filing_date[:4])
        month = int(filing_date[5:7])

        if form_type == "10-K":
            # Annual filing — fiscal year is typically the year before filing date
            fiscal_year = year - 1 if month <= 3 else year
            return fiscal_year, "FY"
        else:
            # Quarterly — rough mapping by month
            if month in [1, 2]:
                return year - 1, "Q1"
            elif month in [4, 5]:
                return year, "Q2"
            elif month in [7, 8]:
                return year, "Q3"
            else:
                return year, "Q4"
    except Exception:
        return 0, "UNKNOWN"


def store_metrics(ticker: str, form_type: str, filing_date: str,
                  metrics: dict, section_name: str, source_file: str):
    """Insert extracted metrics into SQLite, skipping duplicates."""
    if not metrics:
        return 0

    fiscal_year, fiscal_quarter = infer_fiscal_period(filing_date, form_type)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    inserted = 0

    for metric_name, value in metrics.items():
        try:
            cursor.execute("""
                INSERT OR IGNORE INTO financials
                    (ticker, form_type, filing_date, fiscal_year, fiscal_quarter,
                     metric_name, value, section_source, source_file)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (ticker, form_type, filing_date, fiscal_year, fiscal_quarter,
                  metric_name, value, section_name, source_file))
            if cursor.rowcount > 0:
                inserted += 1
        except sqlite3.Error as e:
            print(f"[EXTRACTOR] DB error for {metric_name}: {e}")

    conn.commit()
    conn.close()
    return inserted


def extract_and_store(sections: list[FilingSection]) -> int:
    """
    Main function — extracts financial metrics from all sections
    and stores them in SQLite.

    Args:
        sections: List of FilingSection objects from pdf_parser

    Returns:
        Total number of metric records inserted
    """
    init_database()
    total_inserted = 0

    for section in sections:
        # Focus on sections most likely to have clean numbers
        if section.section_name not in PRIORITY_SECTIONS:
            continue

        metrics = extract_metrics_from_text(section.content)

        if metrics:
            inserted = store_metrics(
                ticker=section.ticker,
                form_type=section.form_type,
                filing_date=section.filing_date,
                metrics=metrics,
                section_name=section.section_name,
                source_file=section.source_file
            )
            total_inserted += inserted
            print(f"[EXTRACTOR] {section.ticker} {section.form_type} {section.filing_date} "
                  f"| {section.section_name} → {inserted} metrics stored")

    print(f"\n[EXTRACTOR] Total metrics stored: {total_inserted}")
    return total_inserted


def query_metric(ticker: str, metric_name: str, limit: int = 20) -> list[dict]:
    """
    Query a specific metric for a company across all filings.
    Used by chart_generator and router.

    Args:
        ticker: e.g. 'AAPL'
        metric_name: e.g. 'revenue', 'gross_margin_pct'
        limit: max rows to return

    Returns:
        List of dicts with filing_date, fiscal_year, fiscal_quarter, value
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT filing_date, fiscal_year, fiscal_quarter, metric_name, value, form_type
        FROM financials
        WHERE ticker = ? AND metric_name = ?
        ORDER BY filing_date ASC
        LIMIT ?
    """, (ticker.upper(), metric_name, limit))

    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def get_available_metrics(ticker: str) -> list[str]:
    """Return all metric names we have data for a given ticker."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT DISTINCT metric_name FROM financials
        WHERE ticker = ?
        ORDER BY metric_name
    """, (ticker.upper(),))
    metrics = [row[0] for row in cursor.fetchall()]
    conn.close()
    return metrics


def get_summary_table(ticker: str) -> list[dict]:
    """Return a summary of all metrics across all filings for a ticker."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT filing_date, form_type, fiscal_year, fiscal_quarter,
               metric_name, value
        FROM financials
        WHERE ticker = ?
        ORDER BY filing_date ASC, metric_name ASC
    """, (ticker.upper(),))

    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from ingestion.edgar_fetcher import fetch_company_filings
    from ingestion.pdf_parser import parse_all_filings

    filings = fetch_company_filings("AAPL", ["10-K", "10-Q"], count_per_type=4)
    sections = parse_all_filings(filings)

    # Extract and store
    total = extract_and_store(sections)

    # Preview what we stored
    print("\n── Revenue Data ──")
    revenue_data = query_metric("AAPL", "revenue")
    for row in revenue_data:
        print(f"  {row['filing_date']} ({row['fiscal_quarter']}) → ${row['value']:,.0f}M")

    print("\n── Available Metrics ──")
    metrics = get_available_metrics("AAPL")
    for m in metrics:
        print(f"  {m}")
