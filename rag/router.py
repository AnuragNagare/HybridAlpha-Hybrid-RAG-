"""
router.py
Query router — classifies every user question and decides how to answer it.

Three route types:
  QUALITATIVE  → semantic search in vector store (text questions)
  QUANTITATIVE → structured query in SQLite (number/chart questions)
  HYBRID       → both (e.g. "why did margin drop and what did mgmt say?")
"""

import re
from dataclasses import dataclass
from enum import Enum


# ─── Route Types ──────────────────────────────────────────────────────────────

class RouteType(Enum):
    QUALITATIVE  = "qualitative"   # Vector search only
    QUANTITATIVE = "quantitative"  # Structured store + chart
    HYBRID       = "hybrid"        # Both


@dataclass
class RouteDecision:
    route_type:     RouteType
    ticker:         str | None
    metric_name:    str | None      # For quantitative routes
    section_hint:   str | None      # Preferred section for vector search
    reasoning:      str             # Why this route was chosen
    original_query: str

    def __repr__(self):
        return (f"<RouteDecision [{self.route_type.value.upper()}] "
                f"ticker={self.ticker} metric={self.metric_name} "
                f"section={self.section_hint}>")


# ─── Keyword Signals ──────────────────────────────────────────────────────────

# Strong signals for quantitative route
QUANTITATIVE_KEYWORDS = [
    "trend", "chart", "graph", "plot", "show me", "compare",
    "over time", "over the years", "quarter", "annual", "yearly",
    "how much", "how many", "total", "grew", "growth", "declined",
    "increased", "decreased", "percent", "%", "ratio",
]

# Strong signals for qualitative route
QUALITATIVE_KEYWORDS = [
    "why", "what did", "explain", "describe", "discuss", "mention",
    "said", "stated", "noted", "risk", "strategy", "outlook",
    "management", "ceo", "cfo", "guidance", "concern", "factor",
    "how does", "what is", "what are", "tell me about",
]

# Section hint mapping — helps vector search focus on right sections
SECTION_HINTS = {
    "risk":        "Risk Factors",
    "risks":       "Risk Factors",
    "danger":      "Risk Factors",
    "threat":      "Risk Factors",
    "strategy":    "Business Overview",
    "business":    "Business Overview",
    "overview":    "Business Overview",
    "management":  "MD&A",
    "discussion":  "MD&A",
    "outlook":     "MD&A",
    "guidance":    "MD&A",
    "liquidity":   "Liquidity",
    "cash flow":   "Liquidity",
    "debt":        "Balance Sheet",
    "assets":      "Balance Sheet",
    "segment":     "Segment Information",
    "geographic":  "Segment Information",
    "region":      "Segment Information",
    "eps":         "Earnings Per Share",
    "earnings per":"Earnings Per Share",
}

# Metric name → display name mapping (mirrors structured_store)
METRIC_KEYWORD_MAP = {
    "revenue":              ["revenue", "sales", "net sales", "top line"],
    "gross_profit":         ["gross profit"],
    "gross_margin_pct":     ["gross margin", "margin percentage", "margin %", "margin"],
    "operating_income":     ["operating income", "operating profit", "ebit"],
    "net_income":           ["net income", "net profit", "bottom line", "profit"],
    "eps_diluted":          ["eps", "earnings per share", "diluted eps"],
    "eps_basic":            ["basic eps", "basic earnings per share"],
    "rd_expense":           ["r&d", "research and development", "research & development"],
    "cash_and_equivalents": ["cash", "cash equivalents"],
    "total_assets":         ["total assets"],
    "services_revenue":     ["services revenue", "services", "service revenue"],
    "products_revenue":     ["products revenue", "product revenue", "hardware"],
}

# Known tickers we support
KNOWN_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]

# Company name → ticker mapping
COMPANY_NAME_MAP = {
    "apple":     "AAPL",
    "microsoft": "MSFT",
    "google":    "GOOGL",
    "alphabet":  "GOOGL",
    "amazon":    "AMZN",
    "meta":      "META",
    "facebook":  "META",
    "nvidia":    "NVDA",
    "tesla":     "TSLA",
}


# ─── Helper Functions ─────────────────────────────────────────────────────────

def extract_ticker(question: str) -> str | None:
    """Extract company ticker or name from question."""
    q = question.upper()
    q_lower = question.lower()

    # Check for explicit ticker (e.g. AAPL, MSFT)
    for ticker in KNOWN_TICKERS:
        if ticker in q:
            return ticker

    # Check for company name
    for name, ticker in COMPANY_NAME_MAP.items():
        if name in q_lower:
            return ticker

    return None


def detect_metric(question: str) -> str | None:
    """Detect which financial metric the question is about."""
    q = question.lower()
    for metric, keywords in METRIC_KEYWORD_MAP.items():
        for kw in keywords:
            if kw in q:
                return metric
    return None


def detect_section_hint(question: str) -> str | None:
    """Detect which filing section is most relevant."""
    q = question.lower()
    for keyword, section in SECTION_HINTS.items():
        if keyword in q:
            return section
    return None


def score_route(question: str) -> tuple[int, int]:
    """
    Score a question for quantitative vs qualitative signals.
    Returns (quantitative_score, qualitative_score).
    """
    q = question.lower()
    quant_score = sum(1 for kw in QUANTITATIVE_KEYWORDS if kw in q)
    qual_score  = sum(1 for kw in QUALITATIVE_KEYWORDS  if kw in q)
    return quant_score, qual_score


# ─── Main Router ─────────────────────────────────────────────────────────────

def route_query(question: str, default_ticker: str = "AAPL") -> RouteDecision:
    """
    Classify a user question and decide how to answer it.

    Logic:
      1. If a financial metric is detected → lean quantitative
      2. If qualitative keywords dominate → qualitative
      3. If both signals present → hybrid
      4. Default to qualitative if uncertain

    Args:
        question: User's natural language question
        default_ticker: Fallback ticker if none detected in question

    Returns:
        RouteDecision with all routing metadata
    """
    ticker       = extract_ticker(question) or default_ticker
    metric       = detect_metric(question)
    section_hint = detect_section_hint(question)
    quant_score, qual_score = score_route(question)

    # ── Decision Logic ────────────────────────────────────────────────────────

    # Case 1: Metric detected + quantitative signals → pure quantitative
    if metric and quant_score >= 1 and qual_score == 0:
        return RouteDecision(
            route_type     = RouteType.QUANTITATIVE,
            ticker         = ticker,
            metric_name    = metric,
            section_hint   = None,
            reasoning      = f"Metric '{metric}' detected with quantitative signals (score={quant_score})",
            original_query = question
        )

    # Case 2: Metric detected + qualitative signals too → hybrid
    if metric and qual_score >= 1:
        return RouteDecision(
            route_type     = RouteType.HYBRID,
            ticker         = ticker,
            metric_name    = metric,
            section_hint   = section_hint,
            reasoning      = f"Metric '{metric}' detected with mixed signals (quant={quant_score}, qual={qual_score})",
            original_query = question
        )

    # Case 3: No metric but strong quantitative → quantitative with best-guess metric
    if quant_score > qual_score and quant_score >= 2:
        return RouteDecision(
            route_type     = RouteType.QUANTITATIVE,
            ticker         = ticker,
            metric_name    = metric,   # May be None — chart generator handles this
            section_hint   = None,
            reasoning      = f"Strong quantitative signals (score={quant_score}) without explicit metric",
            original_query = question
        )

    # Case 4: Qualitative dominant or no clear signals → vector search
    return RouteDecision(
        route_type     = RouteType.QUALITATIVE,
        ticker         = ticker,
        metric_name    = None,
        section_hint   = section_hint,
        reasoning      = f"Qualitative signals dominant (quant={quant_score}, qual={qual_score})",
        original_query = question
    )


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_questions = [
        # Quantitative
        "How did Apple's revenue trend over the last 3 years?",
        "Show me the gross margin chart for AAPL",
        "What was Apple's net income growth quarter by quarter?",
        "Plot EPS diluted over time",

        # Qualitative
        "What risks did Apple mention in their 2024 annual report?",
        "What did Apple's management say about AI strategy?",
        "Describe Apple's business segments",
        "What are the main risk factors for AAPL?",

        # Hybrid
        "Why did Apple's gross margin decline and what did management say about it?",
        "How did revenue grow and what factors drove the increase?",
    ]

    print("── Router Decision Test ──\n")
    for q in test_questions:
        decision = route_query(q)
        print(f"Q : {q}")
        print(f"→  {decision}")
        print(f"   Reason: {decision.reasoning}\n")
