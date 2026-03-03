"""
chain.py
LLM answer generation using LangChain + Groq.
Takes retrieved context and generates cited, intelligent answers.
"""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from storage.vector_store import search
from storage.structured_store import get_metric_timeseries, get_multi_metric_snapshot
from rag.router import RouteDecision, RouteType

load_dotenv()

# ─── LLM Setup ────────────────────────────────────────────────────────────────

def get_llm(temperature: float = 0.1) -> ChatGroq:
    """Initialize Groq LLM. Low temperature for factual financial answers."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env file")

    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=temperature,
        groq_api_key=api_key,
        max_tokens=1024,
    )


# ─── Prompt Templates ─────────────────────────────────────────────────────────

QUALITATIVE_SYSTEM_PROMPT = """You are a senior financial analyst assistant specializing in SEC filings analysis.
Your job is to answer questions about companies based ONLY on the provided filing excerpts.

Rules:
- Answer based strictly on the provided context. Do not hallucinate facts.
- Always cite your sources using the format: [Source: TICKER | FORM_TYPE | DATE | SECTION]
- If the context doesn't contain enough information, say so clearly.
- Be concise but thorough. Use professional financial language.
- Highlight key numbers, percentages, and trends when present in the context.
"""

QUANTITATIVE_SYSTEM_PROMPT = """You are a senior financial analyst assistant.
You have been provided with structured financial data extracted from SEC filings.
Your job is to analyze this data and provide clear insights.

Rules:
- Interpret the numbers provided and explain what they mean for the business.
- Identify trends, growth rates, and notable changes.
- Be specific with numbers — cite exact figures.
- Keep the analysis concise and focused on what matters most.
- Note if data appears incomplete or if some periods are missing.
"""

HYBRID_SYSTEM_PROMPT = """You are a senior financial analyst assistant specializing in SEC filings.
You have access to both structured financial data AND qualitative filing excerpts.
Your job is to provide a complete analysis combining both quantitative trends and qualitative context.

Rules:
- Start with the quantitative data (numbers and trends).
- Then explain the qualitative context (what management said, risk factors, strategy).
- Connect the two — explain WHY the numbers moved based on what management discussed.
- Always cite qualitative sources: [Source: TICKER | FORM_TYPE | DATE | SECTION]
- Be analytical, not just descriptive.
"""


def format_qualitative_context(search_results: list[dict]) -> str:
    """Format vector search results into a context block for the LLM."""
    if not search_results:
        return "No relevant filing excerpts found."

    context_parts = []
    for i, result in enumerate(search_results, 1):
        meta = result["metadata"]
        context_parts.append(
            f"[Excerpt {i}]\n"
            f"Source: {meta['ticker']} | {meta['form_type']} | "
            f"{meta['filing_date']} | {meta['section_name']}\n"
            f"Content: {result['text'][:800]}\n"
        )
    return "\n---\n".join(context_parts)


def format_quantitative_context(metric_name: str, ticker: str) -> tuple[str, list]:
    """
    Fetch structured data and format it for the LLM.
    Returns (formatted_string, raw_data_list).
    """
    df = get_metric_timeseries(ticker, metric_name)

    if df.empty:
        # Try snapshot if timeseries is empty
        snapshot = get_multi_metric_snapshot(ticker)
        if snapshot.empty:
            return "No structured financial data available.", []
        context = f"Latest financial snapshot for {ticker}:\n"
        for _, row in snapshot.iterrows():
            context += f"  {row['label']}: {row['value']:,.2f} ({row['period']})\n"
        return context, snapshot.to_dict("records")

    label = df["label"].iloc[0]
    context = f"Time series data for {ticker} — {label}:\n\n"
    for _, row in df.iterrows():
        context += f"  {row['period']} ({row['filing_date']}): {row['value']:,.2f}\n"

    # Add basic trend analysis
    if len(df) >= 2:
        first_val = df["value"].iloc[0]
        last_val  = df["value"].iloc[-1]
        change    = ((last_val - first_val) / first_val) * 100
        direction = "increased" if change > 0 else "decreased"
        context += f"\nOverall change: {direction} by {abs(change):.1f}% "
        context += f"from {df['period'].iloc[0]} to {df['period'].iloc[-1]}"

    return context, df.to_dict("records")


# ─── Main Answer Generation ───────────────────────────────────────────────────

def generate_answer(decision: RouteDecision, top_k: int = 4) -> dict:
    """
    Generate a complete answer for a user query based on routing decision.

    Args:
        decision: RouteDecision from router.route_query()
        top_k: Number of vector search results to use

    Returns:
        dict with keys:
            answer        - The LLM-generated text answer
            citations     - List of source citation strings
            chart_data    - Raw data for chart generation (or None)
            metric_name   - Metric name if quantitative (or None)
            route_type    - Which route was used
    """
    llm = get_llm()
    result = {
        "answer":      "",
        "citations":   [],
        "chart_data":  None,
        "metric_name": decision.metric_name,
        "route_type":  decision.route_type.value,
        "ticker":      decision.ticker,
    }

    # ── QUALITATIVE Route ─────────────────────────────────────────────────────
    if decision.route_type == RouteType.QUALITATIVE:
        search_results = search(
            query          = decision.original_query,
            ticker         = decision.ticker,
            section_filter = decision.section_hint,
            top_k          = top_k
        )

        context = format_qualitative_context(search_results)
        result["citations"] = [r["citation"] for r in search_results]

        messages = [
            SystemMessage(content=QUALITATIVE_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Question: {decision.original_query}\n\n"
                f"Filing Excerpts:\n{context}\n\n"
                f"Please answer the question based on the excerpts above."
            ))
        ]

        response = llm.invoke(messages)
        result["answer"] = response.content

    # ── QUANTITATIVE Route ────────────────────────────────────────────────────
    elif decision.route_type == RouteType.QUANTITATIVE:
        if not decision.metric_name:
            result["answer"] = (
                "I detected a quantitative question but couldn't identify "
                "a specific metric. Please mention a specific metric like "
                "revenue, gross margin, net income, or EPS."
            )
            return result

        quant_context, chart_data = format_quantitative_context(
            decision.metric_name, decision.ticker
        )

        result["chart_data"] = chart_data

        messages = [
            SystemMessage(content=QUANTITATIVE_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Question: {decision.original_query}\n\n"
                f"Financial Data:\n{quant_context}\n\n"
                f"Please analyze this data and answer the question."
            ))
        ]

        response = llm.invoke(messages)
        result["answer"] = response.content

    # ── HYBRID Route ──────────────────────────────────────────────────────────
    elif decision.route_type == RouteType.HYBRID:
        # Fetch both types of context
        quant_context, chart_data = ("", [])
        if decision.metric_name:
            quant_context, chart_data = format_quantitative_context(
                decision.metric_name, decision.ticker
            )

        search_results = search(
            query          = decision.original_query,
            ticker         = decision.ticker,
            section_filter = decision.section_hint,
            top_k          = top_k
        )

        qual_context = format_qualitative_context(search_results)
        result["citations"]  = [r["citation"] for r in search_results]
        result["chart_data"] = chart_data

        messages = [
            SystemMessage(content=HYBRID_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Question: {decision.original_query}\n\n"
                f"=== STRUCTURED FINANCIAL DATA ===\n{quant_context}\n\n"
                f"=== FILING EXCERPTS ===\n{qual_context}\n\n"
                f"Please provide a complete analysis combining both the data and the qualitative context."
            ))
        ]

        response = llm.invoke(messages)
        result["answer"] = response.content

    return result


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from rag.router import route_query

    test_questions = [
        "What risks did Apple mention regarding supply chain in their filings?",
        "Show me Apple's EPS diluted trend",
        "Why did Apple's gross margin change and what did management say about it?",
    ]

    for question in test_questions:
        print(f"\n{'='*60}")
        print(f"Q: {question}")
        print("="*60)

        decision = route_query(question)
        print(f"Route: {decision.route_type.value.upper()} | "
              f"Ticker: {decision.ticker} | Metric: {decision.metric_name}")

        result = generate_answer(decision)

        print(f"\nAnswer:\n{result['answer']}")

        if result["citations"]:
            print(f"\nSources:")
            for c in result["citations"]:
                print(f"  • {c}")

        if result["chart_data"]:
            print(f"\nChart data available: {len(result['chart_data'])} data points")
