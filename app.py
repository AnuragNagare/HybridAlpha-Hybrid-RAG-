"""
app.py
Financial RAG Analyzer — Gradio UI
Ties together all modules into a polished, interactive web application.
"""

import gradio as gr
import plotly.graph_objects as go
from ingestion.edgar_fetcher import fetch_company_filings
from ingestion.pdf_parser import parse_all_filings
from processing.chunker import chunk_all_sections
from processing.extractor import extract_and_store
from storage.vector_store import ingest_chunks, get_store_stats
from storage.structured_store import get_available_tickers, get_available_metrics
from analytics.chart_generator import generate_chart, generate_dashboard
from rag.router import route_query
from rag.chain import generate_answer

# ─── State ────────────────────────────────────────────────────────────────────

ingested_tickers = set(get_available_tickers())

# ─── Custom CSS ───────────────────────────────────────────────────────────────

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;700;800&display=swap');

:root {
    --bg:        #080C14;
    --surface:   #0D1421;
    --surface2:  #111827;
    --border:    #1E2D45;
    --cyan:      #00E5FF;
    --purple:    #8B5CF6;
    --green:     #00C896;
    --red:       #FF4757;
    --text:      #E2EAF4;
    --text-dim:  #6B7A99;
    --font-mono: 'Space Mono', monospace;
    --font-main: 'Syne', sans-serif;
}

* { box-sizing: border-box; }

body, .gradio-container {
    background: var(--bg) !important;
    font-family: var(--font-main) !important;
    color: var(--text) !important;
}

/* Header */
.app-header {
    background: linear-gradient(135deg, var(--surface) 0%, #0A1628 100%);
    border-bottom: 1px solid var(--border);
    padding: 28px 40px;
    display: flex;
    align-items: center;
    gap: 20px;
    margin-bottom: 0;
}
.app-header .logo {
    width: 44px; height: 44px;
    background: linear-gradient(135deg, var(--cyan), var(--purple));
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 20px;
}
.app-header h1 {
    font-family: var(--font-main) !important;
    font-size: 22px !important;
    font-weight: 800 !important;
    color: var(--text) !important;
    margin: 0 !important;
    letter-spacing: -0.5px;
}
.app-header p {
    font-family: var(--font-mono) !important;
    font-size: 11px !important;
    color: var(--text-dim) !important;
    margin: 2px 0 0 0 !important;
    letter-spacing: 1px;
}

/* Tabs */
.tab-nav button {
    font-family: var(--font-mono) !important;
    font-size: 11px !important;
    letter-spacing: 1.5px !important;
    text-transform: uppercase !important;
    color: var(--text-dim) !important;
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    padding: 14px 20px !important;
    transition: all 0.2s !important;
}
.tab-nav button.selected, .tab-nav button:hover {
    color: var(--cyan) !important;
    border-bottom-color: var(--cyan) !important;
}
.tab-nav { border-bottom: 1px solid var(--border) !important; }

/* Panels */
.panel {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 24px !important;
}

/* Input fields */
input, textarea, .gr-textbox textarea {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: var(--font-main) !important;
    font-size: 14px !important;
    padding: 12px 16px !important;
    transition: border-color 0.2s !important;
}
input:focus, textarea:focus {
    border-color: var(--cyan) !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(0, 229, 255, 0.08) !important;
}

/* Dropdowns */
.gr-dropdown select, select {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
}

/* Buttons */
.gr-button, button.primary {
    font-family: var(--font-mono) !important;
    font-size: 11px !important;
    letter-spacing: 1.5px !important;
    text-transform: uppercase !important;
    border-radius: 8px !important;
    padding: 12px 24px !important;
    transition: all 0.2s !important;
    cursor: pointer !important;
}
.btn-primary {
    background: linear-gradient(135deg, var(--cyan), var(--purple)) !important;
    border: none !important;
    color: #080C14 !important;
    font-weight: 700 !important;
}
.btn-primary:hover { opacity: 0.85 !important; transform: translateY(-1px) !important; }
.btn-secondary {
    background: transparent !important;
    border: 1px solid var(--border) !important;
    color: var(--text-dim) !important;
}
.btn-secondary:hover {
    border-color: var(--cyan) !important;
    color: var(--cyan) !important;
}

/* Answer box */
.answer-box {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-left: 3px solid var(--cyan);
    border-radius: 8px;
    padding: 20px 24px;
    font-family: var(--font-main);
    font-size: 14px;
    line-height: 1.8;
    color: var(--text);
    white-space: pre-wrap;
    min-height: 120px;
}

/* Citations */
.citations-box {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-left: 3px solid var(--purple);
    border-radius: 8px;
    padding: 14px 18px;
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--text-dim);
    line-height: 2;
}

/* Route badge */
.route-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-family: var(--font-mono);
    font-size: 10px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    font-weight: 700;
}
.route-qualitative  { background: rgba(0,229,255,0.1); color: var(--cyan); border: 1px solid rgba(0,229,255,0.3); }
.route-quantitative { background: rgba(0,200,150,0.1); color: var(--green); border: 1px solid rgba(0,200,150,0.3); }
.route-hybrid       { background: rgba(139,92,246,0.1); color: var(--purple); border: 1px solid rgba(139,92,246,0.3); }

/* Status indicators */
.status-ok  { color: var(--green); font-family: var(--font-mono); font-size: 12px; }
.status-err { color: var(--red);   font-family: var(--font-mono); font-size: 12px; }
.status-dim { color: var(--text-dim); font-family: var(--font-mono); font-size: 12px; }

/* Metric cards */
.metric-card {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 20px;
}
.metric-card .value {
    font-family: var(--font-mono);
    font-size: 22px;
    font-weight: 700;
    color: var(--cyan);
}
.metric-card .label {
    font-size: 11px;
    color: var(--text-dim);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 4px;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }

/* Labels */
label, .gr-form label {
    font-family: var(--font-mono) !important;
    font-size: 10px !important;
    letter-spacing: 1.5px !important;
    text-transform: uppercase !important;
    color: var(--text-dim) !important;
    margin-bottom: 6px !important;
}

/* Hide Gradio footer */
footer { display: none !important; }
"""


# ─── Helper Builders ──────────────────────────────────────────────────────────

def build_header_html():
    return """
    <div class="app-header">
        <div class="logo">📊</div>
        <div>
            <h1>Financial RAG Analyzer</h1>
            <p>SEC FILINGS · EARNINGS · AI-POWERED INSIGHTS</p>
        </div>
    </div>
    """


def build_answer_html(answer: str, citations: list, route_type: str) -> str:
    route_class = f"route-{route_type}"
    badge = f'<span class="route-badge {route_class}">{route_type}</span>'

    citations_html = ""
    if citations:
        unique = list(dict.fromkeys(citations))
        items  = "".join(f"<div>▸ {c}</div>" for c in unique)
        citations_html = f'<div style="margin-top:16px;"><div style="font-family:var(--font-mono);font-size:10px;letter-spacing:1.5px;color:var(--text-dim);margin-bottom:8px;">SOURCES</div><div class="citations-box">{items}</div></div>'

    return f"""
    <div style="margin-bottom:10px;">{badge}</div>
    <div class="answer-box">{answer}</div>
    {citations_html}
    """


def build_status_html(message: str, status: str = "ok") -> str:
    icon  = {"ok": "●", "err": "✕", "dim": "○"}.get(status, "○")
    cls   = f"status-{status}"
    return f'<span class="{cls}">{icon} {message}</span>'


# ─── Core Functions ───────────────────────────────────────────────────────────

def ingest_company(ticker: str, num_filings: int, progress=gr.Progress()):
    """Full ingestion pipeline for a company."""
    ticker = ticker.strip().upper()
    if not ticker:
        return build_status_html("Please enter a valid ticker symbol.", "err"), gr.update()

    try:
        progress(0.1, desc="Fetching filings from SEC EDGAR...")
        filings = fetch_company_filings(ticker, ["10-K", "10-Q"], count_per_type=num_filings)

        if not filings:
            return build_status_html(f"No filings found for {ticker}.", "err"), gr.update()

        progress(0.3, desc="Parsing filing sections...")
        sections = parse_all_filings(filings)

        progress(0.5, desc="Chunking for vector store...")
        chunks = chunk_all_sections(sections)

        progress(0.65, desc="Extracting financial metrics...")
        extract_and_store(sections)

        progress(0.8, desc="Ingesting into vector store...")
        ingest_chunks(chunks)

        ingested_tickers.add(ticker)

        stats  = get_store_stats()
        metrics = get_available_metrics(ticker)

        progress(1.0, desc="Done!")

        msg = (f"✓ {ticker} ingested successfully\n"
               f"  {len(filings)} filings · {len(sections)} sections · "
               f"{len(chunks)} chunks · {len(metrics)} metrics")

        return (
            build_status_html(msg, "ok"),
            gr.update(choices=list(ingested_tickers), value=ticker)
        )

    except Exception as e:
        return build_status_html(f"Error: {str(e)}", "err"), gr.update()


def ask_question(question: str, ticker: str):
    """Run the full RAG pipeline for a question."""
    if not question.strip():
        return build_answer_html("Please enter a question.", [], "qualitative"), None

    if not ticker:
        return build_answer_html("Please ingest a company first.", [], "qualitative"), None

    try:
        decision = route_query(question, default_ticker=ticker)
        result   = generate_answer(decision)

        answer_html = build_answer_html(
            result["answer"],
            result.get("citations", []),
            result["route_type"]
        )

        # Generate chart if quantitative data available
        chart = None
        if result.get("chart_data") and result.get("metric_name"):
            chart = generate_chart(ticker, result["metric_name"])

        return answer_html, chart

    except Exception as e:
        return build_answer_html(f"Error generating answer: {str(e)}", [], "qualitative"), None


def load_dashboard(ticker: str):
    """Load all charts for the dashboard tab."""
    if not ticker:
        return [None] * 4

    charts = generate_dashboard(ticker)
    # Pad to always return 4 figures
    while len(charts) < 4:
        charts.append(None)
    return charts[:4]


def get_sample_questions(ticker: str) -> str:
    if not ticker:
        return ""
    return "\n".join([
        f"• What are the main risk factors for {ticker}?",
        f"• Show me {ticker}'s revenue trend",
        f"• What did {ticker} management say about AI strategy?",
        f"• How did {ticker}'s net income change over time?",
        f"• Why did {ticker}'s gross margin change and what did management say?",
    ])


# ─── UI Layout ────────────────────────────────────────────────────────────────

with gr.Blocks(css=CUSTOM_CSS, title="Financial RAG Analyzer") as app:

    # Header
    gr.HTML(build_header_html())

    with gr.Tabs(elem_classes="main-tabs"):

        # ── Tab 1: Ingest ──────────────────────────────────────────────────
        with gr.Tab("⬆  Ingest"):
            gr.HTML('<div style="padding: 8px 0 20px; font-family: var(--font-mono); font-size: 11px; color: var(--text-dim); letter-spacing: 1px;">STEP 1 — LOAD COMPANY FILINGS FROM SEC EDGAR</div>')

            with gr.Row():
                with gr.Column(scale=2):
                    ticker_input = gr.Textbox(
                        label="TICKER SYMBOL",
                        placeholder="e.g. AAPL, MSFT, GOOGL",
                        max_lines=1
                    )
                with gr.Column(scale=1):
                    num_filings = gr.Slider(
                        minimum=2, maximum=8, value=4, step=1,
                        label="FILINGS PER TYPE (10-K + 10-Q)"
                    )

            ingest_btn = gr.Button("▶  FETCH & INGEST FILINGS", elem_classes="btn-primary")
            ingest_status = gr.HTML(build_status_html("Ready to ingest.", "dim"))

            gr.HTML('<div style="margin-top:24px; padding-top:20px; border-top:1px solid var(--border);"><div style="font-family:var(--font-mono);font-size:10px;letter-spacing:1.5px;color:var(--text-dim);margin-bottom:12px;">SUPPORTED COMPANIES</div></div>')
            gr.HTML("""
            <div style="display:flex;gap:10px;flex-wrap:wrap;">
                <span style="background:rgba(0,229,255,0.06);border:1px solid rgba(0,229,255,0.2);padding:6px 14px;border-radius:6px;font-family:var(--font-mono);font-size:11px;color:var(--cyan)">AAPL</span>
                <span style="background:rgba(0,229,255,0.06);border:1px solid rgba(0,229,255,0.2);padding:6px 14px;border-radius:6px;font-family:var(--font-mono);font-size:11px;color:var(--cyan)">MSFT</span>
                <span style="background:rgba(0,229,255,0.06);border:1px solid rgba(0,229,255,0.2);padding:6px 14px;border-radius:6px;font-family:var(--font-mono);font-size:11px;color:var(--cyan)">GOOGL</span>
                <span style="background:rgba(0,229,255,0.06);border:1px solid rgba(0,229,255,0.2);padding:6px 14px;border-radius:6px;font-family:var(--font-mono);font-size:11px;color:var(--cyan)">AMZN</span>
                <span style="background:rgba(0,229,255,0.06);border:1px solid rgba(0,229,255,0.2);padding:6px 14px;border-radius:6px;font-family:var(--font-mono);font-size:11px;color:var(--cyan)">NVDA</span>
                <span style="background:rgba(0,229,255,0.06);border:1px solid rgba(0,229,255,0.2);padding:6px 14px;border-radius:6px;font-family:var(--font-mono);font-size:11px;color:var(--cyan)">META</span>
                <span style="background:rgba(0,229,255,0.06);border:1px solid rgba(0,229,255,0.2);padding:6px 14px;border-radius:6px;font-family:var(--font-mono);font-size:11px;color:var(--cyan)">+ ANY S&P 500</span>
            </div>
            """)

        # ── Tab 2: Ask ─────────────────────────────────────────────────────
        with gr.Tab("💬  Ask"):
            gr.HTML('<div style="padding: 8px 0 20px; font-family: var(--font-mono); font-size: 11px; color: var(--text-dim); letter-spacing: 1px;">STEP 2 — ASK QUESTIONS ABOUT INGESTED FILINGS</div>')

            with gr.Row():
                with gr.Column(scale=3):
                    question_input = gr.Textbox(
                        label="YOUR QUESTION",
                        placeholder="e.g. What risks did Apple mention regarding AI competition?",
                        lines=3
                    )
                with gr.Column(scale=1):
                    active_ticker = gr.Dropdown(
                        label="ACTIVE COMPANY",
                        choices=list(ingested_tickers),
                        value=list(ingested_tickers)[0] if ingested_tickers else None
                    )
                    ask_btn = gr.Button("▶  ASK", elem_classes="btn-primary")

            sample_questions = gr.HTML()

            gr.HTML('<div style="margin-top:20px;font-family:var(--font-mono);font-size:10px;letter-spacing:1.5px;color:var(--text-dim);margin-bottom:10px;">ANSWER</div>')
            answer_output = gr.HTML(build_answer_html("Ask a question to get started.", [], "qualitative"))

            gr.HTML('<div style="margin-top:20px;font-family:var(--font-mono);font-size:10px;letter-spacing:1.5px;color:var(--text-dim);margin-bottom:10px;">CHART (IF APPLICABLE)</div>')
            chart_output = gr.Plot(label="")

        # ── Tab 3: Dashboard ───────────────────────────────────────────────
        with gr.Tab("📈  Dashboard"):
            gr.HTML('<div style="padding: 8px 0 20px; font-family: var(--font-mono); font-size: 11px; color: var(--text-dim); letter-spacing: 1px;">FINANCIAL METRICS DASHBOARD</div>')

            with gr.Row():
                dashboard_ticker = gr.Dropdown(
                    label="SELECT COMPANY",
                    choices=list(ingested_tickers),
                    value=list(ingested_tickers)[0] if ingested_tickers else None,
                    scale=2
                )
                dashboard_btn = gr.Button("▶  LOAD DASHBOARD", elem_classes="btn-primary", scale=1)

            with gr.Row():
                chart1 = gr.Plot(label="")
                chart2 = gr.Plot(label="")
            with gr.Row():
                chart3 = gr.Plot(label="")
                chart4 = gr.Plot(label="")

    # ── Event Handlers ─────────────────────────────────────────────────────

    ingest_btn.click(
        fn       = ingest_company,
        inputs   = [ticker_input, num_filings],
        outputs  = [ingest_status, active_ticker]
    )

    ask_btn.click(
        fn      = ask_question,
        inputs  = [question_input, active_ticker],
        outputs = [answer_output, chart_output]
    )

    question_input.submit(
        fn      = ask_question,
        inputs  = [question_input, active_ticker],
        outputs = [answer_output, chart_output]
    )

    active_ticker.change(
        fn      = get_sample_questions,
        inputs  = [active_ticker],
        outputs = [sample_questions]
    )

    dashboard_btn.click(
        fn      = load_dashboard,
        inputs  = [dashboard_ticker],
        outputs = [chart1, chart2, chart3, chart4]
    )

    # Update dashboard ticker when ingest completes
    ingest_btn.click(
        fn      = lambda t: gr.update(choices=list(ingested_tickers), value=t.strip().upper()),
        inputs  = [ticker_input],
        outputs = [dashboard_ticker]
    )


# ─── Launch ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*50)
    print("  Financial RAG Analyzer")
    print("  Starting at http://localhost:7860")
    print("="*50 + "\n")

    app.launch(
        server_name = "0.0.0.0",
        server_port = 7860,
        share       = False,
        show_error  = True
    )
