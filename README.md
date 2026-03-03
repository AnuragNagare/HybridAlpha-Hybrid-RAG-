# 📊 Financial RAG Analyzer

> AI-powered SEC filings analysis with semantic search, structured financial data querying, and auto-generated charts — built on a hybrid RAG architecture.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![LangChain](https://img.shields.io/badge/LangChain-1.2-green?style=flat-square)
![Groq](https://img.shields.io/badge/LLM-Groq%20Llama3-orange?style=flat-square)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-purple?style=flat-square)
![Gradio](https://img.shields.io/badge/UI-Gradio%205-ff7c00?style=flat-square)

---

## What This Project Does

Most RAG projects are just "chat with a PDF." This project goes further.

It ingests **real SEC filings** (10-K annual reports + 10-Q quarterly reports) directly from the US government's EDGAR database, builds a **dual retrieval system** (vector store for text + SQLite for numbers), and uses a **query router** to intelligently decide how to answer each question — with citations and auto-generated interactive charts.

Ask it:
- *"What risks did Apple mention about AI competition?"* → Cited answer from filing excerpts
- *"Show me Apple's revenue trend over 3 years"* → Structured data + Plotly line chart
- *"Why did gross margin change and what did management say about it?"* → Hybrid answer combining numbers AND qualitative context

---

## Architecture

```
User Question
      │
      ▼
┌─────────────┐
│   Router    │  ← Classifies question type
└─────────────┘
   │        │        │
   ▼        ▼        ▼
QUAL.   QUANT.   HYBRID
   │        │        │
   ▼        ▼        ▼
Vector   SQLite   Both
Store    Query    Sources
   │        │        │
   └────────┴────────┘
            │
            ▼
    ┌──────────────┐
    │  Groq LLM    │  ← Generates cited answer
    └──────────────┘
            │
            ▼
   Answer + Citations
        + Chart
```

### Three Route Types

| Route | Triggered By | Data Source | Output |
|---|---|---|---|
| **QUALITATIVE** | "What did management say...", "What risks..." | ChromaDB vector search | Cited text answer |
| **QUANTITATIVE** | "Show revenue trend", "Plot EPS..." | SQLite structured query | Data analysis + Plotly chart |
| **HYBRID** | "Why did margin change and what did mgmt say?" | Both sources | Combined analysis + chart |

---

## Project Structure

```
financial-rag-analyzer/
│
├── app.py                          # Gradio UI — entry point
├── .env                            # GROQ_API_KEY
├── requirements.txt
│
├── ingestion/
│   ├── edgar_fetcher.py            # Pulls 10-K/10-Q from SEC EDGAR API
│   └── pdf_parser.py               # Extracts text + splits into named sections
│
├── processing/
│   ├── chunker.py                  # Smart section-based chunking with overlap
│   └── extractor.py                # Regex extraction of financial metrics → SQLite
│
├── storage/
│   ├── vector_store.py             # ChromaDB ingestion + semantic search
│   └── structured_store.py         # SQLite query interface + metric detection
│
├── rag/
│   ├── router.py                   # Query classifier (QUAL / QUANT / HYBRID)
│   └── chain.py                    # LangChain + Groq answer generation
│
├── analytics/
│   └── chart_generator.py          # Plotly chart generation (5 chart types)
│
└── data/
    ├── raw/                        # Downloaded HTML filings
    ├── chroma_db/                  # ChromaDB vector store (local)
    └── financials.db               # SQLite structured metrics database
```

---

## How It Works — Step by Step

### 1. Data Ingestion (`ingestion/`)

**`edgar_fetcher.py`** hits the [SEC EDGAR API](https://www.sec.gov/developer) — a free US government database — and downloads real 10-K and 10-Q filings as HTML files. No API key required. Supports any publicly traded US company.

**`pdf_parser.py`** parses those HTML files using BeautifulSoup, strips all tags, and splits the text into **named sections** (MD&A, Risk Factors, Balance Sheet, Segment Information, etc.) using regex pattern matching against SEC's standardized filing structure. This is smarter than random chunking — each section has meaning.

### 2. Processing (`processing/`)

**`chunker.py`** takes each named section and splits it into **800-word overlapping chunks** (150-word overlap for context continuity). Each chunk gets a unique ID and carries full metadata: ticker, form type, filing date, section name, source file.

**`extractor.py`** runs 13 financial metric regex patterns against the text to pull out structured numbers — revenue, gross margin, net income, EPS, R&D expense, cash, total assets, and more. These are stored in SQLite with a `UNIQUE` constraint to prevent duplicates. A sanity range filter removes bad extractions (e.g. "$8M revenue for Apple" is clearly wrong and gets filtered).

### 3. Storage (`storage/`)

**`vector_store.py`** ingests all chunks into **ChromaDB** using `BAAI/bge-base-en-v1.5` embeddings from HuggingFace — completely free, runs locally, downloads once. Supports optional filtering by ticker and section for more precise retrieval.

**`structured_store.py`** provides a clean pandas interface to the SQLite database. Returns time-series DataFrames with sanity-filtered values, a snapshot view of latest metrics, and `detect_metric_from_question()` for keyword-based metric identification.

### 4. RAG Pipeline (`rag/`)

**`router.py`** is the brain. It scores every question against two keyword lists (quantitative signals like "trend", "chart", "how much" vs qualitative signals like "why", "what did management say", "explain"), detects the company ticker, identifies the financial metric if present, and hints at the most relevant section. Returns a `RouteDecision` dataclass with all routing metadata.

**`chain.py`** uses LangChain + Groq (Llama 3.3 70B) to generate answers. Each route type gets a different system prompt persona — the qualitative route uses a "cite your sources" analyst, the quantitative route uses a "interpret the numbers" analyst, and the hybrid route uses a "connect the dots" analyst that explicitly links quantitative trends to qualitative management commentary.

### 5. Charts (`analytics/`)

**`chart_generator.py`** automatically picks the right chart type per metric: line charts with shaded fill for revenue/income trends, bar charts for R&D/cash, dual-line EPS charts for basic vs diluted, and stacked bars for Products vs Services revenue breakdown. All charts use a consistent dark theme with cyan/purple accents.

---

## Tech Stack

| Category | Technology | Why |
|---|---|---|
| **LLM** | Groq — Llama 3.3 70B | Free tier, extremely fast inference |
| **Embeddings** | BAAI/bge-base-en-v1.5 | Free, local, excellent for financial text |
| **Vector Store** | ChromaDB | Free, local, no infrastructure needed |
| **Structured Store** | SQLite | Built into Python, zero setup |
| **Orchestration** | LangChain 1.2 | Prompt management + LLM abstraction |
| **Data Source** | SEC EDGAR API | Free US government API, no key needed |
| **HTML Parsing** | BeautifulSoup4 | Extracting text from SEC HTML filings |
| **Data Manipulation** | Pandas | Time series DataFrames, metric queries |
| **Charts** | Plotly 5 | Interactive charts, dark theme |
| **UI** | Gradio 5 | Fast web UI, easy to demo |
| **Python** | 3.10.11 | Type hints, dataclasses, match/case |

**Total external API cost: ~$0** (Groq free tier is sufficient for development and demo)

---

## What Makes This Different From Basic RAG

| Feature | Basic RAG | This Project |
|---|---|---|
| Data source | Static PDFs | Live SEC EDGAR API |
| Chunking | Random fixed-size | Section-aware semantic chunking |
| Retrieval | Single vector search | Dual: vector + structured SQL |
| Routing | None | 3-way router (qual/quant/hybrid) |
| Output | Text only | Text + citations + interactive charts |
| Deduplication | None | Unique constraints + sanity filtering |
| Metadata | Minimal | Full filing provenance on every chunk |

---

## Getting Started

### 1. Clone and install

```bash
git clone https://github.com/yourusername/financial-rag-analyzer.git
cd financial-rag-analyzer
pip install -r requirements.txt
```

### 2. Set up your API key

Create a `.env` file in the project root:

```
GROQ_API_KEY=gsk_your_key_here
```

Get a free key at [console.groq.com](https://console.groq.com) — no credit card required.

### 3. Run the app

```bash
python app.py
```

Open `http://localhost:7860` in your browser.

### 4. Ingest a company

Go to the **Ingest** tab, enter a ticker (e.g. `AAPL`, `MSFT`, `NVDA`), and click **Fetch & Ingest Filings**. The pipeline will:
- Download filings from SEC EDGAR (~30 seconds)
- Parse and chunk all sections
- Extract financial metrics into SQLite
- Embed and index all chunks into ChromaDB

The first run also downloads the embedding model (~438MB, one-time).

### 5. Ask questions

Go to the **Ask** tab and try:

```
What risks did Apple mention regarding supply chain and tariffs?
Show me Apple's revenue trend
Why did Apple's gross margin change and what did management say?
```

---

## Example Questions by Type

**Qualitative** (vector search + citations)
```
What are the main risk factors for AAPL?
What did management say about AI investment strategy?
Describe Apple's geographic revenue segments
What did Apple mention about competition in their filings?
```

**Quantitative** (structured data + chart)
```
Show me Apple's revenue trend over 3 years
Plot EPS diluted over time
How did net income change quarter by quarter?
Chart Apple's R&D expense
```

**Hybrid** (both — most impressive)
```
Why did Apple's gross margin change and what did management say about it?
How did revenue grow and what factors drove the increase?
What was net income trend and what did management attribute it to?
```

---

## Limitations & Known Issues

- **Regex extraction accuracy**: Financial metrics are extracted via regex from messy HTML. Some values may be incorrect — the sanity range filter catches most outliers but isn't perfect. For production use, replace with XBRL structured data parsing.
- **Earnings call transcripts**: Not included in v1 (SEC doesn't host these). Future work: scrape from Motley Fool / Seeking Alpha.
- **Single company per session**: The router defaults to one active ticker. Multi-company comparative analysis ("Compare Apple vs Microsoft margins") is not yet supported.
- **Fiscal year offsets**: Apple's fiscal year ends in September. The period labeling logic handles this but may be off by one quarter for edge cases.

---

## Future Improvements

- XBRL structured data parsing for precise financial figures
- Earnings call transcript ingestion
- Multi-company comparative analysis ("Compare AAPL vs MSFT gross margin")
- GraphRAG for multi-hop financial reasoning
- Self-RAG / CRAG for answer quality validation
- Export answers as PDF reports

---

## License

MIT License — free to use, modify, and distribute.

---

*Built with LangChain, ChromaDB, Groq, SEC EDGAR API, and Gradio.*
