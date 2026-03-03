"""
pdf_parser.py
Extracts clean text from SEC EDGAR HTML filings and splits into named sections.
Handles 10-K and 10-Q HTML documents.
"""

import re
from pathlib import Path
from bs4 import BeautifulSoup
from dataclasses import dataclass


# ─── Data Structure for a parsed section ─────────────────────────────────────

@dataclass
class FilingSection:
    ticker: str
    form_type: str
    filing_date: str
    section_name: str
    content: str
    source_file: str

    def __repr__(self):
        return f"<FilingSection [{self.ticker} | {self.form_type} | {self.filing_date} | {self.section_name}] ({len(self.content)} chars)>"


# ─── Section keywords to look for in filings ─────────────────────────────────
# SEC filings follow a standard structure — these are the key sections we care about

SECTION_PATTERNS = {
    "Business Overview":        [r"item\s*1[\.\s]*business", r"overview of business"],
    "Risk Factors":             [r"item\s*1a[\.\s]*risk factors", r"risk factors"],
    "MD&A":                     [r"item\s*7[\.\s]*management", r"management.{0,10}discussion", r"md&a"],
    "Quantitative Disclosures": [r"item\s*7a", r"quantitative.*qualitative.*market risk"],
    "Financial Statements":     [r"item\s*8[\.\s]*financial statements", r"consolidated statements"],
    "Income Statement":         [r"consolidated statements? of operations", r"consolidated statements? of income"],
    "Balance Sheet":            [r"consolidated balance sheet"],
    "Cash Flow":                [r"consolidated statements? of cash flow"],
    "Notes to Financials":      [r"notes to consolidated financial"],
    "Earnings Per Share":       [r"earnings per share", r"net income per share"],
    "Segment Information":      [r"segment information", r"reportable segment"],
    "Liquidity":                [r"liquidity and capital resources"],
    "Forward Looking":          [r"forward.looking statements", r"cautionary"],
}


def clean_text(text: str) -> str:
    """Remove excessive whitespace, special chars, and boilerplate noise."""
    # Remove excessive newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Remove excessive spaces
    text = re.sub(r' {2,}', ' ', text)
    # Remove non-printable characters
    text = re.sub(r'[^\x20-\x7E\n]', ' ', text)
    # Remove very short lines (table borders, page numbers etc.)
    lines = [line.strip() for line in text.split('\n')]
    lines = [line for line in lines if len(line) > 3]
    return '\n'.join(lines).strip()


def extract_text_from_html(file_path: Path) -> str:
    """
    Extract all visible text from an SEC HTML filing.
    Removes scripts, styles, and hidden elements.
    """
    with open(file_path, 'rb') as f:
        raw = f.read()

    soup = BeautifulSoup(raw, 'html.parser')

    # Remove noise tags
    for tag in soup(['script', 'style', 'meta', 'link', 'header', 'footer', 'nav']):
        tag.decompose()

    # Get text with newlines between block elements
    text = soup.get_text(separator='\n')
    return clean_text(text)


def detect_sections(full_text: str) -> dict[str, str]:
    """
    Split the full filing text into named sections using regex patterns.
    Returns a dict of {section_name: section_content}.
    """
    lines = full_text.split('\n')
    sections = {}
    current_section = "Header"
    current_content = []

    for line in lines:
        line_lower = line.lower().strip()
        matched_section = None

        # Check if this line matches any known section header
        for section_name, patterns in SECTION_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, line_lower):
                    matched_section = section_name
                    break
            if matched_section:
                break

        if matched_section and matched_section != current_section:
            # Save the previous section if it has meaningful content
            content = '\n'.join(current_content).strip()
            if len(content) > 200:  # Skip tiny/empty sections
                sections[current_section] = content
            # Start new section
            current_section = matched_section
            current_content = [line]
        else:
            current_content.append(line)

    # Save the last section
    content = '\n'.join(current_content).strip()
    if len(content) > 200:
        sections[current_section] = content

    return sections


def parse_filing(filing: dict) -> list[FilingSection]:
    """
    Parse a single filing dict (from edgar_fetcher) into a list of FilingSections.
    Each section becomes a separate document for RAG chunking.

    Args:
        filing: dict with keys: ticker, form_type, filing_date, local_path

    Returns:
        List of FilingSection objects
    """
    file_path = Path(filing["local_path"])

    if not file_path.exists():
        print(f"[PARSER] File not found: {file_path}")
        return []

    print(f"[PARSER] Parsing: {file_path.name}")

    # Step 1: Extract raw text
    full_text = extract_text_from_html(file_path)
    print(f"[PARSER] Extracted {len(full_text):,} characters")

    # Step 2: Split into sections
    sections = detect_sections(full_text)
    print(f"[PARSER] Found {len(sections)} sections: {list(sections.keys())}")

    # Step 3: Build FilingSection objects
    result = []
    for section_name, content in sections.items():
        result.append(FilingSection(
            ticker=filing.get("ticker", "UNKNOWN"),
            form_type=filing.get("form_type", "UNKNOWN"),
            filing_date=filing.get("filing_date", "UNKNOWN"),
            section_name=section_name,
            content=content,
            source_file=file_path.name
        ))

    return result


def parse_all_filings(filings: list[dict]) -> list[FilingSection]:
    """
    Parse all filings returned by edgar_fetcher.fetch_company_filings().
    Returns a flat list of all sections across all filings.

    Args:
        filings: List of filing dicts from edgar_fetcher

    Returns:
        List of FilingSection objects across all filings
    """
    all_sections = []

    for filing in filings:
        sections = parse_filing(filing)
        all_sections.extend(sections)
        print(f"[PARSER] {filing['form_type']} {filing['filing_date']} → {len(sections)} sections\n")

    print(f"[PARSER] Total sections parsed: {len(all_sections)}")
    return all_sections


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from ingestion.edgar_fetcher import fetch_company_filings

    # Use already-downloaded filings (won't re-download)
    filings = fetch_company_filings(
        ticker="AAPL",
        form_types=["10-K", "10-Q"],
        count_per_type=4
    )

    # Parse all filings into sections
    all_sections = parse_all_filings(filings)

    # Preview
    print("\n── Section Preview ──")
    for section in all_sections[:5]:
        print(f"\n{section}")
        print(f"Preview: {section.content[:200]}...")
