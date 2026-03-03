"""
chunker.py
Splits FilingSection objects into smaller overlapping chunks for vector store ingestion.
Each chunk retains full metadata for citations.
"""

import re
from dataclasses import dataclass
from ingestion.pdf_parser import FilingSection


# ─── Data Structure for a single chunk ───────────────────────────────────────

@dataclass
class FilingChunk:
    # Content
    text: str
    chunk_index: int        # Which chunk within the section (0, 1, 2...)

    # Metadata for citations
    ticker: str
    form_type: str
    filing_date: str
    section_name: str
    source_file: str

    # Unique ID for vector store
    chunk_id: str           # e.g. "AAPL_10K_2025-10-31_MDA_0"

    def to_metadata(self) -> dict:
        """Return metadata dict for ChromaDB storage."""
        return {
            "ticker": self.ticker,
            "form_type": self.form_type,
            "filing_date": self.filing_date,
            "section_name": self.section_name,
            "source_file": self.source_file,
            "chunk_index": self.chunk_index,
            "chunk_id": self.chunk_id,
        }

    def to_citation(self) -> str:
        """Human-readable citation string for UI display."""
        return f"{self.ticker} | {self.form_type} | {self.filing_date} | {self.section_name}"

    def __repr__(self):
        return f"<FilingChunk [{self.chunk_id}] ({len(self.text)} chars)>"


# ─── Sections to skip entirely (not useful for RAG) ──────────────────────────

SKIP_SECTIONS = {"Header"}

# Sections that are mostly numbers — useful for structured store but not ideal
# for vector search. We keep them but give them lower priority.
NUMBER_HEAVY_SECTIONS = {"Balance Sheet", "Income Statement", "Cash Flow", "Financial Statements"}


def is_xbrl_noise(text: str) -> bool:
    """Detect if a chunk is mostly XBRL/XML metadata noise."""
    xbrl_patterns = [
        r'http://fasb\.org',
        r'http://xbrl\.',
        r'us-gaap/',
        r'xmlns:',
        r'<[a-z]+:[a-z]+',
    ]
    matches = sum(1 for p in xbrl_patterns if re.search(p, text))
    return matches >= 2


def clean_section_text(text: str) -> str:
    """Additional cleaning specific to chunking — remove XBRL artifacts."""
    # Remove lines that look like XBRL namespaces
    lines = text.split('\n')
    cleaned = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Skip XBRL/namespace lines
        if re.search(r'http://[a-z]+\.org|xmlns:|us-gaap/|http://fasb', line):
            continue
        # Skip lines that are just numbers or single characters
        if re.match(r'^[\d\s\.\,\-\$\%]+$', line) and len(line) < 10:
            continue
        cleaned.append(line)
    return '\n'.join(cleaned)


def split_into_chunks(
    text: str,
    chunk_size: int = 800,
    overlap: int = 150
) -> list[str]:
    """
    Split text into overlapping chunks by word count.

    Args:
        text: Full section text
        chunk_size: Target words per chunk
        overlap: Words to repeat between consecutive chunks (context continuity)

    Returns:
        List of text chunks
    """
    words = text.split()

    if len(words) <= chunk_size:
        # Section is small enough to be a single chunk
        return [text]

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk_text = ' '.join(chunk_words)

        # Only add if chunk has meaningful content
        if len(chunk_text.strip()) > 100:
            chunks.append(chunk_text)

        # Move forward by chunk_size minus overlap
        start += chunk_size - overlap

        # Avoid infinite loop on very small remaining text
        if end == len(words):
            break

    return chunks


def chunk_section(section: FilingSection, chunk_size: int = 800, overlap: int = 150) -> list[FilingChunk]:
    """
    Convert a single FilingSection into a list of FilingChunks.

    Args:
        section: FilingSection from pdf_parser
        chunk_size: Target words per chunk
        overlap: Overlap words between chunks

    Returns:
        List of FilingChunk objects
    """
    # Skip noise sections
    if section.section_name in SKIP_SECTIONS:
        return []

    # Clean the text
    cleaned_text = clean_section_text(section.content)

    # Skip if mostly XBRL noise
    if is_xbrl_noise(cleaned_text):
        return []

    # Skip if too short after cleaning
    if len(cleaned_text.strip()) < 100:
        return []

    # Split into chunks
    raw_chunks = split_into_chunks(cleaned_text, chunk_size, overlap)

    # Build FilingChunk objects
    result = []
    section_key = section.section_name.replace(" ", "").replace("&", "")

    for i, chunk_text in enumerate(raw_chunks):
        chunk_id = f"{section.ticker}_{section.form_type}_{section.filing_date}_{section_key}_{i}"

        result.append(FilingChunk(
            text=chunk_text,
            chunk_index=i,
            ticker=section.ticker,
            form_type=section.form_type,
            filing_date=section.filing_date,
            section_name=section.section_name,
            source_file=section.source_file,
            chunk_id=chunk_id
        ))

    return result


def chunk_all_sections(
    sections: list[FilingSection],
    chunk_size: int = 800,
    overlap: int = 150
) -> list[FilingChunk]:
    """
    Chunk all sections from all filings into RAG-ready chunks.

    Args:
        sections: All FilingSection objects from pdf_parser
        chunk_size: Words per chunk
        overlap: Overlap words between chunks

    Returns:
        Flat list of all FilingChunk objects
    """
    all_chunks = []
    skipped = 0

    for section in sections:
        chunks = chunk_section(section, chunk_size, overlap)
        if chunks:
            all_chunks.extend(chunks)
        else:
            skipped += 1

    print(f"[CHUNKER] Total chunks created : {len(all_chunks)}")
    print(f"[CHUNKER] Sections skipped     : {skipped}")
    print(f"[CHUNKER] Avg chunk size       : ~{chunk_size} words")

    return all_chunks


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from ingestion.edgar_fetcher import fetch_company_filings
    from ingestion.pdf_parser import parse_all_filings

    # Load already-downloaded filings
    filings = fetch_company_filings("AAPL", ["10-K", "10-Q"], count_per_type=4)
    sections = parse_all_filings(filings)

    # Chunk everything
    chunks = chunk_all_sections(sections)

    # Preview
    print("\n── Chunk Preview ──")
    for chunk in chunks[:3]:
        print(f"\n{chunk}")
        print(f"Citation : {chunk.to_citation()}")
        print(f"Preview  : {chunk.text[:200]}...")

    # Show distribution by section
    print("\n── Chunk Distribution by Section ──")
    from collections import Counter
    section_counts = Counter(c.section_name for c in chunks)
    for section, count in section_counts.most_common():
        print(f"  {section:<30} {count} chunks")
