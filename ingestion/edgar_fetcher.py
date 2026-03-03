"""
edgar_fetcher.py
Fetches 10-K and 10-Q filings from SEC EDGAR for a given company.
"""

import requests
import os
import time
from pathlib import Path

# SEC EDGAR requires a User-Agent header — your name + email
HEADERS = {
    "User-Agent": "FinancialRAG Project contact@example.com"
}

BASE_URL = "https://data.sec.gov"
RAW_DATA_DIR = Path("data/raw")
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_cik(ticker: str) -> str:
    """
    Convert a stock ticker (e.g. 'AAPL') to SEC CIK number.
    CIK is the unique company ID used by EDGAR.
    """
    url = "https://efts.sec.gov/LATEST/search-index?q=%22{}%22&dateRange=custom&startdt=2000-01-01&enddt=2025-01-01&forms=10-K".format(ticker)
    
    # Use the company tickers JSON — faster and more reliable
    tickers_url = "https://www.sec.gov/files/company_tickers.json"
    response = requests.get(tickers_url, headers=HEADERS)
    response.raise_for_status()
    
    data = response.json()
    
    for entry in data.values():
        if entry["ticker"].upper() == ticker.upper():
            # CIK must be zero-padded to 10 digits
            cik = str(entry["cik_str"]).zfill(10)
            print(f"[EDGAR] Found CIK for {ticker.upper()}: {cik}")
            return cik
    
    raise ValueError(f"Ticker '{ticker}' not found in SEC EDGAR.")


def get_filings_metadata(cik: str, form_type: str = "10-K", count: int = 5) -> list[dict]:
    """
    Get metadata (accession numbers, dates) for recent filings of a given type.
    form_type: '10-K' for annual, '10-Q' for quarterly
    count: how many recent filings to fetch
    """
    url = f"{BASE_URL}/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type={form_type}&dateb=&owner=include&count={count}&search_text=&output=atom"
    
    # Use submissions endpoint instead — more reliable JSON response
    submissions_url = f"{BASE_URL}/submissions/CIK{cik}.json"
    response = requests.get(submissions_url, headers=HEADERS)
    response.raise_for_status()
    
    data = response.json()
    filings = data.get("filings", {}).get("recent", {})
    
    forms = filings.get("form", [])
    accession_numbers = filings.get("accessionNumber", [])
    filing_dates = filings.get("filingDate", [])
    primary_docs = filings.get("primaryDocument", [])
    
    results = []
    for i, form in enumerate(forms):
        if form == form_type:
            results.append({
                "form_type": form,
                "accession_number": accession_numbers[i],
                "filing_date": filing_dates[i],
                "primary_document": primary_docs[i],
                "cik": cik
            })
            if len(results) >= count:
                break
    
    print(f"[EDGAR] Found {len(results)} {form_type} filings for CIK {cik}")
    return results


def download_filing(filing: dict, ticker: str, max_retries: int = 3) -> Path | None:
    """
    Download the actual filing document (HTML or PDF) and save it locally.
    Returns the local file path. Retries on network errors.
    """
    cik = filing["cik"]
    accession = filing["accession_number"].replace("-", "")
    primary_doc = filing["primary_document"]
    filing_date = filing["filing_date"]
    form_type = filing["form_type"].replace("-", "")
    
    # Construct the document URL
    doc_url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession}/{primary_doc}"
    
    # Create a clean filename
    filename = f"{ticker.upper()}_{form_type}_{filing_date}_{accession[:8]}.html"
    save_path = RAW_DATA_DIR / ticker.upper() / filename
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Skip if already downloaded
    if save_path.exists():
        print(f"[EDGAR] Already exists, skipping: {filename}")
        return save_path
    
    # Retry loop
    for attempt in range(1, max_retries + 1):
        try:
            print(f"[EDGAR] Downloading (attempt {attempt}/{max_retries}): {filename}")
            
            # Stream=True handles large files and prevents IncompleteRead
            response = requests.get(doc_url, headers=HEADERS, stream=True, timeout=30)
            
            if response.status_code == 200:
                # Write in chunks to avoid memory issues and connection drops
                with open(save_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                print(f"[EDGAR] Saved to: {save_path}")
                time.sleep(0.5)  # Be polite to SEC servers
                return save_path
            
            elif response.status_code == 503:
                print(f"[EDGAR] Server busy (503), waiting 5s before retry...")
                time.sleep(5)
            
            else:
                print(f"[EDGAR] Failed: HTTP {response.status_code} — skipping {filename}")
                return None
        
        except Exception as e:
            print(f"[EDGAR] Network error on attempt {attempt}: {e}")
            if attempt < max_retries:
                wait = attempt * 3  # Wait 3s, 6s, 9s between retries
                print(f"[EDGAR] Retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"[EDGAR] All retries failed for {filename}, skipping.")
                return None
    
    return None


def fetch_company_filings(
    ticker: str,
    form_types: list[str] = ["10-K", "10-Q"],
    count_per_type: int = 4
) -> list[dict]:
    """
    Main function — fetches all filings for a company.
    Returns a list of dicts with filing metadata + local file path.
    
    Args:
        ticker: Stock ticker e.g. 'AAPL', 'MSFT'
        form_types: List of form types to fetch
        count_per_type: How many of each type to fetch (4 = ~1 year of 10-Qs)
    
    Returns:
        List of filing dicts with local_path added
    """
    print(f"\n{'='*50}")
    print(f"Fetching filings for: {ticker.upper()}")
    print(f"Form types: {form_types} | Count per type: {count_per_type}")
    print(f"{'='*50}")
    
    cik = get_cik(ticker)
    all_filings = []
    
    for form_type in form_types:
        filings = get_filings_metadata(cik, form_type, count_per_type)
        
        for filing in filings:
            local_path = download_filing(filing, ticker)
            if local_path:
                filing["local_path"] = str(local_path)
                filing["ticker"] = ticker.upper()
                all_filings.append(filing)
    
    print(f"\n[EDGAR] Total filings downloaded: {len(all_filings)}")
    return all_filings


# ─── Quick Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Test with Apple — fetches 4 annual + 4 quarterly filings
    filings = fetch_company_filings(
        ticker="AAPL",
        form_types=["10-K", "10-Q"],
        count_per_type=4
    )
    
    print("\n── Downloaded Filings ──")
    for f in filings:
        print(f"  {f['form_type']} | {f['filing_date']} | {f['local_path']}")