#!/usr/bin/env python3
"""
Script to download PDFs of all papers that cite a given paper.

Usage:
    python download_citing_papers.py --title "Paper Title" --url "https://scholar.google.com/..."
    python download_citing_papers.py --title "Paper Title" --url "https://scholar.google.com/..." --output-dir "./pdfs"
"""

import argparse
import os
import re
import random
import time
import requests
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException
from typing import List, Tuple, Optional
from urllib.parse import urljoin, urlparse, parse_qs
import json
from xml.etree import ElementTree as ET

# Try to import scholarly - optional dependency
try:
    from scholarly import scholarly
    SCHOLARLY_AVAILABLE = True
except ImportError:
    SCHOLARLY_AVAILABLE = False
    print("[INFO] scholarly library not installed. Install with: pip install scholarly")
    print("[INFO] Will use Selenium-based extraction instead.")

# Reuse the driver and CAPTCHA handling from the existing codebase
global_driver = None

def get_driver():
    """Get or create a Selenium WebDriver instance."""
    global global_driver
    if global_driver is None:
        options = webdriver.ChromeOptions()
        # Uncomment the next line if you want to run headless (no browser window)
        # options.add_argument('--headless')
        global_driver = webdriver.Chrome(options=options)
        # Set page load timeout to prevent hanging
        global_driver.set_page_load_timeout(30)  # 30 seconds max for page load
        print("[INFO] Browser opened. You can solve CAPTCHAs (if prompted) in the browser window.")
        print("[INFO] KEEP THE POP-UP BROWSER OPEN until the download is complete.")
    return global_driver

def wait_for_captcha(driver):
    """Wait for user to solve CAPTCHA if present."""
    page_source = driver.page_source
    if 'CAPTCHA' in page_source or 'not a robot' in page_source:
        print("\n" + "=" * 60)
        print("CAPTCHA DETECTED! Please solve it in the browser.")
        print("Waiting for the page to update...")
        print("=" * 60)
        while True:
            time.sleep(5)
            try:
                page_source = driver.page_source
            except Exception:
                continue
            if 'CAPTCHA' not in page_source and 'not a robot' not in page_source:
                break
    return

def sanitize_filename(filename: str) -> str:
    """Sanitize a filename to remove invalid characters."""
    # Remove invalid characters for filenames
    filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
    # Remove leading/trailing spaces and dots
    filename = filename.strip(' .')
    # Limit length
    if len(filename) > 200:
        filename = filename[:200]
    return filename

def sanitize_folder_name(name: str, max_length: int = 50) -> str:
    """Sanitize a folder name from paper title."""
    # Remove invalid characters for folder names
    name = re.sub(r'[<>:"/\\|?*]', '_', name)
    # Replace spaces with underscores
    name = re.sub(r'\s+', '_', name)
    # Remove leading/trailing spaces, dots, and underscores
    name = name.strip(' ._')
    # Limit length
    if len(name) > max_length:
        name = name[:max_length].rstrip('_')
    return name

def normalize_scholar_url(url: str) -> str:
    """
    Normalize a Google Scholar URL to the citation page format.
    Handles both direct citation URLs and paper URLs.
    """
    
    # If it's already a citation URL, return as is
    if 'cites=' in url:
        # Ensure it's a full URL
        if not url.startswith('http'):
            url = 'https://scholar.google.com' + url
        return url
    
    # If it's a paper URL, try to extract citation ID
    # Format: https://scholar.google.com/citations?view_op=view_citation&hl=en&user=...&citation_for_view=...
    parsed = urlparse(url)
    query_params = parse_qs(parsed.query)
    
    # Try to get citation ID from various URL formats
    if 'citation_for_view' in query_params:
        # This is a paper detail page, we need to navigate to citations
        # For now, return the URL as-is and let the user provide the citation URL
        print("[INFO] Please provide the citation page URL (with 'cites=' parameter)")
        print("[INFO] You can find it by clicking 'Cited by X' on the paper's Google Scholar page")
        return url
    
    # If we can't determine, return as-is
    return url

def extract_citing_papers_with_scholarly(scholar_url: str, paper_title: str) -> List[Tuple[str, str, Optional[str], Optional[str]]]:
    """
    Extract citing papers using the scholarly library (more reliable, less blocking).
    
    Returns:
        List of tuples: (paper_title, paper_url, pdf_url, citation_id)
    """
    if not SCHOLARLY_AVAILABLE:
        return []
    
    citing_papers = []
    
    try:
        # Extract citation ID from URL
        # Format: https://scholar.google.com/scholar?cites=15996277939479053685
        cites_match = re.search(r'cites=(\d+)', scholar_url)
        if not cites_match:
            print("[WARNING] Could not extract citation ID from URL for scholarly")
            return []
        
        citation_id = cites_match.group(1)
        print(f"[INFO] Using scholarly library to get citing papers (citation ID: {citation_id})...")
        
        # Search for the paper to get its publication object
        # We'll search by title first (scholarly needs a publication object for citedby)
        print(f"  Searching for paper: {paper_title[:60]}...")
        search_query = scholarly.search_pubs(paper_title)
        
        # Try to find the matching publication
        publication = None
        max_search = 10  # Search more results to find the match
        for i, pub in enumerate(search_query):
            if i >= max_search:
                break
            # Check if this publication matches (by title similarity)
            pub_title = pub.get('bib', {}).get('title', '').lower()
            title_lower = paper_title.lower()
            
            # More flexible matching
            if (title_lower[:50] in pub_title or 
                pub_title[:50] in title_lower or
                any(word in pub_title for word in title_lower.split()[:3] if len(word) > 4)):
                publication = pub
                print(f"  Found matching publication: {pub.get('bib', {}).get('title', 'Unknown')[:60]}")
                break
        
        if not publication:
            print(f"  [WARNING] Could not find publication in scholarly search results.")
            print(f"  [INFO] Falling back to Selenium-based extraction")
            return []
        
        # Fill publication details to get citation information
        print(f"  Filling publication details...")
        publication = scholarly.fill(publication)
        
        # Check if publication has citation info
        if 'cites_id' not in publication and 'num_citations' not in publication:
            print(f"  [WARNING] Publication doesn't have citation information")
            print(f"  [INFO] Falling back to Selenium-based extraction")
            return []
        
        # Get all papers that cited this publication
        print(f"  Getting citing papers using scholarly.citedby()...")
        citing_iter = scholarly.citedby(publication)
        
        count = 0
        for citing_pub in citing_iter:
            count += 1
            if count % 10 == 0:
                print(f"  Processed {count} citing papers...")
            
            # Extract information from citing paper
            bib = citing_pub.get('bib', {})
            title = bib.get('title', 'Unknown Title')
            
            # Get URL (eprint_url, pub_url, or citation link)
            paper_url = None
            if 'eprint_url' in citing_pub:
                paper_url = citing_pub['eprint_url']
            elif 'pub_url' in citing_pub:
                paper_url = citing_pub['pub_url']
            elif 'author_pub_id' in citing_pub:
                # Construct Google Scholar URL
                try:
                    author_id, pub_id = citing_pub['author_pub_id'].split(':')
                    paper_url = f"https://scholar.google.com/citations?view_op=view_citation&hl=en&user={author_id}&citation_for_view={author_id}:{pub_id}"
                except:
                    pass
            
            # Get PDF URL if available
            pdf_url = None
            if 'eprint_url' in citing_pub:
                pdf_url = citing_pub['eprint_url']
                # Convert arXiv abstract to PDF if needed
                if 'arxiv.org/abs' in pdf_url:
                    pdf_url = pdf_url.replace('/abs/', '/pdf/') + '.pdf'
            
            # Get citation ID for BibTeX (if needed later)
            citation_id = citing_pub.get('author_pub_id')
            
            citing_papers.append((title, paper_url, pdf_url, citation_id))
            
            # Rate limiting - scholarly handles some of this, but add small delay
            time.sleep(random.uniform(0.5, 1.0))
        
        print(f"  [SUCCESS] Found {len(citing_papers)} citing papers using scholarly")
        return citing_papers
        
    except Exception as e:
        print(f"  [ERROR] Error using scholarly library: {e}")
        import traceback
        traceback.print_exc()
        print(f"  [INFO] Falling back to Selenium-based extraction")
        return []

def extract_citing_papers_with_links(paper_url: str) -> List[Tuple[str, str, Optional[str], Optional[str]]]:
    """
    Extract citing papers with their titles, Google Scholar links, PDF links, and citation IDs.
    Uses Selenium + BeautifulSoup (fallback method).
    
    Returns:
        List of tuples: (paper_title, paper_url, pdf_url, citation_id)
    """
    # Normalize URL
    paper_url = normalize_scholar_url(paper_url)
    
    citing_papers = []
    driver = get_driver()
    # Longer initial delay
    initial_delay = random.uniform(2, 4)
    print(f"Initial delay: {initial_delay:.1f}s to avoid rate limiting...")
    time.sleep(initial_delay)
    
    driver.get(paper_url)
    wait_for_captcha(driver)
    
    soup = BeautifulSoup(driver.page_source, 'html.parser')
    
    # Check for blocking and rate limiting
    page_text = soup.text.lower()
    blocking_indicators = [
        'access denied', 'forbidden', '429', 'too many requests',
        'unusual traffic', 'automated queries', 'robot', 'captcha',
        'sorry, we can\'t verify', 'our systems have detected',
        'error 404', '404 not found', 'page not found'
    ]
    
    for indicator in blocking_indicators:
        if indicator in page_text:
            print(f'\n[WARNING!] Blocking detected: "{indicator}"')
            print('[WARNING!] Google Scholar may be rate-limiting or blocking requests.')
            print('[WARNING!] Consider:')
            print('  - Waiting 10-30 minutes before retrying')
            print('  - Using a VPN or different IP')
            print('  - Reducing the number of requests')
            return []
    
    # Extract papers from current page
    citing_papers += extract_papers_from_page(soup)
    
    # Navigate through pages
    current_page = 1
    max_pages = 100  # Safety limit
    
    while current_page < max_pages:
        navigation_buttons = soup.find_all('a', class_='gs_nma')
        next_button = None
        
        for nav in navigation_buttons:
            page_number_str = nav.text
            if page_number_str and page_number_str.isnumeric() and int(page_number_str) == current_page + 1:
                next_button = nav
                break
        
        if next_button is None:
            break
        
        current_page += 1
        next_url = 'https://scholar.google.com' + next_button['href']
        print(f"Navigating to page {current_page}...")
        
        # Longer delay between pages to avoid rate limiting
        delay = random.uniform(3, 6)  # Increased from 1-3 to 3-6 seconds
        print(f"  Waiting {delay:.1f}s to avoid rate limiting...")
        time.sleep(delay)
        
        driver.get(next_url)
        wait_for_captcha(driver)
        soup = BeautifulSoup(driver.page_source, 'html.parser')
        
        # Check for blocking on each page
        page_text = soup.text.lower()
        if any(indicator in page_text for indicator in ['access denied', 'forbidden', '429', 'too many requests', 'unusual traffic']):
            print(f'\n[WARNING!] Blocked on page {current_page}. Stopping extraction.')
            break
        
        citing_papers += extract_papers_from_page(soup)
    
    return citing_papers

def extract_papers_from_page(soup: BeautifulSoup) -> List[Tuple[str, str, Optional[str], Optional[str]]]:
    """Extract paper information from a single page of Google Scholar results.
    
    Returns:
        List of tuples: (paper_title, paper_url, pdf_url, citation_id)
    """
    papers = []
    
    for result in soup.find_all('div', class_='gs_ri'):
        title_tag = result.find('h3', class_='gs_rt')
        if not title_tag:
            continue
        
        # Extract citation ID from the result (for BibTeX extraction)
        citation_id = None
        # Look for "Cite" link which contains citation information
        cite_links = result.find_all('a', href=True)
        for link in cite_links:
            href = link.get('href', '')
            link_text = link.get_text().strip().lower()
            
            # Check if this is a cite link
            if 'cite' in link_text or 'cites=' in href or 'citation_for_view=' in href:
                # Extract citation ID from URL
                # Pattern 1: cites=ID
                match = re.search(r'cites=(\d+)', href)
                if match:
                    citation_id = match.group(1)
                    break
                # Pattern 2: citation_for_view=USER_ID:CITATION_ID
                match = re.search(r'citation_for_view=([^:]+):([^&]+)', href)
                if match:
                    citation_id = f"{match.group(1)}:{match.group(2)}"
                    break
                # Pattern 3: Just citation_for_view=ID
                match = re.search(r'citation_for_view=([^&]+)', href)
                if match:
                    citation_id = match.group(1)
                    break
        
        # Extract title
        title_link = title_tag.find('a')
        if title_link:
            paper_title = title_link.get_text().strip()
            paper_title = paper_title.replace('[HTML]', '').replace('[PDF]', '').strip()
            paper_url = title_link.get('href', '')
            
            # Make absolute URL if relative
            if paper_url and not paper_url.startswith('http'):
                paper_url = 'https://scholar.google.com' + paper_url
        else:
            paper_title = title_tag.get_text().strip()
            paper_title = paper_title.replace('[HTML]', '').replace('[PDF]', '').strip()
            paper_url = ''
        
        # Look for PDF link in the result
        pdf_url = None
        
        # Method 1: Check for PDF in the citation info area (gs_ggs) - this is usually the most reliable
        citation_info = result.find('div', class_='gs_ggs')
        if citation_info:
            pdf_link = citation_info.find('a', href=True)
            if pdf_link:
                href = pdf_link.get('href', '')
                if href:
                    if href.startswith('http'):
                        pdf_url = href
                    else:
                        pdf_url = urljoin('https://scholar.google.com', href)
        
        # Method 2: Check all links in the result for PDF indicators
        if not pdf_url:
            pdf_links = result.find_all('a', href=True)
            for link in pdf_links:
                href = link.get('href', '')
                link_text = link.get_text().strip()
                
                # Direct PDF link
                if href.endswith('.pdf'):
                    if href.startswith('http'):
                        pdf_url = href
                    else:
                        pdf_url = urljoin('https://scholar.google.com', href)
                    break
                
                # Check for PDF indicator in text or URL
                if '[PDF]' in link_text or ('pdf' in link_text.lower() and 'download' in link_text.lower()):
                    if href.startswith('http'):
                        pdf_url = href
                    else:
                        pdf_url = urljoin('https://scholar.google.com', href)
                    break
                
                # Check URL for PDF indicators
                if 'pdf' in href.lower() and ('download' in href.lower() or 'file' in href.lower()):
                    if href.startswith('http'):
                        pdf_url = href
                    else:
                        pdf_url = urljoin('https://scholar.google.com', href)
                    break
        
        papers.append((paper_title, paper_url, pdf_url, citation_id))
    
    return papers

def get_arxiv_pdf_url(arxiv_url: str) -> Optional[str]:
    """
    Convert an arXiv abstract page URL to its PDF URL.
    Example: https://arxiv.org/abs/1234.5678 -> https://arxiv.org/pdf/1234.5678.pdf
    """
    # Handle different arXiv URL formats
    arxiv_patterns = [
        r'arxiv\.org/abs/(\d+\.\d+)',  # https://arxiv.org/abs/1234.5678
        r'arxiv\.org/pdf/(\d+\.\d+)',  # Already a PDF URL
    ]
    
    for pattern in arxiv_patterns:
        match = re.search(pattern, arxiv_url)
        if match:
            arxiv_id = match.group(1)
            # Return PDF URL
            return f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    
    return None

def get_cvf_pdf_url(cvf_url: str) -> Optional[str]:
    """
    Convert a CVF/OpenAccess HTML page URL to its PDF URL.
    Example: http://openaccess.thecvf.com/content/CVPR2024/html/Li_Paper_CVPR_2024_paper.html
    -> http://openaccess.thecvf.com/content/CVPR2024/papers/Li_Paper_CVPR_2024_paper.pdf
    """
    # Pattern: openaccess.thecvf.com/content/CONFERENCE/html/PAPER_NAME.html
    # Convert to: openaccess.thecvf.com/content/CONFERENCE/papers/PAPER_NAME.pdf
    pattern = r'openaccess\.thecvf\.com/content/([^/]+)/html/([^/]+)\.html'
    match = re.search(pattern, cvf_url)
    if match:
        conference = match.group(1)
        paper_name = match.group(2)
        pdf_url = f"http://openaccess.thecvf.com/content/{conference}/papers/{paper_name}.pdf"
        return pdf_url
    return None

def get_bibtex_from_scholar(citation_id: str, paper_title: str) -> Optional[str]:
    """
    Get BibTeX entry from Google Scholar using citation ID.
    
    Args:
        citation_id: Google Scholar citation ID (can be "USER_ID:CITATION_ID" or just "CITATION_ID")
        paper_title: Paper title (used as fallback key)
    
    Returns:
        BibTeX entry as string, or None if not found
    """
    if not citation_id:
        return None
    
    try:
        driver = get_driver()
        
        # Handle different citation ID formats
        if ':' in citation_id:
            # Format: USER_ID:CITATION_ID
            user_id, cite_id = citation_id.split(':', 1)
            cite_url = f"https://scholar.google.com/citations?view_op=view_citation&hl=en&user={user_id}&citation_for_view={user_id}:{cite_id}"
        else:
            # Try direct citation URL
            cite_url = f"https://scholar.google.com/scholar?q=info:{citation_id}:scholar.google.com/&output=cite&hl=en"
        
        # Longer delay for BibTeX requests to avoid rate limiting
        # Check if slow_mode is available (passed via global or context)
        delay = random.uniform(2, 4)  # Increased delay
        time.sleep(delay)
        
        try:
            driver.set_page_load_timeout(20)
            driver.get(cite_url)
        except TimeoutException:
            print(f"  [WARNING] Timeout loading citation page")
            return None
        
        # Check for 404 or blocking BEFORE waiting for CAPTCHA
        page_source_check = driver.page_source
        page_text_lower = page_source_check.lower()
        
        # Check for 404 errors specifically
        if '404' in page_text_lower or 'not found on this server' in page_text_lower or 'that\'s an error' in page_text_lower:
            print(f"  [WARNING] 404 error - Google Scholar blocking BibTeX requests")
            print(f"  [INFO] Will use fallback BibTeX instead")
            return None
        
        # Check for other blocking indicators
        blocking_indicators = ['access denied', 'forbidden', '429', 'too many requests', 'unusual traffic']
        if any(indicator in page_text_lower for indicator in blocking_indicators):
            print(f"  [WARNING] Blocked when getting BibTeX - skipping")
            return None
        
        wait_for_captcha(driver)
        time.sleep(1)  # Give page time to render
        
        soup = BeautifulSoup(driver.page_source, 'html.parser')
        
        # Method 1: Look for BibTeX in textarea (most common)
        bibtex_elements = soup.find_all('textarea')
        for elem in bibtex_elements:
            bibtex_text = elem.get_text().strip()
            if bibtex_text.startswith('@'):
                return bibtex_text
        
        # Method 2: Look for BibTeX in pre tags
        bibtex_elements = soup.find_all('pre')
        for elem in bibtex_elements:
            bibtex_text = elem.get_text().strip()
            if bibtex_text.startswith('@'):
                return bibtex_text
        
        # Method 3: Look for BibTeX in divs with specific classes
        bibtex_divs = soup.find_all('div', class_=re.compile(r'bibtex|citation', re.I))
        for div in bibtex_divs:
            text = div.get_text().strip()
            if text.startswith('@'):
                return text
        
        # Method 4: Search page source for BibTeX pattern
        page_source = driver.page_source
        # Look for @article{ or @inproceedings{ etc.
        bibtex_match = re.search(r'@\w+\{[^@]+?\}', page_source, re.DOTALL)
        if bibtex_match:
            bibtex_text = bibtex_match.group(0).strip()
            # Clean up HTML entities
            bibtex_text = bibtex_text.replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>')
            if bibtex_text.startswith('@'):
                return bibtex_text
    
    except Exception as e:
        print(f"  [WARNING] Error getting BibTeX for {paper_title[:50]}: {e}")
    
    return None

def generate_bibtex_fallback(paper_title: str, paper_url: str, authors: str = "") -> str:
    """
    Generate a basic BibTeX entry when we can't get it from Google Scholar.
    
    Args:
        paper_title: Title of the paper
        paper_url: URL of the paper
        authors: Authors (if available)
    
    Returns:
        Basic BibTeX entry
    """
    # Create a key from the title
    key = re.sub(r'[^a-zA-Z0-9]', '', paper_title[:50]).lower()
    if not key:
        key = "paper"
    
    # Extract year from URL if possible
    year_match = re.search(r'/(\d{4})/', paper_url)
    year = year_match.group(1) if year_match else "2024"
    
    bibtex = f"""@article{{{key},
    title = {{{paper_title}}},
    author = {{{authors if authors else "Unknown"}}},
    year = {{{year}}},
    url = {{{paper_url}}},
    note = {{Retrieved from Google Scholar}}
}}"""
    return bibtex

def get_neurips_pdf_url(neurips_url: str) -> Optional[str]:
    """
    Convert a NeurIPS abstract page URL to its PDF URL.
    Example: https://proceedings.neurips.cc/paper_files/paper/2022/hash/abc123-Abstract-Conference.html
    -> https://proceedings.neurips.cc/paper_files/paper/2022/file/abc123-Paper-Conference.pdf
    """
    # Pattern: proceedings.neurips.cc/paper_files/paper/YEAR/hash/HASH-Abstract-Conference.html
    # Convert to: proceedings.neurips.cc/paper_files/paper/YEAR/file/HASH-Paper-Conference.pdf
    pattern = r'proceedings\.neurips\.cc/paper_files/paper/(\d+)/hash/([^-]+)-Abstract-Conference\.html'
    match = re.search(pattern, neurips_url)
    if match:
        year = match.group(1)
        paper_hash = match.group(2)
        pdf_url = f"https://proceedings.neurips.cc/paper_files/paper/{year}/file/{paper_hash}-Paper-Conference.pdf"
        return pdf_url
    return None

def find_pdf_from_paper_page(paper_url: str) -> Optional[str]:
    """
    Try to find a PDF link from the paper's own page.
    This is a fallback if no PDF was found in the Google Scholar result.
    
    Handles special cases for:
    - arXiv (converts abs/ URLs to pdf/ URLs)
    - Other common paper sources
    """
    if not paper_url or not paper_url.startswith('http'):
        return None
    
    # Special handling for arXiv - direct URL conversion
    if 'arxiv.org' in paper_url:
        arxiv_pdf = get_arxiv_pdf_url(paper_url)
        if arxiv_pdf:
            print(f"  Found arXiv PDF: {arxiv_pdf}")
            return arxiv_pdf
    
    # Special handling for CVF/OpenAccess - direct URL conversion
    if 'openaccess.thecvf.com' in paper_url:
        cvf_pdf = get_cvf_pdf_url(paper_url)
        if cvf_pdf:
            print(f"  Found CVF PDF: {cvf_pdf}")
            return cvf_pdf
    
    # Special handling for NeurIPS - direct URL conversion
    if 'proceedings.neurips.cc' in paper_url:
        neurips_pdf = get_neurips_pdf_url(paper_url)
        if neurips_pdf:
            print(f"  Found NeurIPS PDF: {neurips_pdf}")
            return neurips_pdf
    
    # Special handling for IEEE - these pages can be slow or require authentication
    if 'ieee.org' in paper_url or 'ieeexplore.ieee.org' in paper_url:
        print(f"  [INFO] IEEE page detected - trying with shorter timeout (15s)")
        # IEEE papers often require institutional access or have complex page loads
        # Try to get PDF URL directly from URL pattern first
        # IEEE Open Access papers sometimes have direct PDF links
        if '/document/' in paper_url:
            # Try to construct potential PDF URL patterns
            doc_id = paper_url.split('/document/')[-1].rstrip('/')
            potential_pdf_urls = [
                f"https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber={doc_id}",
                f"https://ieeexplore.ieee.org/document/{doc_id}/pdf",
            ]
            # Quick test if any of these work (don't wait long)
            for pdf_test_url in potential_pdf_urls:
                try:
                    test_response = requests.get(pdf_test_url, timeout=5, allow_redirects=True)
                    if test_response.status_code == 200:
                        content_type = test_response.headers.get('Content-Type', '').lower()
                        if 'pdf' in content_type or test_response.content[:4] == b'%PDF':
                            print(f"  Found IEEE PDF via URL pattern: {pdf_test_url[:60]}...")
                            return pdf_test_url
                except:
                    continue
    
    # ACM Digital Library
    if 'dl.acm.org' in paper_url:
        # ACM papers have PDF links, but may require authentication
        print(f"  [INFO] ACM page detected - may require authentication")
        pass  # Continue to page scraping
    
    # Try to find PDF from the page content
    try:
        driver = get_driver()
        time.sleep(random.uniform(1, 2))
        
        # Shorter timeout for IEEE pages
        timeout = 15 if ('ieee.org' in paper_url or 'ieeexplore.ieee.org' in paper_url) else 30
        print(f"  Loading page (timeout: {timeout}s)...")
        try:
            driver.set_page_load_timeout(timeout)
            driver.get(paper_url)
        except TimeoutException:
            print(f"  [WARNING] Page load timeout after {timeout}s - stopping page load")
            print(f"  [INFO] This is common for IEEE/ACM pages that require authentication or have slow loading")
            # Stop page loading immediately
            try:
                driver.execute_script("window.stop();")
            except:
                pass
            # For IEEE pages, don't wait long - just return None quickly
            if 'ieee.org' in paper_url or 'ieeexplore.ieee.org' in paper_url:
                print(f"  [SKIP] IEEE page timeout - skipping to avoid getting stuck")
                return None
        
        wait_for_captcha(driver)
        
        # Give a moment for dynamic content to load (but not too long)
        # Shorter wait for IEEE pages
        wait_time = 1 if ('ieee.org' in paper_url or 'ieeexplore.ieee.org' in paper_url) else 2
        time.sleep(wait_time)
        
        soup = BeautifulSoup(driver.page_source, 'html.parser')
        
        # Method 1: Look for direct PDF links
        pdf_links = soup.find_all('a', href=True)
        for link in pdf_links:
            href = link.get('href', '')
            link_text = link.get_text().lower()
            
            # Direct PDF link
            if href.endswith('.pdf'):
                if href.startswith('http'):
                    print(f"  Found PDF link on page: {href[:80]}...")
                    return href
                else:
                    full_url = urljoin(paper_url, href)
                    print(f"  Found PDF link on page: {full_url[:80]}...")
                    return full_url
            
            # PDF indicator in text (common patterns)
            pdf_indicators = ['pdf', 'download pdf', 'full text pdf', 'get pdf']
            if any(indicator in link_text for indicator in pdf_indicators):
                if href.startswith('http'):
                    print(f"  Found PDF link via text: {href[:80]}...")
                    return href
                else:
                    full_url = urljoin(paper_url, href)
                    print(f"  Found PDF link via text: {full_url[:80]}...")
                    return full_url
        
        # Method 2: Check for common PDF link patterns in HTML
        # Look for buttons or divs with PDF-related classes/IDs
        pdf_elements = soup.find_all(['a', 'button'], 
                                     class_=re.compile(r'pdf|download', re.I),
                                     href=True)
        for elem in pdf_elements:
            href = elem.get('href', '')
            if href:
                if href.startswith('http'):
                    print(f"  Found PDF via class/ID: {href[:80]}...")
                    return href
                else:
                    full_url = urljoin(paper_url, href)
                    print(f"  Found PDF via class/ID: {full_url[:80]}...")
                    return full_url
        
        # Method 3: Check meta tags for PDF links
        meta_tags = soup.find_all('meta', property=True)
        for meta in meta_tags:
            content = meta.get('content', '')
            if 'pdf' in content.lower() and 'http' in content:
                print(f"  Found PDF via meta tag: {content[:80]}...")
                return content
        
        # Method 4: Look for PDF in data attributes or JavaScript variables
        # This is more advanced and might catch dynamically loaded PDFs
        page_text = driver.page_source
        pdf_url_patterns = [
            r'["\']([^"\']*\.pdf)["\']',  # Quoted PDF URLs
            r'(https?://[^\s"\'<>]+\.pdf)',  # Full PDF URLs
        ]
        
        for pattern in pdf_url_patterns:
            matches = re.findall(pattern, page_text)
            for match in matches:
                if match.startswith('http'):
                    # Verify it's not just a random string
                    if 'pdf' in match.lower() or match.endswith('.pdf'):
                        print(f"  Found PDF via pattern matching: {match[:80]}...")
                        return match
        
    except Exception as e:
        print(f"  [WARNING] Error finding PDF from paper page {paper_url}: {e}")
    
    return None

def search_arxiv_by_title(paper_title: str, max_results: int = 5) -> Optional[str]:
    """
    Search arXiv for a paper by title and return the arXiv PDF URL if found.
    
    Args:
        paper_title: Title of the paper to search for
        max_results: Maximum number of results to check
    
    Returns:
        arXiv PDF URL if found, None otherwise
    """
    try:
        # Use arXiv API to search
        # Clean title for search - remove special characters, keep key words
        search_terms = re.sub(r'[^\w\s]', ' ', paper_title)
        search_terms = ' '.join(search_terms.split()[:10])  # Limit to first 10 words
        
        # arXiv API search
        api_url = f"http://export.arxiv.org/api/query"
        params = {
            'search_query': f'ti:"{search_terms}"',  # Search in title
            'start': 0,
            'max_results': max_results,
            'sortBy': 'relevance',
            'sortOrder': 'descending'
        }
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        response = requests.get(api_url, params=params, headers=headers, timeout=10)
        if response.status_code != 200:
            return None
        
        # Parse XML response
        root = ET.fromstring(response.content)
        
        # Namespace for arXiv API
        ns = {'atom': 'http://www.w3.org/2005/Atom'}
        
        entries = root.findall('atom:entry', ns)
        if not entries:
            return None
        
        # Compare titles to find best match
        title_lower = paper_title.lower()
        best_match = None
        best_score = 0
        
        for entry in entries:
            entry_title = entry.find('atom:title', ns)
            if entry_title is None:
                continue
            
            entry_title_text = entry_title.text.strip().replace('\n', ' ')
            entry_title_lower = entry_title_text.lower()
            
            # Calculate similarity score
            # Check if key words from original title are in arXiv title
            original_words = set(word.lower() for word in title_lower.split() if len(word) > 3)
            entry_words = set(word.lower() for word in entry_title_lower.split() if len(word) > 3)
            
            if original_words:
                common_words = original_words.intersection(entry_words)
                score = len(common_words) / len(original_words)
                
                # Bonus if title is very similar
                if title_lower[:50] in entry_title_lower or entry_title_lower[:50] in title_lower:
                    score += 0.3
                
                if score > best_score:
                    best_score = score
                    # Get arXiv ID
                    arxiv_id_elem = entry.find('atom:id', ns)
                    if arxiv_id_elem is not None:
                        arxiv_id = arxiv_id_elem.text.split('/')[-1]
                        best_match = (arxiv_id, entry_title_text, score)
        
        # If we found a good match (score > 0.3), return PDF URL
        if best_match and best_match[2] > 0.3:
            arxiv_id = best_match[0]
            print(f"  [ARXIV] Found match (score: {best_match[2]:.2f}): {best_match[1][:60]}...")
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            return pdf_url
        
        return None
        
    except Exception as e:
        print(f"  [WARNING] Error searching arXiv: {e}")
        return None

def find_scihub_mirror() -> Optional[str]:
    """
    Find a working SciHub mirror.
    Returns the URL of a working mirror, or None if none found.
    """
    scihub_repo = "https://sci-hub.41610.org/"
    try:
        response = requests.get(scihub_repo, timeout=10)
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Look for SciHub links in the page
        links = soup.find_all('a', href=True)
        for link in links:
            href = link.get('href', '')
            if 'sci-hub' in href.lower() and href.startswith('http'):
                # Test if this mirror works
                try:
                    test_response = requests.get(href, timeout=5)
                    if test_response.status_code == 200:
                        return href.rstrip('/')
                except:
                    continue
    except:
        pass
    
    # Fallback to common mirrors
    common_mirrors = [
        "https://sci-hub.st",
        "https://sci-hub.se",
        "https://sci-hub.ru",
    ]
    
    for mirror in common_mirrors:
        try:
            response = requests.get(mirror, timeout=5)
            if response.status_code == 200:
                return mirror
        except:
            continue
    
    return None

def extract_pdf_from_scihub_page(html: str) -> Optional[str]:
    """
    Extract PDF URL from SciHub page HTML.
    Returns the PDF URL if found, None otherwise.
    """
    soup = BeautifulSoup(html, 'html.parser')
    
    # Method 1: Look for iframe with id='pdf'
    iframe = soup.find('iframe', id='pdf')
    if iframe and iframe.get('src'):
        return iframe.get('src')
    
    # Method 2: Look for embed tag
    embed = soup.find('embed')
    if embed and embed.get('src'):
        return embed.get('src')
    
    # Method 3: Look for direct PDF links
    pdf_links = soup.find_all('a', href=re.compile(r'\.pdf$', re.I))
    for link in pdf_links:
        href = link.get('href', '')
        if href.startswith('http'):
            return href
        elif href.startswith('/'):
            # Relative URL, need to construct full URL
            return None  # Would need base URL
    
    return None

def download_pdf_enhanced(paper_title: str, paper_url: str, pdf_url: Optional[str], 
                         doi: Optional[str], output_path: str, 
                         use_scihub: bool = True, use_scidb: bool = True) -> Tuple[bool, str]:
    """
    Enhanced PDF download using multiple sources (inspired by PyPaperBot).
    
    Tries sources in this order:
    1. arXiv search by title (most reliable if available)
    2. Direct PDF URL (if provided)
    3. SciDB (via DOI) - if use_scidb=True
    4. SciHub (via DOI) - if use_scihub=True
    5. SciHub (via paper URL) - if use_scihub=True
    6. Direct download from paper URL
    
    Returns:
        (success: bool, source: str)
    """
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    
    # Method 1: Check arXiv first (most reliable source if available)
    print(f"  Checking arXiv for: {paper_title[:60]}...")
    arxiv_pdf_url = search_arxiv_by_title(paper_title)
    if arxiv_pdf_url:
        try:
            print(f"  [ARXIV] Found arXiv version, downloading...")
            response = requests.get(arxiv_pdf_url, headers=headers, stream=True, timeout=30)
            if response.status_code == 200 and response.content[:4] == b'%PDF':
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                with open(output_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                return True, "arXiv"
        except Exception as e:
            print(f"  [WARNING] arXiv download failed: {e}")
    
    # Method 2: Direct PDF URL (if provided and not from arXiv)
    if pdf_url and pdf_url.endswith('.pdf') and 'arxiv.org' not in pdf_url.lower():
        try:
            response = requests.get(pdf_url, headers=headers, stream=True, timeout=30)
            if response.status_code == 200:
                content_type = response.headers.get('Content-Type', '').lower()
                if 'pdf' in content_type or response.content[:4] == b'%PDF':
                    os.makedirs(os.path.dirname(output_path), exist_ok=True)
                    with open(output_path, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=8192):
                            f.write(chunk)
                    return True, "Direct PDF"
        except:
            pass
    
    # Method 3: SciDB via DOI
    if use_scidb and doi:
        try:
            scidb_url = f"https://annas-archive.se/scidb/{doi}"
            print(f"  Trying SciDB: {scidb_url[:60]}...")
            response = requests.get(scidb_url, headers=headers, timeout=20)
            if response.status_code == 200:
                # Look for direct PDF download link
                soup = BeautifulSoup(response.text, 'html.parser')
                pdf_link = soup.find('a', href=re.compile(r'\.pdf$', re.I), 
                                    string=re.compile(r'Download', re.I))
                if pdf_link:
                    pdf_download_url = pdf_link.get('href')
                    if not pdf_download_url.startswith('http'):
                        pdf_download_url = urljoin(scidb_url, pdf_download_url)
                    response = requests.get(pdf_download_url, headers=headers, stream=True, timeout=30)
                    if response.status_code == 200 and response.content[:4] == b'%PDF':
                        os.makedirs(os.path.dirname(output_path), exist_ok=True)
                        with open(output_path, 'wb') as f:
                            for chunk in response.iter_content(chunk_size=8192):
                                f.write(chunk)
                        return True, "SciDB"
        except Exception as e:
            pass
    
    # Method 4: SciHub via DOI
    if use_scihub and doi:
        try:
            scihub_mirror = find_scihub_mirror()
            if scihub_mirror:
                scihub_url = f"{scihub_mirror}/{doi}"
                print(f"  Trying SciHub: {scihub_url[:60]}...")
                response = requests.get(scihub_url, headers=headers, timeout=20)
                if response.status_code == 200:
                    pdf_url_from_page = extract_pdf_from_scihub_page(response.text)
                    if pdf_url_from_page:
                        if not pdf_url_from_page.startswith('http'):
                            pdf_url_from_page = urljoin(scihub_mirror, pdf_url_from_page)
                        response = requests.get(pdf_url_from_page, headers=headers, stream=True, timeout=30)
                        if response.status_code == 200 and response.content[:4] == b'%PDF':
                            os.makedirs(os.path.dirname(output_path), exist_ok=True)
                            with open(output_path, 'wb') as f:
                                for chunk in response.iter_content(chunk_size=8192):
                                    f.write(chunk)
                            return True, "SciHub"
        except Exception as e:
            pass
    
    # Method 5: SciHub via paper URL
    if use_scihub and paper_url:
        try:
            scihub_mirror = find_scihub_mirror()
            if scihub_mirror:
                scihub_url = f"{scihub_mirror}/{paper_url}"
                print(f"  Trying SciHub (via URL): {scihub_url[:60]}...")
                response = requests.get(scihub_url, headers=headers, timeout=20)
                if response.status_code == 200:
                    pdf_url_from_page = extract_pdf_from_scihub_page(response.text)
                    if pdf_url_from_page:
                        if not pdf_url_from_page.startswith('http'):
                            pdf_url_from_page = urljoin(scihub_mirror, pdf_url_from_page)
                        response = requests.get(pdf_url_from_page, headers=headers, stream=True, timeout=30)
                        if response.status_code == 200 and response.content[:4] == b'%PDF':
                            os.makedirs(os.path.dirname(output_path), exist_ok=True)
                            with open(output_path, 'wb') as f:
                                for chunk in response.iter_content(chunk_size=8192):
                                    f.write(chunk)
                            return True, "SciHub (URL)"
        except Exception as e:
            pass
    
    # Method 6: Original direct download (fallback)
    if pdf_url:
        try:
            response = requests.get(pdf_url, headers=headers, stream=True, timeout=30)
            # Check for 404 or other errors
            if response.status_code == 404:
                print(f"  [WARNING] 404 Not Found: {pdf_url[:60]}...")
                return False, "404 Not Found"
            if response.status_code != 200:
                print(f"  [WARNING] HTTP {response.status_code} error")
                return False, f"HTTP {response.status_code}"
            
            response.raise_for_status()
            content_type = response.headers.get('Content-Type', '').lower()
            if 'pdf' in content_type or response.content[:4] == b'%PDF':
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                with open(output_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                return True, "Direct"
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                print(f"  [WARNING] 404 Not Found")
            return False, f"HTTP Error: {e}"
        except Exception as e:
            pass
    
    return False, "Failed"

def download_pdf(pdf_url: str, output_path: str, headers: dict = None) -> bool:
    """
    Download a PDF from a URL (legacy function, kept for compatibility).
    Use download_pdf_enhanced for better success rate.
    
    Returns:
        True if successful, False otherwise
    """
    if headers is None:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
    
    try:
        response = requests.get(pdf_url, headers=headers, stream=True, timeout=30)
        response.raise_for_status()
        
        # Check if it's actually a PDF
        content_type = response.headers.get('Content-Type', '').lower()
        if 'pdf' not in content_type and not pdf_url.endswith('.pdf'):
            # Check first bytes for PDF magic number
            first_bytes = response.content[:4]
            if first_bytes != b'%PDF':
                print(f"[WARNING] {pdf_url} doesn't appear to be a PDF")
                return False
        
        # Save the file
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        return True
    
    except Exception as e:
        print(f"[ERROR] Failed to download {pdf_url}: {e}")
        return False

def write_skipped_paper(skipped_file: str, paper_title: str, paper_url: str, reason: str) -> None:
    """
    Write a skipped paper to the skipped papers text file.
    
    Args:
        skipped_file: Path to the skipped papers file
        paper_title: Title of the skipped paper
        paper_url: URL of the skipped paper
        reason: Reason for skipping (e.g., "No PDF available", "Download failed")
    """
    try:
        with open(skipped_file, 'a', encoding='utf-8') as f:
            f.write(f"{'='*80}\n")
            f.write(f"Title: {paper_title}\n")
            f.write(f"URL: {paper_url}\n")
            f.write(f"Reason: {reason}\n")
            f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'='*80}\n\n")
    except Exception as e:
        print(f"[WARNING] Failed to write skipped paper to file: {e}")

def download_citing_papers(paper_title: str, scholar_url: str, output_dir: Optional[str] = None, 
                          use_enhanced_downloader: bool = True, slow_mode: bool = False,
                          skip_bibtex: bool = True, use_scholarly: bool = True) -> None:
    """
    Main function to download all PDFs of papers that cite the given paper.
    
    Args:
        paper_title: Title of the paper being cited
        scholar_url: Google Scholar URL showing citations (e.g., "https://scholar.google.com/scholar?cites=...")
        output_dir: Directory to save downloaded PDFs (if None, auto-generate from paper title)
    """
    # Auto-generate folder name from paper title if not provided
    if output_dir is None:
        folder_name = sanitize_folder_name(paper_title, max_length=50)
        output_dir = os.path.join(".", folder_name)
        print(f"[INFO] Auto-generated folder name: {folder_name}")
    
    print(f"\n{'='*60}")
    print(f"Downloading PDFs of papers citing: {paper_title}")
    print(f"Google Scholar URL: {scholar_url}")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}\n")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Create skipped papers file
    skipped_file = os.path.join(output_dir, 'skipped_papers.txt')
    # Clear or create the skipped papers file
    with open(skipped_file, 'w', encoding='utf-8') as f:
        f.write(f"Skipped Papers - Papers that could not be downloaded\n")
        f.write(f"Cited Paper: {paper_title}\n")
        f.write(f"Google Scholar URL: {scholar_url}\n")
        f.write(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"{'='*80}\n\n")
    
    # Extract citing papers
    print("Step 1: Extracting citing papers from Google Scholar...")
    
    # Try scholarly library first (more reliable, less blocking)
    citing_papers = []
    if use_scholarly and SCHOLARLY_AVAILABLE:
        print("[INFO] Attempting to use scholarly library (more reliable)...")
        citing_papers = extract_citing_papers_with_scholarly(scholar_url, paper_title)
        
        if len(citing_papers) == 0:
            print("[INFO] scholarly didn't find papers, falling back to Selenium extraction...")
            citing_papers = extract_citing_papers_with_links(scholar_url)
        else:
            print(f"[SUCCESS] Found {len(citing_papers)} citing papers using scholarly library\n")
    else:
        # Use Selenium-based extraction
        if not SCHOLARLY_AVAILABLE:
            print("[INFO] Using Selenium-based extraction (scholarly not available)")
        else:
            print("[INFO] Using Selenium-based extraction (--no-scholarly flag set)")
        citing_papers = extract_citing_papers_with_links(scholar_url)
        print(f"Found {len(citing_papers)} citing papers.\n")
    
    if not citing_papers:
        print("No citing papers found. Exiting.")
        return
    
    # Save metadata
    metadata = {
        'cited_paper': paper_title,
        'scholar_url': scholar_url,
        'citing_papers': []
    }
    
    # BibTeX collection (optional - skipped by default to avoid blocking)
    bibtex_file = None
    if not skip_bibtex:
        # Create BibTeX file only if not skipping
        bibtex_file = os.path.join(output_dir, 'citations.bib')
        with open(bibtex_file, 'w', encoding='utf-8') as f:
            f.write(f"% BibTeX entries for papers citing: {paper_title}\n")
            f.write(f"% Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"% Total papers: {len(citing_papers)}\n\n")
        
        print("Step 2: Collecting BibTeX entries...")
        bibtex_collected = 0
        bibtex_failed = 0
        bibtex_404_count = 0
        skip_bibtex_extraction = False
    else:
        print("Step 2: Skipping BibTeX collection (focusing on PDF downloads)")
        bibtex_collected = 0
        bibtex_failed = 0
        skip_bibtex_extraction = True
    
    # Download PDFs - MAIN FOCUS
    print("\nStep 3: Downloading PDFs...")
    downloaded = 0
    failed = 0
    no_pdf = 0
    
    for idx, paper_info in enumerate(citing_papers, 1):
        # Handle both old format (3 items) and new format (4 items with citation_id)
        if len(paper_info) == 4:
            paper_title_citing, paper_url, pdf_url, citation_id = paper_info
        else:
            paper_title_citing, paper_url, pdf_url = paper_info
            citation_id = None
        
        print(f"\n[{idx}/{len(citing_papers)}] Processing: {paper_title_citing[:80]}...")
        
        # Skip BibTeX extraction (not important - focus on PDFs)
        # Only collect BibTeX if explicitly requested
        bibtex_entry = None
        if not skip_bibtex_extraction and bibtex_file:
            # Try to get BibTeX only if not skipping
            if citation_id:
                print(f"  Getting BibTeX from Google Scholar...")
                bibtex_entry = get_bibtex_from_scholar(citation_id, paper_title_citing)
                
                if bibtex_entry is None:
                    bibtex_404_count += 1
                    if bibtex_404_count >= 3:
                        print(f"\n  [WARNING] Multiple 404 errors - stopping BibTeX extraction\n")
                        skip_bibtex_extraction = True
            
            if not bibtex_entry:
                bibtex_entry = generate_bibtex_fallback(paper_title_citing, paper_url)
                bibtex_failed += 1
            else:
                bibtex_collected += 1
                bibtex_404_count = 0
            
            # Save BibTeX to file
            try:
                with open(bibtex_file, 'a', encoding='utf-8') as f:
                    f.write(f"% Entry {idx}: {paper_title_citing[:60]}...\n")
                    f.write(bibtex_entry)
                    f.write("\n\n")
            except Exception as e:
                print(f"  [WARNING] Failed to write BibTeX: {e}")
        
        paper_metadata = {
            'title': paper_title_citing,
            'url': paper_url,
            'pdf_url': pdf_url,
            'citation_id': citation_id,
            'downloaded': False,
            'filename': None
        }
        
        # Optional: Try to download PDF (can be skipped if only BibTeX is needed)
        # Try to find PDF if not already found
        if not pdf_url:
            print(f"  No PDF link found in Google Scholar result.")
            # For IEEE pages, skip page scraping and rely on enhanced downloader
            if paper_url and ('ieee.org' in paper_url or 'ieeexplore.ieee.org' in paper_url):
                print(f"  [INFO] IEEE page - will try SciHub/SciDB instead of scraping page")
                # Extract DOI from IEEE URL if possible for better SciHub success
                doi_match = re.search(r'/document/(\d+)', paper_url)
                if doi_match:
                    # IEEE document IDs can sometimes be used, but DOI is better
                    pass  # Will try SciHub with paper URL
            elif paper_url:
                print(f"  Visiting paper page to find PDF: {paper_url[:80]}...")
                pdf_url = find_pdf_from_paper_page(paper_url)
                paper_metadata['pdf_url'] = pdf_url
            else:
                print("  No paper URL available to check.")
        
        # Even if no PDF URL found, we can still try enhanced downloader with paper URL
        # (it will try SciHub/SciDB)
        if not pdf_url and not paper_url:
            print("  [SKIP] No PDF available and no paper URL to try enhanced downloader.")
            no_pdf += 1
            write_skipped_paper(skipped_file, paper_title_citing, "N/A", "No PDF available and no URL")
            metadata['citing_papers'].append(paper_metadata)
            continue
        
        # Generate filename
        safe_title = sanitize_filename(paper_title_citing)
        filename = f"{idx:04d}_{safe_title}.pdf"
        output_path = os.path.join(output_dir, filename)
        
        # Skip if already downloaded
        if os.path.exists(output_path):
            print(f"  [SKIP] Already exists: {filename}")
            paper_metadata['downloaded'] = True
            paper_metadata['filename'] = filename
            downloaded += 1
            metadata['citing_papers'].append(paper_metadata)
            continue
        
        # Download PDF using enhanced multi-source downloader
        print(f"  Downloading PDF (trying multiple sources)...")
        
        # Try to extract DOI from paper URL or metadata if available
        doi = None
        # Simple DOI extraction from URL patterns
        doi_pattern = r'10\.\d+/[^\s<>"\'&]+'
        if paper_url:
            doi_match = re.search(doi_pattern, paper_url)
            if doi_match:
                doi = doi_match.group(0)
        
        # For IEEE papers, try to extract document ID for better SciHub lookup
        if not doi and paper_url and ('ieee.org' in paper_url or 'ieeexplore.ieee.org' in paper_url):
            ieee_doc_match = re.search(r'/document/(\d+)', paper_url)
            if ieee_doc_match:
                # Note: IEEE document IDs aren't DOIs, but we can still try SciHub with the URL
                print(f"  [INFO] IEEE document ID found: {ieee_doc_match.group(1)}")
        
        # Use enhanced downloader (tries SciHub, SciDB, and direct) or legacy downloader
        # Even if no PDF URL found, enhanced downloader can try SciHub/SciDB with paper URL
        if use_enhanced_downloader:
            # Enhanced downloader will try multiple sources even without direct PDF URL
            success, source = download_pdf_enhanced(
                paper_title_citing, 
                paper_url or "", 
                pdf_url, 
                doi,
                output_path,
                use_scihub=True,
                use_scidb=True
            )
        else:
            # Legacy direct download only (requires PDF URL)
            if pdf_url:
                success = download_pdf(pdf_url, output_path)
                source = "Direct" if success else "Failed"
            else:
                print(f"  [SKIP] No PDF URL found and enhanced downloader disabled")
                success = False
                source = "No PDF URL"
        
        if success:
            # Successfully downloaded - DO NOT add to skipped list
            print(f"  [SUCCESS] Saved: {filename} (from {source})")
            paper_metadata['downloaded'] = True
            paper_metadata['filename'] = filename
            paper_metadata['download_source'] = source
            downloaded += 1
        else:
            # Failed to download - add to skipped list
            print(f"  [FAILED] Could not download PDF from any source")
            failed += 1
            write_skipped_paper(skipped_file, paper_title_citing, paper_url or pdf_url or "N/A", 
                              f"Download failed from all sources (tried: arXiv, Direct, SciDB, SciHub)")
        
        metadata['citing_papers'].append(paper_metadata)
        
        # Rate limiting - longer delays to avoid getting blocked
        if slow_mode:
            # Very slow mode: 5-10 seconds between papers, 20-30 seconds every 10 papers
            delay = random.uniform(5, 10)
            if idx % 10 == 0:
                delay = random.uniform(20, 30)
                print(f"  [INFO] Slow mode: Longer delay ({delay:.1f}s) after {idx} papers...")
        else:
            # Normal mode: 3-6 seconds, 10-15 seconds every 10 papers
            delay = random.uniform(3, 6)
            if idx % 10 == 0:
                delay = random.uniform(10, 15)
                print(f"  [INFO] Longer delay ({delay:.1f}s) after {idx} papers to avoid rate limiting...")
        time.sleep(delay)
    
    # Save metadata JSON
    metadata_path = os.path.join(output_dir, 'metadata.json')
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    # Print summary
    print(f"\n{'='*60}")
    print("Summary:")
    print(f"  Total papers found: {len(citing_papers)}")
    if not skip_bibtex and bibtex_file:
        print(f"  BibTeX entries collected: {bibtex_collected}")
        print(f"  BibTeX entries (fallback): {bibtex_failed}")
        print(f"  BibTeX file: {bibtex_file}")
    else:
        print(f"  BibTeX collection: Skipped (focusing on PDF downloads)")
    print(f"  Successfully downloaded PDFs: {downloaded}")
    print(f"  Failed PDF downloads: {failed}")
    print(f"  No PDF available: {no_pdf}")
    print(f"  PDF Success Rate: {downloaded}/{len(citing_papers)} ({100*downloaded/len(citing_papers):.1f}%)" if len(citing_papers) > 0 else "  PDF Success Rate: N/A")
    print(f"  Output directory: {output_dir}")
    print(f"  Metadata saved to: {metadata_path}")
    if no_pdf > 0 or failed > 0:
        print(f"  Skipped papers logged to: {skipped_file}")
    print(f"{'='*60}\n")

def main():
    parser = argparse.ArgumentParser(
        description='Download PDFs of all papers that cite a given paper from Google Scholar',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python download_citing_papers.py --title "Attention Is All You Need" --url "https://scholar.google.com/scholar?cites=1234567890"
  
  python download_citing_papers.py --title "My Paper" --url "https://scholar.google.com/scholar?cites=1234567890" --output-dir "./my_pdfs"
        """
    )
    
    parser.add_argument(
        '--title',
        type=str,
        required=True,
        help='Title of the paper being cited'
    )
    
    parser.add_argument(
        '--url',
        type=str,
        required=True,
        help='Google Scholar URL showing citations (e.g., https://scholar.google.com/scholar?cites=...)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Directory to save downloaded PDFs (default: auto-generated from paper title)'
    )
    
    parser.add_argument(
        '--use-enhanced-downloader',
        action='store_true',
        default=True,
        help='Use enhanced multi-source downloader (SciHub, SciDB) for better PDF success rate (default: True)'
    )
    
    parser.add_argument(
        '--no-enhanced-downloader',
        action='store_false',
        dest='use_enhanced_downloader',
        help='Disable enhanced downloader, use only direct PDF links'
    )
    
    parser.add_argument(
        '--slow-mode',
        action='store_true',
        default=False,
        help='Use slower rate limiting (5-10s delays) to avoid getting blocked. Recommended if you see 404 errors.'
    )
    
    parser.add_argument(
        '--skip-bibtex',
        action='store_true',
        default=True,  # Default to True - skip BibTeX by default
        help='Skip BibTeX extraction from Google Scholar (default: True). Focus on PDF downloads.'
    )
    
    parser.add_argument(
        '--collect-bibtex',
        action='store_false',
        dest='skip_bibtex',
        help='Enable BibTeX collection from Google Scholar (may cause 404 errors/blocking)'
    )
    
    parser.add_argument(
        '--use-scholarly',
        action='store_true',
        default=True,
        help='Use scholarly library to extract citing papers (default: True). More reliable, less blocking.'
    )
    
    parser.add_argument(
        '--no-scholarly',
        action='store_false',
        dest='use_scholarly',
        help='Disable scholarly library, use Selenium extraction instead'
    )
    
    args = parser.parse_args()
    
    try:
        download_citing_papers(args.title, args.url, args.output_dir, args.use_enhanced_downloader, 
                              args.slow_mode, args.skip_bibtex, args.use_scholarly)
    except KeyboardInterrupt:
        print("\n\nDownload interrupted by user.")
    except Exception as e:
        print(f"\n\n[ERROR] An error occurred: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Close browser if opened
        global global_driver
        if global_driver:
            try:
                global_driver.quit()
            except:
                pass

if __name__ == '__main__':
    main()
