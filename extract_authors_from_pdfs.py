#!/usr/bin/env python3
"""
Script to extract author names and affiliations from PDFs using NVIDIA NIM VLM.

Usage:
    python extract_authors_from_pdfs.py --folder "FRAG__Frame_Selection_Augmented_Generation_for_Lon"
    python extract_authors_from_pdfs.py --folder "Discobox__Weakly_supervised_instance_segmentation" --api-key "your-api-key"
"""

import argparse
import os
import json
import csv
import time
import requests
from pathlib import Path
from typing import List, Dict, Optional
import base64
from io import BytesIO
import re

try:
    from pdf2image import convert_from_path
    PDF2IMAGE_AVAILABLE = True
except ImportError:
    PDF2IMAGE_AVAILABLE = False
    print("[WARNING] pdf2image not installed. Install with: pip install pdf2image")
    print("[WARNING] Also need: brew install poppler (on macOS) or apt-get install poppler-utils (on Linux)")

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("[WARNING] PIL/Pillow not installed. Install with: pip install Pillow")


def pdf_to_images(pdf_path: str, first_page_only: bool = True, dpi: int = 200) -> List[bytes]:
    """
    Convert PDF pages to images.
    
    Args:
        pdf_path: Path to PDF file
        first_page_only: If True, only convert first page (usually has author info)
        dpi: Resolution for image conversion
    
    Returns:
        List of image bytes (base64 encoded or raw bytes)
    """
    if not PDF2IMAGE_AVAILABLE:
        raise ImportError("pdf2image is required. Install with: pip install pdf2image")
    
    try:
        # Try to find poppler path
        poppler_path = None
        possible_paths = [
            '/opt/homebrew/bin',
            '/usr/local/bin',
            '/opt/homebrew/opt/poppler/bin',
            '/usr/local/opt/poppler/bin',
            '/opt/homebrew/var/homebrew/tmp/.cellar/poppler/26.02.0/bin',  # Temporary install location
        ]
        # Also check for any poppler in tmp directory
        import glob
        tmp_poppler = glob.glob('/opt/homebrew/var/homebrew/tmp/.cellar/poppler/*/bin/pdftoppm')
        if tmp_poppler:
            possible_paths.insert(0, os.path.dirname(tmp_poppler[0]))
        
        for path in possible_paths:
            if os.path.exists(os.path.join(path, 'pdftoppm')):
                poppler_path = path
                break
        
        # Convert PDF to images
        if first_page_only:
            if poppler_path:
                images = convert_from_path(pdf_path, dpi=dpi, first_page=1, last_page=1, poppler_path=poppler_path)
            else:
                images = convert_from_path(pdf_path, dpi=dpi, first_page=1, last_page=1)
        else:
            if poppler_path:
                images = convert_from_path(pdf_path, dpi=dpi, poppler_path=poppler_path)
            else:
                images = convert_from_path(pdf_path, dpi=dpi)
        
        # Convert PIL images to bytes
        image_bytes_list = []
        for img in images:
            img_byte_arr = BytesIO()
            img.save(img_byte_arr, format='PNG')
            img_byte_arr.seek(0)
            image_bytes_list.append(img_byte_arr.getvalue())
        
        return image_bytes_list
    except Exception as e:
        print(f"  [ERROR] Failed to convert PDF to images: {e}")
        return []


def image_to_base64(image_bytes: bytes) -> str:
    """Convert image bytes to base64 string."""
    return base64.b64encode(image_bytes).decode('utf-8')


def call_nvidia_nim_api(image_bytes: bytes, api_key: str, model: str = "openai/gpt-4o", 
                        base_url: str = None) -> Optional[Dict]:
    """
    Call NVIDIA NIM API to extract author information from PDF page image.
    
    Note: For NVIDIA NIM, the base_url is typically:
    - https://integrate.api.nvidia.com/v1 (for integrated API)
    - Or check NVIDIA NIM documentation for your specific endpoint
    
    Model format examples:
    - "openai/gpt-4o" 
    - "openai/gpt-5.1" (multimodal)
    - "openai/openai/gpt-5.1" (if that's the format)
    """
    """
    Call NVIDIA NIM API to extract author information from PDF page image.
    
    Args:
        image_bytes: Image bytes from PDF page
        api_key: NVIDIA API key
        model: Model name (default: gpt-4o, but user mentioned gpt-5.1)
        base_url: Base URL for NVIDIA NIM API
    
    Returns:
        API response as dictionary, or None if failed
    """
    # Convert image to base64
    image_base64 = image_to_base64(image_bytes)
    
    # Prepare the prompt for extracting author information
    system_prompt = """You are an expert at extracting academic paper metadata from PDF pages. 
Your task is to identify and extract:
1. Author names (all authors, in order)
2. Author affiliations (universities, institutions, organizations)
3. Corresponding author (if marked)

Return the information in a structured JSON format."""
    
    user_prompt = """Please extract the following information from this PDF page:
1. Paper title (full title as it appears)
2. All author names (list them in order as they appear)
3. Author affiliations (match each author to their affiliation if possible)
4. Corresponding author (if indicated)

Return the response as JSON with this structure:
{
    "paper_title": "Full Paper Title",
    "authors": [
        {
            "name": "Full Author Name",
            "affiliation": "University/Institution Name",
            "is_corresponding": false
        }
    ]
}"""
    
    # Determine base URL - NVIDIA NIM API endpoint
    # Correct base URL: https://inference-api.nvidia.com/v1
    if base_url is None:
        base_url = "https://inference-api.nvidia.com/v1"
    
    # Prepare the API request
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    # For vision models, we need to send the image in the message
    # Format depends on the API - using OpenAI-compatible format
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": user_prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_base64}"
                        }
                    }
                ]
            }
        ],
        "temperature": 0.1,  # Low temperature for more consistent extraction
        "max_tokens": 2048
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"  [ERROR] API request failed: {e}")
        if hasattr(e.response, 'text'):
            print(f"  [ERROR] Response: {e.response.text}")
        return None


def extract_authors_from_response(api_response: Dict) -> Dict:
    """
    Extract author information from API response.
    
    Args:
        api_response: Response from NVIDIA NIM API
    
    Returns:
        Dictionary with author information
    """
    try:
        # Extract the content from the response
        content = api_response.get('choices', [{}])[0].get('message', {}).get('content', '')
        
        # Try to parse as JSON (the model should return JSON)
        # Sometimes the response might have markdown code blocks
        if '```json' in content:
            json_start = content.find('```json') + 7
            json_end = content.find('```', json_start)
            content = content[json_start:json_end].strip()
        elif '```' in content:
            json_start = content.find('```') + 3
            json_end = content.find('```', json_start)
            content = content[json_start:json_end].strip()
        
        # Parse JSON
        try:
            author_data = json.loads(content)
            return author_data
        except json.JSONDecodeError:
            # If not JSON, try to extract information from text
            print(f"  [WARNING] Response not in JSON format, attempting to parse text...")
            return {"raw_response": content, "parsed": False}
    
    except Exception as e:
        print(f"  [ERROR] Failed to parse response: {e}")
        return {"error": str(e)}


def extract_paper_title_from_filename(pdf_name: str) -> str:
    """
    Extract paper title from PDF filename.
    Format is usually: 0001_Paper_Title.pdf or similar
    """
    # Remove extension
    name_without_ext = os.path.splitext(pdf_name)[0]
    # Remove leading numbers and underscores
    title = re.sub(r'^\d+_', '', name_without_ext)
    # Replace underscores with spaces
    title = title.replace('_', ' ')
    return title

def process_pdf(pdf_path: str, api_key: str, model: str = "openai/gpt-4o", base_url: str = None) -> Dict:
    """
    Process a single PDF to extract author information.
    
    Args:
        pdf_path: Path to PDF file
        api_key: NVIDIA API key
        model: Model name
    
    Returns:
        Dictionary with extracted information
    """
    pdf_name = os.path.basename(pdf_path)
    print(f"\nProcessing: {pdf_name}")
    
    # Extract paper title from filename as fallback
    fallback_title = extract_paper_title_from_filename(pdf_name)
    
    result = {
        "pdf_file": pdf_name,
        "pdf_path": pdf_path,
        "paper_title": fallback_title,  # Fallback title from filename
        "authors": [],
        "extraction_success": False,
        "error": None
    }
    
    try:
        # Convert first page of PDF to image (authors are typically on first page)
        print(f"  Converting first page of PDF to image...")
        images = pdf_to_images(pdf_path, first_page_only=True, dpi=200)
        
        if not images:
            result["error"] = "Failed to convert PDF to image"
            return result
        
        print(f"  Calling NVIDIA NIM API...")
        # Call API with first page image
        api_response = call_nvidia_nim_api(images[0], api_key, model, base_url)
        
        if not api_response:
            result["error"] = "API call failed"
            return result
        
        # Extract author information
        print(f"  Extracting author information...")
        author_data = extract_authors_from_response(api_response)
        
        if "error" not in author_data:
            # Update paper title if extracted from PDF
            if "paper_title" in author_data and author_data["paper_title"]:
                result["paper_title"] = author_data["paper_title"]
            
            result["authors"] = author_data.get("authors", [])
            result["extraction_success"] = True
            print(f"  [SUCCESS] Found {len(result['authors'])} authors")
            print(f"  [SUCCESS] Paper title: {result['paper_title'][:60]}...")
        else:
            result["error"] = author_data.get("error", "Unknown error")
        
        return result
    
    except Exception as e:
        print(f"  [ERROR] {e}")
        result["error"] = str(e)
        return result


def main():
    parser = argparse.ArgumentParser(
        description='Extract author names and affiliations from PDFs using NVIDIA NIM VLM',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python extract_authors_from_pdfs.py --folder "FRAG__Frame_Selection_Augmented_Generation_for_Lon" --api-key "your-key"
  
  python extract_authors_from_pdfs.py --folder "Discobox__Weakly_supervised_instance_segmentation" --api-key "your-key" --model "openai/gpt-5.1"
        """
    )
    
    parser.add_argument(
        '--folder',
        type=str,
        required=True,
        help='Folder containing PDF files'
    )
    
    parser.add_argument(
        '--api-key',
        type=str,
        required=True,
        help='NVIDIA API key (or set NVIDIA_API_KEY environment variable)'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default='openai/openai/gpt-5.1',
        help='NVIDIA NIM model name (default: openai/openai/gpt-5.1). Format: "openai/openai/gpt-5.1"'
    )
    
    parser.add_argument(
        '--base-url',
        type=str,
        default=None,
        help='NVIDIA NIM API base URL (default: https://inference-api.nvidia.com/v1)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output CSV file (default: <folder_name>_authors.csv)'
    )
    
    parser.add_argument(
        '--delay',
        type=float,
        default=1.0,
        help='Delay between API calls in seconds (default: 1.0)'
    )
    
    args = parser.parse_args()
    
    # Get API key from argument or environment
    api_key = args.api_key or os.getenv('NVIDIA_API_KEY')
    if not api_key:
        print("[ERROR] API key required. Provide --api-key or set NVIDIA_API_KEY environment variable")
        return
    
    # Check dependencies
    if not PDF2IMAGE_AVAILABLE:
        print("[ERROR] pdf2image is required. Install with: pip install pdf2image")
        print("[ERROR] Also install poppler: brew install poppler (macOS) or apt-get install poppler-utils (Linux)")
        return
    
    if not PIL_AVAILABLE:
        print("[ERROR] Pillow is required. Install with: pip install Pillow")
        return
    
    # Find folder
    folder_path = args.folder
    if not os.path.isdir(folder_path):
        folder_path = os.path.join('.', args.folder)
    
    if not os.path.isdir(folder_path):
        print(f"[ERROR] Folder not found: {args.folder}")
        return
    
    # Find all PDFs
    pdf_files = list(Path(folder_path).glob('*.pdf'))
    if not pdf_files:
        print(f"[ERROR] No PDF files found in {folder_path}")
        return
    
    total_pdfs = len(pdf_files)
    print(f"\n{'='*60}")
    print(f"Extracting authors from PDFs")
    print(f"Folder: {folder_path}")
    print(f"PDFs found: {total_pdfs}")
    print(f"Model: {args.model}")
    if args.delay > 0:
        estimated_seconds = total_pdfs * (args.delay + 2)  # 2 seconds for API call estimate
        estimated_minutes = estimated_seconds // 60
        estimated_secs = estimated_seconds % 60
        print(f"Estimated time: ~{estimated_minutes}m {estimated_secs}s")
    print(f"{'='*60}")
    print(f"Starting extraction...\n")
    
    # Process each PDF
    results = []
    for idx, pdf_path in enumerate(pdf_files, 1):
        # Calculate percentage
        percentage = int((idx / total_pdfs) * 100)
        # Create progress bar (20 characters wide)
        bar_width = 20
        filled = int((idx / total_pdfs) * bar_width)
        bar = '█' * filled + '░' * (bar_width - filled)
        
        print(f"[{idx}/{total_pdfs}] ({percentage}%) [{bar}] ", end='', flush=True)
        result = process_pdf(str(pdf_path), api_key, args.model, args.base_url)
        results.append(result)
        
        # Print completion status on same line
        if result.get('extraction_success', False):
            authors_count = len(result.get('authors', []))
            print(f"✓ Extracted {authors_count} author(s)")
        else:
            print(f"✗ Failed")
        
        # Rate limiting
        if idx < total_pdfs:
            time.sleep(args.delay)
    
    # Save results as CSV (one row per author) - save in the paper folder
    folder_name = os.path.basename(folder_path.rstrip('/'))
    if args.output:
        # If custom output path provided, use it
        output_file = args.output
    else:
        # Save in the paper folder
        output_file = os.path.join(folder_path, f"{folder_name}_authors.csv")
    
    # Prepare CSV data - one row per author
    csv_rows = []
    for result in results:
        paper_title = result.get('paper_title', result.get('pdf_file', 'Unknown'))
        authors = result.get('authors', [])
        
        if authors:
            # One row per author
            for author in authors:
                author_name = author.get('name', 'Unknown')
                affiliation = author.get('affiliation', '')
                is_corresponding = author.get('is_corresponding', False)
                # Convert boolean to "true"/"false" string
                corresponding_str = "true" if is_corresponding else "false"
                csv_rows.append({
                    'Paper Title': paper_title,
                    'Author Name': author_name,
                    'Affiliation': affiliation,
                    'Corresponding Author': corresponding_str
                })
        else:
            # If no authors extracted, still add a row with paper title
            csv_rows.append({
                'Paper Title': paper_title,
                'Author Name': '',
                'Affiliation': '',
                'Corresponding Author': 'false'
            })
    
    # Write CSV file
    if csv_rows:
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            fieldnames = ['Paper Title', 'Author Name', 'Affiliation', 'Corresponding Author']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
    
    # Also save detailed JSON for reference
    json_output_file = output_file.replace('.csv', '_detailed.json')
    with open(json_output_file, 'w', encoding='utf-8') as f:
        json.dump({
            "folder": folder_path,
            "total_pdfs": len(pdf_files),
            "extraction_date": time.strftime('%Y-%m-%d %H:%M:%S'),
            "results": results
        }, f, indent=2, ensure_ascii=False)
    
    # Print summary
    successful = sum(1 for r in results if r.get('extraction_success', False))
    total_authors = sum(len(r.get('authors', [])) for r in results)
    total_rows = len(csv_rows)
    
    print(f"\n{'='*60}")
    print("Summary:")
    print(f"  Total PDFs processed: {len(pdf_files)}")
    print(f"  Successful extractions: {successful}")
    print(f"  Failed extractions: {len(pdf_files) - successful}")
    print(f"  Total authors found: {total_authors}")
    print(f"  Total CSV rows: {total_rows}")
    print(f"  CSV file saved to: {output_file}")
    print(f"  Detailed JSON saved to: {json_output_file}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
