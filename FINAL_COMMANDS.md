# CitationMap - Complete Command Reference

This document provides all commands needed to download papers, extract author information, and geocode affiliations.

---

## 1. Download Papers from Google Scholar

Download all PDFs of papers that cite a given paper.

### Basic Usage

```bash
python3 download_citing_papers.py \
    --title "Paper Title" \
    --url "https://scholar.google.com/citations?view_op=view_citation&hl=en&user=USER_ID&citation_for_view=CITATION_ID"
```

### With Custom Output Directory

```bash
python3 download_citing_papers.py \
    --title "FRAG: Frame Selection Augmented Generation for Long Video Question Answering" \
    --url "https://scholar.google.com/citations?view_op=view_citation&hl=en&user=USER_ID&citation_for_view=CITATION_ID" \
    --output-dir "./papers"
```

### Options

- `--title`: Title of the paper (used for folder naming)
- `--url`: Google Scholar citation page URL
- `--output-dir`: Output directory (default: current directory)
- `--use-enhanced-downloader`: Use enhanced PDF downloader (default: True)
- `--slow-mode`: Add delays between requests (for rate limiting)
- `--skip-bibtex`: Skip BibTeX collection
- `--use-scholarly`: Use scholarly library instead of Selenium

### Example

```bash
python3 download_citing_papers.py \
    --title "FRAG: Frame Selection Augmented Generation for Long Video Question Answering" \
    --url "https://scholar.google.com/citations?view_op=view_citation&hl=en&user=USER_ID&citation_for_view=CITATION_ID"
```

**Output**: Creates a folder named `FRAG__Frame_Selection_Augmented_Generation_for_Lon` (or similar) with all downloaded PDFs.

---

## 2. Extract Authors from PDFs

Extract author names and affiliations from PDF files using NVIDIA NIM VLM (Vision Language Model).

### Basic Usage

```bash
python3 extract_authors_from_pdfs.py \
    --folder "FRAG__Frame_Selection_Augmented_Generation_for_Lon" \
    --api-key "your-nvidia-api-key"
```

### With Custom Model and Delay

```bash
python3 extract_authors_from_pdfs.py \
    --folder "Discobox__Weakly_supervised_instance_segmentation" \
    --api-key "sk-4RtSf22ZRkGBrSUKEbXKCA" \
    --model "openai/openai/gpt-5.1" \
    --delay 1.5
```

### Options

- `--folder`: Folder containing PDF files (required)
- `--api-key`: NVIDIA API key for NIM service (required)
- `--model`: Model name (default: `"openai/openai/gpt-5.1"`)
- `--base-url`: Base URL for API (default: `"https://inference.nvidia.com/openai/openai/gpt-5.1?category=Multimodal"`)
- `--output`: Output filename prefix (default: auto-generated from folder name)
- `--delay`: Delay between API calls in seconds (default: 1.0)

### Example

```bash
python3 extract_authors_from_pdfs.py \
    --folder "Discobox__Weakly_supervised_instance_segmentation" \
    --api-key "sk-4RtSf22ZRkGBrSUKEbXKCA" \
    --model "openai/openai/gpt-5.1" \
    --delay 1.5
```

**Output**: 
- `{folder_name}_authors.csv`: CSV file with author names and affiliations
- `{folder_name}_authors_detailed.json`: JSON file with detailed extraction results

---

## 3. Geocode Affiliations

Extract unique affiliations from authors CSV and geocode them to get latitude/longitude coordinates.

### Basic Usage (Using Nominatim Geocoder)

```bash
python3 geocode_affiliations.py \
    --csv "FRAG__Frame_Selection_Augmented_Generation_for_Lon/FRAG__Frame_Selection_Augmented_Generation_for_Lon_authors.csv"
```

### With LLM-Enhanced Location Extraction

```bash
python3 geocode_affiliations.py \
    --csv "FRAG__Frame_Selection_Augmented_Generation_for_Lon/FRAG__Frame_Selection_Augmented_Generation_for_Lon_authors.csv" \
    --use-llm-location \
    --api-key "sk-4RtSf22ZRkGBrSUKEbXKCA" \
    --delay 1.0
```

### Options

- `--csv`: Path to authors CSV file (required)
- `--output`: Output CSV filename (default: `affiliations_geocoded.csv`)
- `--delay`: Delay between geocoding requests in seconds (default: 1.0)
- `--api-key`: NVIDIA API key (required if using `--use-llm` or `--use-llm-location`)
- `--use-llm`: Use LLM to extract location from affiliation text
- `--use-llm-location`: Use LLM to extract and geocode location (recommended)
- `--model`: Model name for LLM (default: `"openai/openai/gpt-5.1"`)
- `--cache-file`: Path to geocoding cache file (default: `geocoding_cache.json`)
- `--no-cache`: Disable caching

### Examples

**Basic geocoding (fast, uses Nominatim):**
```bash
python3 geocode_affiliations.py \
    --csv "FRAG__Frame_Selection_Augmented_Generation_for_Lon/FRAG__Frame_Selection_Augmented_Generation_for_Lon_authors.csv"
```

**LLM-enhanced geocoding (more accurate, slower):**
```bash
python3 geocode_affiliations.py \
    --csv "Discobox__Weakly_supervised_instance_segmentation/Discobox__Weakly_supervised_instance_segmentation_authors.csv" \
    --use-llm-location \
    --api-key "sk-4RtSf22ZRkGBrSUKEbXKCA" \
    --delay 1.0
```

**Output**: `affiliations_geocoded.csv` in the same directory as the input CSV, containing:
- Affiliation name
- County, City, State, Country
- Latitude, Longitude
- Geocoding source

---

## 4. Combined Script (Author Extraction + Geocoding)

Use the bash script to run both author extraction and geocoding in sequence.

### Basic Usage

```bash
./process_paper_folder.sh "FRAG__Frame_Selection_Augmented_Generation_for_Lon" --api-key "sk-4RtSf22ZRkGBrSUKEbXKCA"
```

### Example

```bash
./process_paper_folder.sh "Discobox__Weakly_supervised_instance_segmentation" --api-key "sk-4RtSf22ZRkGBrSUKEbXKCA"
```

### What It Does

1. **Validates** the folder exists and contains PDF files
2. **Extracts authors** from all PDFs in the folder using NVIDIA NIM VLM
3. **Geocodes affiliations** using LLM-enhanced location extraction (`--use-llm-location` is automatically enabled when `--api-key` is provided)
4. **Generates summary** of created files

**Note**: When you provide `--api-key`, the script automatically uses `--use-llm-location` for more accurate geocoding. If you want basic geocoding without LLM, you'll need to run the geocoding step separately.

### Output Files

After running the script, you'll have:
- `{folder_name}_authors.csv`: Author names and affiliations
- `{folder_name}_authors_detailed.json`: Detailed extraction results
- `affiliations_geocoded.csv`: Geocoded affiliations with coordinates

### Script Options

- `--api-key`: NVIDIA API key (required)
  - When provided, automatically enables `--use-llm-location` for geocoding
  - Required for both author extraction and LLM-enhanced geocoding

---

## Complete Workflow Example

Here's a complete example workflow:

### Step 1: Download Papers

```bash
python3 download_citing_papers.py \
    --title "FRAG: Frame Selection Augmented Generation for Long Video Question Answering" \
    --url "https://scholar.google.com/citations?view_op=view_citation&hl=en&user=USER_ID&citation_for_view=CITATION_ID"
```

### Step 2: Extract Authors and Geocode (Combined)

```bash
./process_paper_folder.sh "FRAG__Frame_Selection_Augmented_Generation_for_Lon" --api-key "sk-4RtSf22ZRkGBrSUKEbXKCA"
```

**OR** run separately:

### Step 2a: Extract Authors

```bash
python3 extract_authors_from_pdfs.py \
    --folder "FRAG__Frame_Selection_Augmented_Generation_for_Lon" \
    --api-key "sk-4RtSf22ZRkGBrSUKEbXKCA" \
    --model "openai/openai/gpt-5.1" \
    --delay 1.5
```

### Step 2b: Geocode Affiliations

```bash
python3 geocode_affiliations.py \
    --csv "FRAG__Frame_Selection_Augmented_Generation_for_Lon/FRAG__Frame_Selection_Augmented_Generation_for_Lon_authors.csv" \
    --use-llm-location \
    --api-key "sk-4RtSf22ZRkGBrSUKEbXKCA" \
    --delay 1.0
```

---

## Notes

- **API Key**: You need a valid NVIDIA API key for author extraction and LLM-enhanced geocoding
- **Processing Time**: 
  - Author extraction: ~2-5 seconds per PDF (depends on API delay)
  - Geocoding: ~1-2 seconds per unique affiliation
- **Rate Limiting**: Use `--delay` option to add delays between API calls if you hit rate limits
- **Caching**: Geocoding results are cached in `geocoding_cache.json` to avoid re-geocoding the same affiliations
- **Browser**: Paper downloading uses Selenium and will open a browser window (keep it open during download)

---

## Troubleshooting

### Author Extraction Fails
- Check that NVIDIA API key is valid
- Ensure PDFs are readable (not corrupted)
- Try increasing `--delay` if hitting rate limits

### Geocoding Fails
- Check that authors CSV file exists
- For LLM-enhanced geocoding, ensure API key is provided
- Check internet connection (Nominatim requires internet)

### Script Permission Denied
```bash
chmod +x process_paper_folder.sh
```
