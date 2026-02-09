#!/bin/bash

# Script to process a paper folder: extract authors and geocode affiliations
# Usage: ./process_paper_folder.sh <folder_name> [--api-key <key>]

set -e  # Exit on error

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if folder is provided
if [ -z "$1" ]; then
    echo "Usage: $0 <folder_name> [--api-key <key>]"
    echo "Example: $0 Discobox__Weakly_supervised_instance_segmentation --api-key sk-xxx"
    exit 1
fi

FOLDER="$1"
API_KEY=""
USE_LLM_LOCATION=""

# Parse arguments
shift
while [[ $# -gt 0 ]]; do
    case $1 in
        --api-key)
            API_KEY="$2"
            USE_LLM_LOCATION="--use-llm-location"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Check if folder exists
if [ ! -d "$FOLDER" ]; then
    echo -e "${YELLOW}[ERROR]${NC} Folder not found: $FOLDER"
    exit 1
fi

# Check if folder has PDFs
PDF_COUNT=$(find "$FOLDER" -maxdepth 1 -name "*.pdf" -type f | wc -l | tr -d ' ')
if [ "$PDF_COUNT" -eq 0 ]; then
    echo -e "${YELLOW}[ERROR]${NC} No PDF files found in $FOLDER"
    exit 1
fi

echo -e "${BLUE}============================================================${NC}"
echo -e "${BLUE}Processing Paper Folder: $FOLDER${NC}"
echo -e "${BLUE}============================================================${NC}"
echo ""

# Step 1: Extract authors from PDFs
echo -e "${GREEN}Step 1: Extracting authors from PDFs...${NC}"
echo "This may take a while depending on the number of PDFs."
echo "Processing $PDF_COUNT PDF files..."
ESTIMATED_TIME=$((PDF_COUNT * 3))  # Rough estimate: 3 seconds per PDF
echo "Estimated time: ~$((ESTIMATED_TIME / 60)) minutes $((ESTIMATED_TIME % 60)) seconds"
echo "You should see progress updates as each PDF is processed..."
echo ""

if [ -z "$API_KEY" ]; then
    echo -e "${YELLOW}[WARNING]${NC} No API key provided. Author extraction requires NVIDIA API key."
    echo "Set NVIDIA_API_KEY environment variable or use --api-key option"
    exit 1
fi

# Run with unbuffered output to see progress in real-time
python3 -u extract_authors_from_pdfs.py \
    --folder "$FOLDER" \
    --api-key "$API_KEY" \
    --model "openai/openai/gpt-5.1" \
    --delay 1.5 2>&1 | tee /tmp/extract_authors_$$.log

EXIT_CODE=${PIPESTATUS[0]}

if [ $EXIT_CODE -ne 0 ]; then
    echo -e "${YELLOW}[ERROR]${NC} Author extraction failed (exit code: $EXIT_CODE)"
    echo "Last 20 lines of output:"
    tail -20 /tmp/extract_authors_$$.log
    rm -f /tmp/extract_authors_$$.log
    exit 1
fi

rm -f /tmp/extract_authors_$$.log

echo ""
echo -e "${GREEN}✅ Author extraction completed${NC}"
echo ""

# Check if authors CSV was created
AUTHORS_CSV=$(find "$FOLDER" -maxdepth 1 -name "*_authors.csv" -type f | head -1)
if [ -z "$AUTHORS_CSV" ]; then
    echo -e "${YELLOW}[ERROR]${NC} Authors CSV file not found. Cannot proceed with geocoding."
    exit 1
fi

echo "Found authors CSV: $AUTHORS_CSV"
echo ""

# Step 2: Geocode affiliations
echo -e "${GREEN}Step 2: Geocoding affiliations...${NC}"
echo ""

# Build geocoding command properly
if [ -n "$USE_LLM_LOCATION" ]; then
    python3 -u geocode_affiliations.py \
        --csv "$AUTHORS_CSV" \
        --delay 1.0 \
        $USE_LLM_LOCATION \
        --api-key "$API_KEY" 2>&1 | tee /tmp/geocode_$$.log
else
    python3 -u geocode_affiliations.py \
        --csv "$AUTHORS_CSV" \
        --delay 1.0 2>&1 | tee /tmp/geocode_$$.log
fi

EXIT_CODE=${PIPESTATUS[0]}

if [ $EXIT_CODE -ne 0 ]; then
    echo -e "${YELLOW}[ERROR]${NC} Geocoding failed (exit code: $EXIT_CODE)"
    echo "Last 20 lines of output:"
    tail -20 /tmp/geocode_$$.log
    rm -f /tmp/geocode_$$.log
    exit 1
fi

rm -f /tmp/geocode_$$.log

echo ""
echo -e "${GREEN}✅ Geocoding completed${NC}"
echo ""

# Summary
echo -e "${BLUE}============================================================${NC}"
echo -e "${BLUE}Summary${NC}"
echo -e "${BLUE}============================================================${NC}"
echo ""

# Count files
AUTHORS_CSV_COUNT=$(find "$FOLDER" -maxdepth 1 -name "*_authors.csv" -type f | wc -l | tr -d ' ')
AUTHORS_JSON_COUNT=$(find "$FOLDER" -maxdepth 1 -name "*_authors_detailed.json" -type f | wc -l | tr -d ' ')
GEOCODED_CSV_COUNT=$(find "$FOLDER" -maxdepth 1 -name "affiliations_geocoded.csv" -type f | wc -l | tr -d ' ')

echo "Generated files:"
[ "$AUTHORS_CSV_COUNT" -gt 0 ] && echo "  ✅ Authors CSV: $(find "$FOLDER" -maxdepth 1 -name "*_authors.csv" -type f | head -1)"
[ "$AUTHORS_JSON_COUNT" -gt 0 ] && echo "  ✅ Authors JSON: $(find "$FOLDER" -maxdepth 1 -name "*_authors_detailed.json" -type f | head -1)"
[ "$GEOCODED_CSV_COUNT" -gt 0 ] && echo "  ✅ Geocoded CSV: $(find "$FOLDER" -maxdepth 1 -name "affiliations_geocoded.csv" -type f | head -1)"

echo ""
echo -e "${GREEN}✅ All processing completed successfully!${NC}"
echo ""
