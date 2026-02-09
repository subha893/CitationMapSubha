#!/usr/bin/env python3
"""
Script to extract unique affiliations from authors CSV and geocode them.

Usage:
    python geocode_affiliations.py --csv "FRAG__Frame_Selection_Augmented_Generation_for_Lon/FRAG__Frame_Selection_Augmented_Generation_for_Lon_authors.csv"
    python geocode_affiliations.py --csv "authors.csv" --output "affiliations_geocoded.csv"
"""

import argparse
import csv
import os
import time
import json
import requests
from typing import Optional, Tuple, List, Dict
from geopy.geocoders import Nominatim
# tqdm removed - using custom progress display instead
from difflib import SequenceMatcher

# Known affiliations dictionary (from citation_map)
KNOWN_AFFILIATION_DICT = {
    'amazon': ('King County', 'Seattle', 'Washington', 'USA', 47.622721, -122.337176),
    'meta': ('Menlo Park', 'San Mateo', 'California', 'USA', 37.4851, -122.1483),
    'microsoft': ('King County', 'Redmond', 'Washington', 'USA', 47.645695, -122.131803),
    'ibm': ('Westchester', 'Armonk', 'New York', 'USA', 41.108252, -73.719887),
    'google': ('Santa Clara', 'Mountain View', 'California', 'USA', 37.421473, -122.080679),
    'morgan stanley': ('New York', 'New York', 'New York', 'USA', 40.760251, -73.98518),
    'siemens healthineers': ('Forchheim', 'Forchheim', 'Bavaria', 'Germany', 49.702088, 11.055870),
    'oracle': ('Travis', 'Austin', 'Texas', 'USA', 30.242913, -97.721641)
}

def format_location(county: Optional[str], city: Optional[str], 
                   state: Optional[str], country: Optional[str]) -> str:
    """Format location string from components."""
    parts = []
    if city:
        parts.append(city)
    elif county:
        parts.append(county)
    if state:
        parts.append(state)
    if country:
        parts.append(country)
    return ', '.join(parts)


def fill_known_affiliations(affiliation_name: str) -> Optional[Tuple[str, str, str, str, float, float]]:
    """
    Check if the affiliation is in the known affiliations dictionary.
    Returns: (county, city, state, country, latitude, longitude) or None
    """
    for key in KNOWN_AFFILIATION_DICT:
        if key in affiliation_name.lower():
            county, city, state, country, lat, lon = KNOWN_AFFILIATION_DICT[key]
            return (county, city, state, country, lat, lon)
    return None


def affiliation_invalid(affiliation_name: str) -> bool:
    """
    Check if the affiliation is invalid.
    Invalid affiliations will waste time in geolocator.geocode().
    """
    if not affiliation_name or not affiliation_name.strip():
        return True
    
    invalid_affiliation_set = {
        'computer', 'computer science', 'electrical', 'engineering', 'researcher',
        'scholar', 'inc.', 'school', 'department', 'student', 'candidate', 
        'professor', 'faculty', 'associate'
    }
    affiliation_lower = affiliation_name.lower()
    for key in invalid_affiliation_set:
        if key in affiliation_lower and len(affiliation_lower.split()) <= 3:
            # Only invalid if it's a short phrase (likely just a department name)
            return True
    return False


def get_location_from_llm(affiliation_name: str, api_key: str, 
                          model: str = "openai/openai/gpt-5.1",
                          base_url: str = "https://inference-api.nvidia.com/v1") -> Optional[str]:
    """
    Use LLM to get location information for an affiliation.
    The LLM can use its knowledge (or web search if available) to find the location.
    
    Returns:
        Location string (e.g., "Toulouse, France") or None if failed
    """
    system_prompt = """You are an expert at finding locations of academic institutions and organizations.
Your task is to:
1. Identify the location (city, state/province, country) of the given institution
2. Use your knowledge or search capabilities to find accurate location information
3. Return the location in format: "City, State/Province, Country" or "City, Country"
4. Be specific and accurate - use the actual location where the institution is based

Return only the location string, nothing else."""
    
    user_prompt = f"""What is the location of this institution/affiliation?
"{affiliation_name}"

Return the location in format: "City, State/Province, Country" or "City, Country"
Example: "Toulouse, Occitanie, France" or "Boston, Massachusetts, United States"
Return only the location, nothing else."""
    
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.1,
        "max_tokens": 100
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        content = result.get('choices', [{}])[0].get('message', {}).get('content', '').strip()
        # Remove quotes if present
        content = content.strip('"').strip("'").strip()
        return content if content else None
    except Exception as e:
        return None


def normalize_affiliation_with_llm(affiliation_name: str, api_key: str, 
                                   model: str = "openai/openai/gpt-5.1",
                                   base_url: str = "https://inference-api.nvidia.com/v1") -> Optional[str]:
    """
    Use LLM to normalize and extract the primary institution from an affiliation string.
    
    Returns:
        Normalized affiliation string or None if failed
    """
    system_prompt = """You are an expert at parsing academic affiliations. Your task is to:
1. Extract the PRIMARY institution name from complex affiliation strings
2. Expand abbreviations (e.g., MBZUAI -> Mohamed bin Zayed University of Artificial Intelligence)
3. If multiple institutions are listed (separated by semicolons), extract the first/main one
4. Return ONLY the clean, full institution name that can be geocoded

Return just the institution name, nothing else."""
    
    user_prompt = f"""Extract and normalize the primary institution from this affiliation:
"{affiliation_name}"

Return only the clean, full institution name that can be geocoded. If there are multiple institutions, return the first/main one."""
    
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.1,
        "max_tokens": 100
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        content = result.get('choices', [{}])[0].get('message', {}).get('content', '').strip()
        # Remove quotes if present
        content = content.strip('"').strip("'").strip()
        return content if content else None
    except Exception as e:
        return None


def geocode_affiliation(affiliation_name: str, geolocator: Nominatim, 
                       max_attempts: int = 3, api_key: Optional[str] = None,
                       use_llm: bool = False, use_llm_location: bool = False) -> Tuple[Optional[str], Optional[float], Optional[float]]:
    """
    Geocode an affiliation to get location, latitude, and longitude.
    
    Returns:
        (location, latitude, longitude) or (None, None, None) if failed
    """
    # Use LLM to get location directly if enabled
    if use_llm_location and api_key:
        llm_location = get_location_from_llm(affiliation_name, api_key)
        if llm_location:
            # Try to geocode the location string from LLM
            try:
                time.sleep(1)  # Rate limiting
                geo_location = geolocator.geocode(llm_location, timeout=10)
                if geo_location is not None:
                    try:
                        location_metadata = geolocator.reverse(
                            f"{geo_location.latitude},{geo_location.longitude}", 
                            language='en',
                            timeout=10
                        )
                        address = location_metadata.raw['address']
                        county = address.get('county')
                        city = address.get('city') or address.get('town') or address.get('village')
                        state = address.get('state') or address.get('region')
                        country = address.get('country')
                        location = format_location(county, city, state, country)
                        return (location, geo_location.latitude, geo_location.longitude)
                    except:
                        return (llm_location, geo_location.latitude, geo_location.longitude)
            except:
                pass  # Fall through to normal geocoding
    
    # Use LLM to normalize affiliation if enabled
    if use_llm and api_key:
        normalized = normalize_affiliation_with_llm(affiliation_name, api_key)
        if normalized and normalized != affiliation_name:
            # Try with normalized name first
            affiliation_name = normalized
    
    # Check known affiliations first
    known_location = fill_known_affiliations(affiliation_name)
    if known_location is not None:
        county, city, state, country, lat, lon = known_location
        location = format_location(county, city, state, country)
        return (location, lat, lon)
    
    # Check if affiliation is invalid
    if affiliation_invalid(affiliation_name):
        return (None, None, None)
    
    # Handle multi-institution affiliations (separated by semicolons)
    # Try to geocode the first/main institution
    if ';' in affiliation_name:
        # Split by semicolon and try each part
        parts = [p.strip() for p in affiliation_name.split(';')]
        # Try the first part (usually the main institution)
        for part in parts:
            if part and not affiliation_invalid(part):
                result = geocode_affiliation(part, geolocator, max_attempts=1, api_key=api_key, use_llm=False)
                if result[0] is not None:
                    return result
        # If all parts failed, try the full string
        affiliation_name = affiliation_name.split(';')[0].strip()
    
    # Try geocoding with Nominatim
    for attempt in range(max_attempts):
        try:
            time.sleep(1)  # Rate limiting for Nominatim
            geo_location = geolocator.geocode(affiliation_name, timeout=10)
            
            if geo_location is not None:
                # Get the full location metadata
                try:
                    location_metadata = geolocator.reverse(
                        f"{geo_location.latitude},{geo_location.longitude}", 
                        language='en',
                        timeout=10
                    )
                    address = location_metadata.raw['address']
                    
                    county = address.get('county')
                    city = address.get('city') or address.get('town') or address.get('village')
                    state = address.get('state') or address.get('region')
                    country = address.get('country')
                    
                    location = format_location(county, city, state, country)
                    return (location, geo_location.latitude, geo_location.longitude)
                except Exception as e:
                    # If reverse geocoding fails, use the geocoded location name
                    location = geo_location.address if hasattr(geo_location, 'address') else str(geo_location)
                    return (location, geo_location.latitude, geo_location.longitude)
        except Exception as e:
            if attempt < max_attempts - 1:
                time.sleep(2)  # Wait before retry
                continue
            else:
                return (None, None, None)
    
    return (None, None, None)


def normalize_for_cache(affiliation: str) -> str:
    """
    Normalize affiliation string for cache lookup.
    - Convert to lowercase
    - Remove extra whitespace
    - Remove trailing punctuation
    """
    normalized = affiliation.lower().strip()
    # Remove trailing commas, semicolons, periods
    normalized = normalized.rstrip('.,;')
    return normalized


def load_cache(cache_file: str = "affiliations_cache.csv") -> Dict[str, Dict[str, str]]:
    """
    Load geocoded affiliations from cache file.
    
    Returns:
        Dictionary mapping normalized affiliation -> {location, lat, long}
    """
    cache = {}
    
    if not os.path.exists(cache_file):
        return cache
    
    try:
        with open(cache_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                affiliation = row.get('affiliation', '').strip()
                location = row.get('location', '').strip()
                lat = row.get('lat', '').strip()
                long = row.get('long', '').strip()
                
                if affiliation and lat and long:
                    normalized = normalize_for_cache(affiliation)
                    cache[normalized] = {
                        'affiliation': affiliation,  # Original
                        'location': location,
                        'lat': lat,
                        'long': long
                    }
    except Exception as e:
        print(f"[WARNING] Error loading cache: {e}")
    
    return cache


def lookup_cache(affiliation: str, cache: Dict[str, Dict[str, str]], 
                 fuzzy_threshold: float = 0.85) -> Optional[Dict[str, str]]:
    """
    Look up affiliation in cache with exact and fuzzy matching.
    
    Args:
        affiliation: Affiliation string to look up
        cache: Cache dictionary
        fuzzy_threshold: Similarity threshold for fuzzy matching (0-1)
    
    Returns:
        Cached entry if found, None otherwise
    """
    normalized = normalize_for_cache(affiliation)
    
    # Exact match
    if normalized in cache:
        return cache[normalized]
    
    # Fuzzy match - check if any cached affiliation is similar
    best_match = None
    best_score = 0.0
    
    for cached_normalized, cached_entry in cache.items():
        # Check if one contains the other (for multi-institution strings)
        if normalized in cached_normalized or cached_normalized in normalized:
            # Prefer longer match (more specific)
            score = min(len(normalized), len(cached_normalized)) / max(len(normalized), len(cached_normalized))
            if score > best_score:
                best_score = score
                best_match = cached_entry
        
        # Sequence similarity
        similarity = SequenceMatcher(None, normalized, cached_normalized).ratio()
        if similarity > best_score and similarity >= fuzzy_threshold:
            best_score = similarity
            best_match = cached_entry
    
    return best_match if best_score >= fuzzy_threshold else None


def update_cache(affiliation: str, location: str, lat: float, long: float,
                cache_file: str = "affiliations_cache.csv") -> None:
    """
    Add or update an entry in the cache file.
    """
    # Check if already exists
    cache = load_cache(cache_file)
    normalized = normalize_for_cache(affiliation)
    
    if normalized in cache:
        # Already exists, skip
        return
    
    # Append to cache file
    file_exists = os.path.exists(cache_file)
    
    with open(cache_file, 'a', newline='', encoding='utf-8') as f:
        fieldnames = ['affiliation', 'location', 'lat', 'long']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        
        if not file_exists:
            writer.writeheader()
        
        writer.writerow({
            'affiliation': affiliation,
            'location': location,
            'lat': lat,
            'long': long
        })


def extract_unique_affiliations(csv_path: str) -> List[str]:
    """
    Extract unique affiliations from the authors CSV file.
    
    Returns:
        List of unique affiliation strings
    """
    affiliations = set()
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            affiliation = row.get('Affiliation', '').strip()
            if affiliation:
                affiliations.add(affiliation)
    
    return sorted(list(affiliations))


def main():
    parser = argparse.ArgumentParser(
        description='Extract unique affiliations from authors CSV and geocode them',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python geocode_affiliations.py --csv "FRAG__Frame_Selection_Augmented_Generation_for_Lon/FRAG__Frame_Selection_Augmented_Generation_for_Lon_authors.csv"
  
  python geocode_affiliations.py --csv "authors.csv" --output "affiliations_geocoded.csv"
        """
    )
    
    parser.add_argument(
        '--csv',
        type=str,
        required=True,
        help='Path to authors CSV file (with Affiliation column)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output CSV file path (default: <input_folder>/affiliations_geocoded.csv)'
    )
    
    parser.add_argument(
        '--delay',
        type=float,
        default=1.0,
        help='Delay between geocoding requests in seconds (default: 1.0, required by Nominatim)'
    )
    
    parser.add_argument(
        '--api-key',
        type=str,
        default=None,
        help='NVIDIA API key for LLM normalization (optional, improves success rate)'
    )
    
    parser.add_argument(
        '--use-llm',
        action='store_true',
        help='Use LLM to normalize affiliations before geocoding (requires --api-key)'
    )
    
    parser.add_argument(
        '--use-llm-location',
        action='store_true',
        help='Use LLM to directly get location information (requires --api-key). More accurate but slower.'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default='openai/openai/gpt-5.1',
        help='NVIDIA NIM model name for LLM normalization (default: openai/openai/gpt-5.1)'
    )
    
    parser.add_argument(
        '--cache-file',
        type=str,
        default='affiliations_cache.csv',
        help='Path to global cache file (default: affiliations_cache.csv)'
    )
    
    parser.add_argument(
        '--no-cache',
        action='store_true',
        help='Disable cache lookup (geocode everything fresh)'
    )
    
    args = parser.parse_args()
    
    # Get API key from argument or environment
    api_key = args.api_key or os.getenv('NVIDIA_API_KEY')
    use_llm = args.use_llm and api_key is not None
    use_llm_location = args.use_llm_location and api_key is not None
    
    # Check if CSV file exists
    if not os.path.exists(args.csv):
        print(f"[ERROR] CSV file not found: {args.csv}")
        return
    
    print(f"\n{'='*60}")
    print("Geocoding Affiliations")
    print(f"Input CSV: {args.csv}")
    print(f"{'='*60}\n")
    
    # Load cache
    cache = {}
    cache_hits = 0
    if not args.no_cache:
        print("Step 1: Loading cache...")
        cache = load_cache(args.cache_file)
        print(f"Loaded {len(cache)} cached affiliations from {args.cache_file}\n")
    
    # Extract unique affiliations
    print("Step 2: Extracting unique affiliations...")
    unique_affiliations = extract_unique_affiliations(args.csv)
    print(f"Found {len(unique_affiliations)} unique affiliations\n")
    
    if not unique_affiliations:
        print("[ERROR] No affiliations found in CSV file")
        return
    
    # Initialize geocoder
    print("Step 3: Initializing geocoder...")
    geolocator = Nominatim(user_agent='citation_mapper_affiliations')
    print("Geocoder ready")
    if use_llm_location:
        print("LLM location lookup: ENABLED (GPT will find locations directly)")
    elif use_llm:
        print("LLM normalization: ENABLED (will improve success rate)")
    if not args.no_cache:
        print(f"Cache: ENABLED ({len(cache)} entries)")
    print()
    
    # Geocode each affiliation
    total_affiliations = len(unique_affiliations)
    print("Step 4: Geocoding affiliations (this may take a while)...")
    if use_llm_location:
        print("Note: Using LLM to get location information, then geocoding")
    elif use_llm:
        print("Note: Using LLM to normalize affiliations, then geocoding")
    if not args.no_cache:
        print("Note: Checking cache first, then geocoding if not found")
    print("Note: Nominatim requires rate limiting (1 request/second)")
    if args.delay > 0:
        estimated_seconds = int(total_affiliations * args.delay)
        estimated_minutes = estimated_seconds // 60
        estimated_secs = estimated_seconds % 60
        print(f"Estimated time: ~{estimated_minutes}m {estimated_secs}s")
    print()
    
    results = []
    successful = 0
    failed = 0
    new_geocodes = 0
    
    for idx, affiliation in enumerate(unique_affiliations, 1):
        # Calculate percentage and progress bar
        percentage = int((idx / total_affiliations) * 100)
        bar_width = 20
        filled = int((idx / total_affiliations) * bar_width)
        bar = '█' * filled + '░' * (bar_width - filled)
        
        # Truncate affiliation name for display (max 50 chars)
        display_affiliation = affiliation[:50] + "..." if len(affiliation) > 50 else affiliation
        
        print(f"[{idx}/{total_affiliations}] ({percentage}%) [{bar}] {display_affiliation}", end='', flush=True)
        
        location = None
        lat = None
        lon = None
        from_cache = False
        
        # Check cache first
        if not args.no_cache:
            cached = lookup_cache(affiliation, cache)
            if cached:
                location = cached['location']
                lat = cached['lat']
                lon = cached['long']
                cache_hits += 1
                from_cache = True
        
        # If not in cache, geocode
        if not location or not lat or not lon:
            location, lat, lon = geocode_affiliation(affiliation, geolocator, max_attempts=3, 
                                                    api_key=api_key, use_llm=use_llm, 
                                                    use_llm_location=use_llm_location)
            
            # Update cache if successful
            if location and lat is not None and lon is not None:
                if not args.no_cache:
                    try:
                        update_cache(affiliation, location, float(lat), float(lon), args.cache_file)
                        new_geocodes += 1
                    except Exception as e:
                        print(f"\n  [WARNING] Failed to update cache: {e}", end='', flush=True)
        
        if location and lat is not None and lon is not None:
            results.append({
                'affiliation': affiliation,
                'location': location,
                'lat': lat,
                'long': lon
            })
            successful += 1
            status_text = " (cached)" if from_cache else ""
            print(f" ✓{status_text}")
        else:
            # Still add to results but with empty location/coordinates
            results.append({
                'affiliation': affiliation,
                'location': '',
                'lat': '',
                'long': ''
            })
            failed += 1
            print(f" ✗ Failed")
        
        # Rate limiting (required by Nominatim) - only if we actually geocoded
        if not args.no_cache and not lookup_cache(affiliation, cache):
            time.sleep(args.delay)
    
    # Determine output path
    if args.output:
        output_file = args.output
    else:
        # Save in same folder as input CSV
        csv_dir = os.path.dirname(os.path.abspath(args.csv))
        if csv_dir:
            output_file = os.path.join(csv_dir, 'affiliations_geocoded.csv')
        else:
            output_file = 'affiliations_geocoded.csv'
    
    # Write results to CSV
    print(f"\nStep 5: Saving results to {output_file}...")
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['affiliation', 'location', 'lat', 'long']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    # Print summary
    print(f"\n{'='*60}")
    print("Summary:")
    print(f"  Total unique affiliations: {len(unique_affiliations)}")
    if not args.no_cache:
        print(f"  Cache hits: {cache_hits}")
        print(f"  New geocodes: {new_geocodes}")
        print(f"  Cache size: {len(cache) + new_geocodes} entries")
    print(f"  Successfully geocoded: {successful}")
    print(f"  Failed to geocode: {failed}")
    print(f"  Success rate: {successful/len(unique_affiliations)*100:.1f}%")
    print(f"  Output file: {output_file}")
    if not args.no_cache:
        print(f"  Cache file: {args.cache_file}")
    print(f"{'='*60}\n")
    
    if failed > 0:
        print("Note: Some affiliations could not be geocoded.")
        print("You may need to manually correct them in the CSV file.")


if __name__ == '__main__':
    main()
