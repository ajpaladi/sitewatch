"""
GDELT Fetcher for Site-Watch
Queries GDELT for military construction/infrastructure news with geocoded locations.

Two main approaches:
1. Free APIs (GEO API, DOC API) - Limited but no setup required
2. BigQuery - Full power, free tier (1TB/month), requires Google Cloud account
"""

import requests
import json
from urllib.parse import urlencode
from datetime import datetime
from pathlib import Path


# =============================================================================
# GDELT GEO API - Returns geocoded locations from news articles
# This is the most useful free API for our purposes
# =============================================================================

def fetch_geocoded_locations(
    query: str,
    timespan: str = "3months",
    output_format: str = "geojson",
) -> dict:
    """
    Fetch geocoded locations from GDELT GEO API.
    Returns places mentioned in articles matching the query with lat/lon coordinates.

    Args:
        query: Search terms (e.g., "military construction russia")
        timespan: Time window - "1week", "1month", "3months", etc.
        output_format: "geojson" or "json"

    Returns:
        GeoJSON FeatureCollection with points
    """
    base_url = "https://api.gdeltproject.org/api/v2/geo/geo"

    params = {
        "query": query,
        "mode": "pointdata",
        "timespan": timespan,
        "format": output_format,
    }

    url = f"{base_url}?{urlencode(params)}"
    print(f"Query: {query}")
    print(f"URL: {url}\n")

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    return response.json()


def fetch_articles(
    query: str,
    timespan: str = "1month",
    max_records: int = 50,
) -> list[dict]:
    """
    Fetch article metadata from GDELT DOC API.
    Note: This API can be rate-limited and results vary.

    Args:
        query: Search terms
        timespan: Time window
        max_records: Max articles (up to 250)

    Returns:
        List of article dictionaries
    """
    base_url = "https://api.gdeltproject.org/api/v2/doc/doc"

    params = {
        "query": query,
        "mode": "artlist",
        "maxrecords": max_records,
        "timespan": timespan,
        "format": "json",
    }

    url = f"{base_url}?{urlencode(params)}"
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    data = response.json()
    return data.get("articles", [])


# =============================================================================
# Predefined queries for military/construction monitoring
# =============================================================================

QUERIES = {
    # General military construction
    "military_construction": "military construction",
    "military_base_satellite": "satellite images military base",
    "new_military_base": "new military base",

    # Russia-specific
    "russia_military_base": "russia military base construction",
    "russia_nuclear": "russia nuclear missile base",
    "russia_arctic": "russia arctic military",
    "oreshnik": "oreshnik missile",

    # China-specific
    "china_military": "china military base construction",
    "china_south_sea": "south china sea artificial island military",
    "china_belt_road": "belt and road military",

    # Other regions
    "iran_military": "iran military base",
    "north_korea_nuclear": "north korea nuclear site satellite",
    "nato_buildup": "nato military buildup",
}


def run_query(query_key: str, timespan: str = "3months") -> dict:
    """Run a predefined query and return GeoJSON results."""
    query = QUERIES.get(query_key, query_key)
    return fetch_geocoded_locations(query, timespan)


def save_geojson(data: dict, filename: str) -> str:
    """Save GeoJSON to file."""
    output_path = Path(filename)
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    return str(output_path.absolute())


# =============================================================================
# BigQuery SQL templates for more powerful queries
# =============================================================================

BIGQUERY_EXAMPLES = """
================================================================================
GDELT BigQuery Examples
================================================================================

Setup:
1. Go to https://console.cloud.google.com/bigquery
2. Create a project (free tier: 1TB queries/month)
3. Run these queries against the public GDELT dataset

--------------------------------------------------------------------------------
Example 1: Military events with geocoding (last 30 days)
--------------------------------------------------------------------------------

SELECT
  SQLDATE,
  Actor1Name,
  Actor2Name,
  EventCode,
  GoldsteinScale,
  NumMentions,
  ActionGeo_FullName,
  ActionGeo_Lat,
  ActionGeo_Long,
  SOURCEURL
FROM `gdelt-bq.gdeltv2.events`
WHERE
  SQLDATE >= FORMAT_DATE('%Y%m%d', DATE_SUB(CURRENT_DATE(), INTERVAL 30 DAY))
  AND (
    EventCode LIKE '14%'  -- Military action
    OR EventCode LIKE '19%'  -- Military engagement
  )
  AND ActionGeo_Lat IS NOT NULL
  AND (
    ActionGeo_CountryCode = 'RS'  -- Russia
    OR ActionGeo_CountryCode = 'UP'  -- Ukraine
    OR ActionGeo_CountryCode = 'CH'  -- China
    OR ActionGeo_CountryCode = 'IR'  -- Iran
  )
ORDER BY SQLDATE DESC
LIMIT 1000;

--------------------------------------------------------------------------------
Example 2: Articles mentioning military construction with themes
--------------------------------------------------------------------------------

SELECT
  DATE,
  SourceCommonName,
  DocumentIdentifier AS url,
  V2Themes,
  V2Locations,
  V2Tone
FROM `gdelt-bq.gdeltv2.gkg`
WHERE
  DATE >= FORMAT_DATE('%Y%m%d%H%M%S', TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 30 DAY))
  AND (
    V2Themes LIKE '%MILITARY%'
    AND (
      V2Themes LIKE '%CONSTRUCTION%'
      OR V2Themes LIKE '%INFRASTRUCTURE%'
    )
  )
LIMIT 500;

--------------------------------------------------------------------------------
Example 3: Specific country military activity over time
--------------------------------------------------------------------------------

SELECT
  PARSE_DATE('%Y%m%d', CAST(SQLDATE AS STRING)) AS event_date,
  ActionGeo_FullName,
  ActionGeo_Lat,
  ActionGeo_Long,
  COUNT(*) AS event_count
FROM `gdelt-bq.gdeltv2.events`
WHERE
  SQLDATE >= 20250101
  AND ActionGeo_CountryCode = 'RS'  -- Russia
  AND EventCode LIKE '14%'  -- Military
GROUP BY event_date, ActionGeo_FullName, ActionGeo_Lat, ActionGeo_Long
ORDER BY event_date DESC;

================================================================================
"""


def print_bigquery_examples():
    """Print BigQuery SQL examples."""
    print(BIGQUERY_EXAMPLES)


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    import time

    print("=" * 70)
    print("GDELT Site-Watch - Military Construction Monitor")
    print("=" * 70)
    print()

    # Run a few queries with delays to avoid rate limiting
    queries_to_run = [
        ("military_construction", "3months"),
        ("russia_military_base", "3months"),
        ("china_south_sea", "3months"),
    ]

    all_features = []

    for query_key, timespan in queries_to_run:
        print(f"\n>>> Query: {query_key}")
        print("-" * 50)

        try:
            result = run_query(query_key, timespan)
            features = result.get("features", [])
            print(f"Found {len(features)} locations:\n")

            for f in features[:10]:
                props = f.get("properties", {})
                coords = f.get("geometry", {}).get("coordinates", [])
                name = props.get("name", "Unknown")
                count = props.get("count", 0)
                lon, lat = coords if len(coords) == 2 else (None, None)
                print(f"  {name}: {count} articles (lat={lat}, lon={lon})")

            # Collect features for combined output
            for f in features:
                f["properties"]["query"] = query_key
            all_features.extend(features)

        except Exception as e:
            print(f"Error: {e}")

        time.sleep(2)  # Rate limit protection

    # Save combined GeoJSON
    if all_features:
        combined = {
            "type": "FeatureCollection",
            "features": all_features,
            "metadata": {
                "generated": datetime.now().isoformat(),
                "source": "GDELT GEO API",
            }
        }
        output_file = save_geojson(combined, "site_watch_locations.geojson")
        print(f"\n>>> Saved combined GeoJSON: {output_file}")
        print("    Visualize at: https://geojson.io/")

    # Print BigQuery examples for more power
    print("\n")
    print("=" * 70)
    print("For more powerful queries, use GDELT BigQuery (free tier available)")
    print("=" * 70)
    print("\nRun with --bigquery flag to see SQL examples")
    print("  python gdelt_fetch.py --bigquery")

    if "--bigquery" in __import__("sys").argv:
        print_bigquery_examples()
