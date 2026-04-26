"""
GDELT BigQuery Fetcher for Site-Watch
Queries GDELT via BigQuery for military construction with precise geocoding.

Usage:
    python gdelt_bigquery.py --test           # Test connection
    python gdelt_bigquery.py --military       # Military construction events
    python gdelt_bigquery.py --query custom   # Custom query
"""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

try:
    from google.cloud import bigquery
    import pandas as pd
except ImportError:
    print("Missing dependencies. Run:")
    print("  pip install google-cloud-bigquery pandas pyarrow db-dtypes")
    exit(1)


# =============================================================================
# BigQuery Client
# =============================================================================

def get_client() -> bigquery.Client:
    """Get authenticated BigQuery client."""
    return bigquery.Client()


def run_query(query: str, client: bigquery.Client | None = None) -> pd.DataFrame:
    """Run a BigQuery query and return results as DataFrame."""
    if client is None:
        client = get_client()

    print(f"Running query ({len(query)} chars)...")
    job = client.query(query)
    df = job.to_dataframe()
    print(f"Returned {len(df)} rows")
    return df


# =============================================================================
# GDELT Tables Reference
# =============================================================================

GDELT_TABLES = {
    "events": "gdelt-bq.gdeltv2.events",           # Structured events with geocoding
    "gkg": "gdelt-bq.gdeltv2.gkg",                 # Global Knowledge Graph - richest data
    "mentions": "gdelt-bq.gdeltv2.eventmentions",  # Event mentions in articles
}

# CAMEO Event Codes relevant to military/construction
MILITARY_EVENT_CODES = {
    "14": "Protest",
    "15": "Exhibit military posture",
    "17": "Coerce",
    "18": "Assault",
    "19": "Fight",
    "20": "Mass violence",
}


# =============================================================================
# Queries for Military/Construction Intelligence
# =============================================================================

def query_military_events(
    days_back: int = 30,
    countries: list[str] | None = None,
    limit: int = 1000,
) -> str:
    """
    Query GDELT Events table for military-related events with geocoding.

    Returns events with precise lat/lon coordinates.
    """
    country_filter = ""
    if countries:
        codes = "', '".join(countries)
        country_filter = f"AND ActionGeo_CountryCode IN ('{codes}')"

    return f"""
    SELECT
        PARSE_DATE('%Y%m%d', CAST(SQLDATE AS STRING)) AS event_date,
        Actor1Name,
        Actor1CountryCode,
        Actor2Name,
        Actor2CountryCode,
        EventCode,
        EventBaseCode,
        GoldsteinScale,
        NumMentions,
        NumSources,
        NumArticles,
        AvgTone,
        ActionGeo_Type,
        ActionGeo_FullName,
        ActionGeo_CountryCode,
        ActionGeo_Lat,
        ActionGeo_Long,
        ActionGeo_FeatureID,
        SOURCEURL
    FROM `{GDELT_TABLES['events']}`
    WHERE
        SQLDATE >= CAST(FORMAT_DATE('%Y%m%d', DATE_SUB(CURRENT_DATE(), INTERVAL {days_back} DAY)) AS INT64)
        AND ActionGeo_Lat IS NOT NULL
        AND ActionGeo_Long IS NOT NULL
        AND (
            EventCode LIKE '15%'  -- Military posture
            OR EventCode LIKE '17%'  -- Coerce
            OR EventCode LIKE '18%'  -- Assault
            OR EventCode LIKE '19%'  -- Fight
            OR EventCode LIKE '20%'  -- Mass violence
        )
        {country_filter}
    ORDER BY SQLDATE DESC, NumMentions DESC
    LIMIT {limit}
    """


def query_gkg_military_construction(
    days_back: int = 30,
    limit: int = 500,
) -> str:
    """
    Query GDELT GKG for articles about military construction/infrastructure.

    GKG has the richest location data - V2Locations contains:
    - Location type (country, state, city, landmark)
    - Lat/Lon coordinates
    - Feature IDs
    """
    return f"""
    SELECT
        DATE,
        SourceCommonName,
        DocumentIdentifier AS url,
        V2Themes,
        V2Locations,
        V2Organizations,
        V2Tone,
        SUBSTR(V2Locations, 1, 500) AS locations_preview
    FROM `{GDELT_TABLES['gkg']}`
    WHERE
        DATE >= CAST(FORMAT_TIMESTAMP('%Y%m%d%H%M%S', TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL {days_back} DAY)) AS INT64)
        AND (
            -- Military + Construction themes
            (V2Themes LIKE '%MILITARY%' AND V2Themes LIKE '%BUILD%')
            OR (V2Themes LIKE '%MILITARY%' AND V2Themes LIKE '%CONSTRUCT%')
            OR (V2Themes LIKE '%MILITARY%' AND V2Themes LIKE '%INFRASTRUCTURE%')
            OR V2Themes LIKE '%MILITARY_BASE%'
            OR V2Themes LIKE '%WMD%'
            OR V2Themes LIKE '%NUCLEAR%'
            -- Satellite imagery mentions often indicate precise locations
            OR (V2Themes LIKE '%SATELLITE%' AND V2Themes LIKE '%MILITARY%')
        )
        AND V2Locations IS NOT NULL
        AND V2Locations != ''
    ORDER BY DATE DESC
    LIMIT {limit}
    """


def query_gkg_with_coordinates(
    themes: list[str],
    days_back: int = 30,
    limit: int = 500,
) -> str:
    """
    Query GKG and extract coordinates from V2Locations field.

    V2Locations format: Type#Name#CountryCode#ADM1Code#ADM2Code#Lat#Long#FeatureID;...
    """
    theme_conditions = " OR ".join([f"V2Themes LIKE '%{t}%'" for t in themes])

    return f"""
    WITH raw_articles AS (
        SELECT
            DATE,
            SourceCommonName,
            DocumentIdentifier AS url,
            V2Themes,
            V2Locations,
            V2Tone
        FROM `{GDELT_TABLES['gkg']}`
        WHERE
            DATE >= CAST(FORMAT_TIMESTAMP('%Y%m%d%H%M%S', TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL {days_back} DAY)) AS INT64)
            AND ({theme_conditions})
            AND V2Locations IS NOT NULL
            AND V2Locations != ''
    ),
    -- Split V2Locations into individual locations
    locations_split AS (
        SELECT
            DATE,
            SourceCommonName,
            url,
            V2Themes,
            SPLIT(V2Locations, ';') AS location_array
        FROM raw_articles
    ),
    -- Unnest and parse each location
    parsed_locations AS (
        SELECT
            DATE,
            SourceCommonName,
            url,
            V2Themes,
            loc,
            SPLIT(loc, '#') AS loc_parts
        FROM locations_split, UNNEST(location_array) AS loc
        WHERE loc != ''
    )
    SELECT
        DATE,
        SourceCommonName,
        url,
        V2Themes,
        loc_parts[SAFE_OFFSET(0)] AS location_type,
        loc_parts[SAFE_OFFSET(1)] AS location_name,
        loc_parts[SAFE_OFFSET(2)] AS country_code,
        loc_parts[SAFE_OFFSET(3)] AS adm1_code,
        loc_parts[SAFE_OFFSET(4)] AS adm2_code,
        SAFE_CAST(loc_parts[SAFE_OFFSET(5)] AS FLOAT64) AS latitude,
        SAFE_CAST(loc_parts[SAFE_OFFSET(6)] AS FLOAT64) AS longitude,
        loc_parts[SAFE_OFFSET(7)] AS feature_id
    FROM parsed_locations
    WHERE
        -- Only keep entries with valid coordinates
        SAFE_CAST(loc_parts[SAFE_OFFSET(5)] AS FLOAT64) IS NOT NULL
        AND SAFE_CAST(loc_parts[SAFE_OFFSET(6)] AS FLOAT64) IS NOT NULL
        -- Filter for more precise location types (not just country-level)
        AND loc_parts[SAFE_OFFSET(0)] IN ('3', '4', '5')  -- City, landmark, or more specific
    ORDER BY DATE DESC
    LIMIT {limit}
    """


def query_specific_region(
    region_name: str,
    days_back: int = 90,
    limit: int = 500,
) -> str:
    """
    Query for military/construction news in a specific region.
    """
    return f"""
    SELECT
        PARSE_DATE('%Y%m%d', CAST(SQLDATE AS STRING)) AS event_date,
        Actor1Name,
        Actor2Name,
        EventCode,
        GoldsteinScale,
        NumMentions,
        ActionGeo_FullName,
        ActionGeo_Lat,
        ActionGeo_Long,
        SOURCEURL
    FROM `{GDELT_TABLES['events']}`
    WHERE
        SQLDATE >= CAST(FORMAT_DATE('%Y%m%d', DATE_SUB(CURRENT_DATE(), INTERVAL {days_back} DAY)) AS INT64)
        AND ActionGeo_Lat IS NOT NULL
        AND (
            LOWER(ActionGeo_FullName) LIKE LOWER('%{region_name}%')
            OR LOWER(Actor1Name) LIKE LOWER('%{region_name}%')
            OR LOWER(Actor2Name) LIKE LOWER('%{region_name}%')
        )
    ORDER BY SQLDATE DESC, NumMentions DESC
    LIMIT {limit}
    """


# =============================================================================
# Output Functions
# =============================================================================

def to_geojson(df: pd.DataFrame, lat_col: str = "latitude", lon_col: str = "longitude") -> dict:
    """Convert DataFrame with lat/lon to GeoJSON."""
    features = []

    for _, row in df.iterrows():
        lat = row.get(lat_col) or row.get("ActionGeo_Lat")
        lon = row.get(lon_col) or row.get("ActionGeo_Long")

        if pd.isna(lat) or pd.isna(lon):
            continue

        properties = {k: str(v) if pd.notna(v) else None for k, v in row.items()
                      if k not in [lat_col, lon_col, "ActionGeo_Lat", "ActionGeo_Long"]}

        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [float(lon), float(lat)]
            },
            "properties": properties
        })

    return {
        "type": "FeatureCollection",
        "features": features,
        "metadata": {
            "generated": datetime.now().isoformat(),
            "source": "GDELT BigQuery",
            "count": len(features)
        }
    }


def save_results(df: pd.DataFrame, name: str, output_dir: Path = Path(".")):
    """Save results as CSV and GeoJSON."""
    output_dir = Path(output_dir)

    # CSV
    csv_path = output_dir / f"{name}.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    # GeoJSON (if has coordinates)
    lat_cols = ["latitude", "ActionGeo_Lat"]
    lon_cols = ["longitude", "ActionGeo_Long"]

    has_coords = any(col in df.columns for col in lat_cols + lon_cols)

    if has_coords:
        geojson = to_geojson(df)
        geojson_path = output_dir / f"{name}.geojson"
        with open(geojson_path, "w") as f:
            json.dump(geojson, f, indent=2)
        print(f"Saved: {geojson_path} ({len(geojson['features'])} features)")


# =============================================================================
# CLI
# =============================================================================

def test_connection():
    """Test BigQuery connection."""
    print("Testing BigQuery connection...")
    try:
        client = get_client()
        query = "SELECT 1 as test"
        result = client.query(query).to_dataframe()
        print("✓ Connection successful!")
        print(f"  Project: {client.project}")
        return True
    except Exception as e:
        print(f"✗ Connection failed: {e}")
        print("\nMake sure you've run:")
        print("  gcloud auth application-default login")
        return False


def main():
    parser = argparse.ArgumentParser(description="GDELT BigQuery Fetcher for Site-Watch")
    parser.add_argument("--test", action="store_true", help="Test BigQuery connection")
    parser.add_argument("--military", action="store_true", help="Query military events")
    parser.add_argument("--construction", action="store_true", help="Query military construction articles")
    parser.add_argument("--region", type=str, help="Query specific region (e.g., 'Belarus', 'Zaporizhzhia')")
    parser.add_argument("--days", type=int, default=30, help="Days to look back (default: 30)")
    parser.add_argument("--limit", type=int, default=500, help="Max results (default: 500)")
    parser.add_argument("--countries", type=str, help="Country codes, comma-separated (e.g., 'RS,UP,CH')")
    parser.add_argument("--output", type=str, default=".", help="Output directory")

    args = parser.parse_args()

    if args.test:
        test_connection()
        return

    client = get_client()
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)

    countries = args.countries.split(",") if args.countries else None

    if args.military:
        print("\n=== Military Events ===")
        query = query_military_events(
            days_back=args.days,
            countries=countries,
            limit=args.limit
        )
        df = run_query(query, client)
        if not df.empty:
            save_results(df, f"military_events_{args.days}d", output_dir)
            print(f"\nSample locations:")
            for _, row in df.head(10).iterrows():
                print(f"  {row['ActionGeo_FullName']}: {row['ActionGeo_Lat']}, {row['ActionGeo_Long']}")

    if args.construction:
        print("\n=== Military Construction Articles (GKG) ===")
        themes = ["MILITARY", "CONSTRUCT", "BUILD", "INFRASTRUCTURE", "SATELLITE"]
        query = query_gkg_with_coordinates(
            themes=themes,
            days_back=args.days,
            limit=args.limit
        )
        df = run_query(query, client)
        if not df.empty:
            save_results(df, f"construction_gkg_{args.days}d", output_dir)
            print(f"\nSample locations:")
            for _, row in df.head(10).iterrows():
                print(f"  {row['location_name']}: {row['latitude']}, {row['longitude']}")

    if args.region:
        print(f"\n=== Region: {args.region} ===")
        query = query_specific_region(
            region_name=args.region,
            days_back=args.days,
            limit=args.limit
        )
        df = run_query(query, client)
        if not df.empty:
            safe_name = args.region.lower().replace(" ", "_")
            save_results(df, f"region_{safe_name}_{args.days}d", output_dir)

    if not any([args.military, args.construction, args.region]):
        parser.print_help()
        print("\n\nExamples:")
        print("  python gdelt_bigquery.py --test")
        print("  python gdelt_bigquery.py --military --days 30")
        print("  python gdelt_bigquery.py --construction --days 60")
        print("  python gdelt_bigquery.py --region 'Belarus' --days 90")
        print("  python gdelt_bigquery.py --military --countries 'RS,UP' --days 30")


if __name__ == "__main__":
    main()
