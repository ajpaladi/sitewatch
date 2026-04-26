"""
Site-Watch CLI entry point.
"""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv

# Load .env file from project root
load_dotenv()


def main():
    parser = argparse.ArgumentParser(
        description="Site-Watch: Global construction & infrastructure monitoring"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Scrape command
    scrape_parser = subparsers.add_parser("scrape", help="Scrape OSINT sources")
    scrape_parser.add_argument(
        "--source",
        type=str,
        help="Source to scrape (e.g., militarnyi, 38north)",
    )
    scrape_parser.add_argument(
        "--all",
        action="store_true",
        help="Scrape all configured sources",
    )
    scrape_parser.add_argument(
        "--days",
        type=int,
        default=30,
        help="Days to look back (default: 30)",
    )
    scrape_parser.add_argument(
        "--output",
        type=str,
        default="data",
        help="Output directory (default: data)",
    )

    # List sources command
    subparsers.add_parser("sources", help="List available sources")

    # Extract command
    extract_parser = subparsers.add_parser("extract", help="Extract locations from articles using LLM")
    extract_parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input JSONL file with articles",
    )
    extract_parser.add_argument(
        "--output",
        type=str,
        default="data/extracted_sites.jsonl",
        help="Output file for extracted sites (default: data/extracted_sites.jsonl)",
    )
    extract_parser.add_argument(
        "--provider",
        type=str,
        choices=["claude", "ollama", "ner", "construction"],
        default="construction",
        help="Extraction method: 'construction' (default) for construction-focused extraction, 'ner' for general NER, 'claude' or 'ollama' for LLM",
    )
    extract_parser.add_argument(
        "--model",
        type=str,
        help="Model to use (default: claude-sonnet-4-20250514 for claude, llama3.1:8b for ollama)",
    )
    extract_parser.add_argument(
        "--limit",
        type=int,
        help="Limit number of articles to process (for testing)",
    )
    extract_parser.add_argument(
        "--geojson",
        type=str,
        help="Also output GeoJSON file (only sites with coordinates)",
    )
    extract_parser.add_argument(
        "--fetch-text",
        action="store_true",
        help="Fetch full article text from URLs (slower but better extraction)",
    )
    extract_parser.add_argument(
        "--workers",
        type=int,
        default=10,
        help="Concurrent API requests for Claude provider (default: 10)",
    )

    # Geocode command
    geocode_parser = subparsers.add_parser("geocode", help="Geocode extracted sites")
    geocode_parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input JSONL file with extracted sites",
    )
    geocode_parser.add_argument(
        "--output",
        type=str,
        help="Output JSONL file (default: overwrites input)",
    )
    geocode_parser.add_argument(
        "--geojson",
        type=str,
        default="data/sites.geojson",
        help="Output GeoJSON file (default: data/sites.geojson)",
    )
    geocode_parser.add_argument(
        "--provider",
        type=str,
        choices=["esri", "photon"],
        default="esri",
        help="Geocoding provider (default: esri)",
    )
    geocode_parser.add_argument(
        "--force",
        action="store_true",
        help="Re-geocode even if coordinates already exist",
    )
    geocode_parser.add_argument(
        "--min-precision",
        type=int,
        default=4,
        help="Minimum precision score to geocode (1-5, default: 4). Set to 1 to geocode all.",
    )
    geocode_parser.add_argument(
        "--use-embeddings",
        action="store_true",
        help="Use sentence transformer embeddings to filter high-precision locations (recommended)",
    )
    geocode_parser.add_argument(
        "--buffer",
        type=int,
        default=500,
        help="Buffer around each point in meters for bbox (default: 500)",
    )

    # Imagery command
    imagery_parser = subparsers.add_parser("imagery", help="Search Sentinel imagery for geocoded sites")
    imagery_parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input GeoJSON file with geocoded sites (must have bbox property)",
    )
    imagery_parser.add_argument(
        "--output",
        type=str,
        default="data/sentinel_imagery.csv",
        help="Output CSV file (default: data/sentinel_imagery.csv)",
    )
    imagery_parser.add_argument(
        "--collection",
        type=str,
        default="sentinel-2-l2a",
        help="STAC collection ID (default: sentinel-2-l2a)",
    )
    imagery_parser.add_argument(
        "--max-cloud",
        type=float,
        default=10.0,
        help="Maximum cloud cover percentage (default: 10)",
    )
    imagery_parser.add_argument(
        "--max-snow",
        type=float,
        default=10.0,
        help="Maximum snow/ice percentage (default: 10)",
    )
    imagery_parser.add_argument(
        "--days-before",
        type=int,
        default=30,
        help="Days before publication date to search (default: 30)",
    )
    imagery_parser.add_argument(
        "--days-after",
        type=int,
        default=30,
        help="Days after publication date to search (default: 30)",
    )
    imagery_parser.add_argument(
        "--monthly",
        action="store_true",
        help="Keep only 1 image per site per month (best cloud cover). Great for change detection.",
    )
    imagery_parser.add_argument(
        "--yoy",
        action="store_true",
        help="Year-over-year mode: search two narrow windows per site (pub date and pub date - 1yr), "
             "keep the single lowest-cloud scene in each. Produces exactly 2 images per site. "
             "Overrides --monthly, --days-before, --days-after.",
    )
    imagery_parser.add_argument(
        "--yoy-window-days",
        type=int,
        default=15,
        help="Half-width in days of each YoY search window (default: 15, so each window is 30 days wide).",
    )
    imagery_parser.add_argument(
        "--years-back",
        type=str,
        default="1",
        help="Comma-separated list of year offsets for the 'before' windows. "
             "E.g. '1' (default), '3', or '1,3,5' to search pub-1yr, pub-3yr, pub-5yr. "
             "Further-back windows are the crop-land baseline for a crop->construction trajectory.",
    )
    imagery_parser.add_argument(
        "--min-coverage",
        type=float,
        default=0.95,
        help="Reject Sentinel-2 tiles whose footprint covers less than this fraction of the "
             "site bbox (default: 0.95). Prevents sliver/edge clips. Set to 0 to disable.",
    )
    imagery_parser.add_argument(
        "--no-date-filter",
        action="store_true",
        help="Don't filter by publication date (fetch all available imagery)",
    )
    imagery_parser.add_argument(
        "--max-age-days",
        type=int,
        default=730,
        help="Maximum age of imagery in days from today (default: 730 = 2 years)",
    )
    imagery_parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of parallel workers (default: 8)",
    )

    # Download command
    download_parser = subparsers.add_parser("download", help="Download and crop Sentinel imagery to per-site folders")
    download_parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input CSV file from imagery search",
    )
    download_parser.add_argument(
        "--output",
        type=str,
        default="data/sites",
        help="Output directory for site folders (default: data/sites)",
    )
    download_parser.add_argument(
        "--bands",
        type=str,
        default="visual,B02,B03,B04,B05,B06,B07,B08,B11,B12",
        help="Comma-separated bands to download (default: visual + all analysis bands)",
    )
    download_parser.add_argument(
        "--sites",
        type=str,
        help="Comma-separated site names to filter (default: all)",
    )
    download_parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel download workers (default: 4)",
    )
    download_parser.add_argument(
        "--limit",
        type=int,
        help="Limit number of sites to download (for testing)",
    )
    download_parser.add_argument(
        "--crop",
        action="store_true",
        help="Crop imagery to site bbox instead of downloading full tile",
    )
    download_parser.add_argument(
        "--no-refresh",
        action="store_true",
        help="Skip SAS token refresh before downloading",
    )

    # Detect command
    detect_parser = subparsers.add_parser("detect", help="Run change detection on downloaded site imagery")
    detect_parser.add_argument(
        "--input",
        type=str,
        default="data/sites",
        help="Input directory with site folders (default: data/sites)",
    )
    detect_parser.add_argument(
        "--output",
        type=str,
        default="data/change",
        help="Output directory for change results (default: data/change)",
    )
    detect_parser.add_argument(
        "--threshold",
        type=float,
        default=0.15,
        help="Change score threshold for flagging (0-1, default: 0.15)",
    )
    detect_parser.add_argument(
        "--geojson",
        type=str,
        default="data/sites.geojson",
        help="GeoJSON file with site bboxes for cropping (default: data/sites.geojson)",
    )
    detect_parser.add_argument(
        "--buffer",
        type=int,
        default=2000,
        help="Buffer in meters around site bbox (default: 2000)",
    )
    detect_parser.add_argument(
        "--method",
        type=str,
        choices=["bandmath", "prithvi", "index"],
        default="index",
        help="Change detection method: 'index' (NDVI/NDBI per-pixel, default), 'prithvi' (foundation model), 'bandmath' (RGB diff)",
    )
    detect_parser.add_argument(
        "--save-diffs",
        action="store_true",
        help="Save visual diff images",
    )
    detect_parser.add_argument(
        "--all-diffs",
        action="store_true",
        help="Save diffs for all pairs, not just flagged ones",
    )

    # Hotspots command — persistent change detection across YoY baselines
    hotspots_parser = subparsers.add_parser(
        "hotspots",
        help="Detect persistent change hotspots across multiple baseline-to-anchor comparisons",
    )
    hotspots_parser.add_argument(
        "--input",
        type=str,
        default="data/sites",
        help="Directory with per-site image folders (default: data/sites)",
    )
    hotspots_parser.add_argument(
        "--output",
        type=str,
        default="data/change",
        help="Output directory (default: data/change)",
    )
    hotspots_parser.add_argument(
        "--pixel-threshold",
        type=float,
        default=0.10,
        help="Per-pixel construction_map threshold for 'hot' (default: 0.10). "
             "Each pair votes 1 if its pixel is above this.",
    )
    hotspots_parser.add_argument(
        "--persistence-min",
        type=int,
        default=2,
        help="Minimum number of pair votes for a pixel to be 'persistent' (default: 2). "
             "Raise to be stricter; lower to tolerate fast projects with 1 supporting pair.",
    )
    hotspots_parser.add_argument(
        "--min-polygon-area",
        type=float,
        default=500.0,
        help="Drop vectorized polygons smaller than this in m² (default: 500). "
             "500 m² ≈ 5 Sentinel-2 pixels, filters micro-artifacts.",
    )
    hotspots_parser.add_argument(
        "--morph-kernel",
        type=int,
        default=3,
        help="Morphological opening kernel in pixels to kill speckle (default: 3). "
             "Set to 0 or 1 to disable.",
    )
    hotspots_parser.add_argument(
        "--no-overlays",
        action="store_true",
        help="Skip per-site PNG overlay generation (faster if you only want the GeoJSON).",
    )

    # Imagery refresh command
    refresh_parser = subparsers.add_parser("imagery-refresh", help="Refresh expired SAS tokens in imagery CSV")
    refresh_parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input CSV file with imagery URLs",
    )
    refresh_parser.add_argument(
        "--output",
        type=str,
        help="Output CSV file (default: overwrites input)",
    )
    refresh_parser.add_argument(
        "--collection",
        type=str,
        default="sentinel-2-l2a",
        help="STAC collection ID (default: sentinel-2-l2a)",
    )

    args = parser.parse_args()

    if args.command == "scrape":
        from site_watch.scrapers import SCRAPERS

        output_dir = Path(args.output)
        output_dir.mkdir(exist_ok=True)

        if args.all:
            sources = list(SCRAPERS.keys())
        elif args.source:
            sources = [args.source]
        else:
            parser.error("Specify --source or --all")
            return

        all_articles = []

        for source in sources:
            if source not in SCRAPERS:
                print(f"Unknown source: {source}")
                continue

            print(f"\n>>> Scraping: {source}")
            scraper = SCRAPERS[source]()

            try:
                articles = list(scraper.fetch_articles(days_back=args.days))
                print(f"    Found {len(articles)} articles")
                all_articles.extend(articles)

                # Save per-source JSONL
                source_file = output_dir / f"{source}_articles.jsonl"
                with open(source_file, "w") as f:
                    for article in articles:
                        record = {
                            "title": article.title,
                            "source": article.source_name,
                            "published_date": article.published_date.isoformat() if article.published_date else None,
                            "text": article.text[:5000] if article.text else None,  # Truncate for storage
                            "scraped_at": datetime.utcnow().isoformat(),
                            "url": article.url,
                        }
                        f.write(json.dumps(record) + "\n")
                print(f"    Saved to: {source_file}")

            except Exception as e:
                print(f"    Error: {e}")
                import traceback
                traceback.print_exc()

        # Save combined output
        if all_articles:
            combined_file = output_dir / f"articles_{datetime.now().strftime('%Y%m%d')}.jsonl"
            with open(combined_file, "w") as f:
                for article in all_articles:
                    record = {
                        "title": article.title,
                        "source": article.source_name,
                        "published_date": article.published_date.isoformat() if article.published_date else None,
                        "text": article.text[:5000] if article.text else None,
                        "scraped_at": datetime.utcnow().isoformat(),
                        "url": article.url,
                    }
                    f.write(json.dumps(record) + "\n")
            print(f"\n>>> Combined output: {combined_file}")
            print(f"    Total articles: {len(all_articles)}")

    elif args.command == "sources":
        from site_watch.scrapers import SCRAPERS

        print("\nAvailable sources:")
        for name, scraper_cls in SCRAPERS.items():
            print(f"  - {name}: {scraper_cls.base_url}")

    elif args.command == "extract":
        from site_watch.extractors import LLMExtractor, NERExtractor, load_articles_from_jsonl
        from site_watch.extractors.construction_extractor import ConstructionExtractor
        from site_watch.scrapers.base import save_to_jsonl, save_to_geojson

        print(f"\n>>> Loading articles from: {args.input}")
        articles = load_articles_from_jsonl(args.input)
        print(f"    Loaded {len(articles)} articles")

        if args.limit:
            articles = articles[: args.limit]
            print(f"    Limited to {len(articles)} articles")

        if args.provider == "construction":
            print(f"\n>>> Extracting with Construction extractor (finds new/expanded sites)")
            try:
                extractor = ConstructionExtractor()
            except Exception as e:
                print(f"    Error initializing construction extractor: {e}")
                return
        elif args.provider == "ner":
            print(f"\n>>> Extracting with NER + regex (fast, no API calls)")
            try:
                extractor = NERExtractor(use_precision_filter=True)
            except Exception as e:
                print(f"    Error initializing NER extractor: {e}")
                return
        else:
            print(f"\n>>> Extracting with {args.provider} ({args.model or 'default model'})")
            try:
                extractor = LLMExtractor(
                    provider=args.provider,
                    model=args.model,
                    workers=getattr(args, "workers", 10),
                )
            except Exception as e:
                print(f"    Error initializing extractor: {e}")
                return

        # Check if fetch_text is supported by this extractor
        fetch_text = getattr(args, 'fetch_text', False)
        if fetch_text and hasattr(extractor, 'fetch_full_text'):
            sites = list(extractor.extract_from_articles(articles, verbose=True, fetch_text=True))
        else:
            sites = list(extractor.extract_from_articles(articles, verbose=True))
        print(f"\n>>> Extracted {len(sites)} site(s) from {len(articles)} articles")

        # Save results
        output_path = Path(args.output)
        output_path.parent.mkdir(exist_ok=True)
        save_to_jsonl(sites, str(output_path))

        if args.geojson:
            geojson_path = Path(args.geojson)
            geojson_path.parent.mkdir(exist_ok=True)
            save_to_geojson(sites, str(geojson_path))

        # Summary stats
        with_coords = sum(1 for s in sites if s.latitude and s.longitude)
        print(f"\n>>> Summary:")
        print(f"    Total locations extracted: {len(sites)}")
        print(f"    Sites with coordinates: {with_coords}")

        # Precision distribution
        precision_counts = {5: 0, 4: 0, 3: 0, 2: 0, 1: 0, None: 0}
        for s in sites:
            p = s.precision if s.precision in precision_counts else None
            precision_counts[p] += 1

        print(f"\n    Precision distribution:")
        print(f"      5 (exact coords):    {precision_counts[5]}")
        print(f"      4 (named facility):  {precision_counts[4]}")
        print(f"      3 (town/village):    {precision_counts[3]}")
        print(f"      2 (city):            {precision_counts[2]}")
        print(f"      1 (region/country):  {precision_counts[1]}")
        if precision_counts[None]:
            print(f"      No precision:        {precision_counts[None]}")

        high_precision = precision_counts[5] + precision_counts[4]
        print(f"\n    High precision (4+) for geocoding: {high_precision}")

        countries = set()
        for s in sites:
            if s.country:
                c = s.country if isinstance(s.country, str) else str(s.country)
                countries.add(c)
        print(f"    Countries: {countries}")
        facility_types = set()
        for s in sites:
            if s.facility_type:
                ft = s.facility_type if isinstance(s.facility_type, str) else str(s.facility_type)
                facility_types.add(ft)
        print(f"    Facility types: {facility_types}")

    elif args.command == "geocode":
        from site_watch.geocoding import SiteGeocoder, ESRIGeocoder, load_sites_from_jsonl
        from site_watch.scrapers.base import save_to_jsonl, save_to_geojson

        print(f"\n>>> Loading sites from: {args.input}")
        all_sites = load_sites_from_jsonl(args.input)
        print(f"    Loaded {len(all_sites)} sites")

        # Filter sites by precision
        if args.use_embeddings:
            # Use sentence transformer embeddings for filtering
            from site_watch.classifiers import filter_high_precision
            sites = filter_high_precision(all_sites, verbose=True)
        else:
            # Use LLM-assigned precision scores
            precision_counts = {5: 0, 4: 0, 3: 0, 2: 0, 1: 0, None: 0}
            for s in all_sites:
                p = s.precision if s.precision in precision_counts else None
                precision_counts[p] += 1
            print(f"    Precision distribution: 5={precision_counts[5]}, 4={precision_counts[4]}, 3={precision_counts[3]}, 2={precision_counts[2]}, 1={precision_counts[1]}")

            min_precision = args.min_precision
            if min_precision > 1:
                sites = [s for s in all_sites if s.precision is not None and s.precision >= min_precision]
                print(f"    Filtered to precision >= {min_precision}: {len(sites)} sites")
            else:
                sites = all_sites
                print(f"    No precision filter applied")

        already_geocoded = sum(1 for s in sites if s.latitude and s.longitude)
        print(f"    Already have coordinates: {already_geocoded}")

        if args.provider == "esri":
            print(f"\n>>> Geocoding with ESRI ArcGIS")
            try:
                geocoder = ESRIGeocoder()
            except ValueError as e:
                print(f"    Error: {e}")
                return
        else:
            print(f"\n>>> Geocoding with Photon (rate limited)")
            geocoder = SiteGeocoder()

        geocoded_sites = geocoder.geocode_sites(sites, verbose=True, force=args.force)

        # Merge geocoded results back into all_sites if we filtered
        filtered = args.use_embeddings or args.min_precision > 1
        if filtered:
            # Create lookup of geocoded sites by source_url + location_name
            geocoded_lookup = {}
            for s in geocoded_sites:
                key = f"{s.source_url}|{s.location_name}"
                geocoded_lookup[key] = s

            # Update all_sites with geocoded coordinates
            for s in all_sites:
                key = f"{s.source_url}|{s.location_name}"
                if key in geocoded_lookup:
                    gs = geocoded_lookup[key]
                    s.latitude = gs.latitude
                    s.longitude = gs.longitude

            output_sites = all_sites
        else:
            output_sites = geocoded_sites

        # Save results
        output_path = args.output or args.input
        save_to_jsonl(output_sites, output_path)

        # Save GeoJSON (only high-precision sites with coordinates)
        geojson_path = Path(args.geojson)
        geojson_path.parent.mkdir(exist_ok=True)
        save_to_geojson(geocoded_sites, str(geojson_path), buffer_m=args.buffer)

        # Summary
        with_coords = sum(1 for s in geocoded_sites if s.latitude and s.longitude)
        print(f"\n>>> Summary:")
        print(f"    High-precision sites geocoded: {with_coords}/{len(geocoded_sites)}")
        print(f"    Total sites saved to JSONL: {len(output_sites)}")
        print(f"    GeoJSON saved to: {geojson_path}")
        print(f"    Bbox buffer: {args.buffer}m around each point")

    elif args.command == "imagery":
        from site_watch.imagery import Sentinel

        print(f"\n>>> Searching Sentinel imagery for sites in: {args.input}")
        print(f"    Collection: {args.collection}")
        print(f"    Max cloud cover: {args.max_cloud}%")
        print(f"    Max snow/ice: {args.max_snow}%")

        # Handle date filtering
        if args.yoy:
            print(f"    YoY mode: ON (2 windows/site, ± {args.yoy_window_days}d around pub and pub-1yr)")
            days_before = 0
            days_after = 0
        elif args.no_date_filter:
            print(f"    Date range: ALL (no filter)")
            days_before = 0
            days_after = 0
        else:
            print(f"    Date range: {args.days_before} days before to {args.days_after} days after publication")
            days_before = args.days_before
            days_after = args.days_after

        if args.monthly and not args.yoy:
            print(f"    Monthly filter: ON (1 best image per site per month)")
        elif args.monthly and args.yoy:
            print(f"    Note: --monthly ignored because --yoy was set")
        print(f"    Workers: {args.workers}")

        try:
            years_back = [int(x.strip()) for x in args.years_back.split(",") if x.strip()]
        except ValueError:
            parser.error(f"--years-back must be comma-separated integers, got: {args.years_back!r}")

        s = Sentinel()
        df = s.search_sites_from_geojson(
            args.input,
            collection_id=args.collection,
            max_cloud_cover=args.max_cloud,
            max_snow_ice=args.max_snow,
            days_before=days_before,
            days_after=days_after,
            verbose=True,
            workers=args.workers,
            yoy=args.yoy,
            yoy_window_days=args.yoy_window_days,
            years_back=years_back,
            min_coverage=args.min_coverage,
        )

        if df.empty:
            print("\nNo imagery found.")
            return

        # Apply max age filter (skipped under --yoy since back-windows are
        # deliberately years old)
        if args.yoy:
            print(f"\n>>> Max age filter: SKIPPED (--yoy uses older baseline windows)")
        elif args.max_age_days and 'properties.datetime' in df.columns:
            cutoff = (datetime.utcnow() - timedelta(days=args.max_age_days)).isoformat()
            before_count = len(df)
            df = df[df['properties.datetime'] >= cutoff]
            after_count = len(df)
            if before_count != after_count:
                print(f"\n>>> Max age filter: removed {before_count - after_count} images older than {args.max_age_days} days")

        # Apply YoY or monthly filter (YoY takes precedence)
        if args.yoy:
            df = s.filter_yoy_best(df, verbose=True)
        elif args.monthly:
            df = s.filter_one_per_month(df, verbose=True)

        # Save to CSV
        output_path = Path(args.output)
        output_path.parent.mkdir(exist_ok=True)
        df.to_csv(output_path, index=False)

        # Summary
        unique_sites = df['site_id'].nunique() if 'site_id' in df.columns else 0
        print(f"\n>>> Summary:")
        print(f"    Total images: {len(df)}")
        print(f"    Sites with imagery: {unique_sites}")
        print(f"    Saved to: {output_path}")

    elif args.command == "download":
        from site_watch.imagery import download_imagery

        bands = [b.strip() for b in args.bands.split(",")]
        sites = [s.strip() for s in args.sites.split(",")] if args.sites else None

        print(f"\n>>> Downloading Sentinel imagery")
        print(f"    Input: {args.input}")
        print(f"    Output: {args.output}")
        print(f"    Bands: {bands}")
        if sites:
            print(f"    Sites filter: {sites}")

        download_imagery(
            csv_path=args.input,
            output_dir=args.output,
            bands=bands,
            sites=sites,
            limit=args.limit,
            crop=args.crop,
            workers=args.workers,
            refresh_tokens=not args.no_refresh,
            verbose=True,
        )

    elif args.command == "detect":
        if args.method == "index":
            from site_watch.imagery.index_change_detect import detect_changes_index

            print(f"\n>>> Running NDVI/NDBI index change detection")
            print(f"    Input: {args.input}")
            print(f"    Threshold: {args.threshold}")

            detect_changes_index(
                sites_dir=args.input,
                output_dir=args.output,
                threshold=args.threshold,
                save_diffs=args.save_diffs,
                diffs_only_flagged=not args.all_diffs,
                verbose=True,
            )
        elif args.method == "prithvi":
            try:
                from site_watch.imagery.prithvi_detect import detect_changes_prithvi
            except ImportError as e:
                print(f"Error: Prithvi dependencies not installed: {e}")
                print("Install with: pip install torch huggingface_hub pyyaml")
                return

            print(f"\n>>> Running Prithvi change detection")
            print(f"    Input: {args.input}")
            print(f"    Threshold: {args.threshold}")

            detect_changes_prithvi(
                sites_dir=args.input,
                output_dir=args.output,
                threshold=args.threshold,
                save_diffs=args.save_diffs,
                diffs_only_flagged=not args.all_diffs,
                verbose=True,
            )
        else:
            from site_watch.imagery import detect_changes

            print(f"\n>>> Running band math change detection")
            print(f"    Input: {args.input}")
            print(f"    Threshold: {args.threshold}")

            detect_changes(
                sites_dir=args.input,
                output_dir=args.output,
                threshold=args.threshold,
                geojson_path=args.geojson,
                buffer_m=args.buffer,
                save_diffs=args.save_diffs,
                diffs_only_flagged=not args.all_diffs,
                verbose=True,
            )

    elif args.command == "hotspots":
        from site_watch.imagery.hotspot_persistence import detect_persistent_hotspots

        print(f"\n>>> Persistent hotspot detection")
        print(f"    Input: {args.input}")
        print(f"    Output: {args.output}")

        detect_persistent_hotspots(
            sites_dir=args.input,
            output_dir=args.output,
            pixel_threshold=args.pixel_threshold,
            persistence_min=args.persistence_min,
            min_polygon_area_m2=args.min_polygon_area,
            morph_kernel=args.morph_kernel,
            save_overlays=not args.no_overlays,
            verbose=True,
        )

    elif args.command == "imagery-refresh":
        from site_watch.imagery import Sentinel

        print(f"\n>>> Refreshing SAS tokens in: {args.input}")

        s = Sentinel()
        s.refresh_tokens(
            args.input,
            collection_id=args.collection,
            output_path=args.output,
            verbose=True,
        )

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
