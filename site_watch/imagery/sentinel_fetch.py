import json
import requests
import pandas as pd
from shapely.wkt import loads
import geopandas as geo
from shapely.geometry import box
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from datetime import datetime, timedelta


class Sentinel():

    def get_collections(self, collection_id=None):

            url = 'https://planetarycomputer.microsoft.com/api/stac/v1/collections'

            response = requests.get(url)

            if response.status_code == 200:
                data = response.json()
                df = pd.json_normalize(data['collections'])
                df = df[['id', 'title', 'keywords', 'providers', 'description', 'msft:short_description',
                            'assets.thumbnail.href', 'extent.spatial.bbox', 'extent.temporal.interval']]
                df = df.sort_values(by = 'title')

            if collection_id:
                df = df[df['id'] == collection_id]

            return df

    def collection_assets(self, collection_id=None):

        url = f'https://planetarycomputer.microsoft.com/api/stac/v1/collections/{collection_id}'
        response = requests.get(url)
        asset_list = []
        if response.status_code == 200:
            data = response.json()
            for item_assets in data['item_assets']:
                if item_assets not in ['thumbnail', 'metadata', 'hh', 'hv', 'schema-noise-hh', 'schema-noise-hv',
                                        'schema-product-hh','schema-product-hv','schema-product-vh','schema-product-vv',
                                        'schema-calibration-hh','schema-calibration-hv','schema-calibration-vh','schema-calibration-vv',
                                        'preview']:
                    asset_list.append(item_assets)
        return asset_list

    def search_collections(self, area=None, collection_id=None, assets=None, datetime_range=None):

        assets = self.collection_assets(collection_id=collection_id)

        # Parse the bounding box
        polygon = loads(area)
        minx, miny, maxx, maxy = polygon.bounds
        bbox_str = f"{minx},{miny},{maxx},{maxy}"

        # Base STAC API search URL
        base_url = "https://planetarycomputer.microsoft.com/api/stac/v1/search"

        # Initialize the dataframe
        all_features = []

        # Initial parameters for the first request
        params = {
            "limit": 1000,
            "filter-lang": "cql2-text",
            "bbox": bbox_str,
            "filter": f"collection = '{collection_id}'"
        }

        # Add datetime filter if provided
        if datetime_range:
            params["datetime"] = datetime_range

        # Perform the initial request
        response = requests.get(base_url, params=params)
        while response.status_code == 200:
            data = response.json()
            all_features.extend(data['features'])  # Collect features

            # Check if there is a "next" link for pagination
            next_link = data.get('links', [])
            next_link = next((link['href'] for link in next_link if link['rel'] == 'next'), None)

            if next_link:
                response = requests.get(next_link)
            else:
                break

        # If no features were found
        if not all_features:
            print("No features found.")
            return geo.GeoDataFrame()

        # Normalize the collected features into a dataframe
        dataframe = pd.json_normalize(all_features)

        # Fetch the SAS token for assets
        token_url = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection_id}"
        response = requests.get(token_url)
        token = response.json().get("token", "")
        print(token)

        # Append the SAS token to asset URLs
        for asset in assets:
            if f'assets.{asset}.href' in dataframe.columns:
                dataframe[f'assets.{asset}.href'] = dataframe[f'assets.{asset}.href'] + '?' + token

        # Convert bbox to geometry and create a GeoDataFrame
        dataframe['geometry'] = dataframe['bbox'].apply(lambda bbox: box(bbox[0], bbox[1], bbox[2], bbox[3]))
        gdf = geo.GeoDataFrame(dataframe, geometry='geometry')
        gdf.set_crs(epsg=4326, inplace=True)

        return gdf

    def bbox_to_polygon_wkt(self, bbox: list) -> str:
        """Convert [min_lon, min_lat, max_lon, max_lat] to WKT POLYGON."""
        min_lon, min_lat, max_lon, max_lat = bbox
        return f"POLYGON (({min_lon} {min_lat}, {max_lon} {min_lat}, {max_lon} {max_lat}, {min_lon} {max_lat}, {min_lon} {min_lat}))"

    def _build_search_windows(
        self,
        published_date: str | None,
        days_before: int,
        days_after: int,
        yoy: bool,
        yoy_window_days: int,
        years_back: list[int] | None = None,
    ) -> list[tuple[str | None, str | None]]:
        """Build the list of (yoy_period_label, datetime_range) tuples to search.

        - yoy=True: 1 'after' window at pub_date ± yoy_window_days, plus one
          'before_Nyr' window per entry in years_back (each pub - N years,
          ± yoy_window_days). If years_back is None, defaults to [1].
        - yoy=False: one window [pub - days_before, pub + days_after], unlabeled.
        - no pub_date or zero-width window: single unfiltered search.
        """
        if not published_date:
            return [(None, None)]

        try:
            pub_dt = datetime.fromisoformat(published_date.replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            return [(None, None)]

        if yoy:
            if not years_back:
                years_back = [1]
            half = timedelta(days=yoy_window_days)
            windows: list[tuple[str, datetime, datetime]] = [
                ("after", pub_dt - half, pub_dt + half),
            ]
            for n in years_back:
                offset = timedelta(days=365 * n)
                windows.append((
                    f"before_{n}yr",
                    pub_dt - offset - half,
                    pub_dt - offset + half,
                ))
            return [
                (label, f"{s.strftime('%Y-%m-%d')}/{e.strftime('%Y-%m-%d')}")
                for label, s, e in windows
            ]

        if days_before > 0 or days_after > 0:
            start_dt = pub_dt - timedelta(days=days_before)
            end_dt = pub_dt + timedelta(days=days_after)
            return [(None, f"{start_dt.strftime('%Y-%m-%d')}/{end_dt.strftime('%Y-%m-%d')}")]

        return [(None, None)]

    def _search_single_site(
        self,
        feature: dict,
        index: int,
        total: int,
        collection_id: str,
        max_cloud_cover: float,
        max_snow_ice: float,
        days_before: int,
        days_after: int,
        verbose: bool,
        print_lock: threading.Lock,
        yoy: bool = False,
        yoy_window_days: int = 15,
        years_back: list[int] | None = None,
        min_coverage: float = 0.95,
    ) -> pd.DataFrame | None:
        """Search imagery for a single site (used by parallel processing)."""
        props = feature.get("properties", {})
        bbox = props.get("bbox")

        if not bbox:
            if verbose:
                with print_lock:
                    print(f"  [{index+1}/{total}] Skipping {props.get('location_name', 'unknown')} - no bbox")
            return None

        site_id = props.get("id", f"site_{index}")
        site_name = props.get("location_name", "unknown")
        site_country = props.get("country", "unknown")
        published_date = props.get("published_date")

        windows = self._build_search_windows(
            published_date, days_before, days_after, yoy, yoy_window_days,
            years_back=years_back,
        )

        if yoy and not published_date:
            if verbose:
                with print_lock:
                    print(f"  [{index+1}/{total}] Skipping {site_name} - YoY requires published_date")
            return None

        if verbose:
            with print_lock:
                if yoy:
                    ranges = ", ".join(f"{lbl}:{rng}" for lbl, rng in windows)
                    print(f"  [{index+1}/{total}] Searching YoY: {site_name}, {site_country} ({ranges})...")
                else:
                    date_info = f" ({windows[0][1]})" if windows[0][1] else ""
                    print(f"  [{index+1}/{total}] Searching: {site_name}, {site_country}{date_info}...")

        try:
            polygon_wkt = self.bbox_to_polygon_wkt(bbox)

            all_gdfs = []
            for label, datetime_range in windows:
                gdf = self.search_collections(
                    area=polygon_wkt,
                    collection_id=collection_id,
                    datetime_range=datetime_range,
                )
                if gdf is None or gdf.empty:
                    continue
                if label is not None:
                    gdf['yoy_period'] = label
                all_gdfs.append(gdf)

            if not all_gdfs:
                if verbose:
                    with print_lock:
                        print(f"    [{index+1}] -> No imagery found")
                return None

            gdf = pd.concat(all_gdfs, ignore_index=True)

            # Add site metadata
            gdf['site_id'] = site_id
            gdf['site_name'] = site_name
            gdf['site_country'] = site_country
            gdf['site_bbox'] = str(bbox)

            # Coverage filter: reject tiles whose footprint covers less than
            # min_coverage of the site bbox. Prevents sliver/edge clips where
            # the site straddles a Sentinel-2 tile boundary.
            if min_coverage > 0 and 'geometry' in gdf.columns:
                site_poly = box(*bbox)
                site_area = site_poly.area
                if site_area > 0:
                    coverage = gdf['geometry'].apply(
                        lambda g: (g.intersection(site_poly).area / site_area)
                        if g is not None else 0.0
                    )
                    before_coverage = len(gdf)
                    gdf = gdf[coverage >= min_coverage]
                    if verbose and before_coverage != len(gdf):
                        with print_lock:
                            print(f"    [{index+1}] -> coverage>={min_coverage:.0%} dropped {before_coverage - len(gdf)} tile(s)")

            # Filter by cloud cover and snow/ice
            if 'properties.eo:cloud_cover' in gdf.columns:
                gdf = gdf[gdf['properties.eo:cloud_cover'] <= max_cloud_cover]
            if 'properties.s2:snow_ice_percentage' in gdf.columns:
                gdf = gdf[gdf['properties.s2:snow_ice_percentage'] <= max_snow_ice]

            if verbose:
                with print_lock:
                    if yoy and 'yoy_period' in gdf.columns:
                        by_period = gdf['yoy_period'].value_counts().to_dict()
                        print(f"    [{index+1}] -> {len(gdf)} images (cloud<={max_cloud_cover}%, snow<={max_snow_ice}%) {by_period}")
                    else:
                        print(f"    [{index+1}] -> {len(gdf)} images (cloud<={max_cloud_cover}%, snow<={max_snow_ice}%)")

            return gdf

        except Exception as e:
            if verbose:
                with print_lock:
                    print(f"    [{index+1}] -> Error: {e}")
            return None

    def search_sites_from_geojson(
        self,
        geojson_path: str,
        collection_id: str = "sentinel-2-l2a",
        max_cloud_cover: float = 10.0,
        max_snow_ice: float = 10.0,
        days_before: int = 30,
        days_after: int = 30,
        columns: list = None,
        verbose: bool = True,
        workers: int = 1,
        yoy: bool = False,
        yoy_window_days: int = 15,
        years_back: list[int] | None = None,
        min_coverage: float = 0.95,
    ) -> pd.DataFrame:
        """Search Sentinel imagery for all sites in a GeoJSON file.

        Args:
            geojson_path: Path to GeoJSON file with sites (must have bbox property)
            collection_id: STAC collection ID (default: sentinel-2-l2a)
            max_cloud_cover: Maximum cloud cover percentage (default: 10)
            max_snow_ice: Maximum snow/ice percentage (default: 10)
            days_before: Days before publication date to search (default: 30)
            days_after: Days after publication date to search (default: 30)
            columns: Columns to keep in output (default: standard set)
            verbose: Print progress
            workers: Number of parallel workers (default: 1, sequential)

        Returns:
            DataFrame with all imagery results for all sites
        """
        # Load GeoJSON
        with open(geojson_path) as f:
            geojson = json.load(f)

        features = geojson.get("features", [])
        if yoy and not years_back:
            years_back = [1]
        if verbose:
            print(f"Loaded {len(features)} sites from {geojson_path}")
            if yoy:
                offsets = ", ".join(f"-{n}yr" for n in years_back)
                total_windows = 1 + len(years_back)
                print(f"YoY mode: {total_windows} windows per site (after + before at {offsets}), ± {yoy_window_days}d each")
            else:
                print(f"Date range: {days_before} days before to {days_after} days after publication")
            if min_coverage > 0:
                print(f"Min tile coverage of site bbox: {min_coverage:.0%}")
            if workers > 1:
                print(f"Using {workers} parallel workers")

        # Default columns to keep
        if columns is None:
            # Include visual, individual bands (B02-B12), and metadata
            band_columns = []
            for band in ['visual', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B11', 'B12']:
                band_columns.extend([
                    f'assets.{band}.href',
                    f'assets.{band}.proj:bbox',
                    f'assets.{band}.proj:shape',
                    f'assets.{band}.proj:transform',
                    f'assets.{band}.gsd',
                    f'assets.{band}.type',
                    f'assets.{band}.roles',
                    f'assets.{band}.title',
                    f'assets.{band}.eo:bands',
                ])

            columns = [
                'site_id',
                'site_name',
                'site_country',
                *band_columns,
                'properties.s2:snow_ice_percentage',
                'properties.eo:cloud_cover',
                'properties.s2:mgrs_tile',
                'properties.datetime',
            ]

        all_results = []
        print_lock = threading.Lock()

        if workers > 1:
            # Parallel processing
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        self._search_single_site,
                        feature,
                        i,
                        len(features),
                        collection_id,
                        max_cloud_cover,
                        max_snow_ice,
                        days_before,
                        days_after,
                        verbose,
                        print_lock,
                        yoy,
                        yoy_window_days,
                        years_back,
                        min_coverage,
                    ): i
                    for i, feature in enumerate(features)
                }

                for future in as_completed(futures):
                    result = future.result()
                    if result is not None and not result.empty:
                        all_results.append(result)
        else:
            # Sequential processing
            for i, feature in enumerate(features):
                result = self._search_single_site(
                    feature,
                    i,
                    len(features),
                    collection_id,
                    max_cloud_cover,
                    max_snow_ice,
                    days_before,
                    days_after,
                    verbose,
                    print_lock,
                    yoy,
                    yoy_window_days,
                    years_back,
                    min_coverage,
                )
                if result is not None and not result.empty:
                    all_results.append(result)

        if not all_results:
            if verbose:
                print("No imagery found for any sites")
            return pd.DataFrame()

        # Combine all results
        combined_df = pd.concat(all_results, ignore_index=True)

        # Filter to requested columns (keep only those that exist)
        available_cols = [c for c in columns if c in combined_df.columns]
        # Always include site metadata (and yoy_period when running YoY mode)
        always_keep = ['site_id', 'site_name', 'site_country', 'site_bbox']
        if yoy:
            always_keep.append('yoy_period')
        for col in always_keep:
            if col not in available_cols and col in combined_df.columns:
                available_cols.insert(0, col)

        combined_df = combined_df[available_cols]

        if verbose:
            print(f"\n>>> Total: {len(combined_df)} images across {len(all_results)} sites")

        return combined_df

    def filter_one_per_month(
        self,
        df: pd.DataFrame,
        date_column: str = "properties.datetime",
        site_column: str = "site_id",
        sort_by: str = "properties.eo:cloud_cover",
        verbose: bool = True,
    ) -> pd.DataFrame:
        """Filter dataframe to keep only 1 image per site per month.

        Keeps the image with lowest cloud cover for each site/month combo.

        Args:
            df: DataFrame with imagery results
            date_column: Column containing datetime (default: properties.datetime)
            site_column: Column containing site ID (default: site_id)
            sort_by: Column to sort by when picking best image (default: cloud cover, ascending)
            verbose: Print stats

        Returns:
            Filtered DataFrame with 1 image per site per month
        """
        if df.empty:
            return df

        original_count = len(df)

        # Parse datetime and extract year-month
        df = df.copy()
        df['_datetime'] = pd.to_datetime(df[date_column])
        df['_year_month'] = df['_datetime'].dt.to_period('M')

        # Sort by cloud cover (ascending) so best image is first
        df = df.sort_values(by=sort_by, ascending=True)

        # Keep first (best) image per site per month
        df = df.drop_duplicates(subset=[site_column, '_year_month'], keep='first')

        # Sort by site and date for nice output
        df = df.sort_values(by=[site_column, '_datetime'])

        # Clean up temp columns
        df = df.drop(columns=['_datetime', '_year_month'])

        if verbose:
            print(f"\n>>> Filtered to 1 image per site per month:")
            print(f"    Before: {original_count} images")
            print(f"    After: {len(df)} images")
            unique_sites = df[site_column].nunique()
            print(f"    Sites: {unique_sites}")
            avg_per_site = len(df) / unique_sites if unique_sites > 0 else 0
            print(f"    Avg images per site: {avg_per_site:.1f}")

        return df

    def filter_yoy_best(
        self,
        df: pd.DataFrame,
        site_column: str = "site_id",
        period_column: str = "yoy_period",
        sort_by: str = "properties.eo:cloud_cover",
        verbose: bool = True,
    ) -> pd.DataFrame:
        """Keep the single lowest-cloud scene per (site, yoy_period).

        For YoY mode this produces exactly 2 images per site: one 'before'
        (same season, prior year) and one 'after' (around publication).

        Sites that only have scenes in one of the two periods are dropped,
        since a one-sided YoY comparison isn't meaningful.
        """
        if df.empty or period_column not in df.columns:
            if verbose:
                print(f"\n>>> YoY filter skipped: '{period_column}' not in columns or df empty")
            return df

        original_count = len(df)

        df = df.copy()
        df = df.sort_values(by=sort_by, ascending=True)
        df = df.drop_duplicates(subset=[site_column, period_column], keep='first')

        # Require each site to have 'after' + at least one 'before_*' period.
        # Sites with only one side of the trajectory can't be compared.
        def _site_is_complete(periods: set) -> bool:
            has_after = "after" in periods
            has_before = any(p.startswith("before_") for p in periods)
            return has_after and has_before

        site_periods = df.groupby(site_column)[period_column].apply(set)
        complete_sites = site_periods[site_periods.apply(_site_is_complete)].index
        dropped = df[~df[site_column].isin(complete_sites)]
        df = df[df[site_column].isin(complete_sites)]

        df = df.sort_values(by=[site_column, period_column])

        if verbose:
            print(f"\n>>> YoY filter: 1 best image per (site, period)")
            print(f"    Before: {original_count} images")
            if len(complete_sites) > 0:
                avg_periods = len(df) / len(complete_sites)
                print(f"    After: {len(df)} images ({len(complete_sites)} sites × ~{avg_periods:.1f} periods)")
            else:
                print(f"    After: 0 images (no site had both after + any before_*)")
            if not dropped.empty:
                dropped_sites = dropped[site_column].nunique()
                print(f"    Dropped {dropped_sites} site(s) missing after or all before_*")

        return df

    def refresh_tokens(
        self,
        csv_path: str,
        collection_id: str = "sentinel-2-l2a",
        output_path: str = None,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """Refresh expired SAS tokens in an existing imagery CSV.

        Args:
            csv_path: Path to CSV with imagery URLs
            collection_id: STAC collection ID (default: sentinel-2-l2a)
            output_path: Output path (default: overwrites input)
            verbose: Print progress

        Returns:
            DataFrame with refreshed URLs
        """
        if verbose:
            print(f"Loading {csv_path}...")

        df = pd.read_csv(csv_path)
        original_count = len(df)

        if verbose:
            print(f"Loaded {original_count} rows")

        # Fetch fresh token
        if verbose:
            print(f"Fetching fresh token for {collection_id}...")

        token_url = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection_id}"
        response = requests.get(token_url)
        new_token = response.json().get("token", "")

        if not new_token:
            print("Error: Could not fetch new token")
            return df

        if verbose:
            print(f"Got new token (valid ~24h)")

        # Find all columns with .href in the name (these contain URLs)
        href_columns = [col for col in df.columns if '.href' in col]

        if verbose:
            print(f"Refreshing tokens in {len(href_columns)} URL columns...")

        # Replace tokens in each URL column
        for col in href_columns:
            if col in df.columns:
                # Strip old token (everything after ?) and add new token
                df[col] = df[col].apply(
                    lambda url: url.split('?')[0] + '?' + new_token if pd.notna(url) and '?' in str(url) else url
                )

        # Save
        output = output_path or csv_path
        df.to_csv(output, index=False)

        if verbose:
            print(f"\n>>> Refreshed {len(href_columns)} URL columns in {original_count} rows")
            print(f"    Saved to: {output}")

        return df