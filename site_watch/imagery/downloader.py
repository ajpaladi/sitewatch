"""Download Sentinel imagery from CSV and organize into per-site folders."""

import ast
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.windows import from_bounds as window_from_bounds


def _slugify(text: str) -> str:
    """Convert text to filesystem-safe slug."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    text = re.sub(r"-+", "-", text)
    return text[:80]


def _parse_bbox(bbox_str: str) -> list[float]:
    """Parse bbox from string representation."""
    if isinstance(bbox_str, list):
        return bbox_str
    try:
        return ast.literal_eval(bbox_str)
    except (ValueError, SyntaxError):
        return None


def _download_and_crop(
    url: str,
    bbox: list[float],
    output_path: Path,
    timeout: int = 120,
) -> bool:
    """Download a COG, crop to site bbox, and save.

    Uses rasterio's windowed reading for COGs to avoid downloading
    the entire tile. Falls back to full download + crop if windowed
    read fails (e.g., non-COG or cross-tile bbox).

    Args:
        url: URL to the GeoTIFF (with SAS token)
        bbox: [min_lon, min_lat, max_lon, max_lat] in EPSG:4326
        output_path: Where to save the cropped TIF
        timeout: Request timeout in seconds

    Returns:
        True if successful, False otherwise
    """
    if output_path.exists():
        return True

    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        # Try windowed read from COG (most efficient)
        with rasterio.open(url) as src:
            # Transform site bbox from EPSG:4326 to the image CRS
            src_crs = src.crs
            min_lon, min_lat, max_lon, max_lat = bbox

            if src_crs.to_epsg() != 4326:
                left, bottom, right, top = transform_bounds(
                    "EPSG:4326", src_crs, min_lon, min_lat, max_lon, max_lat
                )
            else:
                left, bottom, right, top = min_lon, min_lat, max_lon, max_lat

            # Clamp to image bounds
            left = max(left, src.bounds.left)
            bottom = max(bottom, src.bounds.bottom)
            right = min(right, src.bounds.right)
            top = min(top, src.bounds.top)

            if left >= right or bottom >= top:
                return False

            # Get the window for the bbox
            window = window_from_bounds(left, bottom, right, top, src.transform)

            # Read the windowed data
            data = src.read(window=window)

            if data.size == 0:
                return False

            # Build output transform
            out_transform = rasterio.transform.from_bounds(
                left, bottom, right, top, data.shape[2], data.shape[1]
            )

            # Write cropped output
            profile = src.profile.copy()
            profile.update(
                width=data.shape[2],
                height=data.shape[1],
                transform=out_transform,
                driver="GTiff",
                compress="deflate",
            )

            with rasterio.open(output_path, "w", **profile) as dst:
                dst.write(data)

        return True

    except Exception:
        # Fall back to full download + crop
        try:
            response = requests.get(url, timeout=timeout, stream=True)
            response.raise_for_status()

            with MemoryFile(response.content) as memfile:
                with memfile.open() as src:
                    src_crs = src.crs
                    min_lon, min_lat, max_lon, max_lat = bbox

                    if src_crs.to_epsg() != 4326:
                        left, bottom, right, top = transform_bounds(
                            "EPSG:4326", src_crs, min_lon, min_lat, max_lon, max_lat
                        )
                    else:
                        left, bottom, right, top = min_lon, min_lat, max_lon, max_lat

                    left = max(left, src.bounds.left)
                    bottom = max(bottom, src.bounds.bottom)
                    right = min(right, src.bounds.right)
                    top = min(top, src.bounds.top)

                    if left >= right or bottom >= top:
                        return False

                    window = window_from_bounds(left, bottom, right, top, src.transform)
                    data = src.read(window=window)

                    if data.size == 0:
                        return False

                    out_transform = rasterio.transform.from_bounds(
                        left, bottom, right, top, data.shape[2], data.shape[1]
                    )

                    profile = src.profile.copy()
                    profile.update(
                        width=data.shape[2],
                        height=data.shape[1],
                        transform=out_transform,
                        driver="GTiff",
                        compress="deflate",
                    )

                    with rasterio.open(output_path, "w", **profile) as dst:
                        dst.write(data)

            return True

        except Exception:
            return False


def _download_site_image(
    row: dict,
    output_dir: Path,
    bands: list[str],
    crop: bool,
    verbose: bool,
    index: int,
    total: int,
) -> dict:
    """Download all bands for a single image row.

    Returns:
        dict with site_name, date, band results
    """
    site_name = row.get("site_name", "unknown")
    site_id = row.get("site_id", "unknown")
    datetime_str = row.get("properties.datetime", "")

    # Parse date for folder organization
    try:
        dt = datetime.fromisoformat(datetime_str.replace("Z", "+00:00"))
        date_folder = dt.strftime("%Y-%m")
        date_str = dt.strftime("%Y-%m-%d")
    except (ValueError, AttributeError):
        date_folder = "unknown"
        date_str = "unknown"

    # Parse bbox
    bbox = _parse_bbox(row.get("site_bbox"))
    if not bbox:
        return {"site": site_name, "date": date_str, "status": "no_bbox"}

    # Create site folder
    site_slug = _slugify(site_name)
    site_dir = output_dir / site_slug / date_folder

    results = {"site": site_name, "date": date_str, "bands": {}}

    for band in bands:
        # Map band name to CSV column
        if band == "visual":
            col = "assets.visual.href"
            filename = f"{date_str}_rgb.tif"
        else:
            col = f"assets.{band}.href"
            filename = f"{date_str}_{band}.tif"

        url = row.get(col)
        if not url or pd.isna(url):
            results["bands"][band] = "no_url"
            continue

        output_path = site_dir / filename

        if crop and bbox:
            success = _download_and_crop(url, bbox, output_path)
        else:
            success = _download_full_tile(url, output_path)
        results["bands"][band] = "ok" if success else "failed"

    status_parts = []
    for band, result in results["bands"].items():
        status_parts.append(f"{band}={result}")

    if verbose:
        print(f"  [{index + 1}/{total}] {site_name} | {date_str} | {', '.join(status_parts)}")

    return results


def _download_full_tile(
    url: str,
    output_path: Path,
    timeout: int = 300,
) -> bool:
    """Download full GeoTIFF tile without cropping.

    Args:
        url: URL to the GeoTIFF (with SAS token)
        output_path: Where to save the TIF
        timeout: Request timeout in seconds

    Returns:
        True if successful, False otherwise
    """
    if output_path.exists():
        return True

    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        response = requests.get(url, timeout=timeout, stream=True)
        response.raise_for_status()

        with open(output_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        return True
    except Exception:
        # Clean up partial download
        if output_path.exists():
            output_path.unlink()
        return False


def download_imagery(
    csv_path: str,
    output_dir: str = "data/sites",
    bands: list[str] | None = None,
    sites: list[str] | None = None,
    limit: int | None = None,
    crop: bool = True,
    workers: int = 4,
    refresh_tokens: bool = True,
    verbose: bool = True,
) -> dict:
    """Download and crop Sentinel imagery from a search CSV.

    Reads the imagery CSV, downloads each image, crops to the site bbox,
    and organizes into folders:

        output_dir/
        ├── burnham-military-camp-christchurch/
        │   ├── 2024-12/
        │   │   ├── 2024-12-08_rgb.tif
        │   │   ├── 2024-12-08_B11.tif
        │   │   └── 2024-12-08_B12.tif
        │   ├── 2025-01/
        │   │   └── ...
        │   └── ...
        ├── another-site/
        │   └── ...

    Args:
        csv_path: Path to sentinel_imagery.csv
        output_dir: Base output directory (default: data/sites)
        bands: List of bands to download (default: ["visual", "B11", "B12"])
        sites: List of site names to filter (default: all)
        workers: Number of parallel download workers (default: 4)
        refresh_tokens: Refresh SAS tokens before downloading (default: True)
        verbose: Print progress

    Returns:
        dict with download statistics
    """
    if bands is None:
        bands = ["visual", "B11", "B12"]

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load CSV
    df = pd.read_csv(csv_path)
    if verbose:
        print(f"Loaded {len(df)} image rows from {csv_path}")
        unique_sites = df["site_name"].nunique()
        print(f"Sites: {unique_sites}")

    # Filter to specific sites if requested
    if sites:
        df = df[df["site_name"].str.lower().isin([s.lower() for s in sites])]
        if verbose:
            print(f"Filtered to {len(df)} rows for {len(sites)} site(s)")

    # Limit by number of sites (keeps all images per site)
    if limit:
        site_names = df["site_name"].unique()[:limit]
        df = df[df["site_name"].isin(site_names)]
        if verbose:
            print(f"Limited to {len(site_names)} sites ({len(df)} images)")

    if df.empty:
        print("No imagery to download.")
        return {"total": 0, "downloaded": 0, "failed": 0, "skipped": 0}

    # Refresh SAS tokens (inline, without reloading full CSV)
    if refresh_tokens:
        if verbose:
            print("Refreshing SAS tokens...")
        token_url = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"
        token_resp = requests.get(token_url)
        new_token = token_resp.json().get("token", "")
        if new_token:
            href_columns = [col for col in df.columns if ".href" in col]
            for col in href_columns:
                df[col] = df[col].apply(
                    lambda url: url.split("?")[0] + "?" + new_token
                    if pd.notna(url) and "?" in str(url)
                    else url
                )
            if verbose:
                print(f"Refreshed {len(href_columns)} URL columns")

    rows = df.to_dict("records")
    total = len(rows)

    if verbose:
        print(f"\nDownloading {total} images × {len(bands)} bands = {total * len(bands)} files")
        print(f"Output: {output_path}/")
        print(f"Workers: {workers}\n")

    stats = {"total": total, "downloaded": 0, "failed": 0, "skipped": 0}

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _download_site_image, row, output_path, bands, crop, verbose, i, total
                ): i
                for i, row in enumerate(rows)
            }
            for future in as_completed(futures):
                result = future.result()
                for band, status in result.get("bands", {}).items():
                    if status == "ok":
                        stats["downloaded"] += 1
                    elif status == "no_url":
                        stats["skipped"] += 1
                    else:
                        stats["failed"] += 1
    else:
        for i, row in enumerate(rows):
            result = _download_site_image(row, output_path, bands, verbose, i, total)
            for band, status in result.get("bands", {}).items():
                if status == "ok":
                    stats["downloaded"] += 1
                elif status == "no_url":
                    stats["skipped"] += 1
                else:
                    stats["failed"] += 1

    if verbose:
        print(f"\n>>> Download Summary:")
        print(f"    Total images: {stats['total']}")
        print(f"    Bands downloaded: {stats['downloaded']}")
        print(f"    Failed: {stats['failed']}")
        print(f"    Skipped (no URL): {stats['skipped']}")
        print(f"    Output: {output_path}/")

        # List sites
        site_dirs = sorted([d for d in output_path.iterdir() if d.is_dir()])
        if site_dirs:
            print(f"\n    Sites downloaded ({len(site_dirs)}):")
            for site_dir in site_dirs:
                months = sorted([d for d in site_dir.iterdir() if d.is_dir()])
                files = sum(len(list(m.glob("*.tif"))) for m in months)
                print(f"      {site_dir.name}/ ({len(months)} months, {files} files)")

    return stats
