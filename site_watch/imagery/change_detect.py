"""Change detection on Sentinel imagery time series.

Compares consecutive monthly images for each site and computes
a change score. Sites exceeding a threshold are flagged.

Supports optional bbox cropping from a GeoJSON file to focus
analysis on the area around each site rather than the full tile.
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds as window_from_bounds

    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


def _load_site_bboxes(geojson_path: str, buffer_m: int = 2000) -> dict[str, list[float]]:
    """Load site bboxes from GeoJSON, keyed by slugified site name.

    Args:
        geojson_path: Path to the sites GeoJSON file.
        buffer_m: Extra buffer in meters to add around each bbox.

    Returns:
        Dict of site_slug -> [min_lon, min_lat, max_lon, max_lat]
    """
    import re

    def _slugify(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^\w\s-]", "", text)
        text = re.sub(r"[\s_]+", "-", text)
        text = re.sub(r"-+", "-", text)
        return text[:80]

    with open(geojson_path) as f:
        geojson = json.load(f)

    bboxes: dict[str, list[float]] = {}
    for feature in geojson.get("features", []):
        props = feature.get("properties", {})
        name = props.get("location_name", "")
        bbox = props.get("bbox")
        if not name or not bbox:
            continue

        slug = _slugify(name)

        # Expand bbox by buffer (approximate degrees from meters)
        # ~111,000m per degree latitude, ~111,000 * cos(lat) per degree longitude
        lat_center = (bbox[1] + bbox[3]) / 2
        lat_buffer = buffer_m / 111_000
        lon_buffer = buffer_m / (111_000 * max(np.cos(np.radians(lat_center)), 0.01))

        expanded = [
            bbox[0] - lon_buffer,
            bbox[1] - lat_buffer,
            bbox[2] + lon_buffer,
            bbox[3] + lat_buffer,
        ]
        bboxes[slug] = expanded

    return bboxes


def _load_rgb_normalized(
    tif_path: Path,
    bbox: list[float] | None = None,
) -> np.ndarray | None:
    """Load a GeoTIFF and normalize to 0-1 float32.

    Args:
        tif_path: Path to the GeoTIFF.
        bbox: Optional [min_lon, min_lat, max_lon, max_lat] in EPSG:4326
              to crop the image before returning.

    Returns:
        numpy array of shape (H, W, 3) normalized to 0-1, or None on error
    """
    try:
        with rasterio.open(tif_path) as src:
            if bbox is not None:
                # Transform bbox from EPSG:4326 to image CRS
                src_crs = src.crs
                if src_crs.to_epsg() != 4326:
                    left, bottom, right, top = transform_bounds(
                        "EPSG:4326", src_crs,
                        bbox[0], bbox[1], bbox[2], bbox[3],
                    )
                else:
                    left, bottom, right, top = bbox

                # Clamp to image bounds
                left = max(left, src.bounds.left)
                bottom = max(bottom, src.bounds.bottom)
                right = min(right, src.bounds.right)
                top = min(top, src.bounds.top)

                if left >= right or bottom >= top:
                    return None

                window = window_from_bounds(left, bottom, right, top, src.transform)
                data = src.read(window=window)
            else:
                data = src.read()  # (bands, H, W)

            if data.shape[0] < 3:
                return None

            # Take first 3 bands, transpose to (H, W, 3)
            rgb = data[:3].transpose(1, 2, 0).astype(np.float32)

            # Normalize based on dtype
            if src.dtypes[0].startswith("uint8"):
                rgb = rgb / 255.0
            elif src.dtypes[0].startswith("uint16"):
                rgb = rgb / 10000.0
            else:
                max_val = rgb.max()
                if max_val > 0:
                    rgb = rgb / max_val

            return np.clip(rgb, 0, 1)

    except Exception:
        return None


def _compute_change_score(img_before: np.ndarray, img_after: np.ndarray) -> dict:
    """Compute change metrics between two normalized RGB images.

    Args:
        img_before: (H, W, 3) normalized float32
        img_after: (H, W, 3) normalized float32

    Returns:
        dict with change metrics
    """
    # Handle shape mismatch (different tile coverage)
    if img_before.shape != img_after.shape:
        # Crop to common area
        min_h = min(img_before.shape[0], img_after.shape[0])
        min_w = min(img_before.shape[1], img_after.shape[1])
        img_before = img_before[:min_h, :min_w]
        img_after = img_after[:min_h, :min_w]

    # Per-pixel absolute difference across all channels
    diff = np.abs(img_after - img_before)  # (H, W, 3)

    # Mean difference per pixel (average across RGB)
    pixel_diff = diff.mean(axis=2)  # (H, W)

    # Overall mean change
    mean_change = float(pixel_diff.mean())

    # Percentage of pixels with significant change (above noise floor)
    noise_floor = 0.05  # 5% brightness change = noise
    significant_pixels = float((pixel_diff > noise_floor).mean())

    # Max local change (95th percentile to avoid outliers)
    p95_change = float(np.percentile(pixel_diff, 95))

    # Brightness change (overall scene getting brighter/darker)
    brightness_before = img_before.mean()
    brightness_after = img_after.mean()
    brightness_delta = float(brightness_after - brightness_before)

    # Combined change score
    # Weights: mean change + area of change + intensity of change
    change_score = (0.4 * mean_change) + (0.3 * significant_pixels) + (0.3 * p95_change)

    return {
        "mean_change": round(mean_change, 4),
        "significant_pixel_pct": round(significant_pixels, 4),
        "p95_change": round(p95_change, 4),
        "brightness_delta": round(brightness_delta, 4),
        "change_score": round(change_score, 4),
    }


def _save_diff_image(
    img_before: np.ndarray,
    img_after: np.ndarray,
    output_path: Path,
) -> bool:
    """Save a visual diff image highlighting changes.

    Red channel = pixels that got brighter
    Blue channel = pixels that got darker
    Green channel = unchanged

    Args:
        img_before: (H, W, 3) normalized
        img_after: (H, W, 3) normalized
        output_path: path to save PNG

    Returns:
        True if saved successfully
    """
    try:
        # Handle shape mismatch
        if img_before.shape != img_after.shape:
            min_h = min(img_before.shape[0], img_after.shape[0])
            min_w = min(img_before.shape[1], img_after.shape[1])
            img_before = img_before[:min_h, :min_w]
            img_after = img_after[:min_h, :min_w]

        diff = img_after.mean(axis=2) - img_before.mean(axis=2)  # (H, W)

        # Create RGB diff visualization
        h, w = diff.shape
        vis = np.zeros((h, w, 3), dtype=np.uint8)

        # Red = got brighter (new construction often brighter)
        brighter = np.clip(diff * 5, 0, 1)  # amplify
        vis[:, :, 0] = (brighter * 255).astype(np.uint8)

        # Blue = got darker
        darker = np.clip(-diff * 5, 0, 1)
        vis[:, :, 2] = (darker * 255).astype(np.uint8)

        # Green = minimal change (base image faintly visible)
        base = img_before.mean(axis=2)
        no_change = (np.abs(diff) < 0.05).astype(np.float32)
        vis[:, :, 1] = (base * no_change * 128).astype(np.uint8)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save as GeoTIFF (keeps spatial reference)
        # Use simple PNG-style write with rasterio
        profile = {
            "driver": "GTiff",
            "dtype": "uint8",
            "width": w,
            "height": h,
            "count": 3,
            "compress": "deflate",
        }

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(vis.transpose(2, 0, 1))

        return True
    except Exception:
        return False


def detect_changes(
    sites_dir: str = "data/sites",
    output_dir: str = "data/change",
    threshold: float = 0.15,
    geojson_path: str | None = None,
    buffer_m: int = 2000,
    save_diffs: bool = True,
    diffs_only_flagged: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run change detection on all downloaded site imagery.

    Loads consecutive monthly images for each site, computes change
    scores, and flags sites exceeding the threshold.

    When a GeoJSON file is provided, images are cropped to the site bbox
    (plus buffer) before scoring. This dramatically reduces false positives
    from seasonal/atmospheric noise across the full tile.

    Args:
        sites_dir: Directory containing per-site image folders
        output_dir: Output directory for results
        threshold: Change score threshold for flagging (default: 0.15)
        geojson_path: Path to sites GeoJSON with bbox per site (optional)
        buffer_m: Buffer in meters around bbox (default: 2000)
        save_diffs: Save visual diff images (default: True)
        diffs_only_flagged: Only save diffs for flagged pairs (default: True)
        verbose: Print progress

    Returns:
        DataFrame with change scores for all site/month pairs
    """
    if not HAS_RASTERIO:
        raise ImportError("rasterio is required for change detection: pip install rasterio")

    sites_path = Path(sites_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load site bboxes if geojson provided
    site_bboxes: dict[str, list[float]] = {}
    if geojson_path:
        site_bboxes = _load_site_bboxes(geojson_path, buffer_m=buffer_m)
        if verbose:
            print(f"Loaded {len(site_bboxes)} site bboxes from {geojson_path} (buffer: {buffer_m}m)")

    # Find all site directories
    site_dirs = sorted([d for d in sites_path.iterdir() if d.is_dir()])
    if not site_dirs:
        print(f"No site directories found in {sites_dir}")
        return pd.DataFrame()

    if verbose:
        print(f"Found {len(site_dirs)} sites in {sites_dir}")
        print(f"Change threshold: {threshold}")
        if not site_bboxes:
            print(f"WARNING: No geojson provided - comparing full tiles (noisy results)")

    all_scores = []

    for site_idx, site_dir in enumerate(site_dirs):
        site_name = site_dir.name

        # Find all monthly folders, sorted chronologically
        month_dirs = sorted([d for d in site_dir.iterdir() if d.is_dir()])
        if len(month_dirs) < 2:
            if verbose:
                print(f"  [{site_idx+1}/{len(site_dirs)}] {site_name} - skipping (only {len(month_dirs)} month(s))")
            continue

        if verbose:
            print(f"\n  [{site_idx+1}/{len(site_dirs)}] {site_name} ({len(month_dirs)} months)")

        # Load images and compare consecutive pairs
        prev_img = None
        prev_month = None
        prev_path = None

        for month_dir in month_dirs:
            month_label = month_dir.name

            # Find the RGB TIF in this month folder
            tifs = sorted(month_dir.glob("*_rgb.tif")) + sorted(month_dir.glob("*_visual.tif"))
            if not tifs:
                # Try any tif
                tifs = sorted(month_dir.glob("*.tif"))
            if not tifs:
                continue

            tif_path = tifs[0]
            site_bbox = site_bboxes.get(site_name)
            current_img = _load_rgb_normalized(tif_path, bbox=site_bbox)

            if current_img is None:
                if verbose:
                    print(f"    {month_label}: failed to load")
                continue

            if prev_img is not None:
                # Compare with previous month
                scores = _compute_change_score(prev_img, current_img)
                flagged = scores["change_score"] >= threshold

                scores.update({
                    "site_name": site_name,
                    "date_before": prev_month,
                    "date_after": month_label,
                    "file_before": str(prev_path),
                    "file_after": str(tif_path),
                    "flagged": flagged,
                })

                all_scores.append(scores)

                flag_str = " *** FLAGGED ***" if flagged else ""
                if verbose:
                    print(f"    {prev_month} → {month_label}: score={scores['change_score']:.4f} "
                          f"(mean={scores['mean_change']:.4f}, area={scores['significant_pixel_pct']:.1%}, "
                          f"p95={scores['p95_change']:.4f}){flag_str}")

                # Save diff image
                if save_diffs and (not diffs_only_flagged or flagged):
                    diff_dir = output_path / site_name
                    diff_path = diff_dir / f"{prev_month}_to_{month_label}_diff.tif"
                    _save_diff_image(prev_img, current_img, diff_path)

            prev_img = current_img
            prev_month = month_label
            prev_path = tif_path

    if not all_scores:
        print("No change comparisons were made.")
        return pd.DataFrame()

    # Build results DataFrame
    df = pd.DataFrame(all_scores)

    # Reorder columns
    col_order = [
        "site_name", "date_before", "date_after",
        "change_score", "mean_change", "significant_pixel_pct",
        "p95_change", "brightness_delta", "flagged",
        "file_before", "file_after",
    ]
    df = df[[c for c in col_order if c in df.columns]]

    # Sort by change score descending
    df = df.sort_values("change_score", ascending=False)

    # Save all scores
    scores_path = output_path / "change_scores.csv"
    df.to_csv(scores_path, index=False)

    # Save flagged sites
    flagged_df = df[df["flagged"]]
    if not flagged_df.empty:
        flagged_path = output_path / "flagged_sites.csv"
        flagged_df.to_csv(flagged_path, index=False)

    # Save summary
    summary = {
        "run_date": datetime.utcnow().isoformat(),
        "sites_analyzed": df["site_name"].nunique(),
        "total_comparisons": len(df),
        "flagged_comparisons": len(flagged_df),
        "flagged_sites": flagged_df["site_name"].nunique() if not flagged_df.empty else 0,
        "threshold": threshold,
        "top_changes": df.head(10)[["site_name", "date_before", "date_after", "change_score"]].to_dict("records"),
    }
    with open(output_path / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Print summary
    if verbose:
        print(f"\n{'='*60}")
        print(f"CHANGE DETECTION SUMMARY")
        print(f"{'='*60}")
        print(f"Sites analyzed:       {summary['sites_analyzed']}")
        print(f"Total comparisons:    {summary['total_comparisons']}")
        print(f"Threshold:            {threshold}")
        print(f"Flagged comparisons:  {summary['flagged_comparisons']}")
        print(f"Flagged sites:        {summary['flagged_sites']}")
        print(f"\nAll scores:  {scores_path}")
        if not flagged_df.empty:
            print(f"Flagged:     {output_path / 'flagged_sites.csv'}")
        print(f"Summary:     {output_path / 'summary.json'}")

        if not flagged_df.empty:
            print(f"\nTop flagged changes:")
            for _, row in flagged_df.head(10).iterrows():
                print(f"  {row['site_name']}: {row['date_before']} → {row['date_after']} "
                      f"(score={row['change_score']:.4f})")

    return df
