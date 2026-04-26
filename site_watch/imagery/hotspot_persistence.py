"""Persistent-hotspot detection across multiple YoY baselines.

For each site, compares every baseline month directly to the anchor (latest)
month, thresholds the NDVI/NDBI change map into a binary hotspot mask, and
votes across all baselines. Pixels that show up hot in >= `persistence_min`
baselines are "persistent hotspots" — high-confidence real construction,
since independent year-pairs agree on the same spatial footprint.

This filters out:
  - Seasonal noise (shifts year-to-year, doesn't persist at same pixels)
  - Cloud/atmospheric artifacts (one-off per scene)
  - Tile-edge nodata (bounded to one acquisition)

What survives:
  - Actual buildings, runways, cleared land that stay in the same pixels
    once constructed

Output polygons can be used for:
  - Attention cropping for the classifier (feed only the changed region)
  - Direct thesis visualization (literal footprint of new construction)

Usage:
    poetry run site-watch hotspots --input data/sites \
        --threshold 0.10 --persistence-min 2 --min-polygon-area 500
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from site_watch.imagery.index_change_detect import (
    _compute_construction_change,
    _compute_indices,
)


def _binary_open(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    """Morphological opening (erode then dilate) to remove speckle.

    Uses a simple square kernel via scipy if available, otherwise skips.
    """
    if kernel_size <= 1:
        return mask
    try:
        from scipy import ndimage
        structure = np.ones((kernel_size, kernel_size), dtype=bool)
        return ndimage.binary_opening(mask, structure=structure)
    except ImportError:
        return mask


def _load_anchor_transform(month_dir: Path) -> tuple | None:
    """Load the rasterio transform + CRS + shape from the anchor month's B04 band.

    Returns (transform, crs, height, width) or None if no band found.
    """
    import rasterio

    for band in ("B04", "B08", "B02"):
        tifs = sorted(month_dir.glob(f"*_{band}.tif"))
        if tifs:
            try:
                with rasterio.open(tifs[0]) as src:
                    return (src.transform, src.crs, src.height, src.width)
            except Exception:
                continue
    return None


def _align_to_shape(mask: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """Pad or crop a binary mask to match the target shape.

    Sentinel-2 acquisitions of the same bbox can differ by a pixel or two at
    the edges due to reprojection. Align by top-left corner.
    """
    h, w = mask.shape
    th, tw = target_shape
    if (h, w) == (th, tw):
        return mask

    out = np.zeros(target_shape, dtype=mask.dtype)
    h_use = min(h, th)
    w_use = min(w, tw)
    out[:h_use, :w_use] = mask[:h_use, :w_use]
    return out


def _vectorize_mask(
    mask: np.ndarray,
    transform,
    crs,
    min_polygon_area_m2: float,
) -> list[dict]:
    """Convert a binary mask to a list of polygons in geographic coords.

    Filters out polygons smaller than min_polygon_area_m2 (measured in the
    raster's CRS, which is UTM for Sentinel-2 — units already in meters).

    Returns list of {"geometry": <shapely polygon>, "area_m2": float, "pixel_count": int}.
    """
    try:
        from rasterio.features import shapes as rio_shapes
        from shapely.geometry import shape as shapely_shape
    except ImportError:
        return []

    polygons = []
    mask_u8 = mask.astype(np.uint8)
    for geom_dict, value in rio_shapes(mask_u8, mask=mask_u8 > 0, transform=transform):
        if value == 0:
            continue
        geom = shapely_shape(geom_dict)
        area_m2 = float(geom.area)  # UTM → square meters
        if area_m2 < min_polygon_area_m2:
            continue
        polygons.append({
            "geometry": geom,
            "area_m2": area_m2,
            "pixel_count": int(round(area_m2 / 100.0)),  # 10m pixels → 100 m²/pixel
        })

    polygons.sort(key=lambda p: p["area_m2"], reverse=True)
    return polygons


def _reproject_polygons_to_wgs84(
    polygons: list[dict],
    src_crs,
) -> list[dict]:
    """Reproject shapely polygons from src_crs to EPSG:4326 for GeoJSON output."""
    try:
        from pyproj import Transformer
        from shapely.ops import transform as shapely_transform
    except ImportError:
        return polygons

    if src_crs is None or src_crs.to_epsg() == 4326:
        return polygons

    transformer = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)

    def _reproject(geom):
        return shapely_transform(transformer.transform, geom)

    out = []
    for p in polygons:
        out.append({
            **p,
            "geometry_wgs84": _reproject(p["geometry"]),
        })
    return out


def _save_persistence_overlay(
    site_name: str,
    anchor_dir: Path,
    vote_count: np.ndarray,
    persistent_mask: np.ndarray,
    pairs_computed: int,
    output_path: Path,
) -> None:
    """Save a 3-panel viz: anchor RGB | vote heatmap | persistent mask overlay."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        import rasterio
    except ImportError:
        return

    output_path.mkdir(parents=True, exist_ok=True)

    rgb_tifs = sorted(anchor_dir.glob("*_rgb.tif")) + sorted(anchor_dir.glob("*_visual.tif"))
    if not rgb_tifs:
        return

    with rasterio.open(rgb_tifs[0]) as src:
        rgb = src.read()
    if rgb.dtype == np.uint16:
        rgb = np.clip(rgb / 3000 * 255, 0, 255).astype(np.uint8)
    elif rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    rgb_img = rgb.transpose(1, 2, 0)[:, :, :3]

    panel_size = 1024
    after_img = Image.fromarray(rgb_img).resize((panel_size, panel_size), Image.BICUBIC)

    # Vote heatmap — more votes = hotter
    if pairs_computed > 0:
        vote_norm = np.clip(vote_count.astype(np.float32) / pairs_computed, 0, 1)
    else:
        vote_norm = np.zeros_like(vote_count, dtype=np.float32)

    vote_pil = Image.fromarray((vote_norm * 255).astype(np.uint8), mode="L")
    vote_pil = vote_pil.resize((panel_size, panel_size), Image.BICUBIC)
    vote_arr = np.array(vote_pil).astype(np.float32) / 255.0
    r = np.clip(vote_arr * 3.0, 0, 1)
    g = np.clip(vote_arr * 3.0 - 1.0, 0, 1)
    b = np.clip(vote_arr * 3.0 - 2.0, 0, 1)
    vote_rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    vote_img = Image.fromarray(vote_rgb, mode="RGB")

    # Persistent overlay — red where persistent
    persist_u8 = (_align_to_shape(persistent_mask, vote_count.shape).astype(np.uint8) * 255)
    persist_pil = Image.fromarray(persist_u8, mode="L")
    persist_pil = persist_pil.resize((panel_size, panel_size), Image.NEAREST)
    persist_arr = np.array(persist_pil)
    overlay = np.array(after_img).copy()
    red_mask = persist_arr > 128
    overlay[red_mask] = (
        overlay[red_mask].astype(np.uint16) * 0 + np.array([255, 40, 40], dtype=np.uint16)
    ).astype(np.uint8)
    overlay_img = Image.fromarray(overlay)
    overlay_img = Image.blend(after_img, overlay_img, alpha=0.55)

    label_height = 36
    canvas = Image.new("RGB", (panel_size * 3, panel_size + label_height), (0, 0, 0))
    canvas.paste(after_img, (0, label_height))
    canvas.paste(vote_img, (panel_size, label_height))
    canvas.paste(overlay_img, (panel_size * 2, label_height))

    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
    except Exception:
        font = ImageFont.load_default()

    labels = [
        (panel_size // 2, f"ANCHOR ({anchor_dir.name})"),
        (panel_size + panel_size // 2, f"VOTE HEATMAP (0..{pairs_computed})"),
        (panel_size * 2 + panel_size // 2, "PERSISTENT HOTSPOTS"),
    ]
    for x_center, text in labels:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        draw.text((x_center - tw // 2, 6), text, fill=(255, 255, 255), font=font)

    canvas.save(output_path / f"persistence_{site_name}.png")


def detect_persistent_hotspots(
    sites_dir: str = "data/sites",
    output_dir: str = "data/change",
    pixel_threshold: float = 0.10,
    persistence_min: int = 2,
    min_polygon_area_m2: float = 500.0,
    morph_kernel: int = 3,
    save_overlays: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Detect persistent change hotspots across multiple baseline-to-anchor comparisons.

    For each site with N month folders, compares every baseline (N-1 earlier
    months) directly to the anchor (latest month). Each pair produces a binary
    hotspot mask (construction_map > pixel_threshold, morphology-cleaned).
    Pixels hot in >= persistence_min pairs are labeled "persistent."

    Args:
        sites_dir: Per-site image folder root (output of download step)
        output_dir: Where to write persistence_summary.csv + persistent_hotspots.geojson
        pixel_threshold: Per-pixel construction_map threshold for "hot" (default 0.10)
        persistence_min: Min number of pair votes a pixel needs to be persistent (default 2)
        min_polygon_area_m2: Drop vectorized polygons smaller than this (default 500 m² = 5 pixels)
        morph_kernel: Opening kernel size in pixels; 0 disables (default 3)
        save_overlays: Save per-site PNG visualizations
        verbose: Print progress

    Returns:
        DataFrame with per-site persistence stats.
    """
    sites_path = Path(sites_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    site_dirs = sorted([d for d in sites_path.iterdir() if d.is_dir()])
    if not site_dirs:
        print(f"No site directories found in {sites_dir}")
        return pd.DataFrame()

    if verbose:
        print(f"Found {len(site_dirs)} sites")
        print(f"Pixel threshold: {pixel_threshold}")
        print(f"Persistence min (pair votes): {persistence_min}")
        print(f"Min polygon area: {min_polygon_area_m2} m²")
        print(f"Morphology kernel: {morph_kernel}px")
        print(f"Anchor policy: latest month per site\n")

    rows = []
    geojson_features = []

    for site_idx, site_dir in enumerate(site_dirs):
        site_name = site_dir.name
        month_dirs = sorted([d for d in site_dir.iterdir() if d.is_dir()])

        if len(month_dirs) < 2:
            if verbose:
                print(f"  [{site_idx+1}/{len(site_dirs)}] {site_name} — skip ({len(month_dirs)} month(s))")
            continue

        anchor_dir = month_dirs[-1]
        baseline_dirs = month_dirs[:-1]

        anchor_indices = _compute_indices(anchor_dir)
        if anchor_indices is None:
            if verbose:
                print(f"  [{site_idx+1}/{len(site_dirs)}] {site_name} — skip (anchor {anchor_dir.name} missing bands)")
            continue

        anchor_shape = anchor_indices["ndvi"].shape
        vote_count = np.zeros(anchor_shape, dtype=np.int32)
        pairs_computed = 0
        pairs_skipped = 0

        for baseline_dir in baseline_dirs:
            baseline_indices = _compute_indices(baseline_dir)
            if baseline_indices is None:
                pairs_skipped += 1
                continue

            metrics = _compute_construction_change(baseline_indices, anchor_indices)
            pair_mask = metrics["construction_map"] > pixel_threshold

            if morph_kernel > 1:
                pair_mask = _binary_open(pair_mask, morph_kernel)

            pair_mask = _align_to_shape(pair_mask, anchor_shape)
            vote_count += pair_mask.astype(np.int32)
            pairs_computed += 1

        persistent_mask = vote_count >= persistence_min

        # Geo-reference via the anchor's raster transform
        geo = _load_anchor_transform(anchor_dir)
        polygons: list[dict] = []
        total_area_m2 = 0.0
        if geo is not None and persistent_mask.any():
            transform, crs, _, _ = geo
            # persistent_mask may be anchor_shape; align to raster dims
            polygons = _vectorize_mask(persistent_mask, transform, crs, min_polygon_area_m2)
            polygons = _reproject_polygons_to_wgs84(polygons, crs)
            total_area_m2 = sum(p["area_m2"] for p in polygons)

        rows.append({
            "site_name": site_name,
            "anchor_month": anchor_dir.name,
            "baseline_months": ";".join(d.name for d in baseline_dirs),
            "pairs_computed": pairs_computed,
            "pairs_skipped": pairs_skipped,
            "persistence_min": persistence_min,
            "persistent_pixel_count": int(persistent_mask.sum()),
            "persistent_polygon_count": len(polygons),
            "persistent_total_area_m2": round(total_area_m2, 1),
            "largest_polygon_area_m2": round(polygons[0]["area_m2"], 1) if polygons else 0.0,
        })

        if polygons:
            for i, p in enumerate(polygons):
                geom_wgs84 = p.get("geometry_wgs84", p["geometry"])
                geojson_features.append({
                    "type": "Feature",
                    "geometry": json.loads(
                        json.dumps(geom_wgs84.__geo_interface__)
                    ),
                    "properties": {
                        "site_name": site_name,
                        "polygon_rank": i + 1,
                        "area_m2": round(p["area_m2"], 1),
                        "pixel_count": p["pixel_count"],
                        "pairs_computed": pairs_computed,
                        "persistence_min": persistence_min,
                        "anchor_month": anchor_dir.name,
                    },
                })

        if verbose:
            flag = " *** PERSISTENT ***" if polygons else ""
            print(
                f"  [{site_idx+1}/{len(site_dirs)}] {site_name}"
                f" pairs={pairs_computed}/{len(baseline_dirs)}"
                f" persistent_px={int(persistent_mask.sum())}"
                f" polygons={len(polygons)}"
                f" area={total_area_m2:.0f}m²{flag}"
            )

        if save_overlays:
            _save_persistence_overlay(
                site_name, anchor_dir, vote_count, persistent_mask,
                pairs_computed, output_path / site_name,
            )

    df = pd.DataFrame(rows)
    if df.empty:
        print("No persistence comparisons were made.")
        return df

    df = df.sort_values("persistent_total_area_m2", ascending=False)
    summary_path = output_path / "persistence_summary.csv"
    df.to_csv(summary_path, index=False)

    geojson = {"type": "FeatureCollection", "features": geojson_features}
    geojson_path = output_path / "persistent_hotspots.geojson"
    with open(geojson_path, "w") as f:
        json.dump(geojson, f, indent=2)

    summary = {
        "run_date": datetime.now(timezone.utc).isoformat(),
        "sites_analyzed": int(df["pairs_computed"].astype(bool).sum()),
        "sites_with_persistent_hotspots": int((df["persistent_polygon_count"] > 0).sum()),
        "total_polygons": int(df["persistent_polygon_count"].sum()),
        "pixel_threshold": pixel_threshold,
        "persistence_min": persistence_min,
        "min_polygon_area_m2": min_polygon_area_m2,
        "morph_kernel": morph_kernel,
    }
    with open(output_path / "persistence_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if verbose:
        print(f"\n{'='*60}")
        print("PERSISTENT HOTSPOT DETECTION")
        print(f"{'='*60}")
        print(f"Sites analyzed:                {summary['sites_analyzed']}")
        print(f"Sites with persistent hotspots: {summary['sites_with_persistent_hotspots']}")
        print(f"Total persistent polygons:     {summary['total_polygons']}")
        print(f"Pixel threshold:               {pixel_threshold}")
        print(f"Persistence min:               {persistence_min}")
        print(f"Min polygon area:              {min_polygon_area_m2} m²")
        print(f"\nSummary:   {summary_path}")
        print(f"GeoJSON:   {geojson_path}")

    return df
