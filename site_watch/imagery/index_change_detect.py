"""Per-pixel spectral index change detection for construction monitoring.

Computes NDVI (vegetation) and NDBI (built-up) indices for each date,
then diffs them to produce pixel-level change maps. Construction shows up
as NDVI decrease + NDBI increase — vegetation cleared, concrete/soil appears.

No ML model required. Works directly on Sentinel-2 bands:
  - B04 (Red, 10m) + B08 (NIR, 10m) -> NDVI
  - B08 (NIR, 10m) + B11 (SWIR, 20m) -> NDBI

Produces full-resolution heatmaps at native 10m pixel size.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# Band combinations for spectral indices
# NDVI = (NIR - Red) / (NIR + Red) — vegetation index
# NDBI = (SWIR - NIR) / (SWIR + NIR) — built-up index
REQUIRED_BANDS_NDVI = ["B04", "B08"]  # Red, NIR (both 10m)
REQUIRED_BANDS_NDBI = ["B08", "B11"]  # NIR (10m), SWIR (20m)


def _load_band(month_dir: Path, band_name: str) -> np.ndarray | None:
    """Load a single band TIF from a month directory."""
    import rasterio

    tifs = sorted(month_dir.glob(f"*_{band_name}.tif"))
    if not tifs:
        return None
    try:
        with rasterio.open(tifs[0]) as src:
            return src.read(1).astype(np.float32)
    except Exception:
        return None


def _resample_to_match(arr: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """Resample array to match target shape (for 20m -> 10m alignment)."""
    if arr.shape == target_shape:
        return arr
    from PIL import Image
    img = Image.fromarray(arr)
    img = img.resize((target_shape[1], target_shape[0]), Image.BILINEAR)
    return np.array(img)


def _safe_index(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute (a - b) / (a + b) safely, returning 0 where denominator is 0."""
    denom = a + b
    result = np.where(denom > 0, (a - b) / denom, 0.0)
    return result.astype(np.float32)


def _compute_indices(month_dir: Path) -> dict[str, np.ndarray] | None:
    """Compute NDVI and NDBI for a month directory.

    Returns dict with 'ndvi', 'ndbi' arrays at 10m resolution, or None if bands missing.
    """
    b04 = _load_band(month_dir, "B04")  # Red, 10m
    b08 = _load_band(month_dir, "B08")  # NIR, 10m

    if b04 is None or b08 is None:
        # Fall back: try B8A if B08 not available
        if b08 is None:
            b08 = _load_band(month_dir, "B8A")
        if b04 is None or b08 is None:
            return None

    # Resample all bands to match B08 (reference grid)
    b04 = _resample_to_match(b04, b08.shape)
    ndvi = _safe_index(b08, b04)  # (NIR - Red) / (NIR + Red)

    # NDBI needs SWIR (B11, 20m) — resample to match 10m grid
    b11 = _load_band(month_dir, "B11")
    if b11 is not None:
        b11 = _resample_to_match(b11, b08.shape)
        ndbi = _safe_index(b11, b08)  # (SWIR - NIR) / (SWIR + NIR)
    else:
        ndbi = None

    return {"ndvi": ndvi, "ndbi": ndbi, "shape": b04.shape}


def _compute_construction_change(
    before: dict[str, np.ndarray],
    after: dict[str, np.ndarray],
) -> dict:
    """Compute per-pixel construction change between two dates.

    Construction signal:
      - NDVI decreases (vegetation cleared)
      - NDBI increases (built-up area appears)

    Returns dict with change maps and summary metrics.
    """
    # Handle shape mismatch
    h = min(before["ndvi"].shape[0], after["ndvi"].shape[0])
    w = min(before["ndvi"].shape[1], after["ndvi"].shape[1])

    ndvi_before = before["ndvi"][:h, :w]
    ndvi_after = after["ndvi"][:h, :w]

    ndvi_change = ndvi_after - ndvi_before  # negative = vegetation lost

    if before["ndbi"] is not None and after["ndbi"] is not None:
        ndbi_before = before["ndbi"][:h, :w]
        ndbi_after = after["ndbi"][:h, :w]
        ndbi_change = ndbi_after - ndbi_before  # positive = more built-up

        # Construction score per pixel: NDVI went down AND NDBI went up
        # Combine: negate NDVI change (so decrease = positive) + NDBI increase
        construction_map = np.clip(-ndvi_change, 0, 1) + np.clip(ndbi_change, 0, 1)
        construction_map = construction_map / 2.0  # normalize to 0-1
    else:
        # Fallback: just use NDVI decrease as proxy
        construction_map = np.clip(-ndvi_change, 0, 1)

    # Threshold for "significant" construction pixel
    sig_threshold = 0.08
    sig_pixels = construction_map > sig_threshold

    # Metrics
    mean_score = float(construction_map.mean())
    max_score = float(construction_map.max())
    pct_construction = float(sig_pixels.mean())
    p95_score = float(np.percentile(construction_map, 95))

    # Construction focus score: mean of significant pixels only
    if sig_pixels.any():
        hotspot_mean = float(construction_map[sig_pixels].mean())
    else:
        hotspot_mean = 0.0

    # Combined score: hotspot intensity * area, penalized if too widespread (seasonal)
    area_factor = min(pct_construction * 10, 1.0)  # cap at 10% area
    construction_score = hotspot_mean * area_factor * (1.0 - min(pct_construction, 0.5))

    return {
        "construction_map": construction_map,
        "ndvi_change": ndvi_change,
        "ndbi_change": ndbi_change if before["ndbi"] is not None else None,
        "mean_score": mean_score,
        "max_score": max_score,
        "p95_score": p95_score,
        "pct_construction": pct_construction,
        "hotspot_mean": hotspot_mean,
        "construction_score": construction_score,
        "shape": (h, w),
    }


def _save_triptych(
    construction_map: np.ndarray,
    before_dir: Path,
    after_dir: Path,
    output_path: Path,
    label: str,
):
    """Save before / heatmap / after triptych at full resolution."""
    from PIL import Image, ImageDraw, ImageFont
    import rasterio

    output_path.mkdir(parents=True, exist_ok=True)

    def load_rgb(month_dir: Path) -> np.ndarray | None:
        rgb_tifs = sorted(month_dir.glob("*_rgb.tif")) + sorted(month_dir.glob("*_visual.tif"))
        if not rgb_tifs:
            return None
        with rasterio.open(rgb_tifs[0]) as src:
            data = src.read()
        if data.dtype == np.uint16:
            data = np.clip(data / 3000 * 255, 0, 255).astype(np.uint8)
        elif data.dtype != np.uint8:
            data = np.clip(data, 0, 255).astype(np.uint8)
        return data.transpose(1, 2, 0)[:, :, :3]

    panel_size = 1024

    before_rgb = load_rgb(before_dir)
    after_rgb = load_rgb(after_dir)

    # Build heatmap from construction_map
    # Absolute scale: below floor = black, above ceiling = full hot
    # Only the strongest changes light up
    floor = 0.10
    ceiling = 0.40
    normalized = np.clip((construction_map - floor) / (ceiling - floor), 0, 1)

    heatmap_pil = Image.fromarray((normalized * 255).astype(np.uint8), mode="L")
    heatmap_pil = heatmap_pil.resize((panel_size, panel_size), Image.BICUBIC)
    heatmap_arr = np.array(heatmap_pil).astype(np.float32) / 255.0

    # Hot colormap
    r = np.clip(heatmap_arr * 3.0, 0, 1)
    g = np.clip(heatmap_arr * 3.0 - 1.0, 0, 1)
    b = np.clip(heatmap_arr * 3.0 - 2.0, 0, 1)
    colored = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    heatmap_img = Image.fromarray(colored, mode="RGB")

    # Build panels
    if before_rgb is not None:
        before_img = Image.fromarray(before_rgb).resize((panel_size, panel_size), Image.BICUBIC)
    else:
        before_img = Image.new("RGB", (panel_size, panel_size), (30, 30, 30))

    if after_rgb is not None:
        after_img = Image.fromarray(after_rgb).resize((panel_size, panel_size), Image.BICUBIC)
        center_panel = Image.blend(after_img, heatmap_img, alpha=0.5)
    else:
        center_panel = heatmap_img

    # Triptych
    label_height = 36
    canvas = Image.new("RGB", (panel_size * 3, panel_size + label_height), (0, 0, 0))
    canvas.paste(before_img, (0, label_height))
    canvas.paste(center_panel, (panel_size, label_height))
    canvas.paste(after_img if after_rgb is not None else Image.new("RGB", (panel_size, panel_size), (30, 30, 30)), (panel_size * 2, label_height))

    # Labels
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
    except Exception:
        font = ImageFont.load_default()

    before_label, after_label = label.split("_to_", 1)
    labels = [
        (panel_size // 2, f"BEFORE ({before_label})"),
        (panel_size + panel_size // 2, "NDVI/NDBI CHANGE"),
        (panel_size * 2 + panel_size // 2, f"AFTER ({after_label})"),
    ]
    for x_center, text in labels:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        draw.text((x_center - tw // 2, 6), text, fill=(255, 255, 255), font=font)

    canvas.save(output_path / f"change_{label}.png")


def detect_changes_index(
    sites_dir: str = "data/sites",
    output_dir: str = "data/change",
    threshold: float = 0.02,
    save_diffs: bool = True,
    diffs_only_flagged: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run per-pixel NDVI/NDBI change detection on downloaded site imagery.

    Computes spectral indices for each monthly image and detects pixels
    where vegetation was cleared (NDVI drop) and built-up area appeared
    (NDBI increase). Full pixel-level resolution — no model needed.

    Args:
        sites_dir: Directory containing per-site image folders
        output_dir: Output directory for results
        threshold: Construction score threshold for flagging (default: 0.02)
        save_diffs: Save triptych images
        diffs_only_flagged: Only save for flagged pairs
        verbose: Print progress

    Returns:
        DataFrame with change scores for all site/month pairs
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
        print(f"Method: per-pixel NDVI/NDBI index change")
        print(f"Threshold: {threshold}")

    all_scores = []

    for site_idx, site_dir in enumerate(site_dirs):
        site_name = site_dir.name
        month_dirs = sorted([d for d in site_dir.iterdir() if d.is_dir()])

        if len(month_dirs) < 2:
            if verbose:
                print(
                    f"  [{site_idx+1}/{len(site_dirs)}] {site_name}"
                    f" - skipping ({len(month_dirs)} month(s))"
                )
            continue

        if verbose:
            print(f"\n  [{site_idx+1}/{len(site_dirs)}] {site_name} ({len(month_dirs)} months)")

        prev_indices = None
        prev_month = None
        prev_dir = None

        for month_dir in month_dirs:
            month_label = month_dir.name

            indices = _compute_indices(month_dir)
            if indices is None:
                if verbose:
                    print(f"    {month_label}: missing bands (need B04, B08)")
                continue

            if prev_indices is not None:
                metrics = _compute_construction_change(prev_indices, indices)
                cs = metrics["construction_score"]
                flagged = cs >= threshold

                score = {
                    "site_name": site_name,
                    "date_before": prev_month,
                    "date_after": month_label,
                    "construction_score": round(cs, 4),
                    "hotspot_mean": round(metrics["hotspot_mean"], 4),
                    "pct_construction": round(metrics["pct_construction"], 4),
                    "p95_score": round(metrics["p95_score"], 4),
                    "max_score": round(metrics["max_score"], 4),
                    "flagged": flagged,
                    "method": "ndvi-ndbi",
                }
                all_scores.append(score)

                flag_str = " *** FLAGGED ***" if flagged else ""
                if verbose:
                    print(
                        f"    {prev_month} -> {month_label}:"
                        f" score={cs:.4f}"
                        f" hotspot={metrics['hotspot_mean']:.3f}"
                        f" area={metrics['pct_construction']:.1%}"
                        f" p95={metrics['p95_score']:.3f}{flag_str}"
                    )

                if save_diffs and (flagged or not diffs_only_flagged):
                    _save_triptych(
                        metrics["construction_map"],
                        prev_dir,
                        month_dir,
                        output_path / site_name,
                        f"{prev_month}_to_{month_label}",
                    )

            prev_indices = indices
            prev_month = month_label
            prev_dir = month_dir

    if not all_scores:
        print("No change comparisons were made.")
        return pd.DataFrame()

    df = pd.DataFrame(all_scores)
    df = df.sort_values("construction_score", ascending=False)

    scores_path = output_path / "change_scores.csv"
    df.to_csv(scores_path, index=False)

    flagged_df = df[df["flagged"]]
    if not flagged_df.empty:
        flagged_path = output_path / "flagged_sites.csv"
        flagged_df.to_csv(flagged_path, index=False)

    summary = {
        "run_date": datetime.now(timezone.utc).isoformat(),
        "method": "ndvi-ndbi",
        "sites_analyzed": df["site_name"].nunique(),
        "total_comparisons": len(df),
        "flagged_comparisons": len(flagged_df),
        "flagged_sites": flagged_df["site_name"].nunique() if not flagged_df.empty else 0,
        "threshold": threshold,
    }
    with open(output_path / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if verbose:
        print(f"\n{'='*60}")
        print("NDVI/NDBI CONSTRUCTION CHANGE DETECTION")
        print(f"{'='*60}")
        print(f"  NDVI decrease = vegetation cleared")
        print(f"  NDBI increase = built-up area appeared")
        print(f"  Per-pixel resolution (10m)")
        print(f"{'='*60}")
        print(f"Sites analyzed:       {summary['sites_analyzed']}")
        print(f"Total comparisons:    {summary['total_comparisons']}")
        print(f"Threshold:            {threshold}")
        print(f"Flagged comparisons:  {summary['flagged_comparisons']}")
        print(f"Flagged sites:        {summary['flagged_sites']}")
        print(f"\nAll scores:  {scores_path}")

    return df
