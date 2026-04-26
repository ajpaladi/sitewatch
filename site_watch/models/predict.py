"""Run trained FMoW classifier on site-watch imagery.

For each site we emit per-zone label trajectories across all available
YoY timestamps. A "zone" is one persistent hotspot polygon — a single
site can have multiple zones (e.g., a power plant has separate hotspots
for the boiler hall, cooling tower, transmission yard) and they often
have different timelines and end states.

Crop modes, in order of preference:

1. --hotspots <persistent_hotspots.geojson>  (PREFERRED when available)
   For each site, classify the top-K largest persistent-hotspot
   polygons (--max-hotspots-per-site, default 10). Each zone gets its
   own bbox + --hotspot-margin attention crop. Robust to imperfect
   geocoding and surfaces multi-zone activity.

2. --geojson <sites.geojson>  (FALLBACK)
   For sites without any persistent hotspot, fall back to a
   --crop-meters box around the geocoded lat/lon (single zone).

Both paths feed a 10-band, 96x96 input to the classifier — matching
FMoW-Sentinel training patches.

Usage:
    poetry run python -m site_watch.models.predict \
        --model checkpoints/best_model.pt \
        --sites data/sites \
        --hotspots data/change/persistent_hotspots.geojson \
        --geojson data/sites.geojson \
        --max-hotspots-per-site 10 \
        --hotspot-margin 100
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from site_watch.imagery.downloader import _slugify
from site_watch.models.classifier import SentinelClassifier
from site_watch.models.dataset import BAND_MEAN, BAND_STD, IMG_SIZE, NUM_BANDS


# Map site-watch band files to FMoW-Sentinel band order (after dropping B1, B9, B10):
# FMoW order: B2, B3, B4, B5, B6, B7, B8A, B8B, B11, B12
# Site-watch has: B02, B03, B04, B05, B06, B07, B08, B11, B12
# B8A missing -> use B08 as proxy. B8B missing -> use B08 as proxy.
SITE_WATCH_BAND_MAP = [
    "B02",  # -> FMoW Band 0 (B2)
    "B03",  # -> FMoW Band 1 (B3)
    "B04",  # -> FMoW Band 2 (B4)
    "B05",  # -> FMoW Band 3 (B5)
    "B06",  # -> FMoW Band 4 (B6)
    "B07",  # -> FMoW Band 5 (B7)
    "B08",  # -> FMoW Band 6 (B8A proxy)
    "B08",  # -> FMoW Band 7 (B8B proxy)
    "B11",  # -> FMoW Band 8 (B11)
    "B12",  # -> FMoW Band 9 (B12)
]


def load_model(model_path: str) -> tuple[SentinelClassifier, list[str]]:
    """Load a trained model from checkpoint."""
    checkpoint = torch.load(model_path, map_location="cpu")
    categories = checkpoint["categories"]
    model = SentinelClassifier(
        num_classes=checkpoint["num_classes"],
        backbone=checkpoint["backbone"],
        pretrained_backbone=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, categories


def load_site_coords(geojson_path: str) -> dict[str, tuple[float, float]]:
    """Build {slugified_location_name: (lon, lat)} from sites.geojson.

    De-duplicates on the slug, keeping the first occurrence (geojson may
    contain multiple features per site from different articles).
    """
    with open(geojson_path) as f:
        gj = json.load(f)

    coords: dict[str, tuple[float, float]] = {}
    for feat in gj.get("features", []):
        props = feat.get("properties", {})
        name = props.get("location_name")
        geom = feat.get("geometry") or {}
        if not name or geom.get("type") != "Point":
            continue
        lon, lat = geom["coordinates"][0], geom["coordinates"][1]
        slug = _slugify(name)
        coords.setdefault(slug, (lon, lat))
    return coords


def load_hotspot_polygons(
    geojson_path: str,
    max_per_site: int = 10,
) -> dict[str, list[dict]]:
    """Build {site_name: [polygon, ...]} keyed by slug, sorted by area desc.

    The hotspot persistence output stores the slug as the `site_name` property
    (since site_dir names and the persistence run both use slugified names).

    Sites can have many persistent polygons — different facility zones change
    on different timelines (e.g., a power plant has separate hotspots for the
    boiler hall, cooling tower, transmission yard). Classifying each zone
    separately yields a per-zone trajectory instead of a single coarse one.

    `max_per_site` caps the per-site polygon count so noisy sites (some have
    400+ flagged polygons from seasonal vegetation) don't blow up runtime.
    Set to 1 for legacy single-hotspot behavior.
    """
    with open(geojson_path) as f:
        gj = json.load(f)

    grouped: dict[str, list[dict]] = {}
    for feat in gj.get("features", []):
        props = feat.get("properties", {})
        site_slug = props.get("site_name")
        geom = feat.get("geometry")
        if not site_slug or not geom:
            continue
        grouped.setdefault(site_slug, []).append({
            "geometry": geom,
            "area_m2": float(props.get("area_m2", 0.0)),
            "polygon_rank": props.get("polygon_rank"),
            "pairs_computed": props.get("pairs_computed"),
        })

    # Sort each site by area desc and cap. Pre-sorted ranks should already
    # match this, but trust the data, not the sort order.
    for slug, polys in grouped.items():
        polys.sort(key=lambda p: p["area_m2"], reverse=True)
        grouped[slug] = polys[:max_per_site]

    return grouped


def load_site_bands_from_polygon(
    month_dir: Path,
    polygon_geojson: dict,
    margin_m: float = 100.0,
) -> np.ndarray | None:
    """Load and stack bands, window-read to the polygon's bbox + margin.

    The polygon is expected in EPSG:4326 (WGS84) — that's what the hotspots
    GeoJSON output uses. Each raster is reopened in its own CRS (typically
    UTM for Sentinel-2), bounds reprojected per-raster, and a padded bbox
    is window-read.
    """
    import rasterio
    from rasterio.warp import transform as warp_transform
    from rasterio.windows import from_bounds as window_from_bounds
    from PIL import Image
    from shapely.geometry import shape as shapely_shape

    poly = shapely_shape(polygon_geojson)
    min_lon, min_lat, max_lon, max_lat = poly.bounds

    bands = []
    for band_name in SITE_WATCH_BAND_MAP:
        tifs = sorted(month_dir.glob(f"*_{band_name}.tif"))
        if not tifs:
            return None
        try:
            with rasterio.open(tifs[0]) as src:
                data = None
                try:
                    if src.crs and src.crs.to_epsg() != 4326:
                        # Transform all 4 corners so we handle rotated/non-axis-aligned CRS
                        xs, ys = warp_transform(
                            "EPSG:4326", src.crs,
                            [min_lon, max_lon, min_lon, max_lon],
                            [min_lat, min_lat, max_lat, max_lat],
                        )
                        left, right = min(xs), max(xs)
                        bottom, top = min(ys), max(ys)
                    else:
                        left, right = min_lon, max_lon
                        bottom, top = min_lat, max_lat

                    # Inflate by margin (UTM = meters; for geographic CRS the
                    # margin ends up in degrees which is fine for tiny adjust)
                    left -= margin_m
                    right += margin_m
                    bottom -= margin_m
                    top += margin_m

                    # Clamp to raster
                    left = max(left, src.bounds.left)
                    right = min(right, src.bounds.right)
                    bottom = max(bottom, src.bounds.bottom)
                    top = min(top, src.bounds.top)

                    if left < right and bottom < top:
                        window = window_from_bounds(
                            left, bottom, right, top, src.transform
                        )
                        data = src.read(1, window=window).astype(np.float32)
                        if data.size == 0:
                            data = None
                except Exception:
                    data = None

                if data is None:
                    # Fall back: full raster (happens if polygon is outside bounds)
                    data = src.read(1).astype(np.float32)
        except Exception:
            return None
        bands.append(data)

    resized = np.zeros((NUM_BANDS, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    for i, band in enumerate(bands):
        img = Image.fromarray(band)
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        resized[i] = np.array(img)

    return resized


def load_site_bands(
    month_dir: Path,
    point: tuple[float, float] | None = None,
    crop_meters: float = 500.0,
) -> np.ndarray | None:
    """Load and stack bands from a site-watch month directory.

    If `point` (lon, lat in EPSG:4326) is provided, each band is
    window-read to a box of `crop_meters` centered on the point,
    transformed into the raster's CRS. Otherwise the full band is read.

    Returns array of shape (10, IMG_SIZE, IMG_SIZE) matching FMoW band
    order, or None if required bands are missing.
    """
    import rasterio
    from rasterio.warp import transform as warp_transform
    from rasterio.windows import from_bounds as window_from_bounds
    from PIL import Image

    bands = []
    for band_name in SITE_WATCH_BAND_MAP:
        tifs = sorted(month_dir.glob(f"*_{band_name}.tif"))
        if not tifs:
            return None
        try:
            with rasterio.open(tifs[0]) as src:
                data = None
                if point is not None:
                    try:
                        lon, lat = point
                        if src.crs and src.crs.to_epsg() != 4326:
                            xs, ys = warp_transform(
                                "EPSG:4326", src.crs, [lon], [lat]
                            )
                            cx, cy = xs[0], ys[0]
                        else:
                            cx, cy = lon, lat

                        half = crop_meters / 2.0
                        left, right = cx - half, cx + half
                        bottom, top = cy - half, cy + half

                        # Clamp to raster extent
                        left = max(left, src.bounds.left)
                        right = min(right, src.bounds.right)
                        bottom = max(bottom, src.bounds.bottom)
                        top = min(top, src.bounds.top)

                        if left < right and bottom < top:
                            window = window_from_bounds(
                                left, bottom, right, top, src.transform
                            )
                            data = src.read(1, window=window).astype(np.float32)
                            if data.size == 0:
                                data = None
                    except Exception:
                        data = None

                if data is None:
                    data = src.read(1).astype(np.float32)
        except Exception:
            return None
        bands.append(data)

    # Resize all bands to IMG_SIZE x IMG_SIZE
    resized = np.zeros((NUM_BANDS, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    for i, band in enumerate(bands):
        img = Image.fromarray(band)
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        resized[i] = np.array(img)

    return resized


def preprocess(data: np.ndarray) -> torch.Tensor:
    """Normalize and prepare for model input."""
    mean = np.array(BAND_MEAN).reshape(-1, 1, 1)
    std = np.array(BAND_STD).reshape(-1, 1, 1)

    # Clamp to mean +/- 2*std, scale to 0-1
    lower = mean - 2 * std
    upper = mean + 2 * std
    data = np.clip(data, lower, upper)
    data = (data - lower) / (upper - lower + 1e-6)

    return torch.from_numpy(data).float().unsqueeze(0)  # (1, 10, 96, 96)


def classify_site(
    model: SentinelClassifier,
    categories: list[str],
    month_dir: Path,
    device: torch.device,
    point: tuple[float, float] | None = None,
    crop_meters: float = 500.0,
    hotspot_polygon: dict | None = None,
    hotspot_margin_m: float = 100.0,
) -> dict | None:
    """Classify a single site/month. Returns dict with label and confidence.

    Crop source priority:
    1. hotspot_polygon (attention crop to NDVI/NDBI-persistent region)
    2. point + crop_meters (centroid + fixed radius)
    3. full band (if neither provided)
    """
    if hotspot_polygon is not None:
        bands = load_site_bands_from_polygon(
            month_dir, hotspot_polygon, margin_m=hotspot_margin_m,
        )
    else:
        bands = load_site_bands(month_dir, point=point, crop_meters=crop_meters)

    if bands is None:
        return None

    tensor = preprocess(bands).to(device)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1).squeeze()

    pred_idx = probs.argmax().item()
    return {
        "label": categories[pred_idx],
        "confidence": round(probs[pred_idx].item(), 4),
        "probabilities": {cat: round(probs[i].item(), 4) for i, cat in enumerate(categories)},
    }


def main():
    parser = argparse.ArgumentParser(description="Classify site-watch imagery")
    parser.add_argument("--model", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--sites", type=str, default="data/sites")
    parser.add_argument("--output", type=str, default="data/classifications.csv")
    parser.add_argument(
        "--geojson",
        type=str,
        default="data/sites.geojson",
        help="Sites GeoJSON with geocoded Point coords. Fallback crop source "
             "when --hotspots is absent or missing a given site.",
    )
    parser.add_argument(
        "--crop-meters",
        type=float,
        default=500.0,
        help="Edge length of the fallback point-crop in meters (default: 500). "
             "Only used when no hotspot polygon is available for a site.",
    )
    parser.add_argument(
        "--hotspots",
        type=str,
        default="data/change/persistent_hotspots.geojson",
        help="Persistent-hotspot GeoJSON (output of `site-watch hotspots`). "
             "When present, the classifier crops to each site's largest "
             "persistent polygon + --hotspot-margin instead of the geocoded "
             "centroid. Robust to imperfect geocoding.",
    )
    parser.add_argument(
        "--hotspot-margin",
        type=float,
        default=100.0,
        help="Meters to inflate the hotspot polygon bbox before cropping "
             "(default: 100). Gives the classifier surrounding context "
             "instead of just the changed pixels.",
    )
    parser.add_argument(
        "--max-hotspots-per-site",
        type=int,
        default=10,
        help="Classify up to this many hotspots per site, ranked by area "
             "(default: 10). Set to 1 for legacy single-largest-polygon "
             "behavior. Each classified hotspot produces its own trajectory.",
    )
    args = parser.parse_args()

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Device: {device}")

    # Load model
    model, categories = load_model(args.model)
    model = model.to(device)
    print(f"Model loaded: {args.model}")
    print(f"Categories: {categories}")

    # Load hotspot polygons (preferred) and point coords (fallback)
    hotspot_polygons: dict[str, list[dict]] = {}
    if args.hotspots and Path(args.hotspots).exists():
        hotspot_polygons = load_hotspot_polygons(
            args.hotspots, max_per_site=args.max_hotspots_per_site,
        )
        total_polys = sum(len(v) for v in hotspot_polygons.values())
        print(
            f"Loaded {total_polys} persistent hotspot polygons across "
            f"{len(hotspot_polygons)} sites (cap {args.max_hotspots_per_site}/site) "
            f"from {args.hotspots}"
        )
        print(f"Hotspot attention crop: polygon bbox + {args.hotspot_margin:.0f}m margin")
    elif args.hotspots:
        print(f"Hotspots file not found: {args.hotspots} (skipping attention crop)")

    site_coords: dict[str, tuple[float, float]] = {}
    use_point_crop = args.crop_meters > 0 and Path(args.geojson).exists()
    if use_point_crop:
        site_coords = load_site_coords(args.geojson)
        print(f"Loaded {len(site_coords)} site coords from {args.geojson}")
        print(f"Point-crop fallback: {args.crop_meters:.0f}m box around geocoded centroid")

    if not hotspot_polygons and not use_point_crop:
        print(f"No crop source available; classifying full-tile bands resized to {IMG_SIZE}x{IMG_SIZE}")

    # Scan sites
    sites_path = Path(args.sites)
    site_dirs = sorted([d for d in sites_path.iterdir() if d.is_dir()])
    print(f"Found {len(site_dirs)} sites\n")

    results = []
    missing_both: list[str] = []
    crop_mode_counts = {"hotspot": 0, "point": 0, "none": 0}

    def _classify_zone(
        site_name: str,
        site_idx_label: str,
        month_dirs: list[Path],
        zone_id: str,
        zone_tag: str,
        crop_mode: str,
        *,
        point: tuple[float, float] | None,
        polygon_geom: dict | None,
        hotspot_area: float | None,
        geometry_wkt: str,
    ) -> None:
        """Classify one site/zone across all months, append rows + trajectory."""
        print(f"{site_idx_label} {site_name} :: {zone_id}{zone_tag} ({len(month_dirs)} months)")
        prev_label = None
        trajectory: list[str] = []
        for month_dir in month_dirs:
            month = month_dir.name
            result = classify_site(
                model, categories, month_dir, device,
                point=point,
                crop_meters=args.crop_meters,
                hotspot_polygon=polygon_geom,
                hotspot_margin_m=args.hotspot_margin,
            )
            if result is None:
                print(f"  {month}: missing bands, skipped")
                continue
            transition = ""
            if prev_label and prev_label != result["label"]:
                transition = f" *** {prev_label} -> {result['label']} ***"
            print(f"  {month}: {result['label']} ({result['confidence']:.1%}){transition}")

            results.append({
                "site": site_name,
                "hotspot_id": zone_id,
                "hotspot_area_m2": hotspot_area if hotspot_area is not None else "",
                "geometry_wkt": geometry_wkt,
                "month": month,
                "label": result["label"],
                "confidence": result["confidence"],
                "crop_mode": crop_mode,
                **result["probabilities"],
            })
            prev_label = result["label"]
            trajectory.append(result["label"])

        if trajectory:
            condensed = [trajectory[0]]
            for lbl in trajectory[1:]:
                if lbl != condensed[-1]:
                    condensed.append(lbl)
            arrow = " -> ".join(condensed)
            tag_tj = " *** TRANSITION ***" if len(condensed) > 1 else ""
            print(f"  TRAJECTORY: {arrow}{tag_tj}")

    for site_idx, site_dir in enumerate(site_dirs):
        site_name = site_dir.name
        month_dirs = sorted([d for d in site_dir.iterdir() if d.is_dir()])

        if not month_dirs:
            continue

        site_idx_label = f"[{site_idx+1}/{len(site_dirs)}]"
        hotspot_entries = hotspot_polygons.get(site_name, [])
        point = site_coords.get(site_name) if use_point_crop else None

        if hotspot_entries:
            from shapely.geometry import shape
            crop_mode_counts["hotspot"] += 1
            print(f"{site_idx_label} {site_name} [{len(hotspot_entries)} hotspot(s)]")
            for rank_idx, hs in enumerate(hotspot_entries, start=1):
                area = hs.get("area_m2", 0.0)
                zone_id = f"hotspot_{rank_idx}"
                zone_tag = f" [{area:.0f}m²]"
                wkt = shape(hs["geometry"]).wkt
                _classify_zone(
                    site_name=site_name,
                    site_idx_label=" " * len(site_idx_label),
                    month_dirs=month_dirs,
                    zone_id=zone_id,
                    zone_tag=zone_tag,
                    crop_mode="hotspot",
                    point=None,
                    polygon_geom=hs["geometry"],
                    hotspot_area=area,
                    geometry_wkt=wkt,
                )
        elif point is not None:
            from shapely.geometry import Point
            crop_mode_counts["point"] += 1
            zone_tag = f" [point @ {point[1]:.4f},{point[0]:.4f}]"
            wkt = Point(point[0], point[1]).wkt
            _classify_zone(
                site_name=site_name,
                site_idx_label=site_idx_label,
                month_dirs=month_dirs,
                zone_id="point",
                zone_tag=zone_tag,
                crop_mode="point",
                point=point,
                polygon_geom=None,
                hotspot_area=None,
                geometry_wkt=wkt,
            )
        else:
            crop_mode_counts["none"] += 1
            missing_both.append(site_name)
            _classify_zone(
                site_name=site_name,
                site_idx_label=site_idx_label,
                month_dirs=month_dirs,
                zone_id="full_tile",
                zone_tag=" [no crop source]",
                crop_mode="none",
                point=None,
                polygon_geom=None,
                hotspot_area=None,
                geometry_wkt="",
            )

    print(f"\n>>> Crop mode breakdown: "
          f"hotspot={crop_mode_counts['hotspot']}  "
          f"point={crop_mode_counts['point']}  "
          f"none={crop_mode_counts['none']}")

    if missing_both:
        print(f"\n>>> {len(missing_both)} site(s) had no hotspot AND no geocoded point "
              f"— classified on full-tile resized to 96x96:")
        for n in missing_both:
            print(f"    {n}")

    # Save results
    if results:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\nResults saved to: {output_path}")
        print(f"Total classifications: {len(results)}")

        # Summary — transitions are per (site, hotspot_id) zone
        transitions = [
            r for i, r in enumerate(results)
            if i > 0
            and results[i-1]["site"] == r["site"]
            and results[i-1]["hotspot_id"] == r["hotspot_id"]
            and results[i-1]["label"] != r["label"]
        ]
        if transitions:
            print(f"\nLabel transitions detected: {len(transitions)}")
            for t in transitions:
                print(f"  {t['site']} :: {t['hotspot_id']}: {t['month']} -> {t['label']}")


if __name__ == "__main__":
    main()
