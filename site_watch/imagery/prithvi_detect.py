"""Prithvi foundation model change detection.

Uses NASA/IBM's Prithvi-100M geospatial foundation model to compute
semantic embeddings of satellite imagery and detect changes via
cosine distance between temporal embeddings.

Prithvi expects 6 Sentinel-2 bands: B02 (Blue), B03 (Green), B04 (Red),
B05 (Narrow NIR), B06 (SWIR 1), B07 (SWIR 2) — downloaded as individual
TIFs per date by the site-watch downloader.

Requirements:
    pip install torch huggingface_hub pyyaml rasterio pillow

Model:
    ibm-nasa-geospatial/Prithvi-100M
    Custom PrithviMAE — NOT compatible with HuggingFace AutoModel.
    Loaded via hf_hub_download + dynamic import of prithvi_mae.py from the repo.
"""

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Prithvi-100M training statistics (HLS reflectance values)
PRITHVI_MEAN = [775.2290, 1080.9920, 1228.5855, 2497.2022, 2204.2139, 1610.8324]
PRITHVI_STD = [1281.526, 1270.030, 1399.480, 1368.345, 1291.676, 1154.506]

# Band order expected by Prithvi-100M
PRITHVI_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07"]

REPO_ID = "ibm-nasa-geospatial/Prithvi-100M"
NO_DATA_FLOAT = 0.0001
IMG_SIZE = 224


def _load_model():
    """Load Prithvi-100M model from HuggingFace.

    Downloads prithvi_mae.py (custom model class), config.yaml, and weights,
    then instantiates PrithviMAE for single-frame inference.

    Returns:
        model (PrithviMAE)
    """
    try:
        import torch
        import yaml
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ImportError(
            "Prithvi change detection requires: pip install torch huggingface_hub pyyaml"
        )

    # Download model files
    model_py_path = hf_hub_download(repo_id=REPO_ID, filename="prithvi_mae.py")
    config_path = hf_hub_download(repo_id=REPO_ID, filename="config.yaml")
    weights_path = hf_hub_download(repo_id=REPO_ID, filename="Prithvi_EO_V1_100M.pt")

    # Dynamically import PrithviMAE from the downloaded prithvi_mae.py
    spec = importlib.util.spec_from_file_location("prithvi_mae", model_py_path)
    prithvi_module = importlib.util.module_from_spec(spec)
    sys.modules["prithvi_mae"] = prithvi_module
    spec.loader.exec_module(prithvi_module)
    PrithviMAE = prithvi_module.PrithviMAE

    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    model_args = config["model_args"]

    # Build model for single-frame inference (num_frames=1 instead of 3)
    model = PrithviMAE(
        img_size=model_args["img_size"],
        num_frames=1,
        patch_size=model_args["patch_size"],
        embed_dim=model_args["embed_dim"],
        depth=model_args["depth"],
        num_heads=model_args["num_heads"],
        decoder_embed_dim=model_args["decoder_embed_dim"],
        decoder_depth=model_args["decoder_depth"],
        decoder_num_heads=model_args["decoder_num_heads"],
        in_chans=model_args["in_chans"],
    )
    model.eval()

    # Load weights — drop positional embeddings (they depend on num_frames)
    state_dict = torch.load(weights_path, map_location="cpu")
    state_dict.pop("encoder.pos_embed", None)
    state_dict.pop("decoder.decoder_pos_embed", None)
    model.load_state_dict(state_dict, strict=False)

    return model


def _preprocess_bands(band_arrays: list[np.ndarray]) -> "torch.Tensor":
    """Normalize and reshape 6-band imagery for Prithvi input.

    Args:
        band_arrays: List of 6 arrays, each shape (H, W), in reflectance units.

    Returns:
        Tensor of shape (1, 6, 1, 224, 224)
    """
    import torch
    from PIL import Image

    mean = np.array(PRITHVI_MEAN).reshape(-1, 1, 1)
    std = np.array(PRITHVI_STD).reshape(-1, 1, 1)

    # Resize each band to 224x224 (bands may have different native resolutions)
    resized = np.zeros((6, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    for i, arr in enumerate(band_arrays):
        pil_img = Image.fromarray(arr)
        pil_img = pil_img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        resized[i] = np.array(pil_img)

    # Normalize with training statistics
    normalized = np.where(resized == 0, NO_DATA_FLOAT, (resized - mean) / std)

    # Reshape to (B, C, T, H, W) — single frame
    tensor = torch.from_numpy(
        normalized.reshape(1, 6, 1, IMG_SIZE, IMG_SIZE)
    ).to(torch.float32)

    return tensor


def _load_site_bands(month_dir: Path) -> list[np.ndarray] | None:
    """Load 6 Prithvi bands from a month directory.

    Looks for files matching *_B02.tif through *_B07.tif.

    Returns:
        List of 6 numpy arrays (H, W), or None if bands are missing.
    """
    import rasterio

    bands = []
    for band_name in PRITHVI_BANDS:
        tifs = sorted(month_dir.glob(f"*_{band_name}.tif"))
        if not tifs:
            return None
        with rasterio.open(tifs[0]) as src:
            data = src.read(1)  # Single band -> (H, W)
        bands.append(data.astype(np.float32))

    return bands


def _get_patch_embeddings(model, month_dir: Path) -> np.ndarray | None:
    """Compute per-patch Prithvi embeddings for a single month's imagery.

    Args:
        model: PrithviMAE instance
        month_dir: Directory containing per-band TIFs

    Returns:
        Patch embeddings array of shape (num_patches, 768), or None on error.
        For 224x224 input with 16x16 patches: (196, 768).
    """
    try:
        import torch

        bands = _load_site_bands(month_dir)
        if bands is None:
            print(f"    Missing bands in {month_dir.name} (need B02-B07)")
            return None

        tensor = _preprocess_bands(bands)

        with torch.no_grad():
            features, _, _ = model.encoder(tensor, mask_ratio=0.0)

        # Skip CLS token at index 0, return per-patch embeddings
        patch_embeddings = features[:, 1:, :].squeeze(0).numpy()  # (196, 768)

        return patch_embeddings

    except Exception as e:
        print(f"    Error computing embedding for {month_dir}: {e}")
        return None


def _patch_change_scores(patches_a: np.ndarray, patches_b: np.ndarray) -> dict:
    """Compare two sets of patch embeddings and compute change metrics.

    Instead of mean-pooling (which drowns out localized change), this compares
    each patch individually. Construction affecting 10% of patches will show up
    clearly in the top-K and pct_changed metrics.

    Args:
        patches_a: (num_patches, 768) embeddings from time A
        patches_b: (num_patches, 768) embeddings from time B

    Returns:
        Dict with multiple change metrics:
        - mean_distance: average cosine distance across all patches
        - max_distance: maximum single-patch distance (hotspot)
        - top10_distance: mean of top 10% most-changed patches
        - pct_changed: fraction of patches with distance > 0.1
        - change_map: (14, 14) spatial change heatmap
    """
    # Normalize patch vectors
    norms_a = np.linalg.norm(patches_a, axis=1, keepdims=True)
    norms_b = np.linalg.norm(patches_b, axis=1, keepdims=True)
    norms_a = np.where(norms_a == 0, 1.0, norms_a)
    norms_b = np.where(norms_b == 0, 1.0, norms_b)

    a_norm = patches_a / norms_a
    b_norm = patches_b / norms_b

    # Per-patch cosine similarity -> distance
    similarities = np.sum(a_norm * b_norm, axis=1)  # (196,)
    distances = 1.0 - similarities  # 0 = identical, 1 = orthogonal

    num_patches = len(distances)
    top_k = max(1, num_patches // 10)  # top 10%
    sorted_distances = np.sort(distances)[::-1]

    grid_size = int(np.sqrt(num_patches))
    change_map = distances.reshape(grid_size, grid_size)

    mean_dist = float(np.mean(distances))
    max_dist = float(np.max(distances))
    top10_dist = float(np.mean(sorted_distances[:top_k]))
    pct_changed = float(np.mean(distances > 0.1))

    # Construction score: rewards localized hotspots, penalizes global change.
    #
    # Seasonal change (snow melt, vegetation): high top10 AND high pct_changed
    #   -> score gets suppressed because (1 - pct_changed) is small
    # Construction (new building, cleared land): high top10 BUT low pct_changed
    #   -> score stays high because change is concentrated in a few patches
    #
    # Additionally boost by the contrast between hotspots and background:
    #   top10 / mean measures how much the hottest patches stand out.
    #   Values > 1 mean localized change; ~1 means uniform change.
    contrast = top10_dist / mean_dist if mean_dist > 0 else 1.0
    construction_score = top10_dist * (1.0 - pct_changed) * min(contrast, 3.0)

    return {
        "mean_distance": mean_dist,
        "max_distance": max_dist,
        "top10_distance": top10_dist,
        "pct_changed": pct_changed,
        "contrast": float(contrast),
        "construction_score": float(construction_score),
        "change_map": change_map,
    }


def _load_rgb_image(month_dir: Path, size: int) -> "Image.Image | None":
    """Load and resize an RGB satellite image from a month directory."""
    from PIL import Image

    rgb_tifs = sorted(month_dir.glob("*_rgb.tif")) + sorted(month_dir.glob("*_visual.tif"))
    if not rgb_tifs:
        return None
    try:
        import rasterio
        with rasterio.open(rgb_tifs[0]) as src:
            rgb_data = src.read()  # (3, H, W)
        if rgb_data.dtype == np.uint16:
            rgb_data = np.clip(rgb_data / 3000 * 255, 0, 255).astype(np.uint8)
        elif rgb_data.dtype != np.uint8:
            rgb_data = np.clip(rgb_data, 0, 255).astype(np.uint8)
        img = Image.fromarray(rgb_data.transpose(1, 2, 0)[:, :, :3], mode="RGB")
        return img.resize((size, size), Image.BICUBIC)
    except Exception:
        return None


def _save_change_heatmap(
    change_map: np.ndarray,
    site_dir: Path,
    label: str,
    before_dir: Path | None = None,
    after_dir: Path | None = None,
):
    """Save change heatmap as a triptych: BEFORE | HEATMAP OVERLAY | AFTER.

    Creates a 3-panel image showing the before satellite image, the heatmap
    blended on the after image, and the after satellite image — so you can
    visually confirm what changed.
    """
    from PIL import Image, ImageDraw, ImageFont

    site_dir.mkdir(parents=True, exist_ok=True)
    panel_size = 1024

    # Build smooth heatmap with ABSOLUTE scale (not per-image relative).
    # Patches below 0.05 distance = black (no meaningful change).
    # Patches at 0.20+ distance = full hot (strong change).
    # This prevents seasonal noise from painting everything red.
    floor = 0.05
    ceiling = 0.20
    normalized = ((change_map - floor) / (ceiling - floor)).clip(0, 1)

    heatmap_pil = Image.fromarray((normalized * 255).astype(np.uint8), mode="L")
    heatmap_pil = heatmap_pil.resize((panel_size, panel_size), Image.BICUBIC)
    heatmap_arr = np.array(heatmap_pil).astype(np.float32) / 255.0

    # Hot colormap: black -> red -> yellow -> white
    r = np.clip(heatmap_arr * 3.0, 0, 1)
    g = np.clip(heatmap_arr * 3.0 - 1.0, 0, 1)
    b = np.clip(heatmap_arr * 3.0 - 2.0, 0, 1)
    colored = np.stack([r, g, b], axis=-1)
    colored = (colored * 255).astype(np.uint8)
    heatmap_img = Image.fromarray(colored, mode="RGB")

    # Load before/after satellite RGB
    before_img = _load_rgb_image(before_dir, panel_size) if before_dir else None
    after_img = _load_rgb_image(after_dir, panel_size) if after_dir else None

    # Build center panel: heatmap blended on after image (or standalone)
    if after_img:
        center_panel = Image.blend(after_img, heatmap_img, alpha=0.5)
    else:
        center_panel = heatmap_img

    # If we have both before and after, create triptych
    if before_img and after_img:
        label_height = 36
        canvas_w = panel_size * 3
        canvas_h = panel_size + label_height
        canvas = Image.new("RGB", (canvas_w, canvas_h), (0, 0, 0))

        # Place panels
        canvas.paste(before_img, (0, label_height))
        canvas.paste(center_panel, (panel_size, label_height))
        canvas.paste(after_img, (panel_size * 2, label_height))

        # Add labels
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
        except Exception:
            font = ImageFont.load_default()

        before_label, after_label = label.split("_to_", 1)
        labels = [
            (panel_size // 2, f"BEFORE ({before_label})"),
            (panel_size + panel_size // 2, "CHANGE HEATMAP"),
            (panel_size * 2 + panel_size // 2, f"AFTER ({after_label})"),
        ]
        for x_center, text in labels:
            bbox = draw.textbbox((0, 0), text, font=font)
            tw = bbox[2] - bbox[0]
            draw.text((x_center - tw // 2, 6), text, fill=(255, 255, 255), font=font)

        canvas.save(site_dir / f"heatmap_{label}.png")
    else:
        # Save just the center panel (overlay or heatmap only)
        center_panel.save(site_dir / f"heatmap_{label}.png")


def detect_changes_prithvi(
    sites_dir: str = "data/sites",
    output_dir: str = "data/change",
    threshold: float = 0.15,
    save_diffs: bool = True,
    diffs_only_flagged: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run Prithvi-based change detection on downloaded site imagery.

    Computes semantic embeddings for each monthly image and measures
    cosine distance between consecutive months. Large distances indicate
    meaningful scene changes (construction, demolition, land clearing).

    Args:
        sites_dir: Directory containing per-site image folders
        output_dir: Output directory for results
        threshold: Cosine distance threshold for flagging (default: 0.15)
        save_diffs: Save visual diff images (default: True)
        diffs_only_flagged: Only save diffs for flagged pairs (default: True)
        verbose: Print progress

    Returns:
        DataFrame with change scores for all site/month pairs
    """
    sites_path = Path(sites_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load model
    if verbose:
        print("Loading Prithvi-100M model...")
    model = _load_model()
    if verbose:
        print("Model loaded.")

    site_dirs = sorted([d for d in sites_path.iterdir() if d.is_dir()])
    if not site_dirs:
        print(f"No site directories found in {sites_dir}")
        return pd.DataFrame()

    if verbose:
        print(f"Found {len(site_dirs)} sites")
        print(f"Change threshold: {threshold}")
        print(f"Bands: {', '.join(PRITHVI_BANDS)}")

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

        prev_patches = None
        prev_month = None
        prev_dir = None

        for month_dir in month_dirs:
            month_label = month_dir.name

            patches = _get_patch_embeddings(model, month_dir)

            if patches is None:
                continue

            if prev_patches is not None:
                metrics = _patch_change_scores(prev_patches, patches)
                # Construction score: localized hotspots score high,
                # global seasonal change gets suppressed
                cs = metrics["construction_score"]
                flagged = cs >= threshold

                score = {
                    "site_name": site_name,
                    "date_before": prev_month,
                    "date_after": month_label,
                    "construction_score": round(cs, 4),
                    "top10_distance": round(metrics["top10_distance"], 4),
                    "max_distance": round(metrics["max_distance"], 4),
                    "mean_distance": round(metrics["mean_distance"], 4),
                    "pct_changed": round(metrics["pct_changed"], 4),
                    "contrast": round(metrics["contrast"], 2),
                    "flagged": flagged,
                    "method": "prithvi-construction",
                }
                all_scores.append(score)

                flag_str = " *** FLAGGED ***" if flagged else ""
                if verbose:
                    print(
                        f"    {prev_month} -> {month_label}:"
                        f" score={cs:.4f}"
                        f" top10={metrics['top10_distance']:.4f}"
                        f" pct={metrics['pct_changed']:.0%}"
                        f" contrast={metrics['contrast']:.1f}x{flag_str}"
                    )

                # Save change heatmap for flagged pairs (or all if requested)
                if save_diffs and (flagged or not diffs_only_flagged):
                    _save_change_heatmap(
                        metrics["change_map"],
                        output_path / site_name,
                        f"{prev_month}_to_{month_label}",
                        before_dir=prev_dir,
                        after_dir=month_dir,
                    )

            prev_patches = patches
            prev_month = month_label
            prev_dir = month_dir

    if not all_scores:
        print("No change comparisons were made.")
        return pd.DataFrame()

    df = pd.DataFrame(all_scores)
    df = df.sort_values("construction_score", ascending=False)

    # Save results
    scores_path = output_path / "change_scores.csv"
    df.to_csv(scores_path, index=False)

    flagged_df = df[df["flagged"]]
    if not flagged_df.empty:
        flagged_path = output_path / "flagged_sites.csv"
        flagged_df.to_csv(flagged_path, index=False)

    summary = {
        "run_date": datetime.now(timezone.utc).isoformat(),
        "method": "prithvi-construction",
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
        print("PRITHVI CONSTRUCTION CHANGE DETECTION")
        print(f"{'='*60}")
        print(f"  Score = top10 * (1 - pct_changed) * contrast")
        print(f"  Rewards localized hotspots, suppresses seasonal noise")
        print(f"{'='*60}")
        print(f"Sites analyzed:       {summary['sites_analyzed']}")
        print(f"Total comparisons:    {summary['total_comparisons']}")
        print(f"Threshold:            {threshold}")
        print(f"Flagged comparisons:  {summary['flagged_comparisons']}")
        print(f"Flagged sites:        {summary['flagged_sites']}")
        print(f"\nAll scores:  {scores_path}")
        if flagged_df is not None and not flagged_df.empty:
            print(f"Flagged:     {output_path / 'flagged_sites.csv'}")

    return df
