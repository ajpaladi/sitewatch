"""FMoW-Sentinel PyTorch dataset loader.

Loads Sentinel-2 multi-spectral GeoTIFFs from the FMoW-Sentinel dataset
with per-band normalization using training set statistics.

Image format: 96x96 pixels, 13 Sentinel-2 bands (we drop B1, B9, B10
leaving 10 usable bands grouped by resolution).

Reference: SatMAE (NeurIPS 2022) — sustainlab-group/SatMAE
"""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


# FMoW-Sentinel band order in TIF files (13 bands):
# B1, B2, B3, B4, B5, B6, B7, B8A, B8B, B9, B10, B11, B12
# Drop indices 0 (B1), 9 (B9), 10 (B10) → 10 usable bands
BANDS_TO_DROP = [0, 9, 10]
NUM_BANDS = 10

# Per-band normalization stats from SatMAE paper (mean, std)
# Order after dropping B1/B9/B10: B2, B3, B4, B5, B6, B7, B8A, B8B, B11, B12
BAND_MEAN = [
    1370.19151926, 1184.3824625, 1120.77120066, 1136.26026392,
    1263.73947144, 1645.40315151, 1846.87040806, 1762.59530783,
    1972.62420416, 1356.13789,
]
BAND_STD = [
    633.15169573, 650.2842772, 712.12507725, 965.23119807,
    948.9819932, 1108.06650639, 1258.36394548, 1233.1492281,
    1364.38688731, 1037.6411916,
]

# Default categories for site-watch (can be overridden)
DEFAULT_CATEGORIES = [
    "construction_site",
    "military_facility",
]

IMG_SIZE = 96


class FMoWSentinelDataset(Dataset):
    """PyTorch dataset for FMoW-Sentinel multi-spectral imagery.

    Args:
        data_root: Root directory containing fmow-sentinel/ folder
        csv_path: Path to train.csv, val.csv, or test_gt.csv
        categories: List of category names to include (None = all 62)
        transform: Optional torchvision transform (applied after normalization)
        img_size: Target image size (default: 96)
    """

    def __init__(
        self,
        data_root: str,
        csv_path: str,
        categories: list[str] | None = None,
        transform=None,
        img_size: int = IMG_SIZE,
        augment: bool = False,
    ):
        self.data_root = Path(data_root)
        self.transform = transform
        self.img_size = img_size
        self.csv_path = Path(csv_path)
        self.augment = augment

        # Build category → label mapping
        if categories is None:
            categories = DEFAULT_CATEGORIES
        self.categories = sorted(categories)
        self.cat_to_label = {cat: i for i, cat in enumerate(self.categories)}
        self.num_classes = len(self.categories)

        # Load and filter CSV
        self.samples = []  # list of (image_path, label)
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                cat = row["category"]
                if cat not in self.cat_to_label:
                    continue

                # Determine split from csv filename
                csv_name = Path(csv_path).stem
                if csv_name == "test_gt":
                    split = "test"
                elif csv_name == "val":
                    split = "val"
                else:
                    split = "train"

                loc_id = row["location_id"]
                img_id = row["image_id"]
                img_path = (
                    self.data_root
                    / "fmow-sentinel"
                    / split
                    / cat
                    / f"{cat}_{loc_id}"
                    / f"{cat}_{loc_id}_{img_id}.tif"
                )
                self.samples.append((img_path, self.cat_to_label[cat]))

        # Validate and remove corrupt images. Sidecar cache keyed by
        # (csv split, sorted category set) so subsequent runs skip the
        # ~10 min rasterio scan over 100K+ files. Delete the cache file
        # to force a fresh validation pass.
        cache_path = self._validation_cache_path()
        if cache_path.exists():
            print(f"    Loading validation cache: {cache_path.name}")
            self._load_validation_cache(cache_path)
            print(f"    {len(self.samples)} valid images (cached)")
        else:
            print(f"    Validating {len(self.samples)} images...")
            self._validate_samples()
            print(f"    {len(self.samples)} valid images")
            self._save_validation_cache(cache_path)

        # Normalization tensors
        self.mean = torch.tensor(BAND_MEAN, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(BAND_STD, dtype=torch.float32).view(-1, 1, 1)

    def _validation_cache_path(self) -> Path:
        """Path keyed by csv split + sorted categories so different class
        subsets get distinct caches. Delete the file to force revalidation."""
        import hashlib
        cat_hash = hashlib.md5(",".join(self.categories).encode()).hexdigest()[:8]
        cache_dir = self.data_root / "_validation_cache"
        cache_dir.mkdir(exist_ok=True)
        return cache_dir / f"{self.csv_path.stem}_{cat_hash}.tsv"

    def _load_validation_cache(self, cache_path: Path) -> None:
        loaded: list[tuple[Path, int]] = []
        with open(cache_path) as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                path_str, label_str = line.rsplit("\t", 1)
                loaded.append((Path(path_str), int(label_str)))
        self.samples = loaded

    def _save_validation_cache(self, cache_path: Path) -> None:
        with open(cache_path, "w") as f:
            for img_path, label in self.samples:
                f.write(f"{img_path}\t{label}\n")

    def _validate_samples(self):
        """Remove corrupt/missing samples (wrong band count, all zeros, missing files)."""
        import rasterio

        valid = []
        skipped = 0
        for img_path, label in self.samples:
            if not img_path.exists():
                skipped += 1
                continue
            try:
                with rasterio.open(img_path) as src:
                    if src.count < 10:
                        skipped += 1
                        continue
                    # Quick check first band for all-zeros
                    band = src.read(1)
                    if band.max() == 0:
                        skipped += 1
                        continue
                valid.append((img_path, label))
            except Exception:
                skipped += 1
                continue

        self.samples = valid
        if skipped > 0:
            print(f"    Skipped {skipped} corrupt/missing images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        try:
            img = self._load_tif(img_path)
        except Exception:
            # Return a zero tensor if load fails at runtime
            img = torch.zeros(NUM_BANDS, self.img_size, self.img_size)

        # Normalize: clamp to mean ± 2*std, then scale to 0-1
        img = self._normalize(img)

        if self.augment:
            # Satellite imagery has no canonical orientation, so flips
            # and 90° rotations preserve label semantics. Free 8× data
            # diversity per epoch, directly fights the train99/val60
            # overfit pattern observed on v1/v2.
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[2])  # horizontal
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[1])  # vertical
            k = int(torch.randint(0, 4, (1,)).item())
            if k > 0:
                img = torch.rot90(img, k=k, dims=[1, 2])

        if self.transform:
            img = self.transform(img)

        return img, label

    def _load_tif(self, path: Path) -> torch.Tensor:
        """Load a multi-spectral GeoTIFF and return as tensor."""
        import rasterio

        with rasterio.open(path) as src:
            data = src.read().astype(np.float32)  # (13, H, W)

        # Drop B1, B9, B10
        keep = [i for i in range(data.shape[0]) if i not in BANDS_TO_DROP]
        data = data[keep]  # (10, H, W)

        # Resize if needed
        if data.shape[1] != self.img_size or data.shape[2] != self.img_size:
            from PIL import Image
            resized = np.zeros((NUM_BANDS, self.img_size, self.img_size), dtype=np.float32)
            for i in range(NUM_BANDS):
                pil = Image.fromarray(data[i])
                pil = pil.resize((self.img_size, self.img_size), Image.BILINEAR)
                resized[i] = np.array(pil)
            data = resized

        return torch.from_numpy(data)

    def _normalize(self, img: torch.Tensor) -> torch.Tensor:
        """Normalize bands using training statistics (clamp + scale to 0-1)."""
        # Clamp to mean ± 2*std
        lower = self.mean - 2 * self.std
        upper = self.mean + 2 * self.std
        img = torch.clamp(img, lower, upper)

        # Scale to 0-1
        img = (img - lower) / (upper - lower + 1e-6)
        return img

    def get_label_name(self, label: int) -> str:
        """Convert numeric label back to category name."""
        return self.categories[label]

    def class_counts(self) -> dict[str, int]:
        """Return number of samples per class."""
        from collections import Counter
        counts = Counter(label for _, label in self.samples)
        return {self.categories[k]: v for k, v in sorted(counts.items())}
