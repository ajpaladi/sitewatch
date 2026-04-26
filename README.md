# SiteWatch

End-to-end pipeline for **detecting and classifying physical construction** at sites the news talks about — from a vague headline ("China is expanding an airbase") to a per-zone, multi-year semantic trajectory ("crop_field → construction_site → factory_or_powerplant"), confirmed against Sentinel-2 satellite imagery.

## Pipeline overview

```
news article → location → AOI polygon → Sentinel-2 imagery → change detection
            → persistent-hotspot polygons → 10-class FMoW classifier
            → per-zone, year-over-year label trajectory
```

| Step | Command | Purpose |
|---|---|---|
| 1. **Scrape** | `site-watch scrape --source google_news_construction --days 30` | Pull articles matching ~110 hand-tuned construction-language queries from Google News RSS |
| 2. **Extract** | `site-watch extract --provider claude --model claude-haiku-4-5-20251001 --fetch-text --workers 10` | Claude Haiku turns each article into a structured site record (name, address, facility type, construction stage) |
| 3. **Geocode** | `site-watch geocode --provider esri --use-embeddings --buffer 2500` | Esri lookup + sentence-transformer precision filter that drops vague locations ("Shipyard, Canada") before they pollute the imagery pipeline |
| 4. **Imagery** | `site-watch imagery --max-cloud 10 --yoy --yoy-window-days 15 --years-back 1,2,3,4,5 --min-coverage 0.95 --workers 8` | Index Sentinel-2 scenes covering each AOI for the last 5 years (one per year, ±15 days from anchor month) |
| 5. **Download** | `site-watch download --bands visual,B02,B03,B04,B05,B06,B07,B08,B11,B12 --crop --workers 4` | Pull the 10 bands the FMoW classifier needs + the visual composite, cropped to each AOI |
| 6. **Detect** | `site-watch detect --method index --threshold 0.05 --save-diffs` | Per-pixel NDVI + NDBI change maps. Construction = vegetation lost + built-up gained |
| 7. **Hotspots** | `site-watch hotspots --pixel-threshold 0.12 --persistence-min 3 --min-polygon-area 1000` | Vote across all year-pairs; pixels hot in ≥3 pairs become persistent polygons. Filters seasonal noise |
| 8. **Classify** | `python -m site_watch.models.predict --model checkpoints/10class_v3/best_model.pt --hotspots data/change/persistent_hotspots.geojson --max-hotspots-per-site 10` | FMoW classifier with **polygon attention crops** — looks at the exact pixels that changed, not a fixed box around an imperfect geocode |

## The classifier (10-class FMoW model)

Trained on the [FMoW-Sentinel](https://huggingface.co/datasets/torchgeo/fmow-sentinel) dataset, 10 categories chosen for construction monitoring:

```
crop_field, construction_site, military_facility,
factory_or_powerplant, multi-unit_residential,
airport, oil_or_gas_facility,
educational_institution, hospital, office_building
```

### Final training command

```bash
caffeinate -i poetry run python -m site_watch.models.train \
  --data-root data/fmow-sentinel \
  --categories construction_site crop_field military_facility \
               factory_or_powerplant multi-unit_residential airport \
               oil_or_gas_facility educational_institution hospital office_building \
  --backbone resnet18 \
  --epochs 20 \
  --batch-size 64 \
  --lr 5e-4 \
  --weight-decay 1e-3 \
  --augment \
  --output checkpoints/10class_v3
```

Result: **70.1% val accuracy** on the 10-class FMoW-Sentinel test split.

### Why each flag

| Flag | Why |
|---|---|
| `resnet18` | 11M params, fast on Apple MPS; bottleneck is generalization, not capacity |
| `--epochs 20` | Lets the cosine LR schedule reach near-zero and find late-epoch minima |
| `--lr 5e-4` | Half the default; smoother convergence (1e-3 caused volatile epochs) |
| `--weight-decay 1e-3` | 10× default L2 regularization; reduces overfitting |
| `--augment` | **The breakthrough flag.** Random flips + 90° rotations (preserve label semantics for satellite imagery → 8× effective data diversity per epoch). Closed the v1/v2 train-99/val-60 overfit gap |
| `caffeinate -i` | Prevents Mac sleep from killing the run mid-training |

The unaugmented v1/v2 runs peaked around 60% val acc. v3 with augmentation hit 70.1%. Built into `train.py` (no flag needed): cosine LR schedule + weighted cross-entropy for class imbalance.

## Two big design choices in the classifier

**1. Polygon attention crops.** Instead of cropping a fixed 500m box around the (often imperfect) geocoded centroid, each crop is bounded by the persistent-hotspot polygon + 100m margin. The classifier looks at the **exact pixels NDVI/NDBI agreed had changed across multiple year-pairs**, not the surrounding land.

**2. Multi-zone classification.** Big sites have multiple distinct change zones (a power plant has separate hotspots for the boiler, cooling tower, transmission yard). Top-10 polygons per site are classified independently, producing per-zone trajectories instead of one coarse site-level label.

## Output

`data/classifications.csv` — 5,536 rows × 18 columns. Each row = one classification of one zone at one timestamp:

| Column | Description |
|---|---|
| `site` | Site slug (matches scraped article location) |
| `hotspot_id` | `hotspot_1`...`hotspot_10`, or `point` (fallback when no persistent polygon) |
| `hotspot_area_m2` | Polygon area in m² |
| `geometry_wkt` | WGS84 polygon WKT — drop the CSV into QGIS / geopandas as a map layer |
| `month` | YoY timestamp (e.g. `2024-04`) |
| `label` | Predicted class |
| `confidence` | Softmax for predicted class |
| `crop_mode` | `hotspot` / `point` / `none` |
| (10 class columns) | Full probability distribution |

## Example trajectory output

```
Leeds City Centre Office Development :: hotspot_5 [2,200 m²]
  2021-04: crop_field (45.8%)
  2022-04: educational_institution (51.5%)
  2023-04: construction_site (76.6%)
  2025-04: office_building (96.9%)
  2026-04: office_building (96.8%)
  TRAJECTORY: crop → construction → office_building   ✓ confirmed
```

The article promised an office development. The classifier confirmed it from imagery, independently.

## Installation

```bash
poetry install
poetry install --extras llm   # required for Claude extraction
```

Set `ANTHROPIC_API_KEY` for the extract step.

For the imagery + classifier steps, you'll also need the FMoW-Sentinel dataset locally:

```bash
# Download fmow-sentinel.tar.gz from torchgeo HuggingFace mirror, then:
cd data/fmow-sentinel
tar -xzf fmow-sentinel.tar.gz
```

## Project layout

```
site-watch/
├── site_watch/
│   ├── scrapers/                       # Per-source RSS/HTML scrapers
│   │   └── google_news_construction.py # ~110 hand-tuned construction queries
│   ├── extractors/                     # LLM + regex location extraction
│   │   └── llm_extractor.py            # Claude / Ollama wrapper
│   ├── classifiers/
│   │   └── precision_classifier.py     # Embedding-based precision filter
│   ├── geocoding/                      # Esri + Nominatim wrappers
│   ├── imagery/                        # Sentinel-2 indexing + change detect
│   │   ├── index_change_detect.py      # NDVI / NDBI per-pixel diffs
│   │   └── hotspot_persistence.py      # Multi-year voting → polygons
│   └── models/
│       ├── train.py                    # FMoW classifier training
│       ├── predict.py                  # Multi-hotspot per-zone inference
│       └── dataset.py                  # FMoW-Sentinel loader (with cache + augment)
├── scripts/
│   └── sankey_trajectories.py          # Per-site Sankey diagrams of label transitions
├── checkpoints/10class_v3/             # Trained model artifacts (weights gitignored)
├── data/                               # Mostly gitignored; classifications.csv kept
├── figs/sankeys/                       # Per-site label-flow visualizations
└── docs/                               # OSINT source list, BigQuery setup
```

## License

MIT
