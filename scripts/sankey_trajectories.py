"""Build per-site Sankey diagrams showing how each hotspot transitioned
between FMoW class labels over time.

Nodes are (year, label) pairs. Links carry one hotspot's transition from
year N's label to year N+1's label, weighted by 1. Multiple hotspots
through the same transition stack visibly.

Usage:
    python scripts/sankey_trajectories.py
    python scripts/sankey_trajectories.py --site leeds-city-centre-office-development-leeds-west-yorkshire-united-kingdom
    python scripts/sankey_trajectories.py --csv data/classifications.csv --out figs/

Renders one HTML (interactive) + one PNG (static, requires kaleido) per
featured site under the output dir.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go


# Color palette for class labels — tuned for slide readability
LABEL_COLORS = {
    "crop_field":              "#7a8b3d",  # olive (baseline)
    "construction_site":       "#d97706",  # amber/orange (transition)
    "factory_or_powerplant":   "#475569",  # slate
    "oil_or_gas_facility":     "#1e3a8a",  # navy
    "military_facility":       "#7f1d1d",  # dark red
    "airport":                 "#0891b2",  # cyan
    "hospital":                "#be185d",  # rose
    "educational_institution": "#7c3aed",  # purple
    "office_building":         "#0d9488",  # teal
    "multi-unit_residential":  "#a16207",  # gold/brown
}


# Default featured sites — one per "domain" to show pipeline generality
DEFAULT_SITES = [
    "louisiana-lng-terminal-plaquemines-parish-louisiana-usa",         # industrial / energy
    "leeds-city-centre-office-development-leeds-west-yorkshire-united-kingdom",  # commercial
    "former-naval-base-bywater-new-orleans-louisiana-united-states",   # residential redev
]


def _hex_to_rgba(hex_color: str, alpha: float = 0.5) -> str:
    """Convert '#RRGGBB' to 'rgba(r,g,b,a)' — Plotly Sankey link colors
    don't accept hex+alpha suffix, only rgba()."""
    h = hex_color.lstrip("#")
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def build_sankey_for_site(df: pd.DataFrame, site: str, max_hotspots: int = 5):
    """Build a Plotly Sankey figure for one site."""
    site_df = df[df["site"] == site].copy()
    if site_df.empty:
        print(f"  ⚠ No rows found for site: {site}")
        return None

    # Pick top-N hotspots by area
    top_hs = (
        site_df.groupby("hotspot_id")["hotspot_area_m2"]
        .first()
        .sort_values(ascending=False)
        .head(max_hotspots)
        .index.tolist()
    )
    site_df = site_df[site_df["hotspot_id"].isin(top_hs)].copy()

    # Sort chronologically per hotspot
    site_df = site_df.sort_values(["hotspot_id", "month"])

    # Collect all year-label nodes
    site_df["year"] = site_df["month"].str[:4]
    years_sorted = sorted(site_df["year"].unique())
    labels_sorted = sorted(site_df["label"].unique())

    # Node = (year, label). Build a stable index.
    node_index: dict[tuple[str, str], int] = {}
    node_labels: list[str] = []
    node_colors: list[str] = []
    node_x: list[float] = []
    node_y: list[float] = []

    for x_pos, yr in enumerate(years_sorted):
        # Distribute labels vertically per column
        present_labels = sorted(site_df[site_df["year"] == yr]["label"].unique())
        for y_pos, lbl in enumerate(present_labels):
            node_index[(yr, lbl)] = len(node_labels)
            node_labels.append(f"{lbl}<br><span style='font-size:10px;color:#666'>{yr}</span>")
            node_colors.append(LABEL_COLORS.get(lbl, "#888888"))
            node_x.append(x_pos / max(1, len(years_sorted) - 1))
            node_y.append(0.05 + 0.9 * y_pos / max(1, len(present_labels)))

    # Build links: per hotspot, year-N → year-N+1
    link_src: list[int] = []
    link_tgt: list[int] = []
    link_val: list[float] = []
    link_color: list[str] = []
    link_label: list[str] = []

    for hs, g in site_df.groupby("hotspot_id"):
        rows = g.sort_values("month").reset_index(drop=True)
        for i in range(len(rows) - 1):
            cur_year, cur_lbl = rows.iloc[i]["year"], rows.iloc[i]["label"]
            nxt_year, nxt_lbl = rows.iloc[i + 1]["year"], rows.iloc[i + 1]["label"]
            src = node_index.get((cur_year, cur_lbl))
            tgt = node_index.get((nxt_year, nxt_lbl))
            if src is None or tgt is None:
                continue
            # Weight = max(start_conf, end_conf), so high-conf flows are thicker
            weight = max(rows.iloc[i]["confidence"], rows.iloc[i + 1]["confidence"])
            link_src.append(src)
            link_tgt.append(tgt)
            link_val.append(float(weight))
            link_color.append(_hex_to_rgba(LABEL_COLORS.get(cur_lbl, "#888888"), 0.5))
            link_label.append(f"{hs}: {cur_lbl} → {nxt_lbl}")

    if not link_src:
        print(f"  ⚠ No transitions for site: {site}")
        return None

    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=node_labels,
            color=node_colors,
            x=node_x,
            y=node_y,
        ),
        link=dict(
            source=link_src,
            target=link_tgt,
            value=link_val,
            color=link_color,
            label=link_label,
        ),
    ))

    site_pretty = site.replace("-", " ").title()[:80]
    fig.update_layout(
        title=dict(
            text=f"<b>{site_pretty}</b><br>"
                 f"<span style='font-size:13px;color:#666'>Top {len(top_hs)} hotspots, "
                 f"yearly label transitions</span>",
            x=0.5,
            xanchor="center",
        ),
        font=dict(size=12, family="Helvetica, Arial, sans-serif"),
        margin=dict(l=20, r=20, t=80, b=20),
        height=600,
        width=1200,
        paper_bgcolor="white",
    )
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/classifications.csv")
    parser.add_argument("--out", default="figs/sankeys")
    parser.add_argument("--site", action="append",
                        help="Site slug (repeatable). Default: 3 featured sites.")
    parser.add_argument("--max-hotspots", type=int, default=5,
                        help="Max hotspots per site to include (default 5)")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    sites = args.site or DEFAULT_SITES
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for site in sites:
        print(f"Building Sankey for {site}")
        fig = build_sankey_for_site(df, site, max_hotspots=args.max_hotspots)
        if fig is None:
            continue
        slug = site.replace("/", "_")[:60]
        html_path = out_dir / f"{slug}.html"
        fig.write_html(html_path)
        print(f"  → {html_path}")
        try:
            png_path = out_dir / f"{slug}.png"
            fig.write_image(png_path, scale=2)
            print(f"  → {png_path}")
        except Exception as e:
            print(f"  (skipped PNG: {e}; install kaleido for static export)")


if __name__ == "__main__":
    main()
