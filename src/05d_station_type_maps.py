"""
05d_station_type_maps.py — Σχήμα 4.1: θέση των τύπων σταθμών ανά πόλη.

Πλέγμα 3 × 6 (γραμμή = πόλη, στήλη = τύπος 0–5). Σε κάθε πλαίσιο οι σταθμοί
του τύπου είναι μπλε και όλοι οι άλλοι σταθμοί της πόλης γκρι. Δεν τρέχει
κανέναν υπολογισμό· διαβάζει μόνο έτοιμα αρχεία:

  Είσοδος:  data/context/osm/station_types.parquet        (05b: station_key, city, origin_type)
            artifacts/network_distance/snap_{city}.csv     (05c: station_key, lat, lng)
  Έξοδος:   artifacts/figures/sxima_4_1_station_type_maps.png / .svg

Σημείωση: το 05c κρατά θέση μόνο για τους σταθμούς που εμφανίζονται στο δείγμα
του 1.000.000 διαδρομών· οι πολύ σπάνιοι σταθμοί (2 στο Σικάγο, 58 στη Νέα
Υόρκη) δεν απεικονίζονται. Τα n κάτω από κάθε πλαίσιο είναι οι σταθμοί που
απεικονίζονται.

Εκτέλεση (από τη ρίζα του project):  python src/05d_station_type_maps.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OSM_DIR

SNAP_DIR = Path("artifacts/network_distance")
OUT_DIR = Path("artifacts/figures")
OUT_NAME = "sxima_4_1_station_type_maps"

CITIES = [("chicago", "Σικάγο"), ("nyc", "Νέα Υόρκη"), ("london", "Λονδίνο")]
TYPE_NAMES = [
    "0 · Κεντρικός\nπυρήνας", "1 · Εσωτερική\nαστική ζώνη", "2 · Ενδιάμεση ζώνη\nχωρίς τρένο",
    "3 · Περιφερειακή\nκατοικία", "4 · Περιφερειακός\nκόμβος", "5 · Απομονωμένος\nπροαστιακός",
]
INK, BASE, ACCENT = "#191919", "#D4D4D4", "#257de0"


def main() -> None:
    types = pd.read_parquet(OSM_DIR / "station_types.parquet")
    types["station_key"] = types["station_key"].astype(str)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
    fig, axes = plt.subplots(3, len(TYPE_NAMES), figsize=(7.2, 5.6), dpi=300)

    for r, (city, label) in enumerate(CITIES):
        pos = pd.read_csv(SNAP_DIR / f"snap_{city}.csv", dtype={"station_key": str})
        d = types[types.city == city].merge(pos, on="station_key", how="inner")
        n_all = int((types.city == city).sum())
        print(f"{city}: {len(d):,} of {n_all:,} stations plotted "
              f"({n_all - len(d)} without position in 05c)")
        lat0 = np.radians(d.lat.median())

        for t in range(len(TYPE_NAMES)):
            ax = axes[r, t]
            ax.scatter(d.lng, d.lat, s=0.6, color=BASE, linewidths=0, rasterized=True)
            k = d[d.origin_type == t]
            ax.scatter(k.lng, k.lat, s=2.2, color=ACCENT, linewidths=0, rasterized=True)
            ax.set_aspect(1 / np.cos(lat0), adjustable="box")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.text(0.5, -0.04, f"n = {len(k)}", transform=ax.transAxes,
                    color=INK, fontsize=6.5, ha="center", va="top")
            if r == 0:
                ax.set_title(TYPE_NAMES[t], fontsize=6.5, color=INK, pad=4)
            if t == 0:
                ax.set_ylabel(label, fontsize=8, color=INK, labelpad=4)

    fig.tight_layout(h_pad=1.2, w_pad=0.3)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        out = OUT_DIR / f"{OUT_NAME}.{ext}"
        fig.savefig(out, bbox_inches="tight", facecolor="white")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
