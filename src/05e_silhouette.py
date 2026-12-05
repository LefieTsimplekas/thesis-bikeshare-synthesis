"""
05e_silhouette.py — Σχήμα silhouette της τυπολογίας σταθμών (05b).

Δύο πλαίσια:
  (α) Μέσο silhouette ανά k (5–8), όπως το υπολόγισε το 05b κατά την επιλογή του k.
  (β) Silhouette κάθε σταθμού, ομαδοποιημένο ανά τύπο 0–5 (ταξινομημένο μέσα σε
      κάθε τύπο), με τη μέση τιμή ως διακεκομμένη γραμμή.

Δεν ξανατρέχει το k-means. Οι σταθμοί, η τυποποίηση και οι τύποι είναι αυτοί του
05b: μόνο σταθμοί ΗΠΑ με τουλάχιστον MIN_TRIPS_FOR_FIT διαδρομές (όσοι όρισαν τους
τύπους), ίδιος λογαριθμικός μετασχηματισμός και ίδια τυποποίηση, τύπος από το
station_types.parquet. Ελέγχει ότι ο μέσος όρος (β) ταυτίζεται με το silhouette
του επιλεγμένου k στο station_types_model.json.

  Είσοδος:  data/context/osm/station_profiles_{city}.parquet          (05a)
            data/context/osm/station_types.parquet                     (05b)
            artifacts/station_types/station_types_model.json           (05b)
  Έξοδος:   artifacts/figures/sxima_4_x_silhouette.png / .svg
            artifacts/station_types/silhouette_by_type.csv

Εκτέλεση (από τη ρίζα του project):  python src/05e_silhouette.py
"""

import importlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_samples

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import OSM_DIR, MIN_TRIPS_FOR_FIT

st = importlib.import_module("05b_station_types")   # ίδια φόρτωση και τυποποίηση με το 05b

MODEL_JSON = Path("artifacts/station_types/station_types_model.json")
OUT_DIR = Path("artifacts/figures")
OUT_NAME = "sxima_4_x_silhouette"
OUT_CSV = Path("artifacts/station_types/silhouette_by_type.csv")

TYPE_NAMES = ["0 · Κεντρικός πυρήνας", "1 · Εσωτερική αστική ζώνη",
              "2 · Ενδιάμεση ζώνη χωρίς τρένο", "3 · Περιφερειακή κατοικία",
              "4 · Περιφερειακός κόμβος", "5 · Απομονωμένος προαστιακός"]
INK, BASE, ACCENT = "#191919", "#B5B5B5", "#257de0"


def main() -> None:
    model = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
    scores = {int(k): v for k, v in model["silhouette"].items()}
    k_chosen = int(model["k_chosen"])

    prof = st.load_profiles()
    Z, _ = st.standardize(prof)
    types = pd.read_parquet(OSM_DIR / "station_types.parquet")
    prof = prof.merge(types, on=["station_key", "city"], how="left", validate="one_to_one")
    if prof["origin_type"].isna().any():
        raise SystemExit("Σταθμοί χωρίς τύπο: ξανατρέξε πρώτα το 05b.")

    fit = (prof["city"].isin(st.SOURCE_CITIES) & (prof["n_trips"] >= MIN_TRIPS_FOR_FIT)).to_numpy()
    Zf, labels = Z[fit], prof.loc[fit, "origin_type"].astype(int).to_numpy()
    if model.get("merges_below_min_share"):
        print("Προσοχή: το 05b συγχώνευσε τύπους· ο μέσος όρος μπορεί να διαφέρει από το k-means.")

    s = silhouette_samples(Zf, labels)
    mean_s = float(s.mean())
    ref = scores[k_chosen]
    print(f"Σταθμοί: {fit.sum():,} (ΗΠΑ, ≥ {MIN_TRIPS_FOR_FIT} διαδρομές) · k = {k_chosen}")
    print(f"Μέσο silhouette: {mean_s:.4f} (05b: {ref:.4f}) "
          f"{'✓' if abs(mean_s - ref) < 5e-4 else '✗ διαφορά — έλεγξε τα δεδομένα'}")

    by_type = (pd.DataFrame({"type": labels, "s": s})
               .groupby("type")["s"]
               .agg(n="size", mean="mean", median="median",
                    pct_negative=lambda x: 100 * (x < 0).mean())
               .round(4))
    by_type.insert(0, "name", [TYPE_NAMES[t] for t in by_type.index])
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    by_type.to_csv(OUT_CSV)
    print("\n" + by_type.to_string())

    # --- Σχήμα ---
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6),
                                   gridspec_kw={"width_ratios": [1, 1.6]})

    ks = sorted(scores)
    ax1.plot(ks, [scores[k] for k in ks], "o-", color=INK, lw=1.3)
    ax1.plot([k_chosen], [scores[k_chosen]], "o", color=ACCENT, ms=9, zorder=3)
    for k in ks:
        ax1.annotate(f"{scores[k]:.3f}", (k, scores[k]), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=8, color=INK)
    ax1.set_xticks(ks)
    ax1.set_xlabel("Πλήθος τύπων k")
    ax1.set_ylabel("Μέσο silhouette")
    ax1.set_title("(α) Επιλογή του k", fontsize=10)
    lo, hi = min(scores.values()), max(scores.values())
    ax1.set_ylim(lo - 0.01, hi + 0.01)
    ax1.grid(alpha=0.3)

    y = 0
    gap = max(10, len(s) // 100)
    ticks, ticklabels = [], []
    for t in sorted(np.unique(labels)):
        vals = np.sort(s[labels == t])
        ax2.fill_betweenx(np.arange(y, y + len(vals)), 0, vals,
                          color=ACCENT if t % 2 == 0 else "#7fb2ec", lw=0)
        ticks.append(y + len(vals) / 2)
        ticklabels.append(TYPE_NAMES[t])
        y += len(vals) + gap
    ax2.axvline(mean_s, color=INK, ls="--", lw=1)
    ax2.axvline(0, color=BASE, lw=0.8)
    ax2.text(mean_s, 0, f" μέσος {mean_s:.3f}", fontsize=8, va="bottom", color=INK)
    ax2.set_yticks(ticks, ticklabels, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Silhouette σταθμού")
    ax2.set_title(f"(β) Silhouette ανά σταθμό και τύπο (k = {k_chosen}, n = {fit.sum():,})",
                  fontsize=10)
    ax2.set_xlim(min(-0.3, s.min() - 0.02), 1)
    ax2.grid(alpha=0.3, axis="x")

    fig.tight_layout()
    for ext in ("png", "svg"):
        out = OUT_DIR / f"{OUT_NAME}.{ext}"
        fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
        print(f"\nΣχήμα: {out}" if ext == "png" else f"Σχήμα: {out}")
    print(f"Πίνακας: {OUT_CSV}")


if __name__ == "__main__":
    main()
