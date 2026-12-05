"""
07b_loss_curves.py — Καμπύλες απώλειας του TabDDPM (Παράρτημα).

Δείχνει ότι η εκπαίδευση των 20.000 βημάτων έχει σταθεροποιηθεί (Ενότητα 5.1).
Δεν εκπαιδεύει τίποτα· διαβάζει μόνο το ιστορικό απώλειας που έσωσε το 07
(μία τιμή ανά 100 βήματα) για το seed 42 κάθε σεναρίου:

  Είσοδος:  artifacts/training/tabddpm_{A,B,C,D}.json
            πεδίο "loss_history_[step,mloss,gloss,loss]" → 3 στήλες ανά γραμμή:
            [απώλεια κατηγορικών (multinomial), απώλεια συνεχών (MSE), συνολική]
  Έξοδος:   artifacts/figures/sxima_P_tabddpm_loss_curves.png / .svg
            artifacts/training/tabddpm_loss_summary.csv

Για τα seeds 43 και 44 το ιστορικό απώλειας δεν σώθηκε, οπότε το σχήμα είναι
μόνο για το seed 42.

Σύνοψη (csv): για κάθε σενάριο ο μέσος της συνολικής απώλειας στην αρχή (πρώτα
1.000 βήματα) και γύρω από τα 5.000, 10.000, 15.000 βήματα και στο τέλος
(τελευταία 1.000), και ποιο ποσοστό της συνολικής πτώσης έγινε μετά τα 5.000,
10.000 και 15.000 βήματα.

Εκτέλεση (από τη ρίζα του project):  python src/07b_loss_curves.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TRAIN_DIR = Path("artifacts/training")
OUT_DIR = Path("artifacts/figures")
OUT_NAME = "sxima_P_tabddpm_loss_curves"
LOG_EVERY = 100                      # βήματα ανά τιμή απώλειας (log_interval του 07)
KEY = "loss_history_[step,mloss,gloss,loss]"

SCENARIOS = [("A", "A · Σικάγο"), ("B", "B · Νέα Υόρκη"),
             ("C", "C · Συνδυασμός"), ("D", "D · Λονδίνο (oracle)")]
PANELS = [(2, "Συνολική απώλεια"),
          (0, "Κατηγορικές στήλες (πολυωνυμική)"),
          (1, "Συνεχείς στήλες (MSE)")]
COLORS = {"A": "#257de0", "B": "#e08a25", "C": "#2a9d55", "D": "#d1453b"}
INK = "#191919"


def load(scenario: str) -> np.ndarray:
    path = TRAIN_DIR / f"tabddpm_{scenario}.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    hist = info.get(KEY)
    if not hist:
        raise SystemExit(f"Δεν υπάρχει ιστορικό απώλειας στο {path}")
    return np.asarray(hist, dtype=float)


def window_mean(total: np.ndarray, step: int) -> float:
    """Μέσος ±500 βημάτων γύρω από ένα βήμα (10 τιμές)."""
    k = step // LOG_EVERY
    return float(total[max(0, k - 5):k + 5].mean())


def summarise(scenario: str, loss: np.ndarray) -> dict:
    total = loss[:, 2]
    start, end = float(total[:10].mean()), float(total[-10:].mean())
    drop = start - end
    row = {"scenario": scenario, "seed": 42, "n_points": len(total),
           "last_step": len(total) * LOG_EVERY,
           "loss_start": round(start, 4), "loss_end": round(end, 4)}
    for s in (5_000, 10_000, 15_000):
        v = window_mean(total, s)
        row[f"loss_{s // 1000}k"] = round(v, 4)
        row[f"pct_drop_after_{s // 1000}k"] = round(100 * (v - end) / drop, 2)
    return row


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True)
    rows = []
    for sc, label in SCENARIOS:
        loss = load(sc)
        rows.append(summarise(sc, loss))
        steps = np.arange(1, len(loss) + 1) * LOG_EVERY
        for ax, (col, _) in zip(axes, PANELS):
            ax.plot(steps, loss[:, col], lw=1.2, color=COLORS[sc], label=label)

    for ax, (_, title) in zip(axes, PANELS):
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("Βήμα εκπαίδευσης")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Απώλεια")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()

    for ext in ("png", "svg"):
        out = OUT_DIR / f"{OUT_NAME}.{ext}"
        fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
        print(f"Σχήμα: {out}")

    summary = pd.DataFrame(rows)
    out_csv = TRAIN_DIR / "tabddpm_loss_summary.csv"
    summary.to_csv(out_csv, index=False)
    print(f"Σύνοψη: {out_csv}\n")
    print(summary[["scenario", "loss_start", "loss_5k", "loss_10k", "loss_end",
                   "pct_drop_after_5k", "pct_drop_after_10k",
                   "pct_drop_after_15k"]].to_string(index=False))


if __name__ == "__main__":
    main()
