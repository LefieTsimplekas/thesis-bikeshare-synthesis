"""
10d_fig6_2_station_types.py

Σχήμα 6.2 του Κεφαλαίου 6: μερίδιο αφετηριών ανά τύπο σταθμού στα συνθετικά κάθε
σεναρίου-πηγής (A, B, C) και στο σύνολο ελέγχου του Λονδίνου.

Διαβάζει τα artifacts/evaluation/by_origin_tabddpm_{A,B,C,D}_s{seed}_g{gen}.csv του 09
(στήλες share_S = μερίδιο στα συνθετικά, share_T = μερίδιο στο London test). Ανά
σενάριο παίρνει τον μέσο όρο των 9 συνόλων (3 μοντέλα × 3 γενέσεις). Τα αρχεία χωρίς
seed (by_origin_tabddpm_A.csv κ.λπ.) και τα σύνολα με συνθήκη (_cond-) δεν μπαίνουν.

Χρήση:
  python src/10d_fig6_2_station_types.py
  python src/10d_fig6_2_station_types.py --eval-dir artifacts/evaluation

Έξοδος: artifacts/figures/Sxima_6_2_typoi.png (200 dpi)
"""

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

EVAL_DIR = Path("artifacts/evaluation")
FIG_DIR = Path("artifacts/figures")
NAME_RE = re.compile(r"^by_origin_tabddpm_(?P<sc>[ABCD])_s\d+_g\d+\.csv$")

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [("A", "A · Σικάγο", "#257de0"),
          ("B", "B · Νέα Υόρκη", "#f47230"),
          ("C", "C · Σικάγο + ΝΥ", "#00b894"),
          ("L", "Λονδίνο (σύνολο ελέγχου)", "#3d3d3d")]
TYPE_NAMES = ["0 · Κεντρικός πυρήνας", "1 · Εσωτερική αστική ζώνη",
              "2 · Ενδιάμεση ζώνη\nχωρίς τρένο", "3 · Περιφερειακή κατοικία",
              "4 · Περιφερειακός κόμβος", "5 · Απομονωμένος\nπροαστιακός"]


def load_shares(eval_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    parts = []
    for f in sorted(eval_dir.glob("by_origin_tabddpm_*.csv")):
        m = NAME_RE.match(f.name)
        if not m:
            continue
        d = pd.read_csv(f)
        d["sc"] = m["sc"]
        parts.append(d)
    if not parts:
        raise SystemExit(f"No by_origin_tabddpm_X_sN_gN.csv files in {eval_dir}")
    b = pd.concat(parts)
    shares = b.groupby(["sc", "origin_type"])["share_S"].mean().unstack(0) * 100
    london = b.groupby("origin_type")["share_T"].mean() * 100
    print("Files per scenario:", b.groupby("sc").size().div(len(london)).astype(int).to_dict())
    return shares, london


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=str(EVAL_DIR))
    ap.add_argument("--out", default=str(FIG_DIR / "Sxima_6_2_typoi.png"))
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    shares, london = load_shares(Path(args.eval_dir))

    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    y = np.arange(len(TYPE_NAMES))
    h = 0.19
    for i, (key, label, color) in enumerate(SERIES):
        values = london.values if key == "L" else shares[key].values
        ax.barh(y - 1.5 * h + i * h, values, height=h * 0.9, color=color, label=label,
                edgecolor="white", linewidth=0.6)
    for t in (3, 4):   # οι τύποι που υποεκπροσωπούνται στα συνθετικά
        ax.text(london.values[t] + 0.6, y[t] + 1.5 * h,
                f"{london.values[t]:.1f}%".replace(".", ","),
                va="center", fontsize=8.5, color=INK)

    ax.set_yticks(y)
    ax.set_yticklabels(TYPE_NAMES)
    ax.invert_yaxis()
    ax.set_xlabel("Μερίδιο αφετηριών (%)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.0f}"))
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)

    table = shares.assign(London=london).round(1)
    print(table.to_string())
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
