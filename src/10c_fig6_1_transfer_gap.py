"""
10c_fig6_1_transfer_gap.py

Σχήμα 6.1 του Κεφαλαίου 6: χάσμα μεταφοράς των συνθετικών (X − D) έναντι του χάσματος
των πραγματικών δεδομένων (R-X − R-D), για κάθε μετρική και σενάριο-πηγή (A, B, C).

Διαβάζει μόνο το artifacts/evaluation/level1_contrasts.csv του 10 (γραμμές kind =
"transfer gap"). Δεν ξανατρέχει καμία αξιολόγηση.

Κάθε σημείο είναι μία μετρική σε ένα σενάριο:
  * x = χάσμα πραγματικών (real_gap), y = χάσμα συνθετικών (diff), με 95% διάστημα
    bootstrap (ci_low, ci_high) ως κάθετη γραμμή.
  * Για μετρικές όπου «μεγαλύτερο = καλύτερο» αλλάζει το πρόσημο, ώστε θετικό να
    σημαίνει πάντα «πιο μακριά από το oracle».
  * Κάθε μετρική κανονικοποιείται με το μέγιστο |χάσμα πραγματικών| της στα A, B, C,
    ώστε μετρικές με διαφορετική κλίμακα να μπαίνουν στο ίδιο σχήμα.
  * Η μετρική χωρίς κατεύθυνση (% αδύνατων ταχυτήτων) δεν μπαίνει.
Σημεία πάνω στη διαγώνιο y = x: το χάσμα των συνθετικών ισούται με των πραγματικών.

Χρήση:
  python src/10c_fig6_1_transfer_gap.py
  python src/10c_fig6_1_transfer_gap.py --contrasts artifacts/evaluation/level1_contrasts.csv

Έξοδος: artifacts/figures/Sxima_6_1_xasma.png (200 dpi)
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

EVAL_DIR = Path("artifacts/evaluation")
FIG_DIR = Path("artifacts/figures")

COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
LABELS = {"A": "A · Σικάγο", "B": "B · Νέα Υόρκη", "C": "C · Σικάγο + ΝΥ"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def greek_decimal(v, _pos):
    return f"{v:.1f}".replace(".", ",")


def load_gaps(path: Path) -> pd.DataFrame:
    c = pd.read_csv(path)
    c = c[(c["kind"] == "transfer gap") & c["better"].notna()]
    rows = []
    for _, r in c.iterrows():
        sign = -1 if r["better"] == "high" else 1
        rows.append({"metric": r["metric"], "sc": r["contrast"][0],
                     "syn": sign * r["diff"], "real": sign * r["real_gap"],
                     "lo": sign * r["ci_low"], "hi": sign * r["ci_high"]})
    g = pd.DataFrame(rows)
    g["scale"] = g.groupby("metric")["real"].transform(lambda x: x.abs().max())
    for k in ["syn", "real", "lo", "hi"]:
        g[k + "_n"] = g[k] / g["scale"]
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contrasts", default=str(EVAL_DIR / "level1_contrasts.csv"))
    ap.add_argument("--out", default=str(FIG_DIR / "Sxima_6_1_xasma.png"))
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    g = load_gaps(Path(args.contrasts))

    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    lim = (-1.35, 1.35)
    ax.plot(lim, lim, color=INK2, lw=1, ls="--", zorder=1)
    ax.axhline(0, color=GRID, lw=1, zorder=0)
    ax.axvline(0, color=GRID, lw=1, zorder=0)
    for sc in "ABC":
        d = g[g["sc"] == sc]
        lo = d[["lo_n", "hi_n"]].min(axis=1)
        hi = d[["lo_n", "hi_n"]].max(axis=1)
        ax.errorbar(d["real_n"], d["syn_n"], yerr=[d["syn_n"] - lo, hi - d["syn_n"]],
                    fmt="o", ms=7, color=COLORS[sc], mec="white", mew=1.5,
                    elinewidth=1.2, capsize=0, label=LABELS[sc], zorder=3)
    for _, r in g[g["metric"] == "TSTR_MAE"].iterrows():
        ax.annotate("MAE διάρκειας", (r["real_n"], r["syn_n"]), xytext=(9, -3),
                    textcoords="offset points", fontsize=8.5, color=INK2)

    ax.set_xlim(lim)
    ax.set_ylim(-2.45, 1.35)
    ax.set_xlabel("Χάσμα πραγματικών δεδομένων (R-X − R-D)")
    ax.set_ylabel("Χάσμα συνθετικών δεδομένων (X − D)")
    ax.xaxis.set_major_formatter(FuncFormatter(greek_decimal))
    ax.yaxis.set_major_formatter(FuncFormatter(greek_decimal))
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    handles = [Line2D([], [], marker="o", ls="", color=COLORS[k], mec="white", ms=8,
                      label=LABELS[k]) for k in "ABC"]
    ax.legend(handles=handles, frameon=False, loc="upper left", fontsize=9)
    ax.text(1.32, 1.02, "y = x", color=INK2, fontsize=8.5, ha="right", va="top")
    fig.text(0.01, 0.005,
             "Κάθε σημείο: μία μετρική σε ένα σενάριο, κανονικοποιημένη με το μέγιστο "
             "|χάσμα πραγματικών| της μετρικής.\nΘετικό = πιο μακριά από το oracle. "
             "Γραμμές: 95% διάστημα bootstrap.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)

    print(g[["metric", "sc", "syn_n", "real_n"]].round(2).to_string(index=False))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
