"""
09b_privacy_dcr.py

Βασικός έλεγχος ιδιωτικότητας (απόφαση 4/12): αντιγράφουν τα γενετικά μοντέλα εγγραφές
του συνόλου εκπαίδευσης; Σενάριο C (Σικάγο + Νέα Υόρκη), 4 μοντέλα × 3 seeds.
Η ιδιωτικότητα αφορά τα δεδομένα ΕΚΠΑΙΔΕΥΣΗΣ (C_train, αμερικανικές πόλεις), όχι το
Λονδίνο, που κανένα μοντέλο του C δεν είδε.

Απόσταση (τύπου Gower, σε μορφή L2): κάθε κατηγορική στήλη ως one-hot κλιμακωμένο κατά
1/√2, ώστε μια διαφορετική κατηγορία να προσθέτει ακριβώς 1 στο τετράγωνο της απόστασης·
οι συνεχείς (διάρκεια, απόσταση) διαιρούνται με το εύρος 1ου–99ου εκατοστημορίου του
C_train. Απόσταση 0 = ίδια εγγραφή σε όλες τις στήλες.

Μετρική — DCR: για κάθε εγγραφή, απόσταση από την πλησιέστερη εγγραφή του C_train.
     Συνθετικά (δείγμα --n ανά σύνολο) έναντι ΠΡΑΓΜΑΤΙΚΩΝ διαδρομών που το μοντέλο δεν
     είδε (δείγμα --n από το C_val). Αναφέρονται διάμεσος, 5ο εκατοστημόριο και ποσοστό
     ακριβών ταυτίσεων (DCR = 0). Επειδή οι στήλες είναι λίγες και κυρίως κατηγορικές,
     πολλές πραγματικές διαδρομές ταυτίζονται ήδη μεταξύ τους· γι' αυτό ο κανόνας είναι
     η σύγκριση με το holdout, όχι ένα απόλυτο όριο. Κίνδυνος = τα συνθετικά είναι
     συστηματικά πιο κοντά στο train από ό,τι οι άγνωστες πραγματικές διαδρομές
     (λόγος διαμέσων < 1, περισσότερες ακριβείς ταυτίσεις από το holdout).
  Δεν χρησιμοποιείται το μερίδιο «πιο κοντά στο train από ό,τι στο holdout»: με
  |C_val| ≈ 11% του |C_train| το ισομεγέθες υποσύνολο του train περιέχει λίγες από τις
  εγγραφές που θα αντέγραφε ένα μοντέλο, και η μετρική βγαίνει κοντά στο 50% ακόμη και
  για πλήρη αντιγραφή (έλεγχος με τεχνητά δεδομένα: 57%).

Χρήση (τοπικά, χωρίς GPU):
  python src/09b_privacy_dcr.py                     # 12 σύνολα + holdout, ~30-60 λεπτά
  python src/09b_privacy_dcr.py --n 5000            # γρήγορη δοκιμή
  python src/09b_privacy_dcr.py --models tabddpm ctgan

Έξοδοι (artifacts/evaluation/):
  dcr.csv          μία γραμμή ανά σύνολο (και holdout C_val)
  dcr_summary.csv  μέσος ανά μοντέλο (GaussianCopula = 1 μοντέλο, ντετερμινιστικό)
  dcr_table.md     πίνακας για το Κεφ. 7
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from config import SAMPLING_SEED
from model_io import load_schema, load_table

SYN_DIR = Path("data/synthetic")
EVAL_DIR = Path("artifacts/evaluation")
SCENARIO = "C"
SEEDS = [SAMPLING_SEED, SAMPLING_SEED + 1, SAMPLING_SEED + 2]
FILES = {                       # ίδια σύνολα με το Επίπεδο 2 (10b)
    "tabddpm": "tabddpm_C_s{seed}_g1",
    "ctgan": "ctgan_C_e50_s{seed}_g1",
    "tvae": "tvae_C_e100_s{seed}_g1",
    "gaussiancopula": "gaussiancopula_C_s{seed}_g1",
}
LABELS = {"tabddpm": "TabDDPM", "ctgan": "CTGAN", "tvae": "TVAE",
          "gaussiancopula": "GaussianCopula", "holdout": "Πραγματικά C_val (holdout)"}
DETERMINISTIC = {"gaussiancopula"}
EXACT = 1e-9


class Encoder:
    """One-hot κλιμακωμένο 1/√2 για τις κατηγορικές, εύρος p1–p99 του train για τις συνεχείς."""

    def __init__(self, train: pd.DataFrame, schema: dict):
        self.cats = schema["categorical"]
        self.nums = schema["continuous"]
        q = train[self.nums].quantile([0.01, 0.99])
        self.scale = (q.loc[0.99] - q.loc[0.01]).replace(0, 1.0)

    def __call__(self, df: pd.DataFrame) -> np.ndarray:
        blocks = []
        for col, levels in self.cats.items():
            codes = pd.Categorical(df[col], categories=levels).codes
            if (codes < 0).any():
                bad = df.loc[codes < 0, col].unique()[:5]
                raise ValueError(f"{col}: τιμές εκτός schema {bad}")
            oh = np.zeros((len(df), len(levels)), dtype=np.float32)
            oh[np.arange(len(df)), codes] = 1 / np.sqrt(2)
            blocks.append(oh)
        blocks.append((df[self.nums] / self.scale).to_numpy(np.float32))
        return np.hstack(blocks)


def nn_dist(ref: np.ndarray, query: np.ndarray) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=1, algorithm="brute", metric="euclidean", n_jobs=-1)
    nn.fit(ref)
    d, _ = nn.kneighbors(query, return_distance=True)
    return d[:, 0]


def summarize(name: str, model: str, seed, d_train: np.ndarray) -> dict:
    return {"dataset": name, "model": model, "seed": seed, "n": len(d_train),
            "dcr_median": float(np.median(d_train)), "dcr_p05": float(np.quantile(d_train, 0.05)),
            "dcr_mean": float(d_train.mean()), "exact_match_pct": 100 * float((d_train < EXACT).mean())}


def gr(v, nd=3) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{v:.{nd}f}".replace(".", ",")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20_000, help="εγγραφές ανά σύνολο (δείγμα)")
    ap.add_argument("--models", nargs="+", default=list(FILES), choices=list(FILES))
    args = ap.parse_args()
    rng = np.random.default_rng(SAMPLING_SEED)
    t0 = time.time()

    schema = load_schema()
    cols = list(schema["categorical"]) + schema["continuous"]
    train = load_table(f"{SCENARIO}_train")[cols]
    hold = load_table(f"{SCENARIO}_val")[cols]
    enc = Encoder(train, schema)
    X_train = enc(train)
    X_hold = enc(hold)
    print(f"C_train {len(X_train):,} · C_val (holdout) {len(X_hold):,} · {X_train.shape[1]} διαστάσεις · "
          f"δείγμα {args.n:,} ανά σύνολο", flush=True)

    rows = []
    # Αναφορά: πραγματικές διαδρομές που δεν μπήκαν στην εκπαίδευση
    q = X_hold[rng.choice(len(X_hold), size=min(args.n, len(X_hold)), replace=False)]
    rows.append(summarize("C_val", "holdout", None, nn_dist(X_train, q)))
    r = rows[-1]
    print(f"\n{'holdout C_val':34s} DCR διάμεσος {r['dcr_median']:.4f} · p05 {r['dcr_p05']:.4f} · "
          f"ακριβείς {r['exact_match_pct']:.2f}%  ({(time.time() - t0) / 60:.1f} λεπτά)", flush=True)

    for model in args.models:
        for seed in SEEDS:
            name = FILES[model].format(seed=seed)
            path = SYN_DIR / f"{name}.parquet"
            if not path.exists():
                print(f"{name}: λείπει ({path}), παραλείπεται")
                continue
            S = pd.read_parquet(path)[cols]
            S = S.sample(n=min(args.n, len(S)), random_state=SAMPLING_SEED)
            X_s = enc(S)
            rows.append(summarize(name, model, seed, nn_dist(X_train, X_s)))
            r = rows[-1]
            print(f"{name:34s} DCR διάμεσος {r['dcr_median']:.4f} · p05 {r['dcr_p05']:.4f} · "
                  f"ακριβείς {r['exact_match_pct']:.2f}%  ({(time.time() - t0) / 60:.1f} λεπτά)", flush=True)

    res = pd.DataFrame(rows)
    h = res[res.model == "holdout"].iloc[0]
    res["median_ratio_vs_holdout"] = res["dcr_median"] / h["dcr_median"] if h["dcr_median"] > 0 else np.nan
    res["p05_ratio_vs_holdout"] = res["dcr_p05"] / h["dcr_p05"] if h["dcr_p05"] > 0 else np.nan
    res["exact_minus_holdout_pp"] = res["exact_match_pct"] - h["exact_match_pct"]

    # Περίληψη ανά μοντέλο: GaussianCopula = ένα μοντέλο (ίδια έξοδος σε κάθε seed)
    summ = []
    for model, g in res.groupby("model", sort=False):
        n_units = 1 if model in DETERMINISTIC else len(g)
        num = g.select_dtypes("number").drop(columns=["seed", "n"], errors="ignore")
        row = {"model": model, "n_models": n_units, **num.mean().to_dict()}
        if len(g) > 1 and model not in DETERMINISTIC:
            row["median_ratio_min"] = g["median_ratio_vs_holdout"].min()
            row["median_ratio_max"] = g["median_ratio_vs_holdout"].max()
        summ.append(row)
    summ = pd.DataFrame(summ)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(EVAL_DIR / "dcr.csv", index=False)
    summ.to_csv(EVAL_DIR / "dcr_summary.csv", index=False)

    L = ["## Πίνακας 7.x · Απόσταση από την πλησιέστερη εγγραφή εκπαίδευσης (DCR, σενάριο C)",
         f"Δείγμα {args.n:,} εγγραφών ανά σύνολο· μέσος των εκπαιδευμένων μοντέλων. "
         "Holdout = πραγματικές διαδρομές C_val που κανένα μοντέλο δεν είδε.", "",
         "| Σύνολο | DCR διάμεσος | DCR 5ο εκατ. | Ακριβείς ταυτίσεις (%) | Λόγος διαμέσων προς holdout |",
         "|---|---|---|---|---|"]
    for _, r in summ.iterrows():
        rng_txt = ""
        if pd.notna(r.get("median_ratio_min", np.nan)):
            rng_txt = f" ({gr(r['median_ratio_min'], 2)}–{gr(r['median_ratio_max'], 2)})"
        L.append(f"| {LABELS[r['model']]} | {gr(r['dcr_median'])} | {gr(r['dcr_p05'])} | "
                 f"{gr(r['exact_match_pct'], 2)} | "
                 f"{'1 (αναφορά)' if r['model'] == 'holdout' else gr(r['median_ratio_vs_holdout'], 2) + rng_txt} |")
    (EVAL_DIR / "dcr_table.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\n===== Περίληψη ανά μοντέλο =====")
    show = ["model", "n_models", "dcr_median", "dcr_p05", "exact_match_pct",
            "median_ratio_vs_holdout", "p05_ratio_vs_holdout", "exact_minus_holdout_pp"]
    print(summ[[c for c in show if c in summ]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nΑνάγνωση: λόγος διαμέσων ≥ 1 και ακριβείς ταυτίσεις όχι πάνω από το holdout = καμία "
          "ένδειξη αντιγραφής εγγραφών εκπαίδευσης.")
    print(f"\nSaved dcr.csv, dcr_summary.csv, dcr_table.md in {EVAL_DIR} "
          f"({(time.time() - t0) / 60:.1f} λεπτά)")


if __name__ == "__main__":
    main()
