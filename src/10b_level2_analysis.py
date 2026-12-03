"""
10b_level2_analysis.py

Ανάλυση του Επιπέδου 2 (σύγκριση μοντέλων, RQ4/H3) και του Επιπέδου 1b (συνθήκη στον
τύπο σταθμού, RQ3/H2). Διαβάζει το artifacts/evaluation/metrics.csv του 09 και δεν
ξανατρέχει καμία αξιολόγηση. Το 10 μένει για το Επίπεδο 1 (μόνο TabDDPM με 3 γενέσεις).

Σύνολα που αναγνωρίζονται (όνομα συνόλου = όνομα αρχείου, βλ. 08c και 11):
  tabddpm_{X}_s{seed}_g{gen}                Επίπεδο 1, X = A..D
  ctgan_{X}_e50_s{seed}_g1                  Επίπεδο 2
  tvae_{X}_e100_s{seed}_g1                  Επίπεδο 2
  gaussiancopula_{X}_s{seed}_g1             Επίπεδο 2
  {model}_C[_eNN]_s{seed}_cond-{mix}        Επίπεδο 1b, mix = stations | rate | oracle
  R-{X}                                     πραγματικά δεδομένα εκπαίδευσης (αναφορά)
Οι εκτελέσεις επιλογής εποχών (ctgan e14/e100, tvae e14/e50) δεν μπαίνουν.

Μονάδα ανάλυσης = το εκπαιδευμένο μοντέλο (training seed), όπως στο 10.
  * TabDDPM: έχει 3 γενέσεις ανά μοντέλο, τα άλλα μία. Με --tabddpm-gens 1 (προεπιλογή)
    κρατιέται μόνο η g1, ώστε κάθε μοντέλο να συμμετέχει με μία γένεση των 200.000
    γραμμών όπως τα CTGAN/TVAE/GaussianCopula. Με --tabddpm-gens mean κάθε μοντέλο
    TabDDPM = μέσος των γενέσεών του (μικρότερη διακύμανση· έλεγχος ευαισθησίας).
  * GaussianCopula: ντετερμινιστικό (ίδια έξοδος σε κάθε seed, set_seed(1) πριν τη
    γένεση), άρα τα 3 «seeds» είναι ΕΝΑ μοντέλο. Μετρά ως n = 1 (μέσος των 3
    αξιολογήσεων). Το script ελέγχει και αναφέρει αν οι 3 τιμές όντως ταυτίζονται.
    Απενεργοποίηση με --no-collapse-deterministic.

Τι υπολογίζεται, για κάθε μετρική:
  1. level2_summary.csv — μοντέλο × σενάριο (A–D, χωρίς συνθήκη) και μοντέλο × μείγμα
     (C με stations/rate/oracle): μέσος των μοντέλων, 95% bootstrap CI (επαναδειγματοληψία
     μοντέλων, B = 10.000), sd μεταξύ μοντέλων, τιμή R-X και Δ = συνθετικό − πραγματικό.
  2. level2_model_contrasts.csv (Πίνακας 7.2) — όλα τα ζεύγη μοντέλων σε κάθε σενάριο
     (κύριο: C). Διαφορά, bootstrap CI (ανεξάρτητα δείγματα), Welch t-CI στους μέσους
     των μοντέλων (ή t-CI ενός δείγματος όταν η άλλη πλευρά έχει n = 1, π.χ.
     GaussianCopula), Cliff's δ. «Νικητής» μόνο όταν ΟΛΑ τα διαθέσιμα CI αποκλείουν το 0.
  3. level2_transfer_gap.csv (Πίνακας 7.3) — για κάθε μοντέλο το χάσμα μεταφοράς
     X − D (X = A, B, C) ως προς το ΔΙΚΟ ΤΟΥ συνθετικό D, με CI· δίπλα το πραγματικό
     χάσμα R-X − R-D. Και διαφορά χασμάτων μεταξύ μοντέλων στο C:
     (M1_C − M1_D) − (M2_C − M2_D): αν είναι ≈ 0, το χάσμα οφείλεται στις πόλεις και όχι
     στο μοντέλο (σύνδεση με το Δ ≈ 0 του Κεφ. 6).
  4. level1b_conditioning.csv (Πίνακας 7.4) — για κάθε μοντέλο και μείγμα:
     μεταβολή = cond − χωρίς συνθήκη (C). Οι δύο προέρχονται από το ΙΔΙΟ εκπαιδευμένο
     μοντέλο, άρα η σύγκριση είναι ζευγαρωτή ανά seed: bootstrap των διαφορών ανά seed
     και paired t-CI· πόσα seeds βελτιώθηκαν. Ποσοστό του χάσματος που κλείνει:
     100 · (cond − C) / (D − C), με D το συνθετικό D του ίδιου μοντέλου. Δίπλα το
     μέγιστο ποσοστό διπλοτύπων της αναδειγματοληψίας (artifacts/conditional/*.json).
     Το μείγμα oracle χρησιμοποιεί το D_train και ΔΕΝ είναι zero-shot (ανώτατο όριο).

Σημείωση: με 3 μοντέλα ανά ομάδα τα CI είναι περιγραφικά, όχι τυπικοί έλεγχοι· δεν
γίνεται διόρθωση πολλαπλών συγκρίσεων (6 ζεύγη × μετρικές). Ένα αποτέλεσμα θεωρείται
σταθερό όταν συμφωνούν bootstrap και Welch. Για το GaussianCopula (n = 1) το διάστημα
μιας σύγκρισης εκφράζει μόνο τη διακύμανση του άλλου μοντέλου· δεν περιέχει θόρυβο
αξιολόγησης (π.χ. του ανιχνευτή), οπότε μικρές διαφορές του να διαβάζονται με επιφύλαξη.

Χρήση:
  python src/10b_level2_analysis.py
  python src/10b_level2_analysis.py --tabddpm-gens mean
  python src/10b_level2_analysis.py --all-metrics --boot 20000

Έξοδοι (artifacts/evaluation/):
  level2_summary.csv, level2_model_contrasts.csv, level2_transfer_gap.csv,
  level1b_conditioning.csv, level2_tables.md (Πίνακες 7.2–7.4 έτοιμοι για αντιγραφή)
"""

import argparse
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from config import SAMPLING_SEED

try:                                    # τοπικό, εκτός git
    from notifier import notify_when_done
except ImportError:                     # pragma: no cover
    def notify_when_done(f):
        return f

EVAL_DIR = Path("artifacts/evaluation")
COND_DIR = Path("artifacts/conditional")
SCENARIOS = ["A", "B", "C", "D"]
MIXES = ["stations", "rate", "oracle"]
MODELS = ["tabddpm", "ctgan", "tvae", "gaussiancopula"]
LABELS = {"tabddpm": "TabDDPM", "ctgan": "CTGAN (50 εποχές)", "tvae": "TVAE (100 εποχές)",
          "gaussiancopula": "GaussianCopula"}
EPOCHS = {"ctgan": 50, "tvae": 100}          # επιλογή εποχών (22/11)· οι άλλες εκτελέσεις εκτός
DETERMINISTIC = {"gaussiancopula"}

NAME_RE = re.compile(
    r"^(?P<model>tabddpm|ctgan|tvae|gaussiancopula)_(?P<sc>[ABCD])(?:_e(?P<ep>\d+))?"
    r"_s(?P<seed>\d+)(?:_g(?P<gen>\d+)|_cond-(?P<mix>stations|rate|oracle))$")

# (στήλη, ετικέτα, κατεύθυνση): "low"/"high" = ποια τιμή είναι καλύτερη, None = περιγραφική
METRICS = [
    ("detection_AUC_nocal", "Detection AUC (no calendar)", "low"),
    ("mean_TVD_cat", "Mean TVD (categorical)", "low"),
    ("mean_KS_num", "Mean KS (continuous)", "low"),
    ("mean_W1norm_num", "Mean W1 norm. (continuous)", "low"),
    ("ContingencySimilarity", "Contingency similarity", "high"),
    ("CorrelationSimilarity", "Correlation similarity", "high"),
    ("assoc_frobenius", "Association matrix diff. (Frobenius)", "low"),
    ("TSTR_R2", "TSTR duration R2", "high"),
    ("TSTR_MAE", "TSTR duration MAE (min)", "low"),
    ("TSTR_bike_AUC", "TSTR bike type AUC", "high"),
    ("TSTR_dist_MAE", "TSTR distance MAE (km)", "low"),
    ("W1_speed", "W1 speed (km/h)", "low"),
    ("pct_round_trip", "% round trips", None),
    ("pct_impossible_speed", "% impossible speed", None),
]
# στήλες των πινάκων του κεφαλαίου (level2_tables.md)
T72 = [("mean_W1norm_num", "Wasserstein (μέσος)"), ("assoc_frobenius", "Διαφορά συσχετίσεων"),
       ("detection_AUC_nocal", "AUC ανιχνευτή"), ("TSTR_R2", "TSTR R²"),
       ("TSTR_MAE", "TSTR MAE")]
T73 = "TSTR_R2"
T74 = [("TSTR_R2", "TSTR R²"), ("mean_TVD_cat", "Μέσο TVD"),
       ("detection_AUC_nocal", "AUC ανιχνευτή")]


# ---------------------------------------------------------------------------
# Δεδομένα
# ---------------------------------------------------------------------------
def load(path: Path, tabddpm_gens: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = pd.read_csv(path)
    p = m["dataset"].str.extract(NAME_RE)
    runs = pd.concat([p, m], axis=1).dropna(subset=["model"]).copy()
    runs["seed"] = runs["seed"].astype(int)
    runs["gen"] = pd.to_numeric(runs["gen"], errors="coerce")
    runs["ep"] = pd.to_numeric(runs["ep"], errors="coerce")
    runs["mix"] = runs["mix"].fillna("none")

    keep = runs["model"].map(EPOCHS).isna() | (runs["ep"] == runs["model"].map(EPOCHS))
    dropped = sorted(runs.loc[~keep, "dataset"])
    runs = runs[keep]
    if tabddpm_gens == "1":
        drop_g = (runs.model == "tabddpm") & (runs.mix == "none") & (runs.gen != 1)
        runs = runs[~drop_g]
    runs = runs[(runs.mix == "none") | (runs.sc == "C")]

    real = m[m["dataset"].str.fullmatch(r"R-[ABCD]")].copy()
    real["sc"] = real["dataset"].str[-1]
    if dropped:
        print(f"Epoch-selection runs not used: {len(dropped)}")
    return runs, real.set_index("sc")


def units(runs: pd.DataFrame, model: str, sc: str, mix: str, metric: str,
          collapse: bool, notes: dict) -> pd.Series:
    """Μία τιμή ανά εκπαιδευμένο μοντέλο (index = seed). Γενέσεις → μέσος όρος."""
    r = runs[(runs.model == model) & (runs.sc == sc) & (runs.mix == mix)]
    if r.empty or metric not in r:
        return pd.Series(dtype=float)
    s = r.groupby("seed")[metric].mean().dropna()
    if collapse and model in DETERMINISTIC and len(s) > 1:
        spread = float(s.max() - s.min())
        notes.setdefault((model, sc, mix), []).append(spread)
        s = pd.Series([s.mean()], index=[-1])          # -1 = συγχωνευμένο μοντέλο
    return s


# ---------------------------------------------------------------------------
# Στατιστικά
# ---------------------------------------------------------------------------
def boot(x: np.ndarray, B: int, rng: np.random.Generator) -> np.ndarray:
    if len(x) == 0:
        return np.full(B, np.nan)
    if len(x) == 1:
        return np.full(B, x[0])
    return x[rng.integers(0, len(x), size=(B, len(x)))].mean(axis=1)


def ci(b: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    if np.all(np.isnan(b)):
        return np.nan, np.nan
    a = (1 - level) / 2
    return float(np.nanquantile(b, a)), float(np.nanquantile(b, 1 - a))


def t_ci(x: np.ndarray, y: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Welch για n ≥ 2 και στις δύο πλευρές· t ενός δείγματος όταν η μία έχει n = 1
    (σταθερή τιμή, π.χ. GaussianCopula)· NaN αλλιώς."""
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0 or (nx < 2 and ny < 2):
        return np.nan, np.nan
    d = x.mean() - y.mean()
    vx = x.var(ddof=1) / nx if nx > 1 else 0.0
    vy = y.var(ddof=1) / ny if ny > 1 else 0.0
    se = np.sqrt(vx + vy)
    if se == 0:
        return float(d), float(d)
    if nx > 1 and ny > 1:
        df = (vx + vy) ** 2 / (vx ** 2 / (nx - 1) + vy ** 2 / (ny - 1))
    else:
        df = (nx if nx > 1 else ny) - 1
    q = stats.t.ppf(0.5 + level / 2, df)
    return float(d - q * se), float(d + q * se)


def paired_ci(d: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    if len(d) < 2:
        return np.nan, np.nan
    se = d.std(ddof=1) / np.sqrt(len(d))
    if se == 0:
        return float(d.mean()), float(d.mean())
    q = stats.t.ppf(0.5 + level / 2, len(d) - 1)
    return float(d.mean() - q * se), float(d.mean() + q * se)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0 or len(y) == 0:
        return np.nan
    return float(np.sign(x[:, None] - y[None, :]).mean())


def cliffs_label(d: float) -> str:
    if np.isnan(d):
        return ""
    a = abs(d)          # κατώφλια Romano et al. (2006)
    return "negligible" if a < 0.147 else "small" if a < 0.33 else "medium" if a < 0.474 else "large"


def excludes0(lo: float, hi: float) -> bool:
    return not np.isnan(lo) and not (lo <= 0 <= hi)


def winner(diff: float, cis: list, first: str, second: str, direction) -> str:
    cis = [c for c in cis if not np.isnan(c[0])]
    if direction is None or not cis or not all(excludes0(*c) for c in cis):
        return "-"
    return first if (diff > 0) == (direction == "high") else second


def improved(diff: float, direction) -> bool:
    return direction is not None and ((diff > 0) == (direction == "high"))


def worse_than(value: float, ref: float, direction) -> bool:
    """True όταν το C είναι χειρότερο από το D· αλλιώς το «% του χάσματος» δεν έχει νόημα."""
    if direction is None or not np.isfinite(ref):
        return False
    return value > ref if direction == "low" else value < ref


def pct(num: float, den: float) -> float:
    return 100 * num / den if np.isfinite(den) and abs(den) > 1e-12 else np.nan


def max_duplicates() -> dict:
    """(model, mix) → μέγιστο % διπλοτύπων στα seeds, από τα resample_*.json του 11."""
    out = {}
    for f in COND_DIR.glob("resample_*_cond-*.json"):
        mm = NAME_RE.match(f.stem.removeprefix("resample_"))
        if not mm:
            continue
        share = 100 * json.loads(f.read_text(encoding="utf-8")).get("duplicate_share", np.nan)
        key = (mm["model"], mm["mix"])
        out[key] = max(out.get(key, 0.0), share)
    return out


# ---------------------------------------------------------------------------
# Πίνακες κεφαλαίου (markdown, δεκαδική υποδιαστολή)
# ---------------------------------------------------------------------------
def gr(v: float, nd: int = 3, sign: bool = False) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return (f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}").replace(".", ",")


def tables_md(summary, gap, cond, real, models, gens_mode) -> str:
    L = [f"# Πίνακες Επιπέδου 2 / 1b (10b, TabDDPM γενέσεις: {gens_mode})", ""]
    s = summary[(summary.scenario == "C") & (summary.mix == "none")]
    L += ["## Πίνακας 7.2 · Πιστότητα και χρησιμότητα ανά μοντέλο (σενάριο C, London test)",
          "Μέσος [95% bootstrap CI]· n = εκπαιδευμένα μοντέλα.", "",
          "| Μοντέλο | n | " + " | ".join(h for _, h in T72) + " |",
          "|---" * (len(T72) + 2) + "|"]
    for mdl in models:
        row = [LABELS[mdl]]
        n = s[(s.model == mdl)].n_units.max()
        row.append("—" if pd.isna(n) else str(int(n)))
        for met, _ in T72:
            r = s[(s.model == mdl) & (s.metric == met)]
            if r.empty:
                row.append("—")
            elif r.n_units.iat[0] < 2:
                row.append(f"{gr(r['mean'].iat[0])} (n = 1)")
            else:
                row.append(f"{gr(r['mean'].iat[0])} [{gr(r.ci_low.iat[0])}, {gr(r.ci_high.iat[0])}]")
        L.append("| " + " | ".join(row) + " |")
    trtr = [gr(real.loc["D", met]) if "D" in real.index and met.startswith("TSTR") else "—"
            for met, _ in T72]
    L += ["| TRTR (R-D, αναφορά) | — | " + " | ".join(trtr) + " |", ""]

    g = gap[(gap.metric == T73) & (gap.scenario == "C")]
    L += ["## Πίνακας 7.3 · Χάσμα μεταφοράς (C − D) ανά μοντέλο, TSTR R²",
          "Χάσμα ως προς το συνθετικό D του ίδιου μοντέλου (αρνητικό = το C υστερεί).", "",
          "| Μοντέλο | R² στο C | R² στο D | Χάσμα | Bootstrap 95% | Welch 95% |",
          "|---|---|---|---|---|---|"]
    for mdl in models:
        r = g[g.model == mdl]
        if r.empty:
            continue
        r = r.iloc[0]
        L.append(f"| {LABELS[mdl]} | {gr(r.x_mean)} | {gr(r.d_mean)} | {gr(r['diff'], sign=True)} | "
                 f"[{gr(r.ci_low, sign=True)}, {gr(r.ci_high, sign=True)}] | "
                 f"[{gr(r.welch_low, sign=True)}, {gr(r.welch_high, sign=True)}] |")
    if "C" in real.index and "D" in real.index:
        L.append(f"| Πραγματικά (R-C − R-D) | {gr(real.loc['C', T73])} | {gr(real.loc['D', T73])} | "
                 f"{gr(real.loc['C', T73] - real.loc['D', T73], sign=True)} | — | — |")
    L.append("")

    for met, head in T74:
        c = cond[cond.metric == met]
        if c.empty:
            continue
        L += [f"## Πίνακας 7.4 · Μεταβολή {head} με αναδειγματοληψία (cond − χωρίς συνθήκη, C)",
              "Διαφορά [paired t 95%] · % του χάσματος C→D που κλείνει · βελτιωμένα seeds.", "",
              "| Μοντέλο | " + " | ".join(MIXES) + " |", "|---" * (len(MIXES) + 1) + "|"]
        for mdl in models:
            row = [LABELS[mdl]]
            for mix in MIXES:
                r = c[(c.model == mdl) & (c.mix == mix)]
                if r.empty:
                    row.append("—")
                    continue
                r = r.iloc[0]
                txt = f"{gr(r['diff'], sign=True)} [{gr(r.paired_low, sign=True)}, {gr(r.paired_high, sign=True)}]"
                if np.isfinite(r.pct_gap_closed):
                    txt += f" · {gr(r.pct_gap_closed, 0)}%"
                txt += f" · {int(r.n_improved)}/{int(r.n_pairs)}"
                if r.max_dup_pct >= 1:
                    txt += f" · διπλ. {gr(r.max_dup_pct, 1)}%"
                row.append(txt)
            L.append("| " + " | ".join(row) + " |")
        L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
@notify_when_done
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-file", default=str(EVAL_DIR / "metrics.csv"))
    ap.add_argument("--boot", type=int, default=10_000, help="επαναλήψεις bootstrap")
    ap.add_argument("--tabddpm-gens", choices=["1", "mean"], default="1",
                    help="1: μόνο g1 (ίδια βάση με τα άλλα μοντέλα)· mean: μέσος των γενέσεων")
    ap.add_argument("--no-collapse-deterministic", action="store_true",
                    help="να ΜΗΝ μετρά το GaussianCopula ως ένα μοντέλο")
    ap.add_argument("--all-metrics", action="store_true")
    args = ap.parse_args()
    collapse = not args.no_collapse_deterministic

    runs, real = load(Path(args.metrics_file), args.tabddpm_gens)
    if runs.empty:
        raise SystemExit("No Level 2 / 1b datasets in metrics.csv")

    models = [m for m in MODELS if m in set(runs.model)]
    print(f"Datasets used: {len(runs)}  (TabDDPM generations: {args.tabddpm_gens})")
    inv = runs.groupby(["model", "mix", "sc"]).seed.nunique().unstack("sc").fillna(0).astype(int)
    print(inv.to_string())
    missing = [f"{m} {sc}" for m in models for sc in SCENARIOS
               if runs[(runs.model == m) & (runs.sc == sc) & (runs.mix == "none")].empty]
    if missing:
        print(f"Missing (no-condition): {', '.join(missing)}")

    metrics = METRICS
    if args.all_metrics:
        known = {m for m, _, _ in METRICS}
        skip = {"rows", "seed", "gen", "ep"} | {c for c in runs.columns if c.endswith("_std")}
        metrics = METRICS + [(c, c, None) for c in runs.select_dtypes("number").columns
                             if c not in known and c not in skip]
    metrics = [m for m in metrics if m[0] in runs.columns]

    dups = max_duplicates()
    notes: dict = {}
    summary, contr, gap, cond = [], [], [], []
    for k, (metric, label, direction) in enumerate(metrics):
        rng = np.random.default_rng(SAMPLING_SEED + k)
        U = {(m, sc, "none"): units(runs, m, sc, "none", metric, collapse, notes)
             for m in models for sc in SCENARIOS}
        U.update({(m, "C", mix): units(runs, m, "C", mix, metric, collapse, notes)
                  for m in models for mix in MIXES})
        U = {key: v for key, v in U.items() if len(v)}
        Bs = {key: boot(v.to_numpy(), args.boot, rng) for key, v in U.items()}
        base = dict(metric=metric, label=label, better=direction or "")

        # 1. περίληψη
        for (m, sc, mix), v in U.items():
            lo, hi = ci(Bs[(m, sc, mix)])
            r_val = real.loc[sc, metric] if sc in real.index and metric in real else np.nan
            summary.append({**base, "model": m, "scenario": sc, "mix": mix, "n_units": len(v),
                            "mean": v.mean(), "ci_low": lo, "ci_high": hi,
                            "sd_models": v.std(ddof=1) if len(v) > 1 else np.nan,
                            "real": r_val, "delta": v.mean() - r_val})

        # 2. ζεύγη μοντέλων ανά σενάριο (χωρίς συνθήκη)
        for sc in SCENARIOS:
            for a, b in combinations(models, 2):
                ka, kb = (a, sc, "none"), (b, sc, "none")
                if ka not in U or kb not in U:
                    continue
                x, y = U[ka].to_numpy(), U[kb].to_numpy()
                diff = x.mean() - y.mean()
                lo, hi = ci(Bs[ka] - Bs[kb])
                wl, wh = t_ci(x, y)
                dlt = cliffs_delta(x, y)
                contr.append({**base, "scenario": sc, "primary": sc == "C",
                              "contrast": f"{a}-{b}", "n_first": len(x), "n_second": len(y),
                              "first_mean": x.mean(), "second_mean": y.mean(), "diff": diff,
                              "ci_low": lo, "ci_high": hi, "welch_low": wl, "welch_high": wh,
                              "ci_excludes_0": excludes0(lo, hi),
                              "welch_excludes_0": excludes0(wl, wh),
                              "cliffs_delta": dlt, "cliffs_size": cliffs_label(dlt),
                              "winner": winner(diff, [(lo, hi), (wl, wh)], a, b, direction)})

        # 3. χάσμα μεταφοράς ανά μοντέλο (X − D, ως προς το συνθετικό D του μοντέλου)
        for m in models:
            kd = (m, "D", "none")
            if kd not in U:
                continue
            for sc in ["A", "B", "C"]:
                kx = (m, sc, "none")
                if kx not in U:
                    continue
                x, d = U[kx].to_numpy(), U[kd].to_numpy()
                lo, hi = ci(Bs[kx] - Bs[kd])
                wl, wh = t_ci(x, d)
                rg = (real.loc[sc, metric] - real.loc["D", metric]
                      if sc in real.index and "D" in real.index else np.nan)
                gap.append({**base, "kind": "model gap", "model": m, "scenario": sc,
                            "x_mean": x.mean(), "d_mean": d.mean(), "diff": x.mean() - d.mean(),
                            "ci_low": lo, "ci_high": hi, "welch_low": wl, "welch_high": wh,
                            "stable": excludes0(lo, hi) and excludes0(wl, wh), "real_gap": rg,
                            "d_minus_real_d": d.mean() - real.loc["D", metric]
                            if "D" in real.index else np.nan})
        # διαφορά χασμάτων μεταξύ μοντέλων στο C
        for a, b in combinations(models, 2):
            ks = [(a, "C", "none"), (a, "D", "none"), (b, "C", "none"), (b, "D", "none")]
            if not all(k_ in U for k_ in ks):
                continue
            ba = Bs[ks[0]] - Bs[ks[1]]
            bb = Bs[ks[2]] - Bs[ks[3]]
            ga = U[ks[0]].mean() - U[ks[1]].mean()
            gb = U[ks[2]].mean() - U[ks[3]].mean()
            lo, hi = ci(ba - bb)
            gap.append({**base, "kind": "gap difference", "model": f"{a}-{b}", "scenario": "C",
                        "x_mean": ga, "d_mean": gb, "diff": ga - gb, "ci_low": lo, "ci_high": hi,
                        "welch_low": np.nan, "welch_high": np.nan,
                        "stable": excludes0(lo, hi), "real_gap": np.nan,
                        "d_minus_real_d": np.nan})

        # 4. Επίπεδο 1b: ζευγαρωτά ανά seed, cond − χωρίς συνθήκη (C)
        for m in models:
            k0 = (m, "C", "none")
            if k0 not in U:
                continue
            d_ref = U[(m, "D", "none")].mean() if (m, "D", "none") in U else np.nan
            for mix in MIXES:
                kc = (m, "C", mix)
                if kc not in U:
                    continue
                pair = pd.concat([U[k0].rename("none"), U[kc].rename("cond")], axis=1).dropna()
                if pair.empty:
                    continue
                d = (pair["cond"] - pair["none"]).to_numpy()
                lo, hi = ci(boot(d, args.boot, rng))
                pl, ph = paired_ci(d)
                c0 = pair["none"].mean()
                cond.append({**base, "model": m, "mix": mix, "zero_shot": mix != "oracle",
                             "n_pairs": len(d), "none_mean": c0, "cond_mean": pair["cond"].mean(),
                             "diff": d.mean(), "boot_low": lo, "boot_high": hi,
                             "paired_low": pl, "paired_high": ph,
                             "stable": excludes0(lo, hi) and (np.isnan(pl) or excludes0(pl, ph)),
                             "n_improved": int(sum(improved(v, direction) for v in d)),
                             "d_mean": d_ref,
                             "pct_gap_closed": (pct(d.mean(), d_ref - c0)
                                                if worse_than(c0, d_ref, direction) else np.nan),
                             "max_dup_pct": dups.get((m, mix), np.nan)})

    summary, contr, gap, cond = map(pd.DataFrame, (summary, contr, gap, cond))
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(EVAL_DIR / "level2_summary.csv", index=False)
    contr.to_csv(EVAL_DIR / "level2_model_contrasts.csv", index=False)
    gap.to_csv(EVAL_DIR / "level2_transfer_gap.csv", index=False)
    cond.to_csv(EVAL_DIR / "level1b_conditioning.csv", index=False)
    md = tables_md(summary, gap, cond, real, models, args.tabddpm_gens) if len(summary) else ""
    (EVAL_DIR / "level2_tables.md").write_text(md, encoding="utf-8")

    # ---------------- εκτύπωση ----------------
    pd.set_option("display.width", 200)
    if notes:
        worst = max(max(v) for v in notes.values())
        print(f"\nGaussianCopula counted as ONE model (deterministic). "
              f"Max spread across its 3 evaluations: {worst:.2e}"
              + ("  (identical)" if worst < 1e-9 else "  (NOT identical: check, or use "
                 "--no-collapse-deterministic)"))

    if len(contr):
        print("\n===== Scenario C: models [bootstrap CI] =====")
        for metric, label, direction in metrics:
            s = summary[(summary.metric == metric) & (summary.scenario == "C") & (summary.mix == "none")]
            if s.empty:
                continue
            arrow = {"low": "lower is better", "high": "higher is better"}.get(direction, "descriptive")
            print(f"\n{label} ({arrow})")
            for _, r in s.iterrows():
                print(f"  {r.model:15s} n={r.n_units}  {r['mean']:.4f} [{r.ci_low:.4f}, {r.ci_high:.4f}]"
                      f"  real C {r.real:.4f}")
            for _, r in contr[(contr.metric == metric) & contr.primary].iterrows():
                print(f"    {r.contrast:28s} {r['diff']:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]"
                      f" | Welch [{r.welch_low:+.4f}, {r.welch_high:+.4f}]"
                      f" | d {r.cliffs_delta:+.2f} ({r.cliffs_size}) | {r.winner}")

    if len(gap):
        g = gap[(gap.kind == "model gap") & (gap.scenario == "C")]
        print("\n===== Transfer gap C - D per model (own synthetic D) =====")
        for metric, label, _ in metrics:
            gg = g[g.metric == metric]
            if gg.empty:
                continue
            print(f"\n{label}   real R-C - R-D: {gg.real_gap.iat[0]:+.4f}")
            for _, r in gg.iterrows():
                print(f"  {r.model:15s} {r['diff']:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]"
                      f" | Welch [{r.welch_low:+.4f}, {r.welch_high:+.4f}]"
                      f" | D - R-D {r.d_minus_real_d:+.4f}")

    if len(cond):
        print("\n===== Level 1b: cond - no condition (scenario C, paired by seed) =====")
        for metric, label, _ in metrics:
            c = cond[cond.metric == metric]
            if c.empty:
                continue
            print(f"\n{label}")
            for _, r in c.iterrows():
                p = "" if np.isnan(r.pct_gap_closed) else f" | {r.pct_gap_closed:+.0f}% of gap"
                dup = "" if not (r.max_dup_pct >= 1) else f" | dup {r.max_dup_pct:.1f}%"
                print(f"  {r.model:15s} {r.mix:9s} {r['diff']:+.4f} "
                      f"[{r.paired_low:+.4f}, {r.paired_high:+.4f}] | improved "
                      f"{r.n_improved}/{r.n_pairs}{p}{dup}")

    print(f"\nSaved level2_summary.csv, level2_model_contrasts.csv, level2_transfer_gap.csv, "
          f"level1b_conditioning.csv, level2_tables.md in {EVAL_DIR}")


if __name__ == "__main__":
    main()
