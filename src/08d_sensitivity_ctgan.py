"""
08d_sensitivity_ctgan.py

Έλεγχος ευαισθησίας υπερπαραμέτρων του CTGAN (απόφαση 3/12). Στο Επίπεδο 2 το TabDDPM
ξεπέρασε σταθερά το CTGAN (TSTR R² 0,403 έναντι 0,357, σενάριο C). Ερώτημα: κλείνει η
διαφορά αν το CTGAN δεν τρέξει με τις προεπιλογές του SDV; Δεν είναι πλήρης ρύθμιση
υπερπαραμέτρων, μόνο 3 εναλλακτικές ρυθμίσεις γύρω από την προεπιλογή.

Σχεδιασμός:
  * Σενάριο C, seed 42, 50 εποχές (όπως το Επίπεδο 2), 200.000 γραμμές, ίδια
    μετεπεξεργασία με το 08c (κοινές συναρτήσεις από εκεί).
  * hp0 = η προεπιλογή του Επιπέδου 2: το υπάρχον ctgan_C_e50_s42_g1 (δεν ξανατρέχει).
    hp1 = μεγαλύτερο δίκτυο: generator/discriminator 512×512 (αντί 256×256)
    hp2 = μεγαλύτερη παρτίδα, μικρότερο learning rate: batch 1000, lr 1e-4 (αντί 500, 2e-4)
    hp3 = περισσότερα βήματα discriminator: 5 ανά βήμα generator (αντί 1)
  * Επιλογή στο London VALIDATION (09 --reference val, κριτήριο TSTR R²), ώστε το
    κλειδωμένο test να μη χρησιμοποιείται για επιλογή. Η καλύτερη ρύθμιση αναφέρεται
    μετά στο test, δίπλα στο TabDDPM.

Ονόματα: ctgan_C_e50_hp{1,2,3}_s42_g1. Δεν ταιριάζουν στο μοτίβο του 10b, άρα δεν
μπαίνουν στις κύριες συγκρίσεις του Επιπέδου 2.

Χρήση:
  python src/08d_sensitivity_ctgan.py train              # Colab (κελί 9), ~3 ώρες συνολικά (hp3 το πιο αργό)
  python src/08d_sensitivity_ctgan.py train --dry-run
  python src/08d_sensitivity_ctgan.py report             # τοπικά, μετά το 09 (val και test)

Τοπικά, μετά τη λήψη των 3 parquet:
  python src/09_evaluate.py --reference val --synthetic "data/synthetic/ctgan_C_e50_hp*_s42_g1.parquet"
  python src/09_evaluate.py --synthetic "data/synthetic/ctgan_C_e50_hp*_s42_g1.parquet"
  python src/08d_sensitivity_ctgan.py report

Έξοδοι:
  data/synthetic/ctgan_C_e50_hp{k}_s42_g1.parquet · models/ctgan_C_e50_hp{k}_s42.pkl
  artifacts/training/ctgan_C_e50_hp{k}_s42.json
  artifacts/evaluation/sensitivity_ctgan.csv (report)
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import time
from pathlib import Path

import pandas as pd

from config import SAMPLING_SEED
from model_io import add_derived, load_schema, load_table

l2 = importlib.import_module("08c_train_level2")          # κοινές συναρτήσεις του Επιπέδου 2

SCENARIO = "C"
SEED = SAMPLING_SEED
EPOCHS = l2.EPOCHS["ctgan"]                               # 50
EVAL_DIR = Path("artifacts/evaluation")

# Προεπιλογές SDV 2.2 για το CTGAN: embedding 128, generator/discriminator (256, 256),
# lr 2e-4 και για τα δύο, discriminator_steps 1, batch 500, pac 10.
CONFIGS = {
    "hp0": dict(note="προεπιλογή SDV (Επίπεδο 2)"),
    "hp1": dict(note="δίκτυο 512x512",
                generator_dim=(512, 512), discriminator_dim=(512, 512)),
    "hp2": dict(note="batch 1000, lr 1e-4",
                batch_size=1000, generator_lr=1e-4, discriminator_lr=1e-4),
    "hp3": dict(note="5 βήματα discriminator",
                discriminator_steps=5),
}
REPORT_METRICS = [("TSTR_R2", "high"), ("detection_AUC_nocal", "low"), ("mean_TVD_cat", "low"),
                  ("assoc_frobenius", "low"), ("TSTR_bike_AUC", "high"), ("pct_round_trip", None)]


def tag_of(hp: str) -> str:
    return f"ctgan_{SCENARIO}_e{EPOCHS}_s{SEED}" if hp == "hp0" else f"ctgan_{SCENARIO}_e{EPOCHS}_{hp}_s{SEED}"


def make(cfg: dict, metadata):
    from sdv.single_table import CTGANSynthesizer

    kw = {k: v for k, v in cfg.items() if k != "note"}
    kw.setdefault("batch_size", l2.BATCH)
    return CTGANSynthesizer(metadata, epochs=EPOCHS, enable_gpu=True,
                            enforce_min_max_values=False, enforce_rounding=False, **kw)


def train_one(hp: str, train: pd.DataFrame, schema: dict, metadata) -> None:
    cfg = CONFIGS[hp]
    tag = tag_of(hp)
    out = l2.SYNTHETIC_DIR / f"{tag}_g1.parquet"
    if out.exists() and (l2.MODELS_DIR / f"{tag}.pkl").exists():
        print(f"{out.name}: υπάρχει ήδη, παραλείπεται")
        return

    print(f"\n===== CTGAN {hp}: {cfg['note']} | scenario {SCENARIO} | {EPOCHS} epochs | seed {SEED} =====",
          flush=True)
    synth = make(cfg, metadata)
    l2.set_seed(SEED)
    t0 = time.time()
    synth.fit({l2.TABLE: train})
    t_fit = time.time() - t0
    synth.save(str(l2.MODELS_DIR / f"{tag}.pkl"))
    batch = cfg.get("batch_size", l2.BATCH)
    steps = EPOCHS * math.ceil(len(train) / batch)
    print(f"Training: {t_fit / 60:.1f} min, {steps:,} steps", flush=True)

    l2.set_seed(1)
    t0 = time.time()
    syn = synth.sample(num_rows=l2.N_SYNTH)
    syn = syn[l2.TABLE] if isinstance(syn, dict) else syn
    t_gen = time.time() - t0
    cols = list(schema["categorical"]) + schema["continuous"]
    syn = add_derived(l2.to_schema_types(syn[cols], schema))
    syn.to_parquet(out, index=False)
    print(f"Generation: {len(syn):,} rows in {t_gen / 60:.1f} min -> {out}", flush=True)
    print(f"  synthetic round trip {100 * syn.round_trip.mean():4.1f}% | "
          f"e-bike {100 * (syn.rideable_type == 'electric_bike').mean():5.1f}%")

    import sdv
    log = {"model": "ctgan", "config": hp, **{k: v for k, v in cfg.items()},
           "scenario": SCENARIO, "epochs": EPOCHS, "steps": steps, "batch_size": batch,
           "seed": SEED, "gen_seed": 1, "train_rows": len(train), "sdv": sdv.__version__,
           "fit_minutes": round(t_fit / 60, 2), "gen_minutes": round(t_gen / 60, 2),
           "file": out.name, "loss": l2.loss_table(synth)}
    (l2.TRAIN_LOG_DIR / f"{tag}.json").write_text(json.dumps(log, indent=1, default=str),
                                                  encoding="utf-8")


def cmd_train(args) -> None:
    hps = [h for h in args.configs if h != "hp0"]
    for d in (l2.SYNTHETIC_DIR, l2.MODELS_DIR, l2.TRAIN_LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    print("Ρυθμίσεις:", ", ".join(f"{h} ({CONFIGS[h]['note']}) -> {tag_of(h)}" for h in hps))
    if args.dry_run:
        return
    schema = load_schema()
    cols = list(schema["categorical"]) + schema["continuous"]
    train = l2.to_schema_types(load_table(f"{SCENARIO}_train")[cols], schema)
    metadata = l2.build_metadata(schema)
    t0 = time.time()
    for h in hps:
        train_one(h, train, schema, metadata)
    print(f"\nΤέλος σε {(time.time() - t0) / 60:.0f} λεπτά")


def cmd_report(args) -> None:
    rows = []
    for ref, fname in [("val", "metrics_val.csv"), ("test", "metrics.csv")]:
        path = EVAL_DIR / fname
        if not path.exists():
            print(f"Λείπει το {path}")
            continue
        m = pd.read_csv(path).set_index("dataset")
        for h in CONFIGS:
            name = f"{tag_of(h)}_g1"
            if name in m.index:
                rows.append({"reference": ref, "config": h, "note": CONFIGS[h]["note"],
                             **{k: m.at[name, k] for k, _ in REPORT_METRICS if k in m}})
        if ref == "test":
            # αναφορά: TabDDPM C seed 42 (g1) και πραγματικά R-C
            for name, label in [(f"tabddpm_{SCENARIO}_s{SEED}_g1", "TabDDPM s42"), ("R-C", "R-C (real)")]:
                if name in m.index:
                    rows.append({"reference": ref, "config": label, "note": "αναφορά",
                                 **{k: m.at[name, k] for k, _ in REPORT_METRICS if k in m}})
    if not rows:
        raise SystemExit("Τίποτα για αναφορά· τρέξε πρώτα το 09 (--reference val και test).")
    rep = pd.DataFrame(rows)
    rep.to_csv(EVAL_DIR / "sensitivity_ctgan.csv", index=False)
    pd.set_option("display.width", 200)
    print(rep.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    val = rep[(rep.reference == "val") & rep.config.str.startswith("hp")]
    if len(val) > 1:
        best = val.sort_values("TSTR_R2", ascending=False).iloc[0]
        print(f"\nΚαλύτερη στο validation (TSTR R²): {best.config} ({best.note}), "
              f"R² {best.TSTR_R2:.4f}")
        test = rep[(rep.reference == "test")].set_index("config")
        if best.config in test.index and "TabDDPM s42" in test.index:
            d = test.at[best.config, "TSTR_R2"] - test.at["TabDDPM s42", "TSTR_R2"]
            d0 = test.at["hp0", "TSTR_R2"] - test.at["TabDDPM s42", "TSTR_R2"] if "hp0" in test.index else float("nan")
            print(f"Test: {best.config} − TabDDPM = {d:+.4f} (προεπιλογή hp0: {d0:+.4f})")
    print(f"\nSaved {EVAL_DIR / 'sensitivity_ctgan.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    t.add_argument("--dry-run", action="store_true")
    sub.add_parser("report")
    args = ap.parse_args()
    cmd_train(args) if args.cmd == "train" else cmd_report(args)


if __name__ == "__main__":
    main()
