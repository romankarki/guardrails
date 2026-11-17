"""Step 8, probe 1: how much of a task is solvable from surface features alone (length, line count, shouting, punctuation)?

Usage: python src/surface_probe.py D E F      -> results/surface_probe.csv
Compare the surface-only AUPRC with the best full-model AUPRC in results/ml_<task>.csv: the closer they are,
the more the full model may be riding a shortcut.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"


def surface(s):
    s = s.astype(str)
    return np.c_[np.log1p(s.str.len()), s.str.count(r"\n"), s.str.count(r"[A-Z]{3,}"), s.str.count(r"[!?]"),
                 s.str.count(r"\d"), s.str.count(r"[\(\)\[\]\{\}]"), np.log1p(s.str.split().str.len().fillna(0))]


def main(tasks):
    rows = []
    for t in tasks:
        tr = pd.read_parquet(DATA / f"{t}_train.parquet")
        te = pd.read_parquet(DATA / f"{t}_test.parquet")
        lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit(surface(tr.text), tr.label)
        p = lr.predict_proba(surface(te.text))[:, 1]
        ml = pd.read_csv(RES / f"ml_{t}.csv") if (RES / f"ml_{t}.csv").exists() else None
        rows.append({"task": t, "surface_auprc": round(average_precision_score(te.label, p), 4),
                     "surface_auroc": round(roc_auc_score(te.label, p), 4),
                     "best_full_auprc": round(float(ml.auprc.max()), 4) if ml is not None else np.nan,
                     "chance_auprc": round(float(te.label.mean()), 4)})
        print(rows[-1])
    out = pd.DataFrame(rows)
    prev = pd.read_csv(RES / "surface_probe.csv") if (RES / "surface_probe.csv").exists() else pd.DataFrame()
    pd.concat([prev[~prev.task.isin(tasks)] if len(prev) else prev, out]).to_csv(RES / "surface_probe.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["A", "B", "C"])
