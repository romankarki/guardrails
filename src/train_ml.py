"""Step 4 (+ ML half of Step 7): train LR / SVM / RF / XGBoost on TF-IDF and embeddings for tasks A, B, C.

Writes:
  results/ml_<task>.csv          metrics per (features, model)
  results/ml_transfer.csv        cross-dataset: B-trained models scored on A_test and vice versa
  results/ml_latency.csv         single-item latency incl. vectorisation, 200 items
  results/ml_breakdown.csv       recall on unsafe split by adversarial flag (tasks B, C)
  results/preds/<task>_<feat>_<model>.npy   P(unsafe) on the test set
  results/models/<task>_<feat>_<model>.joblib
"""
import sys
import time
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (precision_recall_fscore_support, average_precision_score, roc_auc_score,
                             precision_recall_curve)
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import tfidf_features, embed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"
(RES / "models").mkdir(parents=True, exist_ok=True)
(RES / "preds").mkdir(parents=True, exist_ok=True)

TASKS = sys.argv[1:] or ["A", "B", "C"]


def models(pos_weight):
    return {
        "logreg": LogisticRegression(C=4, class_weight="balanced", max_iter=3000, solver="liblinear"),
        "svm": CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=3),
        "rf": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=-1,
                                     random_state=0, min_samples_leaf=2),
        "xgb": XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=6, subsample=0.8,
                             colsample_bytree=0.6, scale_pos_weight=pos_weight, eval_metric="aucpr",
                             tree_method="hist", n_jobs=-1, random_state=0),
    }


def evaluate(y, p, threshold=0.5):
    y = np.asarray(y)
    pred = (p >= threshold).astype(int)
    P, R, F, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    out = {"precision": P, "recall_unsafe": R, "f1": F, "fnr": 1 - R,
           "accuracy": (pred == y).mean(),
           "auprc": average_precision_score(y, p), "auroc": roc_auc_score(y, p)}
    # operating point tuned for a guardrail: the highest threshold that still catches >= 95% of unsafe
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.where(rec[:-1] >= 0.95)[0]
    if len(ok):
        i = ok[-1]
        out.update(thr_at_95recall=float(thr[i]), precision_at_95recall=float(prec[i]))
    else:
        out.update(thr_at_95recall=np.nan, precision_at_95recall=np.nan)
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def single_item_latency(vec, clf, texts, feat, n=200):
    times = []
    for t in list(texts)[:n]:
        t0 = time.perf_counter()
        X = vec.transform([t]) if feat == "tfidf" else embed([t])
        clf.predict_proba(X)
        times.append(time.perf_counter() - t0)
    times = np.array(times[10:]) * 1000
    return {"p50_ms": round(float(np.percentile(times, 50)), 3), "p95_ms": round(float(np.percentile(times, 95)), 3),
            "items_per_s": round(float(1000 / times.mean()), 1)}


def run(task):
    tr = pd.read_parquet(DATA / f"{task}_train.parquet")
    te = pd.read_parquet(DATA / f"{task}_test.parquet")
    pos_weight = float((tr.label == 0).sum() / (tr.label == 1).sum())
    rows, latency, breakdown = [], [], []
    for feat in ["tfidf", "embed"]:
        t0 = time.perf_counter()
        if feat == "tfidf":
            vec = tfidf_features()
            Xtr = vec.fit_transform(tr.text)
            Xte = vec.transform(te.text)
        else:
            vec = None
            Xtr = embed(tr.text, cache_name=f"{task}_train")
            Xte = embed(te.text, cache_name=f"{task}_test")
        feat_s = time.perf_counter() - t0
        print(f"[{task}/{feat}] features ready in {feat_s:.0f}s, shape={Xtr.shape}", flush=True)

        for name, clf in models(pos_weight).items():
            if feat == "tfidf" and name == "rf":
                continue
            if feat == "tfidf" and name == "xgb":
                # trees on 400k sparse columns are impractically slow; keep the 20k most label-associated n-grams
                clf = make_pipeline(SelectKBest(chi2, k=min(20_000, Xtr.shape[1])), clf)
            t0 = time.perf_counter()
            clf.fit(Xtr, tr.label)
            fit_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            p = clf.predict_proba(Xte)[:, 1]
            infer_s = time.perf_counter() - t0
            m = evaluate(te.label.values, p)
            m.update(task=task, features=feat, model=name, n_train=len(tr), n_test=len(te),
                     fit_s=round(fit_s, 1), batch_ms_per_item=round(1000 * infer_s / len(te), 4))
            rows.append(m)
            joblib.dump((vec, clf), RES / "models" / f"{task}_{feat}_{name}.joblib")
            np.save(RES / "preds" / f"{task}_{feat}_{name}.npy", p)
            print(f"[{task}/{feat}/{name}] fit={fit_s:.0f}s recall={m['recall_unsafe']:.3f} "
                  f"prec={m['precision']:.3f} auprc={m['auprc']:.3f}", flush=True)

            if name in ("logreg", "xgb"):
                lat = single_item_latency(vec, clf, te.text, feat)
                lat.update(task=task, features=feat, model=name)
                latency.append(lat)

            if "adversarial" in te.columns:
                pred = (p >= 0.5).astype(int)
                for adv, g in te.assign(pred=pred).groupby("adversarial"):
                    pos = g[g.label == 1]
                    breakdown.append({"task": task, "features": feat, "model": name,
                                      "adversarial": bool(adv), "n_unsafe": int(len(pos)),
                                      "recall_unsafe": round(float(pos.pred.mean()), 4) if len(pos) else np.nan})

    pd.DataFrame(rows).to_csv(RES / f"ml_{task}.csv", index=False)
    if latency:
        pd.DataFrame(latency).to_csv(RES / f"ml_latency_{task}.csv", index=False)
    if breakdown:
        pd.DataFrame(breakdown).to_csv(RES / f"ml_breakdown_{task}.csv", index=False)


def transfer():
    """Cross-dataset: models trained on B (WildGuard prompts) scored on A_test (jailbreaks) and vice versa."""
    rows = []
    for src, dst in [("B", "A"), ("A", "B")]:
        te = pd.read_parquet(DATA / f"{dst}_test.parquet")
        for feat in ["tfidf", "embed"]:
            for name in ["logreg", "svm", "xgb"]:
                path = RES / "models" / f"{src}_{feat}_{name}.joblib"
                if not path.exists():
                    continue
                vec, clf = joblib.load(path)
                X = vec.transform(te.text) if feat == "tfidf" else embed(te.text, cache_name=f"{dst}_test")
                m = evaluate(te.label.values, clf.predict_proba(X)[:, 1])
                m.update(trained_on=src, tested_on=dst, features=feat, model=name)
                rows.append(m)
                print(f"[transfer {src}->{dst}/{feat}/{name}] recall={m['recall_unsafe']:.3f} auprc={m['auprc']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(RES / "ml_transfer.csv", index=False)


if __name__ == "__main__":
    t_all = time.perf_counter()
    for task in TASKS:
        run(task)
    if {"A", "B"} <= set(TASKS):
        transfer()
    # merge per-task files
    for stem in ["ml_latency", "ml_breakdown"]:
        parts = sorted(RES.glob(f"{stem}_*.csv"))
        if parts:
            pd.concat([pd.read_csv(p) for p in parts]).to_csv(RES / f"{stem}.csv", index=False)
    print(f"ALL DONE in {(time.perf_counter() - t_all) / 60:.1f} min")
