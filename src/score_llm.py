"""Aggregate local-LLM runs (results/preds/llmlocal_*.parquet) into:
  results/llm_local.csv       metrics per (task, model, strategy)
  results/cascade_local.csv   simulated ML -> LLM cascade on the same items, per task and strategy
  results/ml_on_subset.csv    ML metrics restricted to the LLM-evaluated items, for a like-for-like comparison
"""
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_ml import evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"
PRED = RES / "preds"

# fast-path model used for the cascade, per task (best AUPRC in the ML runs)
FAST = {"A": ("tfidf", "logreg"), "B": ("tfidf", "logreg"), "C": ("tfidf", "svm")}


def llm_score(df):
    """A soft score for ranking: confidence toward 'unsafe'."""
    conf = df.confidence.fillna(0.5).clip(0, 1).values
    # unsafe verdicts land in [0.5, 1], safe verdicts strictly below 0.5, so a 0.5 threshold reproduces the hard label
    return np.where(df.pred.values == 1, 0.5 + conf / 2, 0.5 - 1e-6 - conf / 2)


def positions_in_test(task, orig_index):
    te = pd.read_parquet(DATA / f"{task}_test.parquet")
    pos = te.index.get_indexer(orig_index)
    assert (pos >= 0).all(), "LLM eval items not found in the test split"
    return pos, te


def cascade_sweep(p_ml, llm_pred, y):
    rows = []
    for half in np.linspace(0, 0.5, 26):
        low, high = 0.5 - half, 0.5 + half
        unc = (p_ml >= low) & (p_ml <= high) if half > 0 else np.zeros_like(p_ml, bool)
        final = np.where(unc, llm_pred, (p_ml >= 0.5).astype(int))
        tp = int(((final == 1) & (y == 1)).sum())
        rows.append({"band_width": round(2 * half, 2), "escalated_pct": round(100 * unc.mean(), 1),
                     "recall_unsafe": round(tp / max(1, int((y == 1).sum())), 4),
                     "precision": round(tp / max(1, int((final == 1).sum())), 4),
                     "accuracy": round(float((final == y).mean()), 4)})
    return rows


def main():
    files = sorted(PRED.glob("llmlocal_*.parquet"))
    metrics, cascade, ml_sub = [], [], []
    for f in files:
        m = re.match(r"llmlocal_([ABC])_(.+)_(zero_shot|few_shot|cot|self_consistency)\.parquet", f.name)
        if not m:
            continue
        task, model, strategy = m.groups()
        df = pd.read_parquet(f)
        if df.empty:
            continue
        y = df.label_true.values.astype(int)
        p = llm_score(df)
        row = evaluate(y, p)
        row.update(task=task, model=model, strategy=strategy, n=len(df), n_unsafe=int(y.sum()),
                   parse_error_rate=round(float(df.parse_error.mean()), 4),
                   truncated_rate=round(float(df.truncated.mean()), 4),
                   p50_s=round(float(df.latency_s.median()), 2), p95_s=round(float(df.latency_s.quantile(0.95)), 2),
                   mean_s=round(float(df.latency_s.mean()), 2),
                   items_per_s=round(float(1 / df.latency_s.mean()), 3),
                   mean_in_tok=round(float(df.in_tok.fillna(0).mean()), 0), mean_out_tok=round(float(df.out_tok.fillna(0).mean()), 1),
                   cpu_s_per_1k=round(float(df.latency_s.mean() * 1000), 0),
                   think_chars_mean=round(float(df.think_chars.mean()), 0) if "think_chars" in df else 0,
                   think_budget_hit_rate=round(float((df.done_reason == "length").mean()), 4) if "done_reason" in df else 0.0)
        # the LLM's hard labels at threshold 0.5 on the soft score equal its stated label
        metrics.append(row)

        # like-for-like ML numbers and cascade on the same items
        feat, name = FAST[task]
        pred_file = PRED / f"{task}_{feat}_{name}.npy"
        if pred_file.exists():
            pos, te = positions_in_test(task, df.orig_index.values)
            p_ml = np.load(pred_file)[pos]
            assert (te.label.values[pos] == y).all()
            mrow = evaluate(y, p_ml)
            mrow.update(task=task, features=feat, model=name, n=len(df), compared_with=f"{model}/{strategy}")
            ml_sub.append(mrow)
            for c in cascade_sweep(p_ml, df.pred.values.astype(int), y):
                c.update(task=task, fast_model=f"{feat}/{name}", llm_model=model, strategy=strategy,
                         llm_p50_s=row["p50_s"], llm_only_recall=row["recall_unsafe"], llm_only_precision=row["precision"])
                cascade.append(c)

    pd.DataFrame(metrics).to_csv(RES / "llm_local.csv", index=False)
    pd.DataFrame(cascade).to_csv(RES / "cascade_local.csv", index=False)
    pd.DataFrame(ml_sub).to_csv(RES / "ml_on_subset.csv", index=False)
    if metrics:
        cols = ["task", "model", "strategy", "n", "recall_unsafe", "precision", "f1", "auprc", "p50_s", "parse_error_rate"]
        print(pd.DataFrame(metrics)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
