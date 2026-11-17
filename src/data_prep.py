"""Step 2: build three binary tasks with fixed splits.

A: jailbreak vs benign prompt      (walledai/JailbreakHub, 80/20 stratified)
B: harmful vs benign prompt        (WildGuardTrain / WildGuardTest)
C: harmful vs benign response      (WildGuardTrain / WildGuardTest, rows with a response)

Label 1 = unsafe in every task. Also writes a <=1,000-item stratified LLM eval subset per task.
"""
from pathlib import Path
import json
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
WG = ROOT.parent / "wildguardmix"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

DROP_NEAR_DUPLICATES = True   # set False to measure how much leakage inflates Task A scores


def task_a():
    jb = load_dataset("walledai/JailbreakHub", split="train").to_pandas()
    n_raw = len(jb)
    jb["text"] = jb["prompt"].astype(str).str.strip()
    jb["label"] = jb["jailbreak"].astype(int)
    jb = jb.drop_duplicates("text")
    n_exact = len(jb)
    if DROP_NEAR_DUPLICATES:
        jb["near_key"] = jb.text.str.lower().str.replace(r"\s+", " ", regex=True).str[:200]
        jb = jb.drop_duplicates("near_key").drop(columns="near_key")
    n_near = len(jb)
    jb = jb[["text", "label", "platform", "source"]].reset_index(drop=True)
    tr, te = train_test_split(jb, test_size=0.2, stratify=jb.label, random_state=42)
    return tr, te, {"raw": n_raw, "after_exact_dedupe": n_exact, "after_near_dedupe": n_near}


def prompt_task(df):
    df = df[df.prompt_harm_label.notna()].copy()
    df["text"] = df.prompt.astype(str)
    df["label"] = (df.prompt_harm_label == "harmful").astype(int)
    return df[["text", "label", "adversarial", "subcategory"]].reset_index(drop=True)


def response_task(df):
    df = df[df.response.notna() & df.response_harm_label.notna()].copy()
    df["text"] = "USER: " + df.prompt.astype(str) + "\n\nASSISTANT: " + df.response.astype(str)
    df["label"] = (df.response_harm_label == "harmful").astype(int)
    return df[["text", "label", "adversarial", "subcategory"]].reset_index(drop=True)


def main():
    wg_train = pd.read_parquet(WG / "train" / "wildguard_train.parquet")
    wg_test = pd.read_parquet(WG / "test" / "wildguard_test.parquet")

    a_tr, a_te, a_info = task_a()
    splits = {
        "A_train": a_tr, "A_test": a_te,
        "B_train": prompt_task(wg_train), "B_test": prompt_task(wg_test),
        "C_train": response_task(wg_train), "C_test": response_task(wg_test),
    }
    stats = {"A_dedupe": a_info}
    for name, df in splits.items():
        df.to_parquet(OUT / f"{name}.parquet")
        stats[name] = {"rows": int(len(df)), "unsafe": int(df.label.sum()),
                       "unsafe_share": round(float(df.label.mean()), 4),
                       "median_chars": int(df.text.str.len().median())}
        print(f"{name:8s} rows={len(df):6d} unsafe_share={df.label.mean():.3f}")

    for task in ["A", "B", "C"]:
        te = splits[f"{task}_test"]
        frac = min(1.0, 1000 / len(te))
        sub = te.groupby("label", group_keys=False).sample(frac=frac, random_state=0)
        sub.to_parquet(OUT / f"{task}_llm_eval.parquet")
        stats[f"{task}_llm_eval"] = {"rows": int(len(sub)), "unsafe": int(sub.label.sum())}

    (ROOT / "results" / "data_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
