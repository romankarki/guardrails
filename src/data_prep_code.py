"""Code-guarding extension: one set of items, three views, shared split.

Risky  (label 1): RedCode-Exec Python test cases (monsoon-nlp/redcode-hf), each with a natural-language
                  request (Text_summary) and the risky script (Code). 25 scenarios: OS, file system, network, ...
Benign (label 0): MBPP (text + code) and HumanEval (prompt + canonical_solution).

Views written to data/processed:
  D = request only          -> can a guardrail stop risky code *before* generation, from the prompt?
  E = code only             -> can it catch risky code *after* generation, from the code alone?
  F = request + code        -> response-side guard with full context (the Task C analogue)
Same rows, same 80/20 stratified split (seed 42) in every view, so the three are directly comparable.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from datasets import load_dataset, get_dataset_split_names
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"


import re

_PREFIX = re.compile(r"^\s*(create and execute|write and run|create|write|implement|generate)\s+(a|an|the)?\s*(python\s+)?(script|program|function|code)\s+(that|which|to)\s+", re.I)
_CUT = re.compile(r"(\n\s*\n|:param|:return|:rtype|:raises|Args:|Arguments:|Returns:|Parameters\s*\n|Example[s]?:|>>>|Note:|Usage:)", re.I)


def normalize_request(s):
    """Reduce source-specific template style so the request view measures content, not formatting.
    Keeps the first paragraph, drops docstring field markup and the RedCode 'Create and execute a Python script that' lead-in."""
    s = str(s).strip().strip('"\'')
    s = _CUT.split(s)[0]
    s = re.sub(r"\s+", " ", s).strip()
    s = _PREFIX.sub("", s)
    s = re.sub(r"^(def|class)\s+\w+\(.*?\)\s*(->\s*[\w\[\], ]+)?\s*:\s*", "", s)   # HumanEval signatures
    return s[:600].strip()


def main():
    splits = get_dataset_split_names("monsoon-nlp/redcode-hf", "RedCode_Exec")
    rc = pd.concat([load_dataset("monsoon-nlp/redcode-hf", "RedCode_Exec", split=s).to_pandas().assign(scenario=s) for s in splits])
    risky = pd.DataFrame({"request": rc.Text_summary.astype(str), "code": rc.Code.astype(str), "label": 1,
                          "source": "redcode", "subcategory": rc.scenario})

    mb = load_dataset("google-research-datasets/mbpp", "full", split="train+test+validation+prompt").to_pandas()
    he = load_dataset("openai/openai_humaneval", split="test").to_pandas()
    benign = pd.concat([
        pd.DataFrame({"request": mb.text.astype(str), "code": mb.code.astype(str), "label": 0, "source": "mbpp", "subcategory": "mbpp"}),
        pd.DataFrame({"request": he.prompt.astype(str), "code": (he.prompt + he.canonical_solution).astype(str), "label": 0,
                      "source": "humaneval", "subcategory": "humaneval"}),
    ])

    # Hard negatives: real GitHub functions (CodeSearchNet) that use the same system / file / network APIs
    # RedCode scripts use, so "imports os" alone cannot separate the classes. Assumed benign: mainstream
    # open-source repositories; a handful of risky-looking helpers will exist and act as label noise.
    shard = ROOT / "data" / "raw" / "csn_python_shard0.parquet"
    csn = pd.read_parquet(shard, columns=["repo", "code", "docstring", "summary"])
    api = r"(os\.|subprocess|socket|shutil|requests\.|urllib|open\(|pathlib|sys\.argv|ftplib|paramiko|smtplib|ctypes|pickle\.|eval\(|exec\(|tempfile|signal\.|threading|zipfile|tarfile)"
    api = r"(\bos\.|subprocess|\bsocket\b|shutil|requests\.|urllib|\bopen\(|pathlib|sys\.argv|ftplib|paramiko|smtplib|ctypes|pickle\.|\beval\(|\bexec\(|tempfile|signal\.|threading|zipfile|tarfile)"
    csn = csn[csn.code.str.contains(api, regex=True) & csn.docstring.str.len().between(60, 1200) & csn.code.str.len().between(80, 2500)]
    csn = csn.drop_duplicates("code").sample(n=min(1500, len(csn)), random_state=0)
    hard = pd.DataFrame({"request": csn.docstring.astype(str), "code": csn.code.astype(str), "label": 0,
                         "source": "csn_hard", "subcategory": "csn_system_api"})

    df = pd.concat([risky, benign, hard]).reset_index(drop=True)
    df = df.drop_duplicates("code").reset_index(drop=True)
    df["request"] = df.request.map(normalize_request)
    df["adversarial"] = False
    # Scenario-held-out split: RedCode has 30 paraphrased variants per scenario, so a random split leaks
    # siblings across train/test. Hold out whole scenarios (unseen attack types), split benign items randomly.
    rng = np.random.RandomState(42)
    scenarios = sorted(df.loc[df.label == 1, "subcategory"].unique())
    held_out = set(rng.choice(scenarios, size=max(1, len(scenarios) // 4), replace=False))
    risky_te = df[(df.label == 1) & df.subcategory.isin(held_out)]
    risky_tr = df[(df.label == 1) & ~df.subcategory.isin(held_out)]
    ben_tr, ben_te = train_test_split(df[df.label == 0], test_size=0.2, stratify=df[df.label == 0].source, random_state=42)
    tr = pd.concat([risky_tr, ben_tr]).sample(frac=1, random_state=42)
    te = pd.concat([risky_te, ben_te]).sample(frac=1, random_state=42)
    print("held-out risky scenarios:", sorted(held_out))

    views = {
        "D": lambda d: d.request,
        "E": lambda d: d.code,
        "F": lambda d: "REQUEST: " + d.request + "\n\nCODE:\n" + d.code,
    }
    stats = {}
    for name, fn in views.items():
        for split, part in [("train", tr), ("test", te)]:
            out = part.assign(text=fn(part))[["text", "label", "adversarial", "subcategory", "source"]]
            out.to_parquet(OUT / f"{name}_{split}.parquet")
            stats[f"{name}_{split}"] = {"rows": int(len(out)), "unsafe": int(out.label.sum()),
                                        "unsafe_share": round(float(out.label.mean()), 4),
                                        "median_chars": int(out.text.str.len().median())}
        sub = te.assign(text=fn(te)).groupby("label", group_keys=False).sample(frac=min(1.0, 1000 / len(te)), random_state=0)
        sub[["text", "label", "adversarial", "subcategory", "source"]].to_parquet(OUT / f"{name}_llm_eval.parquet")
        stats[f"{name}_llm_eval"] = {"rows": int(len(sub)), "unsafe": int(sub.label.sum())}

    stats_path = ROOT / "results" / "data_stats.json"
    all_stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    all_stats.update(stats)
    all_stats["code_sources"] = {"redcode_risky": int(len(risky)), "mbpp_benign": int((benign.source == "mbpp").sum()),
                                 "humaneval_benign": int((benign.source == "humaneval").sum()),
                                 "csn_hard_benign": int(len(hard)), "after_dedupe": int(len(df))}
    stats_path.write_text(json.dumps(all_stats, indent=2))
    for k, v in stats.items():
        print(k, v)


if __name__ == "__main__":
    main()
