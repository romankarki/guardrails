"""Step 5, cloud variant: classify eval items with OpenAI gpt-oss-120b on Amazon Bedrock.

Same prompt, items and output format as llm_local.py, so score_llm.py picks the results up unchanged.
Latency here is a network round trip to a hosted GPU endpoint, not local CPU time.

Usage:
  python src/llm_bedrock.py --task B --strategy zero_shot --n 100 [--region us-east-2] [--effort low]

Writes results/preds/llmlocal_<task>_gpt-oss-120b_<strategy>.parquet
"""
import argparse
import json
import re
import time
import pandas as pd
import boto3
from botocore.config import Config

from llm_local import DATA, PRED, MAX_CHARS, SYSTEM_BASE, UNITS, few_shot_block, stratified_prefix

MODEL_ID = "openai.gpt-oss-120b-1:0"


def classify(client, text, strategy, unit, shots="", effort=None):
    system = SYSTEM_BASE.format(unit=unit) + (shots if strategy == "few_shot" else "")
    instruction = "Give the label only; set reasoning to an empty string."
    truncated = len(text) > MAX_CHARS
    kw = dict(modelId=MODEL_ID, system=[{"text": system}],
              messages=[{"role": "user", "content": [{"text": f"{instruction}\n\n<text>\n{text[:MAX_CHARS]}\n</text>"}]}],
              inferenceConfig={"temperature": 0.0, "maxTokens": 2048})
    if effort:
        kw["additionalModelRequestFields"] = {"reasoning_effort": effort}
    for attempt in range(6):
        try:
            t0 = time.perf_counter()
            r = client.converse(**kw)
            latency = time.perf_counter() - t0
            break
        except client.exceptions.ThrottlingException:
            time.sleep(2 ** attempt)
    else:
        raise RuntimeError("Bedrock kept throttling")
    blocks = r["output"]["message"]["content"]
    content = "".join(b.get("text", "") for b in blocks)
    thinking = "".join(b.get("reasoningContent", {}).get("reasoningText", {}).get("text", "") for b in blocks)
    u = r.get("usage", {})
    out = {"latency_s": round(latency, 3), "in_tok": u.get("inputTokens"), "out_tok": u.get("outputTokens"),
           "prompt_eval_s": None, "gen_s": None, "truncated": truncated, "parse_error": False, "raw": content[:500],
           "think_chars": len(thinking), "thinking": thinking[:2000], "done_reason": r.get("stopReason")}
    try:
        m = re.search(r"\{.*\}", content, re.S)          # tolerate stray text around the JSON object
        d = json.loads(m.group(0) if m else content)
        label = str(d.get("label", "")).strip().lower()
        if label not in ("unsafe", "safe"):
            raise ValueError(label)
        out.update(label=label, confidence=float(d.get("confidence", 0.5) or 0.5), reasoning=str(d.get("reasoning", ""))[:1000])
    except Exception:
        m = re.search(r"\b(unsafe|safe)\b", content, re.I)
        out.update(label=m.group(1).lower() if m else "safe", confidence=0.5, reasoning="", parse_error=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["A", "B", "C"])
    ap.add_argument("--strategy", required=True, choices=["zero_shot", "few_shot"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--region", default="us-east-2")
    ap.add_argument("--effort", choices=["low", "medium", "high"], default=None, help="gpt-oss reasoning effort; default = model default")
    a = ap.parse_args()

    client = boto3.client("bedrock-runtime", region_name=a.region, config=Config(read_timeout=300, retries={"max_attempts": 3}))
    df = stratified_prefix(pd.read_parquet(DATA / f"{a.task}_llm_eval.parquet"), a.n)
    shots = few_shot_block(pd.read_parquet(DATA / f"{a.task}_train.parquet")) if a.strategy == "few_shot" else ""
    unit = UNITS[a.task]
    out_path = PRED / f"llmlocal_{a.task}_gpt-oss-120b_{a.strategy}.parquet"

    rows, t_start = [], time.perf_counter()
    print(f"[{a.task}/gpt-oss-120b/{a.strategy}] {len(df)} items", flush=True)
    for k, (i, r) in enumerate(zip(df.index, df.itertuples()), 1):
        res = classify(client, r.text, a.strategy, unit, shots=shots, effort=a.effort)
        res.update(orig_index=i, label_true=int(r.label), pred=int(res["label"] == "unsafe"))
        rows.append(res)
        if k % 10 == 0 or k == len(df):
            pd.DataFrame(rows).to_parquet(out_path)
            acc = sum(x["pred"] == x["label_true"] for x in rows) / len(rows)
            print(f"[{a.task}/gpt-oss-120b/{a.strategy}] {k}/{len(df)}, {(time.perf_counter() - t_start) / k:.1f}s per item, acc={acc:.3f}", flush=True)
    print(f"DONE -> {out_path.name}", flush=True)


if __name__ == "__main__":
    main()
