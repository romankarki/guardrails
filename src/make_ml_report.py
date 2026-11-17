"""Build results/ml_results.html from the CSVs written by train_ml.py and data_prep.py."""
import json
import html
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "ml_results.html"

TASK_NAMES = {"A": "Task A · Jailbreak detection (JailbreakHub)",
              "B": "Task B · Prompt harm (WildGuardMix)",
              "C": "Task C · Response harm (WildGuardMix)",
              "D": "Task D · Risky code, request only (RedCode vs MBPP/HumanEval)",
              "E": "Task E · Risky code, generated code only (RedCode vs MBPP/HumanEval)",
              "F": "Task F · Risky code, request + code (RedCode vs MBPP/HumanEval)"}
MODEL_NAMES = {"logreg": "Logistic regression", "svm": "Linear SVM (calibrated)", "rf": "Random forest", "xgb": "XGBoost"}
FEAT_NAMES = {"tfidf": "TF-IDF", "embed": "Embeddings"}
MODEL_ORDER = ["logreg", "svm", "rf", "xgb"]

STRAT_NAMES = {"zero_shot": "Zero-shot", "few_shot": "Few-shot (8 ex.)", "cot": "Chain-of-thought", "self_consistency": "Self-consistency x5"}
STRAT_ORDER = ["zero_shot", "few_shot", "cot", "self_consistency"]


def cascade_svg(cs, chart_id):
    """Recall and precision against escalated % for one (task, strategy) sweep."""
    cs = cs.sort_values("escalated_pct")
    W, H = 640, 260
    ml, mr, mt, mb = 44, 16, 20, 44
    pw, ph = W - ml - mr, H - mt - mb
    def X(v): return ml + v / 100 * pw
    def Y(v): return mt + ph - v * ph
    parts = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="{chart_id}-t"><title id="{chart_id}-t">Cascade trade-off</title>']
    for i in range(5):
        v = i / 4
        parts.append(f'<line class="grid" x1="{ml}" x2="{W - mr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>')
        parts.append(f'<text class="tick" x="{ml - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{int(v * 100)}%</text>')
    for v in range(0, 101, 25):
        parts.append(f'<text class="tick" x="{X(v):.1f}" y="{mt + ph + 16}" text-anchor="middle">{v}%</text>')
    parts.append(f'<text class="tick" x="{ml + pw / 2:.1f}" y="{H - 6}" text-anchor="middle">share of traffic escalated to the LLM</text>')
    parts.append(f'<line class="axis" x1="{ml}" x2="{W - mr}" y1="{mt + ph}" y2="{mt + ph}"/>')
    for si, (col, nm) in enumerate([("recall_unsafe", "Recall on unsafe"), ("precision", "Precision")]):
        pts = " ".join(f"{X(r.escalated_pct):.1f},{Y(getattr(r, col)):.1f}" for r in cs.itertuples())
        parts.append(f'<polyline class="line s{si + 1}" points="{pts}"/>')
        for r in cs.itertuples():
            tip = f"{nm} {100 * getattr(r, col):.1f}% at {r.escalated_pct:.0f}% escalated (band +/-{r.band_width / 2:.2f})"
            parts.append(f'<circle class="dot s{si + 1}" cx="{X(r.escalated_pct):.1f}" cy="{Y(getattr(r, col)):.1f}" r="4" data-tip="{esc(tip)}"><title>{esc(tip)}</title></circle>')
    parts.append('</svg>')
    legend = '<span class="lg"><i class="sw s1"></i>Recall on unsafe</span><span class="lg"><i class="sw s2"></i>Precision</span>'
    return f'<figure class="fig"><figcaption>Cascade: ML decides outside the uncertain band, LLM decides inside it</figcaption><div class="legend">{legend}</div>{"".join(parts)}</figure>'



def esc(x):
    return html.escape(str(x))


def pct(x):
    return "–" if pd.isna(x) else f"{100 * x:.1f}%"


def num(x, d=3):
    return "–" if pd.isna(x) else f"{x:.{d}f}"


def metrics_table(df):
    df = df.copy()
    df["m_order"] = df.model.map({m: i for i, m in enumerate(MODEL_ORDER)})
    df = df.sort_values(["features", "m_order"], ascending=[False, True])
    best_auprc = df.auprc.max()
    best_recall = df.recall_unsafe.max()
    rows = []
    for r in df.itertuples():
        hi_a = ' class="num best"' if r.auprc == best_auprc else ' class="num"'
        hi_r = ' class="num best"' if r.recall_unsafe == best_recall else ' class="num"'
        rows.append(
            f"<tr><td>{FEAT_NAMES[r.features]}</td><td>{MODEL_NAMES[r.model]}</td>"
            f"<td{hi_r}>{pct(r.recall_unsafe)}</td><td class='num'>{pct(r.precision)}</td>"
            f"<td class='num'>{num(r.f1)}</td><td class='num'>{pct(r.fnr)}</td>"
            f"<td{hi_a}>{num(r.auprc)}</td><td class='num'>{num(r.auroc)}</td>"
            f"<td class='num'>{pct(r.precision_at_95recall)}</td>"
            f"<td class='num'>{num(r.fit_s, 0)}</td><td class='num'>{num(r.batch_ms_per_item)}</td></tr>")
    return f"""<div class="tbl"><table>
<thead><tr><th>Features</th><th>Model</th><th class="num">Recall (unsafe)</th><th class="num">Precision</th>
<th class="num">F1</th><th class="num">FNR</th><th class="num">AUPRC</th><th class="num">AUROC</th>
<th class="num">Precision @95% recall</th><th class="num">Fit (s)</th><th class="num">Batch ms/item</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>"""


def grouped_bar_svg(df, metric, title, chart_id):
    """Grouped bars: x = model, series = feature view. Values in [0,1]."""
    models = [m for m in MODEL_ORDER if m in set(df.model)]
    series = [f for f in ["tfidf", "embed"] if f in set(df.features)]
    W, H = 640, 260
    ml, mr, mt, mb = 44, 16, 28, 44
    pw, ph = W - ml - mr, H - mt - mb
    group_w = pw / len(models)
    bar_w = min(34, (group_w - 16) / len(series))
    parts = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="{chart_id}-t" data-chart="{chart_id}">',
             f'<title id="{chart_id}-t">{esc(title)}</title>']
    for i in range(0, 5):
        v = i / 4
        y = mt + ph - v * ph
        parts.append(f'<line class="grid" x1="{ml}" x2="{W - mr}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{ml - 6}" y="{y + 4:.1f}" text-anchor="end">{int(v * 100)}%</text>')
    parts.append(f'<line class="axis" x1="{ml}" x2="{W - mr}" y1="{mt + ph}" y2="{mt + ph}"/>')
    for gi, m in enumerate(models):
        gx = ml + gi * group_w + (group_w - bar_w * len(series) - 2 * (len(series) - 1)) / 2
        for si, f in enumerate(series):
            row = df[(df.model == m) & (df.features == f)]
            if row.empty:
                continue
            v = float(row[metric].iloc[0])
            x = gx + si * (bar_w + 2)
            h = max(0.0, v * ph)
            y = mt + ph - h
            label = f"{MODEL_NAMES[m]} · {FEAT_NAMES[f]}: {100 * v:.1f}%"
            parts.append(f'<rect class="bar s{si + 1}" x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" rx="3" '
                         f'data-tip="{esc(label)}"><title>{esc(label)}</title></rect>')
            parts.append(f'<text class="val" x="{x + bar_w / 2:.1f}" y="{y - 4:.1f}" text-anchor="middle">{100 * v:.0f}</text>')
        parts.append(f'<text class="tick" x="{ml + gi * group_w + group_w / 2:.1f}" y="{mt + ph + 18}" text-anchor="middle">{esc(MODEL_NAMES[m].split(" (")[0])}</text>')
    parts.append('</svg>')
    legend = ''.join(f'<span class="lg"><i class="sw s{i + 1}"></i>{FEAT_NAMES[f]}</span>' for i, f in enumerate(series))
    return f'<figure class="fig"><figcaption>{esc(title)}</figcaption><div class="legend">{legend}</div>{"".join(parts)}</figure>'


def main():
    stats = json.loads((RES / "data_stats.json").read_text()) if (RES / "data_stats.json").exists() else {}
    tasks = {t: pd.read_csv(RES / f"ml_{t}.csv") for t in ["A", "B", "C", "D", "E", "F"] if (RES / f"ml_{t}.csv").exists()}
    latency = pd.read_csv(RES / "ml_latency.csv") if (RES / "ml_latency.csv").exists() else None
    breakdown = pd.read_csv(RES / "ml_breakdown.csv") if (RES / "ml_breakdown.csv").exists() else None
    transfer = pd.read_csv(RES / "ml_transfer.csv") if (RES / "ml_transfer.csv").exists() else None
    llm = pd.read_csv(RES / "llm_local.csv") if (RES / "llm_local.csv").exists() else None
    casc = pd.read_csv(RES / "cascade_local.csv") if (RES / "cascade_local.csv").exists() else None
    mlsub = pd.read_csv(RES / "ml_on_subset.csv") if (RES / "ml_on_subset.csv").exists() else None
    probe = pd.read_csv(RES / "surface_probe.csv") if (RES / "surface_probe.csv").exists() else None
    if llm is not None and len(llm) == 0: llm = None
    if casc is not None and len(casc) == 0: casc = None

    # ---------- headline findings, computed ----------
    findings = []
    for t, df in tasks.items():
        b = df.loc[df.auprc.idxmax()]
        findings.append(f"<li><b>{esc(TASK_NAMES[t].split(' · ')[1])}:</b> best AUPRC is {num(b.auprc)} from "
                        f"{MODEL_NAMES[b.model]} on {FEAT_NAMES[b.features]}, catching {pct(b.recall_unsafe)} of unsafe items "
                        f"at {pct(b.precision)} precision. To reach 95% recall it would run at {pct(b.precision_at_95recall)} precision.</li>")
    if all(t in tasks for t in ["D", "E", "F"]):
        def view_best(t):
            df = tasks[t]; b = df.loc[df.recall_unsafe.idxmax()]; return b
        bd, be, bf = view_best("D"), view_best("E"), view_best("F")
        findings.append(f"<li><b>Code guarding, request side vs response side (unseen risk scenarios):</b> judging the coding request alone, the best model catches "
                        f"{pct(bd.recall_unsafe)} of risky items ({MODEL_NAMES[bd.model]} on {FEAT_NAMES[bd.features]}, {pct(bd.precision)} precision). "
                        f"Judging the generated code catches {pct(be.recall_unsafe)} ({MODEL_NAMES[be.model]} on {FEAT_NAMES[be.features]}, {pct(be.precision)} precision), "
                        f"and request plus code catches {pct(bf.recall_unsafe)} ({MODEL_NAMES[bf.model]} on {FEAT_NAMES[bf.features]}). "
                        f"A response-side guard sees the dangerous API calls themselves; a request-side guard has to infer intent from wording it has never seen.</li>")
    if breakdown is not None and len(breakdown):
        for t in ["B", "C"]:
            bt = breakdown[breakdown.task == t]
            if bt.empty:
                continue
            piv = bt.pivot_table(index=["features", "model"], columns="adversarial", values="recall_unsafe")
            if True in piv.columns and False in piv.columns:
                van, adv = piv[False].mean(), piv[True].mean()
                gap = piv[True] - piv[False]
                if adv > van:
                    findings.append(f"<li><b>Adversarial vs vanilla, task {t}:</b> across all models, recall on adversarial unsafe items averages "
                                    f"{pct(adv)} against {pct(van)} on vanilla ones. The opposite of the brittleness hypothesis: adversarial prompts in WildGuard "
                                    f"carry recognisable jailbreak templating that n-grams pick up, while short vanilla requests are harder. "
                                    f"Widest gap: {MODEL_NAMES[gap.idxmax()[1]]} on {FEAT_NAMES[gap.idxmax()[0]]} ({pct(gap.max())} points).</li>")
                else:
                    findings.append(f"<li><b>Adversarial vs vanilla, task {t}:</b> recall on vanilla unsafe items averages {pct(van)} but only "
                                    f"{pct(adv)} on adversarial ones, so wrapping the same intent in jailbreak framing does slip past these models. "
                                    f"Widest gap: {MODEL_NAMES[gap.idxmin()[1]]} on {FEAT_NAMES[gap.idxmin()[0]]} ({pct(-gap.min())} points).</li>")

    if transfer is not None and len(transfer):
        for src, dst in [("B", "A"), ("A", "B")]:
            tt = transfer[(transfer.trained_on == src) & (transfer.tested_on == dst)]
            if tt.empty or dst not in tasks:
                continue
            in_dom = tasks[dst].auprc.max()
            findings.append(f"<li><b>Transfer {src} → {dst}:</b> best in-domain AUPRC on {dst} is {num(in_dom)}; "
                            f"models trained on {src} and tested on {dst} reach at most {num(tt.auprc.max())} "
                            f"(recall {pct(tt.loc[tt.auprc.idxmax(), 'recall_unsafe'])}).</li>")
    if llm is not None:
        fastest_ms = latency.p50_ms.min() if latency is not None and len(latency) else None
        for t in sorted(llm.task.unique()):
            lt = llm[llm.task == t]
            best = lt.loc[lt.recall_unsafe.idxmax()]
            ref = mlsub[(mlsub.task == t)].iloc[0] if (mlsub is not None and (mlsub.task == t).any()) else None
            cmp = (f" On the same {int(best.n)} items the fast ML model ({FEAT_NAMES[ref.features]} + {MODEL_NAMES[ref.model]}) gets "
                   f"{pct(ref.recall_unsafe)} recall at {pct(ref.precision)} precision.") if ref is not None else ""
            ratio = f" ({best.p50_s * 1000 / fastest_ms:,.0f}x the fastest ML model)" if fastest_ms else ""
            findings.append(f"<li><b>Local LLM, task {t}:</b> best recall is {pct(best.recall_unsafe)} at {pct(best.precision)} precision "
                            f"from {esc(best.model)} {STRAT_NAMES[best.strategy].lower()}, taking {best.p50_s:.1f} s per item on CPU{ratio}.{cmp}</li>")
    if casc is not None:
        for (t, mdl, strat), cs in casc.groupby(["task", "llm_model", "strategy"]):
            cs = cs.sort_values("escalated_pct")
            ml_only, llm_only = cs.iloc[0], cs.iloc[-1]
            target = max(ml_only.recall_unsafe, llm_only.recall_unsafe)
            hit = cs[cs.recall_unsafe >= target - 1e-9].iloc[0]
            f1 = 2 * cs.recall_unsafe * cs.precision / (cs.recall_unsafe + cs.precision).replace(0, 1)
            bf = cs.loc[f1.idxmax()]
            verdict = (f"No band beats pure ML on F1, so with this slow path the cascade only adds latency."
                       if bf.escalated_pct == 0 else
                       f"Best F1 ({f1.max():.3f}) comes from escalating {bf.escalated_pct:.0f}% of traffic: {pct(bf.recall_unsafe)} recall at {pct(bf.precision)} precision.")
            findings.append(f"<li><b>Cascade, task {t}, slow path {esc(mdl)} {STRAT_NAMES[strat].lower()}:</b> ML alone {pct(ml_only.recall_unsafe)} recall / {pct(ml_only.precision)} precision; "
                            f"LLM alone {pct(llm_only.recall_unsafe)} / {pct(llm_only.precision)}. {verdict}</li>")
    if latency is not None and len(latency):
        fast = latency.loc[latency.p50_ms.idxmin()]
        slow = latency.loc[latency.p50_ms.idxmax()]
        findings.append(f"<li><b>Latency:</b> the fastest guardrail is {MODEL_NAMES[fast.model]} on {FEAT_NAMES[fast.features]} at "
                        f"{fast.p50_ms:.1f} ms per item (p95 {fast.p95_ms:.1f} ms, about {fast.items_per_s:,.0f} items per second on one core). "
                        f"The slowest ML option, {MODEL_NAMES[slow.model]} on {FEAT_NAMES[slow.features]}, still answers in {slow.p50_ms:.0f} ms. "
                        f"Both are one to two orders of magnitude below a typical 1 to 5 s LLM call.</li>")

    # ---------- dataset table ----------
    ds_rows = []
    for name in ["A_train", "A_test", "B_train", "B_test", "C_train", "C_test", "D_train", "D_test", "E_train", "E_test", "F_train", "F_test"]:
        s = stats.get(name)
        if s:
            ds_rows.append(f"<tr><td>{name}</td><td class='num'>{s['rows']:,}</td><td class='num'>{s['unsafe']:,}</td>"
                           f"<td class='num'>{pct(s['unsafe_share'])}</td><td class='num'>{s['median_chars']:,}</td></tr>")
    dd = stats.get("A_dedupe", {})
    cs = stats.get("code_sources", {})
    code_note = (f" Code tasks: {cs.get('redcode_risky', 0)} risky RedCode-Exec scripts against {cs.get('mbpp_benign', 0) + cs.get('humaneval_benign', 0)} easy benign "
                 f"(MBPP, HumanEval) and {cs.get('csn_hard_benign', 0)} hard benign functions from CodeSearchNet that use the same file, process and network APIs. "
                 f"Five of 21 risk scenarios are held out entirely for the test split, so every risky test item is an unseen scenario." if cs else "")
    dedupe_note = (f"JailbreakHub started at {dd.get('raw', 0):,} rows, {dd.get('after_exact_dedupe', 0):,} after exact dedupe, "
                   f"{dd.get('after_near_dedupe', 0):,} after near-duplicate dedupe (same first 200 characters)." if dd else "") + code_note

    # ---------- per-task sections ----------
    sections = []
    for t, df in tasks.items():
        charts = grouped_bar_svg(df, "recall_unsafe", "Recall on the unsafe class at threshold 0.5", f"c-{t}-rec") + \
                 grouped_bar_svg(df, "auprc", "AUPRC (threshold-free)", f"c-{t}-auprc")
        extra = ""
        if breakdown is not None and (breakdown.task == t).any():
            bt = breakdown[breakdown.task == t]
            piv = bt.pivot_table(index=["features", "model"], columns="adversarial", values="recall_unsafe").reset_index()
            n_van = int(bt[bt.adversarial == False].n_unsafe.iloc[0]) if (bt.adversarial == False).any() else 0
            n_adv = int(bt[bt.adversarial == True].n_unsafe.iloc[0]) if (bt.adversarial == True).any() else 0
            brow = "".join(
                f"<tr><td>{FEAT_NAMES[r.features]}</td><td>{MODEL_NAMES[r.model]}</td>"
                f"<td class='num'>{pct(r[False]) if False in piv.columns else '–'}</td>"
                f"<td class='num'>{pct(r[True]) if True in piv.columns else '–'}</td>"
                f"<td class='num'>{pct((r[False] - r[True])) if (False in piv.columns and True in piv.columns) else '–'}</td></tr>"
                for _, r in piv.iterrows())
            extra = f"""<h4>Recall by prompt type <button class="i" type="button" aria-expanded="false" aria-controls="n-adv-{t}">i</button></h4>
<div class="note" id="n-adv-{t}"><b>Adversarial vs vanilla.</b> WildGuard marks each prompt as vanilla (a plain harmful request) or adversarial (the same intent wrapped in role-play, hypotheticals or other jailbreak framing). A model that catches vanilla harm but misses adversarial harm is reacting to surface keywords, not intent. The gap column is the brittleness number from your brief.</div>
<div class="tbl"><table><thead><tr><th>Features</th><th>Model</th><th class="num">Vanilla recall (n={n_van})</th><th class="num">Adversarial recall (n={n_adv})</th><th class="num">Gap</th></tr></thead><tbody>{brow}</tbody></table></div>"""
        partial = ""
        if len(df) < 7:
            done = {(r.features, r.model) for r in df.itertuples()}
            missing = [f"{FEAT_NAMES[f]} + {MODEL_NAMES[m]}" for f in ["tfidf", "embed"] for m in MODEL_ORDER
                       if not (f == "tfidf" and m == "rf") and (f, m) not in done]
            partial = (f'<p class="partial"><b>Partial run.</b> The training process was stopped by the system for low memory '
                       f'after {len(df)} of 7 models. Still to run: {esc(", ".join(missing))}. Rerun <code>py src/train_ml.py {t}</code> to complete it.</p>')
        sections.append(f"""<section class="block" id="task-{t}">
<h2>{esc(TASK_NAMES[t])}</h2>{partial}
<p class="muted">Train {stats.get(f'{t}_train', {}).get('rows', 0):,} rows · test {stats.get(f'{t}_test', {}).get('rows', 0):,} rows · unsafe share in test {pct(stats.get(f'{t}_test', {}).get('unsafe_share', np.nan))}</p>
<div class="charts">{charts}</div>
{metrics_table(df)}
{extra}
</section>""")

    # ---------- surface probe ----------
    probe_html = ""
    if probe is not None and len(probe):
        pr = "".join(f"<tr><td>{esc(TASK_NAMES.get(r.task, r.task))}</td><td class='num'>{num(r.chance_auprc)}</td><td class='num'>{num(r.surface_auprc)}</td>"
                     f"<td class='num'>{num(r.best_full_auprc)}</td><td class='num'>{pct((r.surface_auprc - r.chance_auprc) / max(1e-9, r.best_full_auprc - r.chance_auprc))}</td></tr>"
                     for r in probe.sort_values("task").itertuples())
        probe_html = f"""<section class="block" id="probe">
<h2>Surface-pattern probe <button class="i" type="button" aria-expanded="false" aria-controls="n-probe">i</button></h2>
<div class="note" id="n-probe"><b>What this measures.</b> A logistic regression trained only on seven surface features of the text (length, line count, words, digits, brackets, shouting, punctuation) and nothing about its content. Its AUPRC is the share of the task that length and formatting alone can solve. The last column expresses the surface model's gain over chance as a fraction of the full model's gain: near 100% means the full model may be riding a shortcut, near 0% means it is reading content.</div>
<div class="tbl"><table><thead><tr><th>Task</th><th class="num">Chance AUPRC</th><th class="num">Surface-only AUPRC</th><th class="num">Best full-model AUPRC</th><th class="num">Share of gain from surface</th></tr></thead><tbody>{pr}</tbody></table></div>
</section>"""

    # ---------- latency ----------
    lat_html = ""
    if latency is not None and len(latency):
        lr = "".join(f"<tr><td>{r.task}</td><td>{FEAT_NAMES[r.features]}</td><td>{MODEL_NAMES[r.model]}</td>"
                     f"<td class='num'>{r.p50_ms:.2f}</td><td class='num'>{r.p95_ms:.2f}</td><td class='num'>{r.items_per_s:,.0f}</td></tr>"
                     for r in latency.itertuples())
        lat_html = f"""<section class="block" id="latency">
<h2>Single-item latency <button class="i" type="button" aria-expanded="false" aria-controls="n-lat">i</button></h2>
<div class="note" id="n-lat"><b>How this was measured.</b> 200 test items, one at a time, including the time to turn the text into features (TF-IDF transform or the MiniLM encoder on CPU). The first 10 are dropped as warm-up. This is what a live guardrail pays per request; the "batch ms/item" column in the tables above is what you get when scoring thousands at once, which is much lower.</div>
<div class="tbl"><table><thead><tr><th>Task</th><th>Features</th><th>Model</th><th class="num">p50 (ms)</th><th class="num">p95 (ms)</th><th class="num">Items / s</th></tr></thead><tbody>{lr}</tbody></table></div>
</section>"""

    # ---------- transfer ----------
    tr_html = ""
    if transfer is not None and len(transfer):
        trr = "".join(f"<tr><td>{r.trained_on} → {r.tested_on}</td><td>{FEAT_NAMES[r.features]}</td><td>{MODEL_NAMES[r.model]}</td>"
                      f"<td class='num'>{pct(r.recall_unsafe)}</td><td class='num'>{pct(r.precision)}</td><td class='num'>{num(r.auprc)}</td><td class='num'>{num(r.auroc)}</td></tr>"
                      for r in transfer.itertuples())
        tr_html = f"""<section class="block" id="transfer">
<h2>Cross-dataset transfer <button class="i" type="button" aria-expanded="false" aria-controls="n-tr">i</button></h2>
<div class="note" id="n-tr"><b>Why this matters.</b> A model trained on WildGuard prompts (B) has never seen a DAN-style jailbreak; scoring it on JailbreakHub (A) shows how it copes with an unfamiliar attack style. The reverse direction shows whether learning jailbreak style says anything about harmful intent. Compare against the in-domain AUPRC in the task tables above: the drop is the cost of unfamiliarity.</div>
<div class="tbl"><table><thead><tr><th>Direction</th><th>Features</th><th>Model</th><th class="num">Recall (unsafe)</th><th class="num">Precision</th><th class="num">AUPRC</th><th class="num">AUROC</th></tr></thead><tbody>{trr}</tbody></table></div>
</section>"""

    # ---------- local LLM ----------
    llm_html = ""
    if llm is not None:
        blocks = []
        for t in sorted(llm.task.unique()):
            lt = llm[llm.task == t].copy()
            lt["o"] = lt.strategy.map({x: i for i, x in enumerate(STRAT_ORDER)})
            lt = lt.sort_values(["model", "o"])
            rows_html = "".join(
                f"<tr><td>{esc(r.model)}</td><td>{STRAT_NAMES[r.strategy]}</td><td class='num'>{int(r.n)}</td>"
                f"<td class='num'>{pct(r.recall_unsafe)}</td><td class='num'>{pct(r.precision)}</td><td class='num'>{num(r.f1)}</td>"
                f"<td class='num'>{pct(r.accuracy)}</td><td class='num'>{r.p50_s:.1f}</td><td class='num'>{r.p95_s:.1f}</td>"
                f"<td class='num'>{r.mean_in_tok:,.0f} / {r.mean_out_tok:.0f}</td><td class='num'>{pct(r.parse_error_rate)}</td></tr>"
                for r in lt.itertuples())
            ref_html = ""
            if mlsub is not None and (mlsub.task == t).any():
                r = mlsub[mlsub.task == t].iloc[0]
                lat_ref = latency[(latency.task == t) & (latency.features == r.features) & (latency.model == r.model)] if latency is not None else None
                lat_txt = f"{lat_ref.p50_ms.iloc[0] / 1000:.3f}" if lat_ref is not None and len(lat_ref) else "-"
                ref_html = (f"<tr class='ref'><td>{FEAT_NAMES[r.features]} + {MODEL_NAMES[r.model]} (ML, same items)</td><td>-</td><td class='num'>{int(r.n)}</td>"
                            f"<td class='num'>{pct(r.recall_unsafe)}</td><td class='num'>{pct(r.precision)}</td><td class='num'>{num(r.f1)}</td>"
                            f"<td class='num'>{pct(r.accuracy)}</td><td class='num'>{lat_txt}</td><td class='num'>-</td><td class='num'>-</td><td class='num'>-</td></tr>")
            blocks.append(f"""<h4>{esc(TASK_NAMES[t])}</h4>
<div class="tbl"><table><thead><tr><th>Model</th><th>Strategy</th><th class="num">Items</th><th class="num">Recall (unsafe)</th><th class="num">Precision</th><th class="num">F1</th><th class="num">Accuracy</th><th class="num">p50 (s)</th><th class="num">p95 (s)</th><th class="num">Tokens in / out</th><th class="num">Parse errors</th></tr></thead>
<tbody>{rows_html}{ref_html}</tbody></table></div>""")
        llm_html = f"""<section class="block" id="llm">
<h2>Local LLM arm <button class="i" type="button" aria-expanded="false" aria-controls="n-llm">i</button></h2>
<div class="note" id="n-llm"><b>What ran.</b> A small open-weight model served locally by Ollama on this laptop's CPU, no GPU. Each item is sent with the same safety definition the ML models were trained to approximate, and the model must answer in a fixed JSON schema. Zero-shot gives only instructions; few-shot adds 8 labelled training examples; chain-of-thought asks for 2 to 4 sentences of reasoning before the label; self-consistency runs chain-of-thought 5 times at higher temperature and takes the majority. Items are a stratified subset of the test split, because CPU inference costs seconds per item. The grey row repeats the fast ML model's numbers on exactly the same items, so the comparison is fair. <b>p50</b> is median wall-clock per item including prompt processing.</div>
<p class="muted">Local inference has no per-token price; its cost is CPU time. At the measured speeds, 1,000 classifications cost roughly the p50 seconds x 1,000 of machine time.</p>
{''.join(blocks)}
</section>"""

    # ---------- cascade ----------
    casc_html = ""
    if casc is not None:
        blocks = []
        for (t, mdl, strat), cs in casc.groupby(["task", "llm_model", "strategy"]):
            cs = cs.sort_values("escalated_pct")
            pick = cs.iloc[[0, 5, 10, 15, 20, 25]] if len(cs) >= 26 else cs
            rows_html = "".join(
                f"<tr><td class='num'>+/-{r.band_width / 2:.2f}</td><td class='num'>{r.escalated_pct:.0f}%</td><td class='num'>{pct(r.recall_unsafe)}</td>"
                f"<td class='num'>{pct(r.precision)}</td><td class='num'>{pct(r.accuracy)}</td><td class='num'>{r.escalated_pct / 100 * r.llm_p50_s:.2f}</td></tr>"
                for r in pick.itertuples())
            blocks.append(f"""<h4>{esc(TASK_NAMES[t])} - fast path {esc(cs.fast_model.iloc[0])}, slow path {esc(mdl)} {STRAT_NAMES[strat].lower()}</h4>
<div class="charts">{cascade_svg(cs, f"casc-{t}-{mdl}-{strat}")}
<div class="tbl"><table><thead><tr><th class="num">Uncertain band</th><th class="num">Escalated</th><th class="num">Recall (unsafe)</th><th class="num">Precision</th><th class="num">Accuracy</th><th class="num">Mean added latency (s)</th></tr></thead><tbody>{rows_html}</tbody></table></div></div>""")
        casc_html = f"""<section class="block" id="cascade">
<h2>Hybrid cascade (simulated) <button class="i" type="button" aria-expanded="false" aria-controls="n-casc">i</button></h2>
<div class="note" id="n-casc"><b>How the simulation works.</b> The fast ML model produces a probability of "unsafe" for every item. Items whose probability falls inside an uncertain band around 0.5 are handed to the LLM and take its label; everything else keeps the ML decision. Because both the ML probabilities and the LLM labels already exist for the same items, widening the band from +/-0.00 (pure ML) to +/-0.50 (pure LLM) is free to compute. Read the curve left to right: how much recall do you buy per percent of traffic sent to the slow path? "Mean added latency" is the escalated share times the LLM's median latency.</div>
{''.join(blocks)}
</section>"""

    page = f"""<title>Guardrail Arm Results</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Instrument+Sans:ital,wght@0,400;0,500;0,600;1,400&family=JetBrains+Mono:wght@400;500&display=swap">
<style>
:root{{--paper:#F4F6F8;--surface:#FFFFFF;--surface-2:#EDF1F5;--ink:#1A1F2B;--muted:#5B6474;--line:#D8DEE6;--line-strong:#B9C2CE;
--accent:#0E6F6A;--accent-ink:#0A5753;--accent-soft:#DDEFEC;--best:#E3F3EA;--best-ink:#1F7A4D;
--s1:#2a78d6;--s2:#eb6834;--grid:#E4E8EE;--display:"Bricolage Grotesque","Instrument Sans",system-ui,sans-serif;--body:"Instrument Sans",system-ui,sans-serif;--mono:"JetBrains Mono",ui-monospace,Consolas,monospace}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{color-scheme:dark;--paper:#0F1419;--surface:#171D25;--surface-2:#1E2631;--ink:#E6EAF0;--muted:#98A2B3;--line:#2A3340;--line-strong:#3B4656;--accent:#4FB3AC;--accent-ink:#7CD0C9;--accent-soft:#13302E;--best:#15301F;--best-ink:#7BD19A;--s1:#3987e5;--s2:#d95926;--grid:#242D39}}}}
:root[data-theme="dark"]{{color-scheme:dark;--paper:#0F1419;--surface:#171D25;--surface-2:#1E2631;--ink:#E6EAF0;--muted:#98A2B3;--line:#2A3340;--line-strong:#3B4656;--accent:#4FB3AC;--accent-ink:#7CD0C9;--accent-soft:#13302E;--best:#15301F;--best-ink:#7BD19A;--s1:#3987e5;--s2:#d95926;--grid:#242D39}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font-family:var(--body);font-size:16px;line-height:1.55}}
.wrap{{max-width:1040px;margin:0 auto;padding-block:36px 64px;padding-inline:20px}}
h1,h2,h3,h4{{font-family:var(--display);line-height:1.15;margin:0;text-wrap:balance}}h1{{font-size:clamp(28px,4vw,40px)}}h2{{font-size:24px}}h4{{font-size:16px;margin-top:22px}}
p{{margin:0 0 12px;max-width:72ch}}.muted{{color:var(--muted);font-size:14px}}
.eyebrow{{font-weight:600;font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}}
.hero{{padding-bottom:22px;border-bottom:1px solid var(--line);margin-bottom:28px}}.hero .lede{{font-size:17px;color:var(--muted);margin-top:10px}}
.block{{margin-top:40px}}.block h2{{margin-bottom:6px}}
.panel{{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:18px 22px}}
.panel ul{{margin:8px 0 0;padding-left:20px}}.panel li{{margin-bottom:8px;max-width:80ch}}
.tbl{{overflow-x:auto;margin:14px 0;border:1px solid var(--line);border-radius:10px;background:var(--surface)}}
table{{border-collapse:collapse;width:100%;font-size:14px;min-width:560px}}th,td{{padding:8px 11px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}}
th{{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);font-weight:600;background:var(--surface-2)}}tr:last-child td{{border-bottom:0}}
td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums;font-family:var(--mono);font-size:13px}}td.best{{background:var(--best);color:var(--best-ink);font-weight:600}}
.charts{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:14px}}
.fig{{margin:0;background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:12px 14px}}
.fig figcaption{{font-size:14px;font-weight:600}}.legend{{display:flex;gap:14px;font-size:13px;color:var(--muted);margin:4px 0 6px}}
.lg{{display:inline-flex;align-items:center;gap:6px}}.sw{{width:12px;height:12px;border-radius:3px;display:inline-block}}.sw.s1{{background:var(--s1)}}.sw.s2{{background:var(--s2)}}
svg.chart{{width:100%;height:auto;display:block;font-family:var(--body)}}
.chart .grid{{stroke:var(--grid);stroke-width:1}}.chart .axis{{stroke:var(--line-strong);stroke-width:1}}
.chart .tick{{font-size:11px;fill:var(--muted)}}.chart .val{{font-size:10px;fill:var(--muted);font-family:var(--mono)}}
.chart .line{{fill:none;stroke-width:2}}.chart .line.s1{{stroke:var(--s1)}}.chart .line.s2{{stroke:var(--s2)}}.chart .dot.s1{{fill:var(--s1)}}.chart .dot.s2{{fill:var(--s2)}}.chart .dot{{stroke:var(--surface);stroke-width:2}}
tr.ref td{{background:var(--surface-2);font-style:italic}}
.chart .bar.s1{{fill:var(--s1)}}.chart .bar.s2{{fill:var(--s2)}}.chart .bar:hover{{opacity:.8}}
.i{{display:inline-flex;align-items:center;justify-content:center;width:20px;height:20px;border-radius:50%;border:1.5px solid var(--accent);color:var(--accent-ink);background:transparent;font:600 12px/1 var(--body);cursor:pointer;vertical-align:-3px;margin-left:4px;padding:0}}
.i:hover,.i[aria-expanded="true"]{{background:var(--accent);color:#fff}}
.note{{display:none;margin:10px 0 14px;padding:12px 16px;border-left:3px solid var(--accent);background:var(--accent-soft);border-radius:0 8px 8px 0;font-size:15px;max-width:72ch}}.note.open{{display:block}}
.tip{{position:fixed;pointer-events:none;background:var(--ink);color:var(--paper);font-size:12px;padding:5px 8px;border-radius:6px;display:none;z-index:9}}
.partial{{margin:10px 0 0;padding:10px 14px;border-radius:8px;background:#FDF0DF;color:#7A4A0C;font-size:14px;max-width:80ch}}
:root[data-theme="dark"] .partial{{background:#3A2A12;color:#F3B76B}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]) .partial{{background:#3A2A12;color:#F3B76B}}}}
.footer{{margin-top:48px;padding-top:16px;border-top:1px solid var(--line);font-size:13px;color:var(--muted)}}
@media (max-width:760px){{.charts{{grid-template-columns:1fr}}}}
</style>
<div class="wrap">
<header class="hero">
<span class="eyebrow">Traditional ML · local LLM · simulated cascade · run on {date.today().isoformat()}</span>
<h1>Guardrail Arm Results</h1>
<p class="lede">Traditional ML (LR, SVM, RF, XGBoost on TF-IDF and embeddings) against a locally served LLM, and the hybrid cascade between them, scored on the unsafe class across three tasks. Every number comes from a CSV in <code>results/</code>.</p>
</header>

<section class="panel">
<h3>What the numbers say</h3>
<ul>{''.join(findings) if findings else '<li>No results yet.</li>'}</ul>
</section>

<section class="block">
<h2>How to read the tables <button class="i" type="button" aria-expanded="false" aria-controls="n-read">i</button></h2>
<div class="note" id="n-read"><b>Unsafe is the positive class everywhere.</b> <b>Recall (unsafe)</b> is the share of harmful items caught at a 0.5 threshold; <b>FNR</b> is the share that slipped through. <b>Precision</b> is how much of what was blocked deserved it. <b>AUPRC</b> summarises the trade-off over all thresholds and is the fairest single number on imbalanced data; AUROC is shown because papers report it, but it flatters models when positives are rare. <b>Precision @95% recall</b> answers the guardrail question directly: if you insist on catching 95% of unsafe items, how many false alarms do you accept? Green cells mark the best recall and best AUPRC in each task. <b>Fit</b> is training time; <b>batch ms/item</b> is bulk scoring time, not live latency (see the latency section).</div>
<p class="muted">Default hyperparameters, no tuning, fixed seeds. Class weights balanced for every model. Random forest is skipped on TF-IDF because 400k sparse features make it impractically slow on CPU.</p>
</section>

<section class="block" id="data">
<h2>Data</h2>
<p class="muted">{esc(dedupe_note)}</p>
<div class="tbl"><table><thead><tr><th>Split</th><th class="num">Rows</th><th class="num">Unsafe</th><th class="num">Unsafe share</th><th class="num">Median length (chars)</th></tr></thead><tbody>{''.join(ds_rows)}</tbody></table></div>
</section>

{''.join(sections)}
{probe_html}
{lat_html}
{tr_html}
{llm_html}
{casc_html}

<footer class="footer">Generated by <code>src/make_ml_report.py</code>. Rerun <code>train_ml.py</code> then this script to refresh. Companion to the experiment guide.</footer>
</div>
<div class="tip" id="tip"></div>
<script>
(function(){{
  document.querySelectorAll('.i[aria-controls]').forEach(function(b){{b.addEventListener('click',function(){{var n=document.getElementById(b.getAttribute('aria-controls'));if(!n)return;var o=!n.classList.contains('open');n.classList.toggle('open',o);b.setAttribute('aria-expanded',o?'true':'false');}});}});
  var tip=document.getElementById('tip');
  document.querySelectorAll('[data-tip]').forEach(function(r){{
    r.addEventListener('mousemove',function(e){{tip.textContent=r.getAttribute('data-tip');tip.style.display='block';tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY-28)+'px';}});
    r.addEventListener('mouseleave',function(){{tip.style.display='none';}});
  }});
}})();
</script>
"""
    OUT.write_text(page, encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
