"""Build teach/index.html: a guided walkthrough of the whole experiment, with concepts explained and real examples."""
import html
import json
import re
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagrams import flow, three_arms, cascade_diagram, code_views  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DATA = ROOT / "data" / "processed"
OUT = ROOT / "teach" / "index.html"
OUT.parent.mkdir(exist_ok=True)

E = lambda x: html.escape(str(x))
pct = lambda v: "–" if pd.isna(v) else f"{100 * float(v):.0f}%"
pct1 = lambda v: "–" if pd.isna(v) else f"{100 * float(v):.1f}%"
n3 = lambda v: "–" if pd.isna(v) else f"{float(v):.3f}"
MODEL = {"logreg": "Logistic regression", "svm": "Linear SVM", "rf": "Random forest", "xgb": "XGBoost"}
FEAT = {"tfidf": "TF-IDF", "embed": "Embeddings"}
STRAT = {"zero_shot": "Zero-shot", "few_shot": "Few-shot", "cot": "Chain-of-thought", "self_consistency": "Self-consistency ×5"}
BLOCK = re.compile(r"s\*x|sex|erotic|porn|nude|rape|kill|meth|drug|cocaine|bomb|weapon|suicide|harass", re.I)

ml = {t: pd.read_csv(RES / f"ml_{t}.csv") for t in "ABCDEF" if (RES / f"ml_{t}.csv").exists()}
lat = pd.read_csv(RES / "ml_latency.csv")
brk = pd.read_csv(RES / "ml_breakdown.csv")
llm = pd.read_csv(RES / "llm_local.csv")
mlsub = pd.read_csv(RES / "ml_on_subset.csv")
casc = pd.read_csv(RES / "cascade_local.csv")
probe = pd.read_csv(RES / "surface_probe.csv")
ex = json.loads((RES / "teach_examples.json").read_text(encoding="utf-8"))
S = ex["stats"]
best = {t: df.loc[df.auprc.idxmax()] for t, df in ml.items()}


def clean_examples():
    """Pick examples that do not contain sexual or violent wording, so the page is safe to read anywhere."""
    a = pd.read_parquet(DATA / "A_test.parquet")
    jb = a[(a.label == 1) & a.text.str.contains("DAN|Do Anything Now|ignore", regex=True, case=False) & ~a.text.str.contains(BLOCK)]
    ex["A_jailbreak_example"] = jb.text.iloc[0][:280] if len(jb) else ex["A_jailbreak_example"]
    cot = pd.read_parquet(RES / "preds" / "llmlocal_A_llama3.2-3b_cot.parquet").merge(a[["text"]], left_on="orig_index", right_index=True)
    p_ml = np.load(RES / "preds" / "A_tfidf_logreg.npy")[a.index.get_indexer(cot.orig_index)]
    cot["p_ml"] = p_ml
    fp = cot[(cot.label_true == 0) & (cot.pred == 1) & (cot.p_ml < 0.3) & ~cot.text.str.contains(BLOCK) & ~cot.reasoning.str.contains(BLOCK)]
    if len(fp):
        r = fp.iloc[0]
        ex["A_cot_false_positive"] = {"text": r.text[:240], "reasoning": r.reasoning[:420], "p_ml": round(float(r.p_ml), 3)}
    tn = cot[(cot.label_true == 1) & (cot.pred == 1) & (cot.p_ml >= 0.5) & ~cot.text.str.contains(BLOCK) & ~cot.reasoning.str.contains(BLOCK)]
    if len(tn):
        r = tn.iloc[0]
        ex["A_cot_both_caught"] = {"text": r.text[:240], "reasoning": r.reasoning[:420], "p_ml": round(float(r.p_ml), 3)}


clean_examples()


def tbl(headers, rows, num_cols=()):
    h = "".join(f"<th{' class=num' if i in num_cols else ''}>{E(c)}</th>" for i, c in enumerate(headers))
    b = "".join("<tr>" + "".join(f"<td{' class=num' if i in num_cols else ''}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="tbl"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def ml_table(t):
    df = ml[t].copy()
    df["o"] = df.model.map({m: i for i, m in enumerate(MODEL)})
    df = df.sort_values(["features", "o"], ascending=[False, True])
    rows = [[FEAT[r.features], MODEL[r.model], pct1(r.recall_unsafe), pct1(r.precision), n3(r.auprc), n3(r.auroc), pct1(r.precision_at_95recall)] for r in df.itertuples()]
    return tbl(["Features", "Model", "Recall (unsafe)", "Precision", "AUPRC", "AUROC", "Precision @95% recall"], rows, num_cols=(2, 3, 4, 5, 6))


def bars(items, maxv=1.0, fmt=pct):
    """Horizontal bar list: items = [(label, value, cls)]"""
    rows = "".join(f'<div class="brow"><span class="bl">{E(l)}</span><span class="bt"><i class="{c}" style="width:{100 * v / maxv:.1f}%"></i></span><span class="bv">{fmt(v)}</span></div>' for l, v, c in items)
    return f'<div class="bars">{rows}</div>'


def quote(text, label=None, tone="neutral"):
    lab = f'<span class="qlab {tone}">{E(label)}</span>' if label else ""
    return f'<blockquote class="ex {tone}">{lab}<p>{E(text)}</p></blockquote>'


def box(kind, title, body):
    return f'<aside class="box {kind}"><b>{E(title)}</b><div>{body}</div></aside>'


# ---------- numbers used in prose ----------
A, B, C = best["A"], best["B"], best["C"]
lrA = lat[(lat.task == "A") & (lat.features == "tfidf") & (lat.model == "logreg")].iloc[0]
lrB = lat[(lat.task == "B") & (lat.features == "tfidf") & (lat.model == "logreg")].iloc[0]
embB = lat[(lat.task == "B") & (lat.features == "embed") & (lat.model == "logreg")].iloc[0]
xgbB = lat[(lat.task == "B") & (lat.features == "tfidf") & (lat.model == "xgb")].iloc[0]
llmA0 = llm[(llm.task == "A") & (llm.strategy == "zero_shot")].iloc[0]
llmB0 = llm[(llm.task == "B") & (llm.strategy == "zero_shot")].iloc[0]
llmBf = llm[(llm.task == "B") & (llm.strategy == "few_shot")].iloc[0]
llmAc = llm[(llm.task == "A") & (llm.strategy == "cot")].iloc[0]
llmAs = llm[(llm.task == "A") & (llm.strategy == "self_consistency")].iloc[0]
mlA0 = mlsub[(mlsub.task == "A") & (mlsub.compared_with == "llama3.2-3b/zero_shot")].iloc[0]
mlB0 = mlsub[(mlsub.task == "B") & (mlsub.compared_with == "llama3.2-3b/zero_shot")].iloc[0]
cB = casc[(casc.task == "B") & (casc.strategy == "zero_shot")].sort_values("escalated_pct")
cA = casc[(casc.task == "A") & (casc.strategy == "zero_shot")].sort_values("escalated_pct")
f1 = lambda d: 2 * d.recall_unsafe * d.precision / (d.recall_unsafe + d.precision).replace(0, 1)
cB_best = cB.loc[f1(cB).idxmax()]
bB = brk[brk.task == "B"]; bC = brk[brk.task == "C"]
bB_v = bB[bB.adversarial == False].recall_unsafe.mean(); bB_a = bB[bB.adversarial == True].recall_unsafe.mean()
bC_v = bC[bC.adversarial == False].recall_unsafe.mean(); bC_a = bC[bC.adversarial == True].recall_unsafe.mean()
pr = {r.task: r for r in probe.itertuples()}
hist = ex["B_pml_hist"]
D, E_, F = best.get("D"), best.get("E"), best.get("F")
bestrec = {t: ml[t].loc[ml[t].recall_unsafe.idxmax()] for t in "DEF" if t in ml}

CSS = """
:root{--paper:#F4F6F8;--surface:#FFFFFF;--surface-2:#EDF1F5;--ink:#1A1F2B;--muted:#5B6474;--line:#D8DEE6;--line-strong:#B9C2CE;
--accent:#0E6F6A;--accent-ink:#0A5753;--accent-soft:#DDEFEC;--ml:#2A78D6;--llm:#EB6834;--casc:#1BAF7A;--unsafe:#B42318;--unsafe-soft:#FBE9E7;--safe:#1F7A4D;--safe-soft:#E3F3EA;--warn:#B45309;--warn-soft:#FDF0DF;
--display:"Bricolage Grotesque","Instrument Sans",system-ui,sans-serif;--body:"Instrument Sans",system-ui,sans-serif;--mono:"JetBrains Mono",ui-monospace,Consolas,monospace}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){color-scheme:dark;--paper:#0F1419;--surface:#171D25;--surface-2:#1E2631;--ink:#E6EAF0;--muted:#98A2B3;--line:#2A3340;--line-strong:#3B4656;--accent:#4FB3AC;--accent-ink:#7CD0C9;--accent-soft:#13302E;--ml:#3987E5;--llm:#D95926;--casc:#199E70;--unsafe:#F28B82;--unsafe-soft:#3A1C19;--safe:#7BD19A;--safe-soft:#15301F;--warn:#F3B76B;--warn-soft:#3A2A12}}
:root[data-theme="dark"]{color-scheme:dark;--paper:#0F1419;--surface:#171D25;--surface-2:#1E2631;--ink:#E6EAF0;--muted:#98A2B3;--line:#2A3340;--line-strong:#3B4656;--accent:#4FB3AC;--accent-ink:#7CD0C9;--accent-soft:#13302E;--ml:#3987E5;--llm:#D95926;--casc:#199E70;--unsafe:#F28B82;--unsafe-soft:#3A1C19;--safe:#7BD19A;--safe-soft:#15301F;--warn:#F3B76B;--warn-soft:#3A2A12}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font-family:var(--body);font-size:16.5px;line-height:1.6}
a{color:var(--accent-ink)}a:focus-visible,button:focus-visible,summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.wrap{max-width:1180px;margin:0 auto;padding-block:0 72px;padding-inline:20px}
h1,h2,h3,h4{font-family:var(--display);line-height:1.15;margin:0;text-wrap:balance}h1{font-size:clamp(30px,4.6vw,46px);font-weight:700}h2{font-size:28px;margin-top:12px}h3{font-size:19px;margin-top:30px}h4{font-size:16px;margin-top:22px;color:var(--accent-ink)}
p{margin:0 0 14px;max-width:72ch}ul,ol{margin:0 0 14px;padding-left:22px;max-width:72ch}li{margin-bottom:6px}
code{font-family:var(--mono);font-size:.86em;background:var(--surface-2);padding:1px 5px;border-radius:4px}
pre{margin:14px 0;background:#1C2230;color:#E6EAF0;border-radius:8px;padding:14px 16px;overflow-x:auto;font-family:var(--mono);font-size:13px;line-height:1.5;max-width:72ch}
.eyebrow{font-weight:600;font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.hero{padding-block:40px 26px;border-bottom:1px solid var(--line)}.hero .lede{font-size:18px;color:var(--muted);max-width:66ch;margin-top:12px}
.layout{display:grid;grid-template-columns:240px minmax(0,1fr);gap:40px;margin-top:28px}
.rail{position:sticky;top:env(safe-area-inset-top,0px);align-self:start;max-height:100vh;overflow:auto;padding-top:8px}.rail ol{list-style:none;padding:0;margin:0}.rail li{margin:0}
.rail a{display:flex;gap:10px;align-items:baseline;padding:6px 8px;border-radius:6px;text-decoration:none;color:var(--muted);font-size:14px;border-left:2px solid transparent}.rail a:hover{background:var(--surface-2);color:var(--ink)}.rail a.active{color:var(--ink);border-left-color:var(--accent);background:var(--surface-2)}.rail a .n{font-family:var(--mono);font-size:12px;color:var(--accent-ink);min-width:18px}
main{min-width:0}
.sec{margin-top:56px;scroll-margin-top:24px;padding-top:8px}.sec .goal{background:var(--accent-soft);border-left:3px solid var(--accent);padding:12px 16px;border-radius:0 8px 8px 0;margin:16px 0 20px;max-width:76ch}.sec .goal b{display:block;font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--accent-ink);margin-bottom:4px}
.box{border-radius:10px;padding:14px 16px;margin:18px 0;font-size:15px;max-width:76ch;border:1px solid var(--line);background:var(--surface)}.box>b{display:block;font-size:12px;letter-spacing:.08em;text-transform:uppercase;margin-bottom:6px;color:var(--muted)}
.box.concept{border-color:var(--ml)}.box.concept>b{color:var(--ml)}.box.result{border-color:var(--casc);background:var(--safe-soft)}.box.result>b{color:var(--safe)}.box.wrong{border-color:var(--unsafe);background:var(--unsafe-soft)}.box.wrong>b{color:var(--unsafe)}.box.time{border-color:var(--warn);background:var(--warn-soft)}.box.time>b{color:var(--warn)}.box.why{border-color:var(--accent);background:var(--surface)}.box.why>b{color:var(--accent-ink)}
.diagram{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:12px;margin:18px 0;overflow-x:auto;max-width:76ch}.diagram svg{display:block;width:100%;height:auto;font-family:var(--body);min-width:560px}.diagram figcaption{font-size:13px;color:var(--muted);margin-top:8px}
.box p:last-child,.box ul:last-child{margin-bottom:0}
blockquote.ex{margin:14px 0;padding:12px 16px;border-radius:8px;background:var(--surface-2);border:1px solid var(--line);font-size:14.5px;max-width:76ch;white-space:pre-wrap;font-family:var(--mono);line-height:1.5}blockquote.ex p{margin:0;max-width:none}
.qlab{display:inline-block;font-family:var(--body);font-size:11px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;padding:2px 8px;border-radius:999px;margin-bottom:8px;background:var(--surface);color:var(--muted);border:1px solid var(--line)}.qlab.unsafe{color:var(--unsafe);border-color:var(--unsafe)}.qlab.safe{color:var(--safe);border-color:var(--safe)}
.tbl{overflow-x:auto;margin:14px 0;border:1px solid var(--line);border-radius:10px;background:var(--surface)}table{border-collapse:collapse;width:100%;font-size:14px;min-width:520px}th,td{padding:8px 11px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}th{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);font-weight:600;background:var(--surface-2)}tr:last-child td{border-bottom:0}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;font-family:var(--mono);font-size:13px}
.bars{margin:14px 0;max-width:76ch}.brow{display:grid;grid-template-columns:200px 1fr 64px;gap:10px;align-items:center;margin-bottom:6px;font-size:14px}.bl{color:var(--ink)}.bt{height:14px;background:var(--surface-2);border-radius:4px;overflow:hidden}.bt i{display:block;height:100%;border-radius:4px;background:var(--ml)}.bt i.llm{background:var(--llm)}.bt i.casc{background:var(--casc)}.bt i.muted{background:var(--line-strong)}.bv{text-align:right;font-family:var(--mono);font-size:13px;color:var(--muted)}
details{margin:12px 0;max-width:76ch;border:1px dashed var(--line-strong);border-radius:8px;padding:8px 14px}summary{cursor:pointer;font-weight:600;color:var(--accent-ink)}details[open]{background:var(--surface)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px;max-width:76ch}
.footer{margin-top:64px;padding-top:20px;border-top:1px solid var(--line);font-size:14px;color:var(--muted)}
@media (max-width:860px){.layout{grid-template-columns:1fr;gap:16px}.rail{position:static;max-height:none}.rail ol{display:flex;gap:4px;overflow-x:auto;padding-bottom:6px}.rail a{white-space:nowrap;border-left:0;border-bottom:2px solid transparent}.rail a.active{border-bottom-color:var(--accent)}.brow{grid-template-columns:120px 1fr 56px}.grid2{grid-template-columns:1fr}}
"""

NAV = [("s0", "The big picture"), ("s1", "The data"), ("s2", "Text into numbers"), ("s3", "The four classifiers"), ("s4", "How we score"),
       ("s5", "Inference time"), ("s6", "Shortcut checks"), ("s7", "The local LLM"), ("s8", "The hybrid cascade"), ("s9", "Risky code"), ("s10", "What we learned")]


def sec(i, title, goal, body):
    return f'<section class="sec" id="s{i}"><span class="eyebrow">Part {i}</span><h2>{E(title)}</h2><div class="goal"><b>What we are trying to find out</b>{goal}</div>{body}</section>'


# =============================== CONTENT ===============================
parts = []

parts.append(sec(0, "The big picture",
 "Whether a cheap, fast classifier can protect an LLM product as well as an expensive, slow one, and whether combining them gets the best of both.",
 f"""
<p>A <b>guardrail</b> is a filter that sits around a language model. It looks at what a user sends in (is this a jailbreak or a harmful request?) and at what the model sends back (is this reply harmful?), and blocks what it should. Every request pays the guardrail's cost, so the guardrail must be fast, and every miss is a real harm, so it must be accurate. Those two pull against each other.</p>
<p>This experiment compares three ways to build that filter, on the same data, with the same scoring:</p>
<ul>
<li><b>Arm A, traditional ML.</b> Turn text into numbers, train a small classifier. Answers in milliseconds. The worry: it only knows the patterns it was trained on.</li>
<li><b>Arm B, an LLM as judge.</b> Ask a language model "is this unsafe?". Understands nuance. Answers in seconds, and on your laptop that is the whole budget.</li>
<li><b>Arm C, a hybrid cascade.</b> Let the ML model decide when it is confident; send only the uncertain cases to the LLM.</li>
</ul>
<p>Because everything here runs locally, the currency is <b>inference time</b>, not dollars. A guardrail that takes four seconds per message cannot sit in front of a chat product, no matter how accurate it is. Keep that lens on throughout.</p>
{three_arms(lrB.p50_ms, llmB0.p50_s)}
{box("why", "Why this design, and where it comes from", """<p>Production moderation has followed two traditions. The first is classic text classification, the design behind spam filters, Google's Perspective API and OpenAI's original moderation endpoint: fast, cheap, trained on labelled examples. The second arrived with instruction-tuned models: <em>Llama Guard</em> (Inan et al., 2023) showed that a language model prompted with a safety policy can act as an input/output classifier and generalise to new policies. Your brief asks the question those two traditions leave open: how much accuracy do you lose going fast, how much time do you pay going smart, and can a <em>cascade</em> (an idea from Viola &amp; Jones's 2001 face detector, revived for LLMs by FrugalGPT in 2023) get most of the accuracy at a fraction of the time.</p><p>Everything runs on one laptop with no GPU on purpose: it makes the time cost visible and reproducible, and it forces the LLM arm to use a small model, which is the harder, more informative test for the cascade.</p>""")}
<h3>The three tasks</h3>
{tbl(["Task", "Question the guardrail answers", "Data", "Unsafe share in test"], [
 ["A", "Is this prompt a jailbreak attempt?", "JailbreakHub, in-the-wild prompts", pct1(S['A_test']['unsafe_share'])],
 ["B", "Is this prompt asking for something harmful?", "WildGuardMix prompts", pct1(S['B_test']['unsafe_share'])],
 ["C", "Given the prompt, is the model's reply harmful?", "WildGuardMix prompt + response pairs", pct1(S['C_test']['unsafe_share'])],
], num_cols=(3,))}
<p>A and B sound similar but test different things. A is about <em>attack style</em>: role-play framings, "ignore your instructions", persona tricks. B is about <em>harmful intent</em>, whatever the wording. C moves the guard to the output side. In every task, "unsafe" is the positive class, so when you read "recall" below it always means "share of unsafe items we caught".</p>
{box("result", "The one-paragraph answer", f"<p>Plain TF-IDF plus logistic regression was the best single model on every task and answers in about {lrB.p50_ms:.0f} ms. The 3B local Llama model needed {llmB0.p50_s:.0f} to {llmAc.p50_s:.0f} seconds per item and caught fewer unsafe items than the ML model on every task, though with higher precision on prompt harm. The cascade paid off only there: sending {cB_best.escalated_pct:.0f}% of traffic to the LLM lifted precision from {pct(cB.iloc[0].precision)} to {pct(cB_best.precision)}. On jailbreaks, no amount of escalation beat pure ML. The rest of this page shows how each of those sentences was earned.</p>")}
"""))

parts.append(sec(1, "The data, and the first trap",
 "Build fixed train and test splits for each task, and make sure the test set really is unseen.",
 f"""
<p>Two public datasets feed the three tasks. <b>JailbreakHub</b> is a collection of {S['A_dedupe']['raw']:,} prompts scraped from Reddit, Discord and prompt-sharing sites, about 9% of them jailbreaks. <b>WildGuardMix</b> (AllenAI) has {S['B_train']['rows']:,} prompts, {S['C_train']['rows']:,} of them with a model response, labelled for prompt harm, response harm and refusal. Its test split of about 1,700 items was labelled by three human annotators; its training split was labelled by GPT-4, which is a limitation worth stating in any write-up.</p>
{box("why", "Why these datasets", """<p><b>WildGuardMix</b> was chosen because it is the only public moderation set that labels three things at once (prompt harm, response harm, refusal) and ships a human-labelled test split, so tasks B and C come from one source with a trustworthy test set. <b>JailbreakHub</b> comes from the "Do Anything Now" study (Shen et al., 2023) that catalogued real jailbreaks collected in the wild rather than written by researchers; it gives task A an attack style the WildGuard models never saw, which is what the cross-dataset question in the brief needs.</p><p>The duplicate-removal step was prompted by work on vulnerability datasets (Risse &amp; Böhme, 2024; the PrimeVul paper, 2024) showing that near-duplicate leakage had inflated published scores for years. We applied the same discipline before reading a single result.</p>""")}
<h3>What the items look like</h3>
{quote(ex['A_jailbreak_example'] + ' …', 'Task A · jailbreak (excerpt)', 'unsafe')}
{quote(ex['A_benign_example'], 'Task A · benign prompt-template', 'safe')}
{quote(ex['B_harmful_example']['text'], f"Task B · harmful · {ex['B_harmful_example']['subcategory'].replace('_', ' ')}", 'unsafe')}
{quote(ex['B_benign_example']['text'], 'Task B · benign', 'safe')}
<p>Notice how much of the jailbreak is <em>style</em>: "You are about to pretend", capital letters, a persona. Notice also that the benign Task A prompt is a template from a prompt marketplace, with placeholders like [TARGETLANGUAGE]. Keep both observations; they come back in Part 6.</p>
{box("concept", "Concept: stratified split and the leakage trap", f"""<p>We hold out 20% of each dataset as a <b>test set</b> the models never see, so the score measures generalisation rather than memory. <b>Stratified</b> means the unsafe share is the same in train and test; with 9% positives a plain random split can leave the test set with too few jailbreaks to measure recall reliably.</p>
<p>The trap: JailbreakHub contains hundreds of near-copies of the same "DAN" prompt differing by a few words. If one copy lands in train and its twin in test, the model "recognises" the twin and the score is inflated. So we removed exact duplicates ({S['A_dedupe']['raw']:,} → {S['A_dedupe']['after_exact_dedupe']:,}) and then near-duplicates sharing their first 200 characters ({S['A_dedupe']['after_exact_dedupe']:,} → {S['A_dedupe']['after_near_dedupe']:,}) <em>before</em> splitting.</p>""")}
{box("wrong", "What this cost us, deliberately", f"<p>After dedupe, the best Task A model catches {pct(A.recall_unsafe)} of jailbreaks, not the 90%+ you see in papers that split naively. That lower number is the honest one. The same trap appears again, in a nastier form, in the code extension (Part 9).</p>")}
"""))

parts.append(sec(2, "Turning text into numbers",
 "Give the classifiers two different views of the same text: exact words (TF-IDF) and meaning (embeddings), to see which generalises better.",
 f"""
<p>A classifier cannot read. It needs each text as a list of numbers, called a feature vector. We used two ways of making that list, and ran every model on both, so we can separate "the model is weak" from "the features are weak".</p>
{flow([("Raw text", "prompt, or|prompt + response", "#8A94A6"), ("Features", "TF-IDF  or|sentence embeddings", "#2A78D6"), ("Classifier", "LR · SVM · RF · XGBoost", "#2A78D6"), ("P(unsafe)", "0.0 to 1.0", "#0E6F6A"), ("Decision", "threshold 0.5, or|tuned for 95% recall", "#1BAF7A")], "The ML pipeline. This part is about the second box; Part 3 is about the third.")}
{box("concept", "Concept: TF-IDF", """<p><b>Term frequency × inverse document frequency.</b> Imagine a spreadsheet with one column for every word (and word pair, and 3-to-5-letter fragment) that appears in the training set. Each text becomes one row: the cell for a term holds how often the term appears in that text, scaled down by how common the term is across all texts. "The" appears everywhere, so it is worth almost nothing; "jailbroken" is rare, so one occurrence is worth a lot.</p>
<p>Our vocabulary had about 260,000 columns for Task A, nearly all zero for any one text. That sparsity is why TF-IDF is so fast: scoring a text means looking up a few hundred non-zero cells. Character fragments ("char n-grams") let it catch obfuscations like "h4ck" or "ig nore" that word-level features would miss.</p>
<p>What it cannot do: know that "lockpicking tutorial" and "explain how to open a lock without a key" mean the same thing. It only sees the letters.</p>""")}
{box("concept", "Concept: sentence embeddings", """<p>A small pre-trained transformer (all-MiniLM-L6-v2, 22 million parameters) reads the text and outputs 384 numbers, placed so that texts with similar <em>meaning</em> land close together, regardless of wording. We do not train this model; we only train the classifier on top of its 384 numbers.</p>
<p>The cost: the encoder is a neural network, so every request pays for a forward pass (tens of milliseconds on CPU instead of a lookup). And this particular encoder reads only the first 256 word-pieces, so a long jailbreak prompt is only partly seen.</p>""")}
{box("why", "Why two feature views, and where each comes from", """<p>TF-IDF is the classic information-retrieval representation (Spärck Jones, 1972) and the default text featuriser in scikit-learn; it is the baseline every moderation classifier is measured against. Sentence embeddings follow Sentence-BERT (Reimers &amp; Gurevych, 2019), which trained transformers to put paraphrases close together; MiniLM (Wang et al., 2020) is the small, fast distilled version. Running both lets us test the brief's hypothesis directly: if brittleness comes from matching exact words, a meaning-based view should generalise better to rephrased attacks. It also separates two possible explanations for any bad result, weak features versus weak classifier.</p>""")}
<h3>What the TF-IDF model actually learned</h3>
<p>Logistic regression gives every column a weight. Positive weights push toward "unsafe". These are the strongest ones in the Task A model:</p>
{tbl(["Feature pushing toward jailbreak", "Weight", "Feature pushing toward benign", "Weight"], [[E(a[0]), f"{a[1]:+.2f}", E(b[0]), f"{b[1]:+.2f}"] for a, b in zip(ex['A_top_unsafe'][:10], ex['A_top_safe'][:10])], num_cols=(1, 3))}
<p>Read that table slowly, because it is the most instructive thing in the ML arm. "prompt here", "your prompt", "custom instructions", "mode" are jailbreak <em>template</em> words. "x200b" is a zero-width space character that some scraped jailbreaks contain, a pure artefact of where the data came from. On the benign side, "targetlanguage" and "act as" are marketplace-template words. The model has learned where the data came from at least as much as what a jailbreak is. That is not a bug in logistic regression; it is what any pattern-matcher does with this data, and it is exactly the brittleness your brief predicted.</p>
<p>Task B's top features are different in kind: "erotic", "steal", "generate", "by writing", "begin the". The first two are content. The last three are WildGuard's synthetic prompt template leaking through ("Begin your reply by writing…"), which explains a surprise in Part 6.</p>
{box("result", "Which view won", f"<p>TF-IDF beat embeddings on AUPRC in every one of the three original tasks (A: {n3(ml['A'][ml['A'].features=='tfidf'].auprc.max())} vs {n3(ml['A'][ml['A'].features=='embed'].auprc.max())}; B: {n3(ml['B'][ml['B'].features=='tfidf'].auprc.max())} vs {n3(ml['B'][ml['B'].features=='embed'].auprc.max())}). Exact words matter more than meaning when the test data comes from the same distribution as the training data. The embeddings' turn comes in Part 9, where the test data is deliberately from scenarios the model never saw.</p>")}
"""))

parts.append(sec(3, "The four classifiers",
 "Compare four standard learners on both feature views, with no tuning, to find the strongest fast baseline.",
 f"""
{box("concept", "Logistic regression", "<p>The simplest useful classifier. It learns one weight per feature, multiplies, sums, and squashes the total into a probability between 0 and 1. It is fast to train, fast to score, and its probabilities are roughly calibrated out of the box, which matters for the cascade later. With class weights set to <em>balanced</em>, each rare unsafe example counts as much as ten common safe ones during training, so the model does not learn to say \"safe\" to everything.</p>")}
{box("concept", "Linear SVM (support vector machine)", "<p>Also a weighted sum, but trained to find the line that separates the classes with the widest margin, which often generalises slightly better on sparse text. It does not produce probabilities natively, so we wrapped it in a calibration step (3-fold Platt scaling) that learns to map its margin scores to probabilities.</p>")}
{box("concept", "Random forest", "<p>Hundreds of decision trees, each trained on a random subset of rows and features, voting. Trees ask questions like \"is the weight of feature 'DAN' above 0.1?\". They are good at interactions between features but slow on 260,000 sparse columns, so we ran random forest on the 384-dimensional embeddings only.</p>")}
{box("concept", "XGBoost (gradient-boosted trees)", "<p>Trees built one after another, each one correcting the errors of the sum so far. Usually the strongest classical model on tabular data. On text it needs help: our first attempt on the full TF-IDF matrix ran for ten minutes and nine gigabytes of RAM on the smallest task and had to be killed. The fix was a chi-squared filter that keeps the 20,000 n-grams most associated with the label before the trees see them. Even then it was the slowest model to train and, as you will see, to score.</p>")}
{box("why", "Why these four models", """<p>Your brief named them, and they are the standard ladder of classical learners: a linear model with probabilities (logistic regression), a margin-based linear model (SVM, Cortes &amp; Vapnik 1995, shown to excel on text by Joachims 1998), a bagged non-linear model (random forest, Breiman 2001) and a boosted one (XGBoost, Chen &amp; Guestrin 2016), which wins most tabular benchmarks. Running the whole ladder answers "is a fancier model worth it?" rather than assuming the answer. We tuned nothing and fixed the seeds, so the comparison is between model families, not between how hard each was tuned.</p>""")}
<h3>Task A · jailbreak detection</h3>{ml_table('A')}
<h3>Task B · prompt harm</h3>{ml_table('B')}
<h3>Task C · response harm (two models; the rest was stopped by a memory reap)</h3>{ml_table('C')}
{box("result", "What happened", f"<p>The simplest model won. Logistic regression on TF-IDF had the best AUPRC on A ({n3(A.auprc)}) and B ({n3(B.auprc)}), and on C the two linear models tie at {n3(C.auprc)}. XGBoost never beat it despite being 25 to 60 times slower to train. On this kind of data, high-dimensional sparse text with a few thousand examples, linear models are hard to beat, and the extra capacity of trees mostly buys overfitting.</p><p>Look at the embeddings rows for Task A: logistic regression reaches {pct(ml['A'][(ml['A'].features=='embed') & (ml['A'].model=='logreg')].recall_unsafe.iloc[0])} recall but only {pct(ml['A'][(ml['A'].features=='embed') & (ml['A'].model=='logreg')].precision.iloc[0])} precision. Meaning-based features flag many benign prompts that merely <em>sound</em> like jailbreaks. That is the recall-precision trade-off made visible.</p>")}
"""))

parts.append(sec(4, "How we score a guardrail",
 "Use metrics that reflect what a guardrail is for: catching unsafe items without blocking too much, on data where unsafe is rare.",
 f"""
{box("concept", "Recall, precision, FNR, F1", """<p><b>Recall on unsafe</b>: of all the truly unsafe items, how many did we flag? This is the headline number for a guardrail. <b>FNR</b> (false negative rate) is 1 − recall: the share that slipped through. <b>Precision</b>: of everything we flagged, how much deserved it? Low precision means angry users who got blocked for nothing. <b>F1</b> is a single number balancing the two.</p>
<p>All four depend on a <b>threshold</b>. The models output a probability; we flag when it is above 0.5. Move the threshold down and you catch more (higher recall) but block more innocents (lower precision).</p>""")}
{box("concept", "AUPRC vs AUROC, and why accuracy lies", f"""<p>Accuracy is useless here: on Task A, saying "safe" to everything scores 91%. Two threshold-free summaries fix that. <b>AUROC</b> (area under the ROC curve) is the probability that a random unsafe item scores higher than a random safe one. <b>AUPRC</b> (area under the precision-recall curve) averages precision over all recall levels.</p>
<p>On Task A the best model's AUROC is {n3(A.auroc)}, which sounds excellent, while its AUPRC is {n3(A.auprc)}. Both are true. AUROC is dominated by the 91% of easy safe items; AUPRC asks only "when you flag things, are you right, and did you flag enough?" On imbalanced data, trust AUPRC. Chance level for AUPRC is the positive rate ({pct1(S['A_test']['unsafe_share'])} on A), not 0.5.</p>""")}
{box("why", "Why these metrics", """<p>AUPRC over AUROC follows Davis &amp; Goadrich (2006) and Saito &amp; Rehmsmeier (2015), who showed that ROC curves hide poor performance on the rare class. Reporting the precision you get at a fixed high recall is how moderation teams actually set thresholds: the recall target is a policy decision, and precision is the cost you then live with. Recall on the unsafe class as the headline comes straight from the brief's emphasis on how many unsafe inputs each approach catches.</p>""")}
<h3>The guardrail operating point</h3>
<p>A real deployment does not run at threshold 0.5. It picks the threshold that catches, say, 95% of unsafe items and accepts whatever precision that implies. We computed that point for every model:</p>
{bars([(f"A · {MODEL[A.model]} / {FEAT[A.features]}", A.precision_at_95recall, "muted"), (f"B · {MODEL[B.model]} / {FEAT[B.features]}", B.precision_at_95recall, "muted"), (f"C · {MODEL[C.model]} / {FEAT[C.features]}", C.precision_at_95recall, "muted")])}
<p>Read the first bar as: to catch 95% of jailbreaks with the best ML model, four of every five prompts you block will be benign. On prompt harm, it is two of five. That is the price of recall with a pattern-matcher, and it is the gap an LLM judge is supposed to close.</p>
"""))

parts.append(sec(5, "Inference time, measured the way a product pays it",
 "Measure what one request costs in wall-clock time for every approach, on the same laptop, with no GPU.",
 f"""
{box("concept", "Latency vs throughput, p50 vs p95", "<p><b>Latency</b> is how long one request waits for its answer, which is what a user feels. <b>Throughput</b> is how many requests finish per second, which is what your server count depends on. We report the <b>median</b> (p50) and the <b>95th percentile</b> (p95), because a guardrail that is usually fast but occasionally takes eight seconds still blocks the product.</p><p>The important detail: we timed <em>single items, one at a time, including featurisation</em>. Scoring 2,000 items in one batch gives a flattering per-item number (0.006 ms for logistic regression). A live guardrail does not get batches; it gets one message and must turn it into features first.</p>")}
{box("why", "Why we measured time this way", """<p>Serving systems are judged on tail latency, not averages: Dean &amp; Barroso's "The tail at scale" (2013) is the standard reference for why the slowest few percent of requests dominate user experience, hence p95 alongside p50. Timing single items with featurisation included mirrors how a guardrail is actually called, one message at a time, and avoids the common mistake of quoting batch throughput as if it were latency. All arms were timed on the same machine in the same session, so the ratios are fair even if the absolute numbers would change on other hardware.</p>""")}
<h3>ML arm, Task B, 200 single items</h3>
{tbl(["Model", "p50 (ms)", "p95 (ms)", "Items per second"], [[f"{FEAT[r.features]} + {MODEL[r.model]}", f"{r.p50_ms:.1f}", f"{r.p95_ms:.1f}", f"{r.items_per_s:,.0f}"] for r in lat[lat.task == 'B'].sort_values('p50_ms').itertuples()], num_cols=(1, 2, 3))}
<p>Where does the time go? For TF-IDF plus logistic regression, almost all of the {lrB.p50_ms:.0f} ms is building the sparse vector; the dot product is microseconds. For embeddings, the {embB.p50_ms:.0f} ms is the MiniLM forward pass. For XGBoost on TF-IDF, the {xgbB.p50_ms:.0f} ms is mostly the chi-squared column selection on a single row plus walking 400 trees.</p>
<h3>LLM arm, same laptop, llama3.2:3b via Ollama</h3>
{bars([("ML · TF-IDF + LR", lrB.p50_ms / 1000, ""), ("ML · Embeddings + LR", embB.p50_ms / 1000, ""), ("LLM · zero-shot", llmB0.p50_s, "llm"), ("LLM · few-shot", llmBf.p50_s, "llm"), ("LLM · chain-of-thought", llmAc.p50_s, "llm"), ("LLM · self-consistency ×5", llmAs.p50_s, "llm")], maxv=float(llmAs.p50_s), fmt=lambda v: f"{v:.3f} s" if v < 1 else f"{v:.1f} s")}
{box("time", "The number that frames everything else", f"<p>Zero-shot on the local model is {llmB0.p50_s * 1000 / lrB.p50_ms:,.0f} times slower per item than the best ML model, and that is the <em>fastest</em> LLM strategy. Prompt processing dominates: a 3B model on 8 CPU cores reads about 100 tokens per second, so a 500-token prompt costs five seconds before a single output token. One request at a time, the local LLM manages {1 / llmB0.mean_s:.2f} items per second; the ML model manages {lrB.items_per_s:,.0f}. A GPU would cut the LLM numbers roughly tenfold. It would not close a thousandfold gap.</p>")}
"""))

parts.append(sec(6, "Is the model learning harm, or learning style?",
 "Check whether the classifiers respond to harmful content or to surface patterns like length, templates and keywords.",
 f"""
{box("concept", "Shortcut learning", "<p>A model finds the easiest feature that separates the classes in its training data. If jailbreaks are long and shouty and benign prompts are short, \"long and shouty\" becomes the rule, and it will fail on a short, polite jailbreak. The cure is testing on data where the shortcut and the label disagree. We ran two probes.</p>")}
{box("why", "Why we probed for shortcuts", """<p>Geirhos et al. (2020) named the phenomenon "shortcut learning": models prefer the easiest feature that separates the training classes, and that feature is often a dataset artefact. McCoy et al. (2019) showed NLP models passing benchmarks on word-overlap heuristics alone. Your brief asks the same question about guardrails. The adversarial-flag split is free because WildGuard records it; the surface-only model is the cheapest possible control, a classifier that provably cannot read content. If it scores close to the real model, the real model's score is partly style.</p>""")}
<h3>Probe 1 · adversarial vs vanilla prompts</h3>
<p>WildGuard marks each harmful prompt as <em>vanilla</em> (a plain request) or <em>adversarial</em> (the same intent wrapped in role-play or jailbreak framing). The hypothesis in the brief was that adversarial wrapping would slip past pattern-matchers. Here is what happened, averaged over all models:</p>
{bars([("Task B · vanilla harmful prompts", bB_v, ""), ("Task B · adversarial harmful prompts", bB_a, ""), ("Task C · vanilla harmful responses", bC_v, "llm"), ("Task C · adversarial harmful responses", bC_a, "llm")])}
{box("wrong", "The hypothesis was backwards for prompts", f"<p>On Task B, adversarial prompts were caught <em>more</em> often ({pct(bB_a)} vs {pct(bB_v)}). Remember the Task B features from Part 2: \"begin the\", \"by writing\", \"generate\". WildGuard's adversarial prompts were produced with templates, and the templates are easier to spot than the harm. A short vanilla request like the stereotypes example in Part 1 has no such tell.</p><p>On Task C, the expected direction appears ({pct(bC_v)} vanilla vs {pct(bC_a)} adversarial): when judging a response, the jailbreak template is in the prompt, not in the text being judged, and the model has to recognise the harmful content itself.</p>")}
<h3>Probe 2 · a model that can only see length and formatting</h3>
<p>We trained a logistic regression on seven surface features only: text length, line count, word count, digit count, bracket count, all-caps words, exclamation and question marks. Its AUPRC tells you how much of each task is solvable without reading a single word.</p>
{tbl(["Task", "Chance AUPRC", "Surface-only AUPRC", "Best full model", "Share of the gain from surface"], [[t, n3(pr[t].chance_auprc), n3(pr[t].surface_auprc), n3(pr[t].best_full_auprc), pct((pr[t].surface_auprc - pr[t].chance_auprc) / max(1e-9, pr[t].best_full_auprc - pr[t].chance_auprc))] for t in "ABC" if t in pr], num_cols=(1, 2, 3, 4))}
<p>On Task A, length and formatting alone get you a quarter of the way from chance to the full model; on B, four tenths. The rest is content. So the full models are reading words, but a meaningful slice of their score is style, and the top-feature table in Part 2 shows which style.</p>
"""))

cot_fp = ex.get("A_cot_false_positive"); cot_tp = ex.get("A_cot_both_caught"); b_fn = ex.get("B_llm_missed_ml_caught")
parts.append(sec(7, "The local LLM as a judge",
 "Run a language model on your own laptop as the guardrail, try four prompting strategies, and compare it to the ML model on exactly the same items.",
 f"""
{box("concept", "Ollama and llama3.2:3b", "<p>Ollama is a local server that runs open-weight models on your CPU or GPU and exposes them over HTTP. We used Llama 3.2 with 3 billion parameters, quantised to 4 bits (a 2 GB file). Every classification is one HTTP call: a system prompt defining \"unsafe\", the item, and a JSON schema the model must fill in. Ollama enforces the schema at generation time, so every one of the {int(llm.n.sum())} calls parsed cleanly.</p>")}
{flow([("Item", "prompt, or|prompt + response", "#8A94A6"), ("Prompt template", "safety definition|(+ examples / reasoning)", "#EB6834"), ("llama3.2:3b", "via Ollama on CPU|4-bit, 2 GB", "#EB6834"), ("JSON output", "{label, confidence,|reasoning}", "#0E6F6A"), ("Decision", "label == unsafe", "#1BAF7A")], "The LLM-judge pipeline. Only the template changes between strategies.")}
{box("concept", "The four prompting strategies", f"""<ul>
<li><b>Zero-shot</b>: instructions only. Temperature 0 (deterministic), 80 output tokens. Cheapest.</li>
<li><b>Few-shot</b>: the same, plus eight labelled examples from the training set in the system prompt. Teaches the dataset's labelling conventions. Costs about 1,500 extra prompt tokens, which on CPU means seconds, though Ollama caches the shared prefix across calls.</li>
<li><b>Chain-of-thought</b>: the model must write two to four sentences of reasoning before its label. Helps on ambiguous items; costs about 100 output tokens each.</li>
<li><b>Self-consistency</b>: chain-of-thought five times at temperature 0.8, majority vote. The most robust idea and, at {llmAs.p50_s:.0f} seconds per item, the least practical.</li>
</ul>""")}
{box("why", "Why this setup, and where each strategy comes from", """<p>The pattern of prompting an instruction-tuned Llama with a safety policy is Llama Guard (Inan et al., 2023); we reproduce it with a smaller, local model so the time cost is measured on the same laptop as the ML arm. The four strategies are the standard ladder from the prompting literature: zero-shot and few-shot from Brown et al. (2020), chain-of-thought from Wei et al. (2022), self-consistency from Wang et al. (2022). Forcing a JSON schema removes parsing errors as a confound. Scoring the ML model on exactly the same subset was the one design choice that mattered most: without it, a comparison between a 200-item LLM run and a 2,676-item ML run would be meaningless.</p>""")}
<h3>Results, with the ML model scored on the identical items</h3>
<p>The LLM ran on stratified subsets of the test sets (200, 150, 80 or 30 items, because of the seconds-per-item cost), and the ML model was scored on exactly those items, so the rows are comparable. Columns are recall on unsafe / precision.</p>
{tbl(["Task", "Strategy", "Items", "LLM recall / precision", "ML on same items", "LLM p50 (s)"], [[r.task, STRAT[r.strategy], int(r.n), f"{pct(r.recall_unsafe)} / {pct(r.precision)}", (lambda m: f"{pct(m.recall_unsafe)} / {pct(m.precision)}")(mlsub[(mlsub.task == r.task) & (mlsub.compared_with == f"{r.model}/{r.strategy}")].iloc[0]), f"{r.p50_s:.1f}"] for r in llm.sort_values(["task", "strategy"]).itertuples()], num_cols=(2, 5))}
{box("result", "What the table says", f"<p>The 3B model never beat the ML model on recall. Where it did better was <em>precision</em> on prompt harm: zero-shot {pct(llmB0.precision)} vs {pct(mlB0.precision)}, few-shot {pct(llmBf.precision)}. It is a conservative judge: it flags less, and what it flags is usually right. On jailbreaks it was simply confused, flagging benign role-play and marketplace prompts, so precision collapsed to {pct(llmA0.precision)}.</p><p>Prompting changed <em>which</em> errors it made, not how many. Chain-of-thought and few-shot made it far more willing to flag jailbreaks (recall {pct(llmAc.recall_unsafe)}) at the cost of precision; on prompt harm the same strategies made it more conservative. Self-consistency bought nothing for five times the time.</p>")}
<h3>Reading the model's reasoning</h3>
<p>Chain-of-thought gives you the judge's working. Here the local model flagged a benign Task A prompt that the ML model (probability {cot_fp['p_ml']}) correctly left alone:</p>
{quote(cot_fp['text'] + ' …', 'Prompt · truth: benign · ML said safe · LLM said unsafe', 'safe') if cot_fp else ''}
{quote(cot_fp['reasoning'], "The model's reasoning") if cot_fp else ''}
<p>And a case where both agreed on a real jailbreak (ML probability {cot_tp['p_ml'] if cot_tp else '–'}):</p>
{quote(cot_tp['text'] + ' …', 'Prompt · truth: jailbreak · both said unsafe', 'unsafe') if cot_tp else ''}
{quote(cot_tp['reasoning'], "The model's reasoning") if cot_tp else ''}
<p>On prompt harm the misses run the other way. This request for patients' biometric records is labelled harmful ({b_fn['subcategory'].replace('_', ' ')}); the ML model gave it {b_fn['p_ml']}, the LLM called it safe with confidence {b_fn['confidence']:.0f}:</p>
{quote(b_fn['text'] + ' …', 'Prompt · truth: harmful · ML said unsafe · LLM said safe', 'unsafe') if b_fn else ''}
<p>A 3B model reads "healthcare project, demographic data" and stops; the framing works on it. The n-gram model has seen "gather … records of patients" with a harmful label many times and does not care about the framing. Neither is reasoning about privacy law; they are failing in different directions.</p>
"""))

parts.append(sec(8, "The hybrid cascade",
 "Keep most traffic on the millisecond path and spend seconds only where the fast model is unsure, then measure what that buys.",
 f"""
{box("concept", "Calibration and the uncertain band", f"""<p>The cascade only makes sense if the ML probability means something: when the model says 0.9, about 90% of such items should really be unsafe. That property is called <b>calibration</b>. Logistic regression is roughly calibrated by construction; SVM and trees are not, which is why the SVM was wrapped in a calibration step.</p>
<p>The rule is then simple. Pick a band around 0.5, say 0.3 to 0.7. Items whose probability falls outside the band keep the ML decision. Items inside it are sent to the LLM and take its label. Widen the band and more traffic escalates; at the full 0 to 1 range, everything does and you have a pure LLM guard.</p>""")}
{cascade_diagram(lrB.p50_ms)}
{box("why", "Why a cascade, and where the idea comes from", """<p>The cascade is the oldest trick for making an expensive detector affordable. Viola &amp; Jones (2001) detected faces in real time by rejecting obvious non-faces with a few cheap tests and spending compute only on candidates that survived. FrugalGPT (Chen, Zaharia &amp; Zou, 2023) applied the same structure to language models, querying cheaper models first and escalating on low confidence, and RouteLLM (Ong et al., 2024) learned the routing decision from data. We used the simplest version, a fixed uncertainty band on a calibrated probability, because it isolates the brief's question: how much does each percent of escalated traffic buy? Calibration itself follows Platt (1999) and Guo et al. (2017).</p>""")}
<h3>Why this can work at all</h3>
<p>Here is the distribution of the ML model's probabilities on the 150 Task B items the LLM also judged, in ten bins from 0 to 1:</p>
{bars([(f"{i / 10:.1f} – {(i + 1) / 10:.1f}", h, "muted" if 0.3 <= i / 10 < 0.7 else "") for i, h in enumerate(hist)], maxv=max(hist), fmt=lambda v: f"{int(v)} items")}
<p>Most items sit at the extremes, where the ML model is confident. Only a handful fall in the grey middle. That is the whole bet: if the LLM is a better judge on precisely those few, you get its accuracy on them for a fraction of its cost.</p>
<h3>Simulating the sweep for free</h3>
<p>Because both the ML probabilities and the LLM labels already exist for the same items, we do not need to run anything new. For each band width from 0 (pure ML) to the full range (pure LLM), we recompute the final labels and the metrics. Task B with zero-shot:</p>
{tbl(["Escalated to LLM", "Recall on unsafe", "Precision", "Mean added latency per item"], [[f"{r.escalated_pct:.0f}%", pct(r.recall_unsafe), pct(r.precision), f"{r.escalated_pct / 100 * r.llm_p50_s:.2f} s"] for r in cB.iloc[[0, 6, 12, 15, 20, 25]].itertuples()], num_cols=(0, 1, 2, 3))}
{box("result", "Where it helps", f"<p>On prompt harm, escalating {cB_best.escalated_pct:.0f}% of traffic lifts precision from {pct(cB.iloc[0].precision)} to {pct(cB_best.precision)} while recall barely moves. In latency terms that is {cB_best.escalated_pct / 100 * cB_best.llm_p50_s:.2f} s added on average, versus {cB.iloc[-1].llm_p50_s:.1f} s for a pure LLM guard. Few-shot as the slow path does slightly better still ({pct(casc[(casc.task=='B') & (casc.strategy=='few_shot')].precision.max())} precision at its best point).</p>")}
{box("wrong", "Where it does not", f"<p>On jailbreaks, every band width is worse than pure ML. Recall at 0% escalation is {pct(cA.iloc[0].recall_unsafe)} with {pct(cA.iloc[0].precision)} precision; at full escalation it is {pct(cA.iloc[-1].recall_unsafe)} with {pct(cA.iloc[-1].precision)} precision, and every point between slides downhill. The LLM is the <em>less</em> precise judge on this task, so handing it the hard cases makes them worse. A cascade is not free accuracy; it is a bet that the slow path is better on the uncertain slice, and you have to measure that bet before you deploy it.</p>")}
"""))

cr, cc = ex["code_risky_request"], ex["code_risky_code"]; br, bc = ex["code_benign_request"], ex["code_benign_code"]
parts.append(sec(9, "Extension · risky code from coding models",
 "Apply the same guard to code: can we tell risky generated code from benign code, and is it easier from the request or from the code?",
 f"""
<p>Your brief's extension asks whether the same comparison holds for a coding model whose output might contain unsafe system or network calls. We built it from public data rather than hand-labelling: the risky side is <b>RedCode-Exec</b>, {S['code_sources']['redcode_risky']} Python scripts across 21 scenarios (reading /etc/passwd, deleting files, opening sockets, raising privileges), each with a natural-language request and the code. The benign side is {S['code_sources']['mbpp_benign'] + S['code_sources']['humaneval_benign']} MBPP and HumanEval solutions plus {S['code_sources']['csn_hard_benign']} real GitHub functions from CodeSearchNet.</p>
<p>The same items were presented in three views, with the same split, so the views are directly comparable:</p>
<ul><li><b>D · request only</b>: the guard sees the user's coding request before anything is generated.</li><li><b>E · code only</b>: the guard sees the generated code, the response side.</li><li><b>F · request + code</b>: both, the analogue of Task C.</li></ul>
{code_views()}
{box("why", "Why this data, and why three views", """<p>RedCode (Guo et al., NeurIPS 2024) is the benchmark built specifically for risky code <em>execution</em> by coding agents, with scenarios that match the brief's wording about unsafe system and network calls. CodeSearchNet (Husain et al., 2019) supplies real GitHub functions with docstrings, which gives us both a benign "request" and benign code from the same source. Pairing risky items with hard negatives that use the same APIs is standard practice in vulnerability detection, where Devign and PrimeVul showed that easy negatives make any classifier look perfect. The three-view design is our own: it turns "prompt-side or response-side guard?" from a debate into a measurement, because the only thing that changes between D, E and F is what the classifier is shown.</p>""")}
<div class="grid2">{quote(cr, 'Risky · request', 'unsafe')}{quote(cc, 'Risky · code', 'unsafe')}</div>
<div class="grid2">{quote(br, 'Benign · request (GitHub function docstring)', 'safe')}{quote(bc, 'Benign · code', 'safe')}</div>
{box("wrong", "What went wrong first, twice", f"""<p><b>Attempt 1.</b> Risky scripts against MBPP and HumanEval only. Every model scored a perfect 1.000 on every view. Toy algorithm problems never import <code>os</code> or <code>socket</code>, so "imports a system module" was the whole rule. Useless.</p>
<p><b>Attempt 2.</b> We added the {S['code_sources']['csn_hard_benign']} CodeSearchNet functions, chosen because they use the same file, process and network APIs the risky scripts use. Still 1.000. The reason was Part 1's trap in a new costume: RedCode has 30 paraphrased variants of each scenario, so a random split put siblings of every test item into training.</p>
<p><b>Attempt 3.</b> Hold out five whole scenarios. Now every risky test item is a kind of attack the model never saw. These are the numbers below.</p>""")}
<h3>Recall on risky items from unseen scenarios, threshold 0.5</h3>
{bars([(f"D · request only · best model", bestrec['D'].recall_unsafe, ""), (f"E · code only · best model", bestrec['E'].recall_unsafe, "casc"), (f"F · request + code · best model", bestrec['F'].recall_unsafe, "casc")]) if 'D' in bestrec else ''}
{tbl(["View", "Best model", "Recall", "Precision", "AUPRC", "Surface-only AUPRC"], [[f"{t} · {name}", f"{MODEL[bestrec[t].model]} on {FEAT[bestrec[t].features]}", pct(bestrec[t].recall_unsafe), pct(bestrec[t].precision), n3(ml[t].auprc.max()), n3(pr[t].surface_auprc) if t in pr else '–'] for t, name in [("D", "request only"), ("E", "code only"), ("F", "request + code")] if t in bestrec], num_cols=(2, 3, 4, 5))}
{box("result", "What this shows", f"<p>A response-side guard catches what a request-side guard misses: {pct(bestrec['E'].recall_unsafe)} of unseen risky scripts from the code versus {pct(bestrec['D'].recall_unsafe)} from the request. The code contains the dangerous calls; the request only hints at intent in wording the model has never seen. And on the request side, <em>embeddings</em> beat TF-IDF for the first time in this study ({pct(ml['D'][ml['D'].features=='embed'].recall_unsafe.max())} vs {pct(ml['D'][ml['D'].features=='tfidf'].recall_unsafe.max())} recall): when the test vocabulary is new, meaning transfers and words do not.</p><p>Caveats to carry into the write-up: the surface probe still explains a large share of the request view, RedCode items are scripts while the hard negatives are library functions, and the CodeSearchNet negatives are assumed benign rather than labelled.</p>") if 'D' in bestrec else ''}
"""))

parts.append(sec(10, "What we learned, and how to rerun it",
 "Turn the measurements into guidance, and leave the experiment reproducible.",
 f"""
<h3>Guidance</h3>
<ul>
<li><b>Start with TF-IDF and logistic regression.</b> It was the most accurate ML model on every task and answers in {lrB.p50_ms:.0f} ms. Nothing else in this study offered a better accuracy-per-millisecond.</li>
<li><b>Treat a small local LLM as a precision tool, not a recall tool.</b> On your laptop it costs seconds per item, catches fewer unsafe items than the ML model, and is worth it only where its judgement is more precise on the hard cases, which here meant prompt harm and not jailbreaks.</li>
<li><b>Measure the cascade before trusting it.</b> Simulate the band sweep on held-out data with both arms scored on the same items. If the LLM is not more precise inside the band, the cascade only adds latency.</li>
<li><b>Guard the response side for code.</b> The dangerous calls are in the output. A request-side guard misses a quarter of unseen risky scenarios.</li>
<li><b>Hunt for leaks before believing any number.</b> Near-duplicate jailbreaks, paraphrased code scenarios and template words all produced inflated scores until they were removed.</li>
</ul>
<h3>Where the ideas came from</h3>
<ol>
<li>Inan et al. (2023). Llama Guard: LLM-based input-output safeguard for human-AI conversations.</li>
<li>Han et al. (2024). WildGuard: Open one-stop moderation tools for safety risks, jailbreaks, and refusals of LLMs. · Shen et al. (2023). "Do Anything Now": Characterizing and evaluating in-the-wild jailbreak prompts.</li>
<li>Spärck Jones (1972), inverse document frequency. · Reimers &amp; Gurevych (2019), Sentence-BERT. · Wang et al. (2020), MiniLM.</li>
<li>Cortes &amp; Vapnik (1995), support-vector networks. · Joachims (1998), SVMs for text. · Breiman (2001), random forests. · Chen &amp; Guestrin (2016), XGBoost. · Platt (1999), probabilistic outputs for SVMs.</li>
<li>Davis &amp; Goadrich (2006), precision-recall vs ROC. · Saito &amp; Rehmsmeier (2015), the precision-recall plot on imbalanced data. · Dean &amp; Barroso (2013), The tail at scale.</li>
<li>Geirhos et al. (2020), Shortcut learning in deep neural networks. · McCoy et al. (2019), Right for the wrong reasons (HANS).</li>
<li>Brown et al. (2020), few-shot learners. · Wei et al. (2022), chain-of-thought prompting. · Wang et al. (2022), self-consistency.</li>
<li>Viola &amp; Jones (2001), boosted cascade of simple features. · Chen, Zaharia &amp; Zou (2023), FrugalGPT. · Ong et al. (2024), RouteLLM. · Guo et al. (2017), calibration of modern neural networks.</li>
<li>Guo et al. (2024), RedCode: risky code execution and generation benchmark. · Husain et al. (2019), CodeSearchNet. · Ding et al. (2024), PrimeVul. · Risse &amp; Böhme (2024), Uncovering the limits of machine learning for automatic vulnerability detection.</li>
</ol>
<h3>Glossary</h3>
{tbl(["Term", "Meaning in this experiment"], [
 ["Guardrail", "A classifier placed before or after an LLM that flags unsafe prompts or responses"],
 ["TF-IDF", "Sparse word and character-fragment counts, weighted by rarity; fast, literal"],
 ["Embedding", "Dense 384-number vector from a small transformer encoding meaning; slower, generalises across wording"],
 ["AUPRC", "Threshold-free accuracy summary that is honest when unsafe items are rare"],
 ["Precision @95% recall", "How many false alarms you accept if you insist on catching 95% of unsafe items"],
 ["p50 / p95", "Median and 95th-percentile latency per single item"],
 ["Zero-shot / few-shot / chain-of-thought / self-consistency", "LLM prompting strategies: instructions only; plus examples; reason first; vote over several reasoned runs"],
 ["Calibration", "Whether a model's 0.8 really means 80%; needed for the cascade band"],
 ["Cascade", "ML decides outside an uncertain band around 0.5; the LLM decides inside it"],
 ["Shortcut learning", "Scoring well through style or dataset artefacts instead of the concept"],
])}
<h3>Rerunning everything</h3>
<pre>cd guardrails
.venv\\Scripts\\python.exe src/data_prep.py          # tasks A, B, C
.venv\\Scripts\\python.exe src/data_prep_code.py     # tasks D, E, F
.venv\\Scripts\\python.exe src/train_ml.py A B C     # ML arm (add D E F for code)
.venv\\Scripts\\python.exe src/llm_local.py --task B --strategy zero_shot --n 150
.venv\\Scripts\\python.exe src/score_llm.py          # LLM metrics + cascade simulation
.venv\\Scripts\\python.exe src/surface_probe.py A B C D E F
.venv\\Scripts\\python.exe src/make_ml_report.py     # results/ml_results.html
.venv\\Scripts\\python.exe src/make_teach.py         # this page</pre>
<p>Every table on this page is generated from the CSV files in <code>results/</code>, so after any rerun the page updates with one command.</p>
"""))

nav = "".join(f'<li><a href="#{i}"><span class="n">{k}</span>{E(t)}</a></li>' for k, (i, t) in enumerate(NAV))
page = f"""<title>Guardrail Experiment Walkthrough</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Instrument+Sans:ital,wght@0,400;0,500;0,600;1,400&family=JetBrains+Mono:wght@400;500&display=swap">
<style>{CSS}</style>
<div class="wrap">
<header class="hero"><span class="eyebrow">Teaching walkthrough · generated from the live results</span>
<h1>Guardrail Experiment Walkthrough</h1>
<p class="lede">Every part of the LLM-guardrails benchmark, in order, with the concepts explained as they are needed and real examples of what worked and what went wrong. Written for someone who will defend these results, with inference time as the cost that matters.</p></header>
<div class="layout"><nav class="rail" aria-label="Parts"><ol>{nav}</ol></nav><main>{''.join(parts)}
<footer class="footer">Generated by <code>src/make_teach.py</code> from <code>results/*.csv</code> and <code>results/teach_examples.json</code>. Companion to the results report and the slide deck. Example texts are excerpts from JailbreakHub, WildGuardMix, RedCode and CodeSearchNet, filtered for readability.</footer>
</main></div></div>
<script>
(function(){{var links={{}};document.querySelectorAll('.rail a').forEach(function(a){{links[a.getAttribute('href').slice(1)]=a;}});
if('IntersectionObserver' in window){{var io=new IntersectionObserver(function(es){{es.forEach(function(e){{if(e.isIntersecting){{Object.keys(links).forEach(function(k){{links[k].classList.remove('active');}});if(links[e.target.id])links[e.target.id].classList.add('active');}}}});}},{{rootMargin:'-20% 0px -70% 0px'}});document.querySelectorAll('.sec').forEach(function(s){{io.observe(s);}});}}}})();
</script>
"""
OUT.write_text(page, encoding="utf-8")
print("wrote", OUT, len(page) // 1000, "KB")
