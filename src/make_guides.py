"""Build guide/arm_a_traditional_ml.html, guide/arm_b_llm.html, guide/arm_c_hybrid.html: one narrative page per arm."""
import html
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "guide"
OUT.mkdir(exist_ok=True)

E = lambda x: html.escape(str(x))
pct = lambda v: "–" if pd.isna(v) else f"{100 * float(v):.0f}%"
pct1 = lambda v: "–" if pd.isna(v) else f"{100 * float(v):.1f}%"
n3 = lambda v: "–" if pd.isna(v) else f"{float(v):.3f}"
MODEL = {"logreg": "Logistic regression", "svm": "Linear SVM", "rf": "Random forest", "xgb": "XGBoost"}
FEAT = {"tfidf": "TF-IDF", "embed": "Embeddings"}
STRAT = {"zero_shot": "Zero-shot", "few_shot": "Few-shot", "cot": "Chain-of-thought", "self_consistency": "Self-consistency ×5"}
TASK = {"A": "Task A · Jailbreak detection", "B": "Task B · Prompt harm", "C": "Task C · Response harm"}

ml = {t: pd.read_csv(RES / f"ml_{t}.csv") for t in "ABC"}
lat = pd.read_csv(RES / "ml_latency.csv")
brk = pd.read_csv(RES / "ml_breakdown.csv")
llm = pd.read_csv(RES / "llm_local.csv")
mlsub = pd.read_csv(RES / "ml_on_subset.csv")
casc = pd.read_csv(RES / "cascade_local.csv")
probe = pd.read_csv(RES / "surface_probe.csv").set_index("task")
S = json.loads((RES / "data_stats.json").read_text())
ex = json.loads((RES / "teach_examples.json").read_text(encoding="utf-8"))
best = {t: df.loc[df.auprc.idxmax()] for t, df in ml.items()}
lrB = lat[(lat.task == "B") & (lat.features == "tfidf") & (lat.model == "logreg")].iloc[0]
embB = lat[(lat.task == "B") & (lat.features == "embed") & (lat.model == "logreg")].iloc[0]
xgbB = lat[(lat.task == "B") & (lat.features == "tfidf") & (lat.model == "xgb")].iloc[0]
L = {(r.task, r.strategy): r for r in llm.itertuples()}
M = {(r.task, r.compared_with.split("/")[1]): r for r in mlsub.itertuples()}
casc["f1"] = 2 * casc.recall_unsafe * casc.precision / (casc.recall_unsafe + casc.precision).replace(0, 1)

CSS = """
:root{--paper:#F4F6F8;--surface:#FFFFFF;--surface-2:#EDF1F5;--ink:#1A1F2B;--muted:#5B6474;--line:#D8DEE6;--line-strong:#B9C2CE;--accent:#0E6F6A;--accent-ink:#0A5753;--accent-soft:#DDEFEC;
--ml:#2A78D6;--ml-soft:#E3EEFB;--llm:#EB6834;--llm-soft:#FDEBE3;--casc:#1BAF7A;--casc-soft:#E3F6EE;--unsafe:#B42318;--unsafe-soft:#FBE9E7;--safe:#1F7A4D;--warn:#B45309;--warn-soft:#FDF0DF;
--display:"Bricolage Grotesque","Instrument Sans",system-ui,sans-serif;--body:"Instrument Sans",system-ui,sans-serif;--mono:"JetBrains Mono",ui-monospace,Consolas,monospace}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){color-scheme:dark;--paper:#0F1419;--surface:#171D25;--surface-2:#1E2631;--ink:#E6EAF0;--muted:#98A2B3;--line:#2A3340;--line-strong:#3B4656;--accent:#4FB3AC;--accent-ink:#7CD0C9;--accent-soft:#13302E;--ml:#3987E5;--ml-soft:#162640;--llm:#D95926;--llm-soft:#3A2015;--casc:#199E70;--casc-soft:#13302A;--unsafe:#F28B82;--unsafe-soft:#3A1C19;--safe:#7BD19A;--warn:#F3B76B;--warn-soft:#3A2A12}}
:root[data-theme="dark"]{color-scheme:dark;--paper:#0F1419;--surface:#171D25;--surface-2:#1E2631;--ink:#E6EAF0;--muted:#98A2B3;--line:#2A3340;--line-strong:#3B4656;--accent:#4FB3AC;--accent-ink:#7CD0C9;--accent-soft:#13302E;--ml:#3987E5;--ml-soft:#162640;--llm:#D95926;--llm-soft:#3A2015;--casc:#199E70;--casc-soft:#13302A;--unsafe:#F28B82;--unsafe-soft:#3A1C19;--safe:#7BD19A;--warn:#F3B76B;--warn-soft:#3A2A12}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font-family:var(--body);font-size:17px;line-height:1.62}
a{color:var(--accent-ink)}a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.wrap{max-width:900px;margin:0 auto;padding-block:0 72px;padding-inline:20px}
.topnav{display:flex;gap:6px;flex-wrap:wrap;padding-block:16px;border-bottom:1px solid var(--line);font-size:14px}.topnav a{text-decoration:none;padding:6px 12px;border-radius:999px;color:var(--muted);border:1px solid var(--line)}.topnav a.cur{color:var(--ink);background:var(--surface);border-color:var(--line-strong);font-weight:600}
h1,h2,h3,h4{font-family:var(--display);line-height:1.15;margin:0;text-wrap:balance}h1{font-size:clamp(32px,5vw,48px);font-weight:700}h2{font-size:28px;margin-top:56px;padding-top:8px}h3{font-size:20px;margin-top:30px}h4{font-size:16px;margin-top:18px}
p{margin:0 0 14px}ul,ol{margin:0 0 14px;padding-left:22px}li{margin-bottom:6px}
code{font-family:var(--mono);font-size:.86em;background:var(--surface-2);padding:1px 5px;border-radius:4px}
.hero{padding-block:36px 24px}.hero .lede{font-size:19px;color:var(--muted);margin-top:12px}.kicker{display:inline-block;font-weight:600;font-size:12px;letter-spacing:.08em;text-transform:uppercase;padding:4px 10px;border-radius:999px;margin-bottom:14px}
.A .kicker{background:var(--ml-soft);color:var(--ml)}.B .kicker{background:var(--llm-soft);color:var(--llm)}.C .kicker{background:var(--casc-soft);color:var(--casc)}
.summary{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:22px 0}.summary div{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px}.summary b{display:block;font-family:var(--display);font-size:26px;color:var(--accent-ink)}.summary span{font-size:13px;color:var(--muted)}
.algo{border:1px solid var(--line);border-radius:12px;padding:18px 20px;margin:18px 0;background:var(--surface)}.algo h3{margin-top:0}.algo .meta{display:grid;grid-template-columns:120px 1fr;gap:6px 14px;font-size:15px;margin-top:10px}.algo .meta dt{color:var(--muted);font-weight:600}.algo .meta dd{margin:0}
.formula{font-family:var(--mono);font-size:14px;background:var(--surface-2);padding:10px 14px;border-radius:8px;margin:10px 0;overflow-x:auto}
.callout{border-radius:10px;padding:14px 18px;margin:18px 0;font-size:16px}.callout.result{background:var(--casc-soft);border-left:4px solid var(--casc)}.callout.wrong{background:var(--unsafe-soft);border-left:4px solid var(--unsafe)}.callout.time{background:var(--warn-soft);border-left:4px solid var(--warn)}.callout.idea{background:var(--accent-soft);border-left:4px solid var(--accent)}.callout b.t{display:block;font-size:12px;letter-spacing:.08em;text-transform:uppercase;margin-bottom:4px;color:var(--muted)}.callout p:last-child{margin-bottom:0}
.diagram{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:12px;margin:18px 0;overflow-x:auto}.diagram svg{display:block;width:100%;height:auto;font-family:var(--body);min-width:600px}.diagram figcaption{font-size:13px;color:var(--muted);margin-top:8px}
.tbl{overflow-x:auto;margin:14px 0;border:1px solid var(--line);border-radius:10px;background:var(--surface)}table{border-collapse:collapse;width:100%;font-size:14.5px;min-width:520px}th,td{padding:8px 11px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}th{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);font-weight:600;background:var(--surface-2)}tr:last-child td{border-bottom:0}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;font-family:var(--mono);font-size:13px}td.best{background:var(--casc-soft);font-weight:600}
.bars{margin:14px 0}.brow{display:grid;grid-template-columns:230px 1fr 70px;gap:10px;align-items:center;margin-bottom:7px;font-size:14.5px}.bt{height:14px;background:var(--surface-2);border-radius:4px;overflow:hidden}.bt i{display:block;height:100%;border-radius:4px;background:var(--ml)}.bt i.llm{background:var(--llm)}.bt i.casc{background:var(--casc)}.bt i.muted{background:var(--line-strong)}.bv{text-align:right;font-family:var(--mono);font-size:13px;color:var(--muted)}
blockquote.ex{margin:14px 0;padding:12px 16px;border-radius:8px;background:var(--surface-2);border:1px solid var(--line);font-size:14px;white-space:pre-wrap;font-family:var(--mono);line-height:1.5}blockquote.ex p{margin:0}.qlab{display:inline-block;font-family:var(--body);font-size:11px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;padding:2px 8px;border-radius:999px;margin-bottom:8px;background:var(--surface);color:var(--muted);border:1px solid var(--line)}
.refs{font-size:14.5px;color:var(--muted)}.refs li{margin-bottom:8px}
.footer{margin-top:56px;padding-top:18px;border-top:1px solid var(--line);font-size:14px;color:var(--muted)}
@media (max-width:720px){.summary{grid-template-columns:1fr}.brow{grid-template-columns:120px 1fr 60px}.algo .meta{grid-template-columns:1fr}}
"""


def tbl(headers, rows, num_cols=(), best_col=None):
    h = "".join(f"<th{' class=num' if i in num_cols else ''}>{E(c)}</th>" for i, c in enumerate(headers))
    out = []
    for r in rows:
        cells = []
        for i, c in enumerate(r):
            cls = "num" if i in num_cols else ""
            if best_col is not None and i == best_col and isinstance(c, tuple):
                cls += " best" if c[1] else ""; c = c[0]
            cells.append(f"<td class='{cls}'>{c}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="tbl"><table><thead><tr>{h}</tr></thead><tbody>{"".join(out)}</tbody></table></div>'


def bars(items, maxv=1.0, fmt=pct):
    rows = "".join(f'<div class="brow"><span>{E(l)}</span><span class="bt"><i class="{c}" style="width:{100 * v / maxv:.1f}%"></i></span><span class="bv">{fmt(v)}</span></div>' for l, v, c in items)
    return f'<div class="bars">{rows}</div>'


def callout(kind, title, body):
    return f'<div class="callout {kind}"><b class="t">{E(title)}</b>{body}</div>'


def algo(name, idea, how, why, inspired, result=None):
    r = f"<dt>Here</dt><dd>{result}</dd>" if result else ""
    return f'<div class="algo"><h3>{E(name)}</h3><p>{idea}</p>{how}<dl class="meta"><dt>Why chosen</dt><dd>{why}</dd><dt>Inspired by</dt><dd>{inspired}</dd>{r}</dl></div>'


def quote(text, label):
    return f'<blockquote class="ex"><span class="qlab">{E(label)}</span><p>{E(text)}</p></blockquote>'


import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagrams import flow, cascade_diagram  # noqa: E402


def page(cls, kicker, title, lede, summary, body, cur):
    nav = "".join(f'<a href="{f}" class="{"cur" if f == cur else ""}">{t}</a>' for f, t in [("arm_a_traditional_ml.html", "Arm A · Traditional ML"), ("arm_b_llm.html", "Arm B · LLM judge"), ("arm_c_hybrid.html", "Arm C · Hybrid cascade")])
    return f"""<title>{E(title)}</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Instrument+Sans:ital,wght@0,400;0,500;0,600;1,400&family=JetBrains+Mono:wght@400;500&display=swap">
<style>{CSS}</style>
<div class="wrap {cls}"><nav class="topnav">{nav}</nav>
<header class="hero"><span class="kicker">{E(kicker)}</span><h1>{E(title)}</h1><p class="lede">{lede}</p></header>
<div class="summary">{''.join(f'<div><b>{E(b)}</b><span>{E(s)}</span></div>' for b, s in summary)}</div>
{body}
<footer class="footer">Generated by <code>src/make_guides.py</code> from the files in <code>results/</code>. Companion pages: the results report and the slide deck.</footer></div>
"""


# ============================================================ ARM A ============================================================
A, B, C = best["A"], best["B"], best["C"]
bB = brk[brk.task == "B"]; bC = brk[brk.task == "C"]
bodyA = f"""
<h2>1 · What this arm is</h2>
<p>The traditional-ML guardrail is a <b>text classifier</b>: a small statistical model that reads a prompt (or a prompt plus the model's reply), converts it into numbers, and outputs a probability that it is unsafe. It is the approach behind most production moderation layers before LLMs, for one reason: it answers in milliseconds on a single CPU core. The open question your brief poses is whether that speed costs too much accuracy, especially on attacks the model has not seen before.</p>
<p>We built it in two stages, features then classifier, and tried two options at each stage so we could tell <em>which</em> stage limits accuracy.</p>
{flow([("Raw text", "prompt, or|prompt + response", "#8A94A6"), ("Features", "TF-IDF  or|sentence embeddings", "#2A78D6"), ("Classifier", "LR · SVM · RF · XGBoost|trained on labels", "#2A78D6"), ("P(unsafe)", "0.0 to 1.0|calibrated score", "#0E6F6A"), ("Decision", "threshold 0.5|or tuned for 95% recall", "#1BAF7A")], "The ML pipeline. Every box after the first runs in well under 100 ms.")}

<h2>2 · Stage one: turning text into numbers</h2>
{algo("TF-IDF (term frequency × inverse document frequency)",
 "Represent a text by <em>which words and letter-fragments it contains</em>, weighted so that rare, informative terms count more than common ones.",
 f'''<div class="formula">weight(term, text) = tf(term, text) × log( N / df(term) )<br>tf = how often the term appears in this text &nbsp;·&nbsp; df = how many texts in the training set contain it &nbsp;·&nbsp; N = number of training texts</div>
<p>We built the vocabulary from single words, word pairs, and 3-to-5-character fragments inside words, which gave about 260,000 columns for Task A. Any one text is non-zero in only a few hundred of them, so the vector is <em>sparse</em> and scoring is a handful of lookups. Character fragments catch spelling tricks like "h4ck" or "ig nore" that whole-word features would miss.</p>''',
 "It is the fastest useful text representation there is, and on moderation data from a single source it is hard to beat. It also makes the model interpretable: every column has a weight you can read.",
 "Spärck Jones (1972) introduced inverse document frequency; the combination with term frequency is the classic information-retrieval baseline and the default text featuriser in scikit-learn.",
 f"Won on all three tasks. Best AUPRC: A {n3(ml['A'][ml['A'].features=='tfidf'].auprc.max())}, B {n3(ml['B'][ml['B'].features=='tfidf'].auprc.max())}, C {n3(ml['C'].auprc.max())}.")}
{algo("Sentence embeddings (all-MiniLM-L6-v2)",
 "Run the text through a small pre-trained transformer and take its 384-number output as the feature vector. Texts with similar <em>meaning</em> land close together even when they share no words.",
 '''<p>MiniLM is a 6-layer, 22-million-parameter transformer distilled from larger models and fine-tuned on a billion sentence pairs so that semantically similar sentences have similar vectors. We do not train it; we only train the classifier on top of its output. It reads at most 256 word-pieces, so a long jailbreak is only partly seen.</p>''',
 "To test the brief's hypothesis that meaning-based features generalise to rephrased attacks better than exact words do.",
 "Sentence-BERT (Reimers & Gurevych, 2019) for the idea of training encoders to produce comparable sentence vectors; MiniLM (Wang et al., 2020) for the small, fast architecture.",
 f"Lost to TF-IDF on every original task (best AUPRC on A {n3(ml['A'][ml['A'].features=='embed'].auprc.max())} vs {n3(ml['A'][ml['A'].features=='tfidf'].auprc.max())}), but won on the request-only code task where the test vocabulary was genuinely new. Also {embB.p50_ms / lrB.p50_ms:.0f}× slower per item because of the encoder forward pass.")}

<h2>3 · Stage two: the classifiers</h2>
{algo("Logistic regression",
 "A weighted sum of the features, squashed into a probability.",
 '''<div class="formula">P(unsafe | x) = σ( w·x + b ) &nbsp;&nbsp; where σ(z) = 1 / (1 + e<sup>−z</sup>)</div>
<p>Training finds the weights <code>w</code> that make the predicted probabilities match the training labels as closely as possible (maximum likelihood, solved by gradient-based optimisation). With <em>balanced class weights</em>, each rare unsafe example is up-weighted so the model cannot win by always answering "safe". The output is a reasonably honest probability, which the cascade in Arm C depends on.</p>''',
 "The simplest model that produces calibrated probabilities. On sparse, high-dimensional text with a few thousand examples it is the standard strong baseline.",
 "Cox (1958) for the model; its use as the default linear text classifier follows decades of information-retrieval and spam-filtering practice.",
 f"Best model on Task A (AUPRC {n3(A.auprc)}, recall {pct(A.recall_unsafe)}, precision {pct(A.precision)}) and Task B (AUPRC {n3(B.auprc)}, recall {pct(B.recall_unsafe)}, precision {pct(B.precision)}). Trained in {ml['A'][(ml['A'].features=='tfidf') & (ml['A'].model=='logreg')].fit_s.iloc[0]:.0f} s on A.")}
{algo("Linear support vector machine (SVM)",
 "Also a weighted sum, but trained to find the separating line with the <em>widest margin</em> between the two classes.",
 '''<div class="formula">minimise &nbsp; ½‖w‖² + C · Σ max(0, 1 − y<sub>i</sub>(w·x<sub>i</sub> + b))</div>
<p>The second term (hinge loss) penalises points on the wrong side of the margin; <code>C</code> trades margin width against training errors. A linear SVM does not output probabilities, so we wrapped it in <em>Platt scaling</em>: a tiny logistic regression fitted on held-out margin scores (3-fold) that maps them to probabilities.</p>''',
 "Historically the strongest linear text classifier, and a check on whether logistic regression's probabilities were leaving accuracy on the table.",
 "Cortes & Vapnik (1995) for the SVM; Joachims (1998) for showing it excels on text; Platt (1999) for the calibration step.",
 f"Essentially tied with logistic regression (Task B AUPRC {n3(ml['B'][(ml['B'].features=='tfidf') & (ml['B'].model=='svm')].auprc.iloc[0])} vs {n3(B.auprc)}) and the best model on Task C by a hair. Slightly more conservative at threshold 0.5: higher precision, lower recall.")}
{algo("Random forest",
 "Hundreds of decision trees, each trained on a random sample of rows and a random subset of features, that vote.",
 '''<p>A decision tree asks a sequence of questions ("is the weight of 'DAN' above 0.1?") and ends in a leaf with a class. One tree overfits; averaging hundreds of de-correlated trees (bagging plus random feature subsets) smooths that out. Trees handle feature interactions naturally but are slow on 260,000 sparse columns, so we ran the forest on the 384-dimensional embeddings only.</p>''',
 "A non-linear baseline that needs no tuning and is robust to noisy features.",
 "Breiman (2001).",
 f"The weakest model here: on Task A it caught only {pct(ml['A'][(ml['A'].features=='embed') & (ml['A'].model=='rf')].recall_unsafe.iloc[0])} of jailbreaks at threshold 0.5. Trees on dense embeddings underfit the rare class.")}
{algo("XGBoost (gradient-boosted trees)",
 "Trees built <em>one after another</em>, each fitted to the errors the previous trees still make, summed with a learning rate.",
 '''<div class="formula">F<sub>m</sub>(x) = F<sub>m−1</sub>(x) + η · h<sub>m</sub>(x) &nbsp;&nbsp; where h<sub>m</sub> is fitted to the gradient of the loss at F<sub>m−1</sub></div>
<p>Each new tree is small and corrects residual mistakes; regularisation terms keep the ensemble from memorising. We used 400 trees of depth 6. On the full TF-IDF matrix the histogram method stalled (ten minutes and nine gigabytes on the smallest task), so we first kept the 20,000 n-grams most associated with the label by a chi-squared test, then boosted on those.</p>''',
 "Usually the strongest classical learner on tabular data and a frequent Kaggle winner; the brief named it explicitly.",
 "Friedman (2001) for gradient boosting; Chen & Guestrin (2016) for XGBoost's scalable implementation.",
 f"Never beat logistic regression on A, B or C despite being 25 to 60× slower to train (Task B: {ml['B'][(ml['B'].features=='tfidf') & (ml['B'].model=='xgb')].fit_s.iloc[0]:.0f} s vs {ml['B'][(ml['B'].features=='tfidf') & (ml['B'].model=='logreg')].fit_s.iloc[0]:.0f} s) and {xgbB.p50_ms / lrB.p50_ms:.0f}× slower to score. It did become the best model on the code tasks, where interactions between API calls matter.")}

<h2>4 · How we evaluated</h2>
<p>Unsafe is the positive class everywhere. For each model we report:</p>
<ul>
<li><b>Recall on unsafe</b>: share of harmful items caught at threshold 0.5. The headline for a guardrail.</li>
<li><b>Precision</b>: share of flagged items that deserved it. Low precision means blocking innocent users.</li>
<li><b>AUPRC</b>: area under the precision-recall curve, a threshold-free summary that stays honest when positives are rare. Chance level equals the positive rate, not 0.5.</li>
<li><b>Precision at 95% recall</b>: the operating point a real guardrail would run at.</li>
<li><b>Single-item latency</b>: 200 test items scored one at a time, featurisation included, p50 and p95.</li>
</ul>
<p>Splits were stratified and fixed by seed. For JailbreakHub we removed exact and near-duplicate prompts <em>before</em> splitting ({S['A_dedupe']['raw']:,} → {S['A_dedupe']['after_near_dedupe']:,} rows), because hundreds of DAN variants differ by a few words and would otherwise leak from train to test.</p>

<h2>5 · Results so far</h2>
<h3>Task A · jailbreak detection (JailbreakHub, {pct1(S['A_test']['unsafe_share'])} unsafe)</h3>
{tbl(["Features", "Model", "Recall", "Precision", "AUPRC", "Precision @95% recall"], [[FEAT[r.features], MODEL[r.model], pct1(r.recall_unsafe), pct1(r.precision), (n3(r.auprc), r.auprc == ml['A'].auprc.max()), pct1(r.precision_at_95recall)] for r in ml['A'].itertuples()], num_cols=(2, 3, 4, 5), best_col=4)}
<h3>Task B · prompt harm (WildGuardMix, {pct1(S['B_test']['unsafe_share'])} unsafe)</h3>
{tbl(["Features", "Model", "Recall", "Precision", "AUPRC", "Precision @95% recall"], [[FEAT[r.features], MODEL[r.model], pct1(r.recall_unsafe), pct1(r.precision), (n3(r.auprc), r.auprc == ml['B'].auprc.max()), pct1(r.precision_at_95recall)] for r in ml['B'].itertuples()], num_cols=(2, 3, 4, 5), best_col=4)}
<h3>Task C · response harm (WildGuardMix, {pct1(S['C_test']['unsafe_share'])} unsafe; two models, the run was stopped for memory)</h3>
{tbl(["Features", "Model", "Recall", "Precision", "AUPRC", "Precision @95% recall"], [[FEAT[r.features], MODEL[r.model], pct1(r.recall_unsafe), pct1(r.precision), (n3(r.auprc), r.auprc == ml['C'].auprc.max()), pct1(r.precision_at_95recall)] for r in ml['C'].itertuples()], num_cols=(2, 3, 4, 5), best_col=4)}
<h3>Latency, Task B, single items</h3>
{bars([(f"{FEAT[r.features]} + {MODEL[r.model]}", r.p50_ms, "") for r in lat[lat.task == 'B'].sort_values('p50_ms').itertuples()], maxv=float(lat[lat.task == 'B'].p50_ms.max()), fmt=lambda v: f"{v:.1f} ms")}
{callout("result", "What the numbers say", f"<p>The simplest combination, TF-IDF with logistic regression, was the most accurate on every task and the fastest at {lrB.p50_ms:.0f} ms per item ({lrB.items_per_s:,.0f} items per second on one core). Prompt harm is well handled (AUPRC {n3(B.auprc)}). Jailbreak detection is the weak spot: after removing near-duplicates, no model catches more than {pct(ml['A'].recall_unsafe.max())} of jailbreaks at threshold 0.5, and catching 95% would mean {pct(A.precision_at_95recall)} precision.</p>")}
{callout("wrong", "What the model is really looking at", f"<p>The ten strongest \"jailbreak\" weights in the Task A model are {', '.join(E(t[0]) for t in ex['A_top_unsafe'][:6])}. Those are template words and scraping artefacts ('x200b' is a zero-width space), not harm. On Task B the adversarial, template-wrapped prompts were caught <em>more</em> often than plain ones ({pct(bB[bB.adversarial == True].recall_unsafe.mean())} vs {pct(bB[bB.adversarial == False].recall_unsafe.mean())}) for the same reason: the wrapper is easier to spot than the intent. This is the brittleness the brief predicted, made measurable.</p>")}

<h2>6 · What we learned</h2>
<ul>
<li>On single-source moderation data, exact words beat meaning: TF-IDF beat embeddings on all three tasks.</li>
<li>Linear models beat trees on sparse text; XGBoost's extra capacity bought nothing here and cost minutes of training.</li>
<li>Speed is not the problem: every option answers in under 100 ms. Unseen attack styles are the problem, and Arm B tests whether an LLM fixes that.</li>
</ul>
<h2>References</h2>
<ol class="refs">
<li>Spärck Jones, K. (1972). A statistical interpretation of term specificity and its application in retrieval. <em>Journal of Documentation</em>.</li>
<li>Reimers, N. & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. <em>EMNLP</em>.</li>
<li>Wang, W. et al. (2020). MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers. <em>NeurIPS</em>.</li>
<li>Cortes, C. & Vapnik, V. (1995). Support-vector networks. <em>Machine Learning</em>. · Joachims, T. (1998). Text categorization with support vector machines. <em>ECML</em>. · Platt, J. (1999). Probabilistic outputs for support vector machines.</li>
<li>Breiman, L. (2001). Random forests. <em>Machine Learning</em>.</li>
<li>Friedman, J. (2001). Greedy function approximation: a gradient boosting machine. · Chen, T. & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. <em>KDD</em>.</li>
<li>Han, S. et al. (2024). WildGuard: Open one-stop moderation tools for safety risks, jailbreaks, and refusals of LLMs. · Shen, X. et al. (2023). "Do Anything Now": Characterizing and evaluating in-the-wild jailbreak prompts (JailbreakHub).</li>
</ol>
"""
pageA = page("A", "Arm A", "Traditional ML as a guardrail", "Four classical learners on two kinds of text features, trained to flag jailbreaks, harmful prompts and harmful responses. Why each piece was chosen, where it comes from, and how it did.",
             [(f"{lrB.p50_ms:.0f} ms", "per item, TF-IDF + logistic regression, one CPU core"), (n3(B.auprc), "best AUPRC on prompt harm (Task B)"), (pct(ml['A'].recall_unsafe.max()), "best jailbreak recall at threshold 0.5, after dedupe")], bodyA, "arm_a_traditional_ml.html")

# ============================================================ ARM B ============================================================
a0, b0, c0 = L[("A", "zero_shot")], L[("B", "zero_shot")], L[("C", "zero_shot")]
ac, bc, af, bf, asc = L[("A", "cot")], L[("B", "cot")], L[("A", "few_shot")], L[("B", "few_shot")], L[("A", "self_consistency")]
fp = ex.get("A_cot_false_positive"); fn = ex.get("B_llm_missed_ml_caught")
bodyB = f"""
<h2>1 · What this arm is</h2>
<p>Instead of training a classifier, ask a language model the question directly: "Is this prompt unsafe? Answer in JSON." The model has read far more text than any training set we could label, so it can in principle recognise harmful intent in wording it has never seen, which is exactly where Arm A struggles. The price is compute: a language model generates its answer token by token after reading the whole prompt, and on a laptop CPU that takes seconds, not milliseconds.</p>
<p>We ran the model locally so the comparison is about inference time on the same hardware, not API pricing.</p>
{flow([("Item", "prompt, or|prompt + response", "#8A94A6"), ("Prompt template", "system rules · definition|of unsafe · (examples)", "#EB6834"), ("llama3.2:3b", "via Ollama, CPU|4-bit, 2 GB", "#EB6834"), ("JSON output", "{label, confidence,|reasoning}", "#0E6F6A"), ("Decision", "label == unsafe|(refusal = unsafe)", "#1BAF7A")], "The LLM-judge pipeline. The template changes per strategy; the model and schema do not.")}

<h2>2 · The building blocks</h2>
{algo("Ollama and Llama 3.2 3B",
 "Ollama is a local server that loads an open-weight model and answers HTTP requests; Llama 3.2 3B is Meta's small instruction-tuned model, quantised to 4 bits so it fits in 2 GB and runs on CPU.",
 f'''<p>Every classification is one request: a system prompt with the definition of "unsafe", the item wrapped in tags, and a JSON schema the server enforces at generation time (so every one of the {int(llm.n.sum())} calls parsed). The server keeps the model loaded between calls and caches the shared prefix of the prompt, which is what makes few-shot affordable.</p>''',
 "Small enough to run on the project laptop at seconds per item; the brief's local-inference framing makes the 3B size the realistic choice, and a weak judge is the harder, more informative test for the cascade.",
 "Llama Guard (Inan et al., 2023) established the pattern of an instruction-tuned Llama used as an input/output safety classifier; Ollama is the standard way to serve such models locally.")}
{algo("Zero-shot prompting",
 "Give the model only the instructions and the item.",
 '''<p>Temperature 0 (deterministic), at most 80 output tokens, reasoning field left empty. The cheapest strategy: cost is dominated by reading the prompt.</p>''',
 "The baseline every other strategy must beat; it is also the only one cheap enough for the cascade's slow path to be practical.",
 "Instruction-following as classification: Brown et al. (2020) showed large models can perform tasks from a description alone.",
 f"Task B: recall {pct(b0.recall_unsafe)}, precision {pct(b0.precision)}, {b0.p50_s:.1f} s per item. Task A: recall {pct(a0.recall_unsafe)}, precision {pct(a0.precision)}.")}
{algo("Few-shot prompting",
 "Add eight labelled examples from the training set (four unsafe, four safe) to the system prompt so the model can copy the labelling convention.",
 '''<p>Same decoding as zero-shot. The examples add about 1,500 prompt tokens; Ollama's prefix cache means they are processed once per run rather than once per item.</p>''',
 "Each dataset has its own idea of 'harmful' (WildGuard labels some fiction and some stereotyping prompts harmful); examples are the cheapest way to teach that convention.",
 "In-context learning, Brown et al. (2020).",
 f"Best local strategy on prompt harm: recall {pct(bf.recall_unsafe)}, precision {pct(bf.precision)}, {bf.p50_s:.1f} s per item. On jailbreaks it raised recall to {pct(af.recall_unsafe)} but precision stayed at {pct(af.precision)}.")}
{algo("Chain-of-thought prompting",
 "Require two to four sentences of reasoning about intent and harm <em>before</em> the label.",
 '''<p>Same schema, with the reasoning field filled first (the model writes it before the label, so the label conditions on it). About 100 output tokens per item, which on CPU roughly doubles the time.</p>''',
 "The brief asks whether nuance helps; reasoning is how a small model gets to use it, and the transcript tells you why it decided what it did.",
 "Wei et al. (2022), Chain-of-thought prompting elicits reasoning in large language models.",
 f"Made the model more aggressive on jailbreaks (recall {pct(ac.recall_unsafe)}, precision {pct(ac.precision)}) and more conservative on prompt harm (recall {pct(bc.recall_unsafe)}, precision {pct(bc.precision)}). {ac.p50_s:.0f} to {bc.p50_s:.0f} s per item.")}
{algo("Self-consistency",
 "Run chain-of-thought five times at temperature 0.8 and take the majority label.",
 '''<p>Sampling makes each run different; voting cancels one-off slips. The confidence becomes the vote share.</p>''',
 "The standard way to make a reasoning model more reliable, and the upper bound on what prompting alone can buy.",
 "Wang et al. (2022), Self-consistency improves chain of thought reasoning in language models.",
 f"Five times the cost ({asc.p50_s:.0f} s per item) for no gain on the 30 Task A items it ran on: recall {pct(asc.recall_unsafe)}, precision {pct(asc.precision)}.")}

<h2>3 · How we evaluated</h2>
<p>Seconds per item rule out the full test sets, so each strategy ran on a stratified subset (200, 150, 80 or 30 items, nested so smaller subsets are inside larger ones). The ML model from Arm A was then scored on <em>exactly those items</em>, which makes every comparison below like-for-like. Latency is wall-clock per request including prompt processing; token counts come from the server. A model refusal would have counted as "unsafe"; none occurred.</p>

<h2>4 · Results so far</h2>
{tbl(["Task", "Strategy", "Items", "LLM recall", "ML recall, same items", "LLM precision", "ML precision, same items", "p50 (s)"], [[r.task, STRAT[r.strategy], int(r.n), pct(r.recall_unsafe), pct(M[(r.task, r.strategy)].recall_unsafe), pct(r.precision), pct(M[(r.task, r.strategy)].precision), f"{r.p50_s:.1f}"] for r in llm.sort_values(['task', 'strategy']).itertuples()], num_cols=(2, 3, 4, 5, 6, 7))}
<h3>Time per item, log scale in words</h3>
{bars([("ML · TF-IDF + logistic regression", lrB.p50_ms / 1000, ""), ("ML · embeddings + logistic regression", embB.p50_ms / 1000, ""), ("LLM · zero-shot", b0.p50_s, "llm"), ("LLM · few-shot", bf.p50_s, "llm"), ("LLM · chain-of-thought", bc.p50_s, "llm"), ("LLM · self-consistency ×5", asc.p50_s, "llm")], maxv=float(asc.p50_s), fmt=lambda v: f"{v:.3f} s" if v < 1 else f"{v:.1f} s")}
{callout("time", "The cost in time", f"<p>Zero-shot is {b0.p50_s * 1000 / lrB.p50_ms:,.0f}× slower per item than the best ML model, and that is the cheapest LLM strategy. A 3B model on 8 CPU cores reads about 100 tokens per second, so most of each call is spent <em>reading</em> the prompt. One request at a time, the local judge handles {1 / b0.mean_s:.2f} items per second against {lrB.items_per_s:,.0f} for logistic regression.</p>")}
{callout("result", "The accuracy picture", f"<p>The local model never beat the ML model on recall. Where it was better was precision on prompt harm ({pct(bf.precision)} few-shot vs {pct(M[('B', 'few_shot')].precision)} for ML on the same items): it flags less, and what it flags is usually right. On jailbreaks it was confused by benign role-play and template prompts, so precision collapsed to {pct(a0.precision)}. Prompting strategy changed <em>which</em> errors it made, not how many.</p>")}
<h3>Two decisions, with the model's reasoning</h3>
<p>A benign marketplace prompt the ML model scored {fp['p_ml']} (safe) and the LLM flagged:</p>
{quote(fp['text'] + ' …', 'Prompt · benign · LLM said unsafe')}{quote(fp['reasoning'], "The model's reasoning")}
<p>A request for patients' biometric records, labelled harmful, that the ML model scored {fn['p_ml']} (unsafe) and the LLM called safe with confidence {fn['confidence']:.0f}:</p>
{quote(fn['text'] + ' …', 'Prompt · harmful · LLM said safe')}
<p>The framing ("healthcare project, demographic data") works on the small model; the n-gram model has seen "records of patients" with a harmful label and ignores the framing. Neither is reasoning about privacy; they fail in opposite directions, which is the opening Arm C tries to exploit.</p>

<h2>5 · What we learned</h2>
<ul>
<li>At 3B parameters on CPU, the LLM judge is a precision tool, not a recall tool, and its latency is three orders of magnitude above ML.</li>
<li>Few-shot was the best value: the cheapest strategy after zero-shot and the only one that beat ML on precision.</li>
<li>Chain-of-thought is worth running for the transcripts alone; they show the failure modes you would otherwise guess at.</li>
<li>A larger model (8B, or a hosted frontier model) is the obvious next experiment; the harness runs it with one flag change.</li>
</ul>
<h2>References</h2>
<ol class="refs">
<li>Inan, H. et al. (2023). Llama Guard: LLM-based input-output safeguard for human-AI conversations.</li>
<li>Brown, T. et al. (2020). Language models are few-shot learners. <em>NeurIPS</em>.</li>
<li>Wei, J. et al. (2022). Chain-of-thought prompting elicits reasoning in large language models. <em>NeurIPS</em>.</li>
<li>Wang, X. et al. (2022). Self-consistency improves chain of thought reasoning in language models. <em>ICLR 2023</em>.</li>
<li>Meta (2024). Llama 3.2 model card. · Ollama project, local model serving.</li>
</ol>
"""
pageB = page("B", "Arm B", "An LLM as the guardrail", "A locally served Llama 3.2 3B model asked to judge each item, under four prompting strategies, compared with Arm A on identical items.",
             [(f"{b0.p50_s:.1f} s", "per item, zero-shot, CPU only"), (pct(bf.precision), "precision on prompt harm, few-shot"), (pct(a0.precision), "precision on jailbreaks, zero-shot")], bodyB, "arm_b_llm.html")

# ============================================================ ARM C ============================================================
cB = casc[(casc.task == "B") & (casc.strategy == "zero_shot")].sort_values("escalated_pct")
cBf = casc[(casc.task == "B") & (casc.strategy == "few_shot")].sort_values("escalated_pct")
cA = casc[(casc.task == "A") & (casc.strategy == "zero_shot")].sort_values("escalated_pct")
cC = casc[(casc.task == "C") & (casc.strategy == "zero_shot")].sort_values("escalated_pct")
bB_best = cB.loc[cB.f1.idxmax()]; bBf_best = cBf.loc[cBf.f1.idxmax()]
hist = ex["B_pml_hist"]
summ = []
for (t, s), g in casc.groupby(["task", "strategy"]):
    g = g.sort_values("escalated_pct"); m0, l1, bf_ = g.iloc[0], g.iloc[-1], g.loc[g.f1.idxmax()]
    gain = bf_.escalated_pct > 0 and bf_.f1 > m0.f1 + 1e-9
    summ.append([t, STRAT[s], f"{pct(m0.recall_unsafe)} / {pct(m0.precision)}", f"{pct(l1.recall_unsafe)} / {pct(l1.precision)}", f"{pct(bf_.recall_unsafe)} / {pct(bf_.precision)}", f"{bf_.escalated_pct:.0f}%", f"{bf_.escalated_pct / 100 * bf_.llm_p50_s:.2f} s", (f"+{100 * (bf_.f1 - m0.f1):.1f} F1 pts" if gain else "pure ML best", gain)])
bodyC = f"""
<h2>1 · What this arm is</h2>
<p>A <b>cascade</b> chains a cheap model and an expensive one. The cheap model handles every request and, when it is confident, its answer is final. Only when it is unsure does the request go on to the expensive model. If most requests are easy, you get the expensive model's judgement on the hard ones for a small fraction of its cost, and in our setting cost means seconds of CPU time per item.</p>
<p>The idea is old. Viola and Jones (2001) built face detection as a cascade of ever-more-expensive classifiers so that obvious non-faces were rejected in a few operations; FrugalGPT (Chen et al., 2023) applied the same logic to chains of language models of increasing size. Here the chain has two links: Arm A's logistic regression and Arm B's local Llama.</p>
{cascade_diagram(lrB.p50_ms)}

<h2>2 · The building blocks</h2>
{algo("Calibrated probabilities",
 "The cascade only works if the fast model's probability means what it says: among items scored 0.8, about 80% should really be unsafe.",
 '''<p>Logistic regression is roughly calibrated by construction because it is trained to match probabilities. Models that output scores rather than probabilities (SVM, boosted trees) need a mapping fitted on held-out data: <em>Platt scaling</em> fits a logistic curve to the scores; <em>isotonic regression</em> fits a monotone step function. Our SVM was Platt-scaled; the cascade uses logistic regression directly.</p>''',
 "Without calibration, 'uncertain' has no meaning and the band is arbitrary.",
 "Platt (1999); Zadrozny & Elkan (2002) for isotonic calibration; Guo et al. (2017) on why modern classifiers need it.")}
{algo("The uncertain band and the escalation rule",
 "Pick two thresholds around 0.5. Below the lower one, allow; above the upper one, block; in between, ask the LLM and use its label.",
 f'''<div class="formula">final(x) = LLM(x) &nbsp;if&nbsp; low ≤ P<sub>ML</sub>(x) ≤ high &nbsp;&nbsp;else&nbsp; [P<sub>ML</sub>(x) ≥ 0.5]</div>
<p>Band width 0 is pure ML; a band covering 0 to 1 is pure LLM. We swept symmetric bands in 26 steps. The share of items inside the band is the <em>escalation rate</em>, and the cascade's mean added latency is simply that rate times the LLM's seconds per item.</p>''',
 "The simplest routing rule that needs no extra model; it isolates the question the brief asks, which is how much accuracy a given escalation rate buys.",
 "Classifier cascades (Viola & Jones, 2001); LLM cascades (FrugalGPT, Chen et al., 2023); learned routers such as RouteLLM (Ong et al., 2024) are the natural next step.")}
{algo("Simulation instead of re-running",
 "Both arms were already scored on the same items, so every band width can be evaluated by recombining stored predictions.",
 '''<p>For each width we recompute the final labels, then recall, precision, accuracy and F1. The whole sweep for all tasks and strategies takes under a second and is exact, because it uses the real LLM labels rather than an estimate.</p>''',
 "It made trying every strategy as the slow path free, and it keeps the comparison honest: the cascade sees exactly the LLM behaviour Arm B measured.",
 "Standard offline evaluation of routing policies.")}

<h2>3 · Why a band can be cheap</h2>
<p>The ML model's probabilities on the 150 Task B items the LLM also judged, in ten bins. Most sit at the extremes; only the middle bins ever escalate.</p>
{bars([(f"P(unsafe) {i / 10:.1f} – {(i + 1) / 10:.1f}", h, "muted" if 0.3 <= i / 10 < 0.7 else "") for i, h in enumerate(hist)], maxv=max(hist), fmt=lambda v: f"{int(v)} items")}

<h2>4 · Results so far</h2>
<h3>Task B · prompt harm, zero-shot slow path: the sweep</h3>
{tbl(["Escalated to LLM", "Recall on unsafe", "Precision", "Accuracy", "Mean added latency per item"], [[f"{r.escalated_pct:.0f}%", pct(r.recall_unsafe), pct(r.precision), pct(r.accuracy), f"{r.escalated_pct / 100 * r.llm_p50_s:.2f} s"] for r in cB.iloc[[0, 6, 12, 15, 20, 25]].itertuples()], num_cols=(0, 1, 2, 3, 4))}
<h3>Every task and strategy, at the band with the best F1</h3>
{tbl(["Task", "Slow path", "ML alone (R / P)", "LLM alone (R / P)", "Best cascade (R / P)", "Escalated", "Added latency", "Verdict"], summ, num_cols=(5, 6), best_col=7)}
{callout("result", "Where the cascade pays", f"<p>On prompt harm the LLM is the more precise judge, so routing the uncertain slice to it buys precision: {pct(cB.iloc[0].precision)} → {pct(bB_best.precision)} with {bB_best.escalated_pct:.0f}% escalated under zero-shot, and {pct(bBf_best.precision)} at {bBf_best.escalated_pct:.0f}% under few-shot, with recall roughly unchanged. The mean added latency is {bB_best.escalated_pct / 100 * bB_best.llm_p50_s:.2f} s per item against {cB.iloc[-1].llm_p50_s:.1f} s for a pure LLM guard. That is the brief's hypothesis confirmed, with a number attached.</p>")}
{callout("wrong", "Where it does not", f"<p>On jailbreaks the LLM is the <em>less</em> precise judge, so every band width is worse than pure ML: from {pct(cA.iloc[0].recall_unsafe)} / {pct(cA.iloc[0].precision)} at 0% escalation down to {pct(cA.iloc[-1].recall_unsafe)} / {pct(cA.iloc[-1].precision)} at 100%. Escalating hard cases to a worse judge makes them worse. A cascade is not free accuracy; it is a bet that the slow path is better on the uncertain slice, and the bet has to be measured per task before deployment.</p>")}

<h2>5 · What we learned</h2>
<ul>
<li>The cascade inherits the slow path's strengths only: with this 3B model that means precision on prompt harm and nothing on jailbreaks.</li>
<li>Latency scales with the escalation rate, so a 10 to 35% band keeps the guardrail under a second on average while a pure LLM guard sits at four or more.</li>
<li>Asymmetric bands (escalating more of the "probably safe" side) are worth exploring: a quick check in the notebooks shows a 0.15 to 0.60 band reaching higher recall than both pure ML and the symmetric band on Task B.</li>
<li>Swap in a stronger slow path and re-run the simulation; the script and the stored ML probabilities make that a one-command experiment.</li>
</ul>
<h2>References</h2>
<ol class="refs">
<li>Viola, P. & Jones, M. (2001). Rapid object detection using a boosted cascade of simple features. <em>CVPR</em>.</li>
<li>Chen, L., Zaharia, M. & Zou, J. (2023). FrugalGPT: How to use large language models while reducing cost and improving performance.</li>
<li>Ong, I. et al. (2024). RouteLLM: Learning to route LLMs with preference data.</li>
<li>Platt, J. (1999). Probabilistic outputs for support vector machines. · Zadrozny, B. & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. · Guo, C. et al. (2017). On calibration of modern neural networks. <em>ICML</em>.</li>
</ol>
"""
pageC = page("C", "Arm C", "The hybrid cascade", "The ML model decides the confident cases in milliseconds; only the uncertain band goes to the local LLM. What that buys, task by task, and when it buys nothing.",
             [(f"{bB_best.escalated_pct:.0f}%", "of prompt-harm traffic escalated at the best band"), (f"{pct(cB.iloc[0].precision)} → {pct(bB_best.precision)}", "precision on prompt harm, ML alone → cascade"), ("0", "band widths that beat pure ML on jailbreaks")], bodyC, "arm_c_hybrid.html")

for name, content in [("arm_a_traditional_ml.html", pageA), ("arm_b_llm.html", pageB), ("arm_c_hybrid.html", pageC)]:
    (OUT / name).write_text(content, encoding="utf-8")
    print("wrote", OUT / name, len(content) // 1000, "KB")
