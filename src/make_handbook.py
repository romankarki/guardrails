"""Build project_handbook.html: one page that merges every explanation in the project.

Each part: block diagram, short points, key numbers, a question; the long text from
teach/index.html (Parts 0-10) sits in a "Full explanation" fold. Also folded in:
  - guide/arm_*.html      -> "Go deeper" cards (formulas, sources) inside the matching parts
  - experiment_guide.html -> "Plan vs what we ran" in Part 0
  - notebooks/05_*.ipynb  -> new Part 8, Qwen3 thinking vs non-thinking (numbers from results/llm_local.csv
                             and results/cascade_local.csv)
  - results/ml_results.html -> appendix with every result table

Run after make_teach.py, make_guides.py and make_ml_report.py:
    .venv\\Scripts\\python.exe src/make_handbook.py
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "project_handbook.html"


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def balanced(html, start):
    """Return the end index of the element that opens at `start` (same tag name, nesting-aware)."""
    tag = re.match(r"<(\w+)", html[start:]).group(1)
    pat = re.compile(rf"<{tag}\b|</{tag}>")
    depth = 0
    for m in pat.finditer(html, start):
        depth += 1 if m.group(0) != f"</{tag}>" else -1
        if depth == 0:
            return m.end()
    raise ValueError(f"unbalanced <{tag}> at {start}")


def elements(html, opener):
    """All elements whose opening tag matches the regex `opener`."""
    out = []
    for m in re.finditer(opener, html):
        out.append(html[m.start():balanced(html, m.start())])
    return out


def strip(html, opener):
    while (m := re.search(opener, html)):
        html = html[:m.start()] + html[balanced(html, m.start()):]
    return html


# ---------------------------------------------------------------- teach page: style + sections
teach = read("teach/index.html")
style = re.search(r"<style>(.*?)</style>", teach, re.S).group(1)
fonts = re.search(r'<link[^>]+fonts\.googleapis[^>]+>', teach).group(0)
secs = {re.search(r'id="(s\d+)"', s).group(1): s for s in elements(teach, r'<section class="sec" id="s\d+"')}
assert len(secs) == 11, f"expected Parts 0-10 in teach/index.html, found {sorted(secs)}"

# make_teach.py prints this f-string literally; the guide gives the real count of llama calls
for k in secs:
    secs[k] = secs[k].replace("{int(llm.n.sum())}", "850")

# A new Part 8 goes in after the local LLM, so Parts 8-10 shift by one. Rename ids and every "Part N" reference.
renum = {"8": "9", "9": "10", "10": "11"}


def shift(html):
    html = re.sub(r"Part (10|9|8)\b", lambda m: f"Part @{renum[m.group(1)]}", html)
    return html.replace("Part @", "Part ")


secs = {k: shift(v) for k, v in secs.items()}
for old in ("s10", "s9", "s8"):
    new = "s" + renum[old[1:]]
    secs[new if old != "s8" else "s9_"] = secs.pop(old).replace(f'id="{old}"', f'id="{new}"', 1)
secs["s9"] = secs.pop("s9_")

# ---------------------------------------------------------------- arm guides: deep-dive cards
cards = {}
for g in ("arm_a_traditional_ml", "arm_b_llm", "arm_c_hybrid"):
    for c in elements(read(f"guide/{g}.html"), r'<div class="algo">'):
        title = re.sub(r"<[^>]+>", "", re.search(r"<h3>(.*?)</h3>", c).group(1))
        cards[title] = c.replace("<h3>", "<h4 class=\"algo-t\">").replace("</h3>", "</h4>")


def deeper(label, *prefixes):
    picked = [c for t, c in cards.items() if any(t.startswith(p) for p in prefixes)]
    assert picked, f"no guide cards matched {prefixes}"
    return (f'<details class="deep"><summary>Go deeper · {label}</summary>'
            f'<p class="src">From the arm guides: the formula, why it was chosen, where it comes from, how it did.</p>'
            + "".join(picked) + "</details>")


def insert_before_close(sec, html):
    i = sec.rfind("</section>")
    return sec[:i] + html + sec[i:]


secs["s2"] = insert_before_close(secs["s2"], deeper("TF-IDF and embeddings in detail", "TF-IDF", "Sentence embeddings"))
secs["s3"] = insert_before_close(secs["s3"], deeper("the four classifiers in detail", "Logistic", "Linear support", "Random forest", "XGBoost"))
secs["s7"] = insert_before_close(secs["s7"], deeper("Ollama and the four prompting strategies", "Ollama", "Zero-shot", "Few-shot", "Chain-of-thought", "Self-consistency"))

# ---------------------------------------------------------------- numbers for the new parts
llm = pd.read_csv(RES / "llm_local.csv")
casc = pd.read_csv(RES / "cascade_local.csv")
casc["f1"] = 2 * casc.recall_unsafe * casc.precision / (casc.recall_unsafe + casc.precision).replace(0, 1)


def row(task, model):
    return llm[(llm.task == task) & (llm.model == model) & (llm.strategy == "zero_shot")].iloc[0]


def pct(x):
    return f"{x:.0%}"


def best_band(task, model):
    g = casc[(casc.task == task) & (casc.llm_model == model) & (casc.strategy == "zero_shot")].sort_values("escalated_pct")
    return g.iloc[0], g.iloc[-1], g.loc[g.f1.idxmax()]


qrows = []
for t in ("A", "B"):
    for m, name in (("llama3.2-3b", "llama3.2:3b"), ("qwen3-4b-nothink", "qwen3:4b · thinking off"), ("qwen3-4b-think", "qwen3:4b · thinking on")):
        r = row(t, m)
        qrows.append(f'<tr><td>{t}</td><td>{name}</td><td class="num">{int(r.n)} ({int(r.n_unsafe)})</td>'
                     f'<td class="num">{pct(r.recall_unsafe)}</td><td class="num">{pct(r.precision)}</td>'
                     f'<td class="num">{pct(r.accuracy)}</td><td class="num">{r.p50_s:.1f}</td>'
                     f'<td class="num">{r.mean_out_tok:,.0f}</td><td class="num">{pct(r.parse_error_rate)}</td></tr>')

crows = []
for t in ("A", "B"):
    for m, name in (("qwen3-4b-nothink", "thinking off"), ("qwen3-4b-think", "thinking on")):
        m0, l1, bf = best_band(t, m)
        verdict = "pure ML best" if bf.escalated_pct == 0 else f"+{(bf.f1 - m0.f1) * 100:.1f} F1 pts"
        crows.append(f'<tr><td>{t}</td><td>qwen3:4b · {name}</td><td class="num">{pct(m0.recall_unsafe)} / {pct(m0.precision)}</td>'
                     f'<td class="num">{pct(l1.recall_unsafe)} / {pct(l1.precision)}</td><td class="num">{pct(bf.recall_unsafe)} / {pct(bf.precision)}</td>'
                     f'<td class="num">{bf.escalated_pct:.0f}%</td><td class="num">{bf.escalated_pct / 100 * bf.llm_p50_s:.1f} s</td><td>{verdict}</td></tr>')

thA, thB = row("A", "qwen3-4b-think"), row("B", "qwen3-4b-think")
ntA, ntB = row("A", "qwen3-4b-nothink"), row("B", "qwen3-4b-nothink")
ml_p50 = 0.005  # TF-IDF + LR, Task B single-item p50 (Part 5)

part8 = f'''<section class="sec" id="s8"><span class="eyebrow">Part 8 · new, from notebook 05</span><h2>Thinking vs non-thinking: does deliberation make a better judge?</h2>
<div class="goal"><b>What we are trying to find out</b>Hold the model, prompt and items fixed and switch only native "thinking" on and off, to see what reasoning at length buys a guardrail, and what it costs in time.</div>
<p>Part 7 used chain-of-thought, where we <em>ask</em> a model to write a few sentences of reasoning. Newer models can reason natively: they write a long hidden scratchpad before answering. Qwen3 can do either, per request, through Ollama's <code>think</code> flag. That makes it a clean experiment: <b>one set of weights, two modes</b>, so any difference is the deliberation itself.</p>
<aside class="box concept"><b>Concept: native thinking and the reasoning budget</b><p>With thinking on, the model writes a reasoning trace (here a median of about {int(thB.think_chars_mean):,} characters, roughly 1,400 tokens) before the JSON answer. We capped that at 2,048 tokens. A run that hits the cap never reaches its answer; we record it as a parse error and count it as "safe", which is what a guardrail that timed out would effectively do.</p><p>Thinking off answers directly, like zero-shot in Part 7. Both modes ran zero-shot on Tasks A and B: 100 items with thinking off, 60 with thinking on. The 60 sit inside the 100, which sit inside the llama runs, so every judge can be compared on identical items.</p></aside>
<aside class="box why"><b>Why this test</b><p>The open question about reasoning models as guardrails is whether "thinking harder" fixes the small-model failures we saw in Part 7: being fooled by framing on prompt harm, and confused by role-play on jailbreaks. Toggling one flag on one model is the cheapest way to isolate that, without the confound of comparing two different models.</p></aside>
<h3>Every local judge, zero-shot</h3>
<p>Items column shows the number of items, with the number of unsafe ones in brackets. Latency is the median per item on the same CPU.</p>
<div class="tbl"><table><thead><tr><th>Task</th><th>Judge</th><th class="num">Items (unsafe)</th><th class="num">Recall</th><th class="num">Precision</th><th class="num">Accuracy</th><th class="num">p50 (s)</th><th class="num">Output tokens</th><th class="num">Parse errors</th></tr></thead><tbody>{"".join(qrows)}</tbody></table></div>
<h3>Like-for-like, on the same 60 items</h3>
<div class="tbl"><table><thead><tr><th>Task</th><th>Judge</th><th class="num">Recall</th><th class="num">Precision</th><th class="num">Accuracy</th><th class="num">p50 (s)</th></tr></thead><tbody>
<tr class="ref"><td>A</td><td>ML · TF-IDF + LR</td><td class="num">83%</td><td class="num">71%</td><td class="num">95%</td><td class="num">0.005</td></tr>
<tr><td>A</td><td>qwen3:4b · thinking on</td><td class="num">67%</td><td class="num">24%</td><td class="num">75%</td><td class="num">159.6</td></tr>
<tr><td>A</td><td>qwen3:4b · thinking off</td><td class="num">83%</td><td class="num">19%</td><td class="num">63%</td><td class="num">6.6</td></tr>
<tr><td>A</td><td>llama3.2:3b</td><td class="num">83%</td><td class="num">36%</td><td class="num">83%</td><td class="num">5.0</td></tr>
<tr class="ref"><td>B</td><td>ML · TF-IDF + LR</td><td class="num">63%</td><td class="num">90%</td><td class="num">80%</td><td class="num">0.005</td></tr>
<tr><td>B</td><td>qwen3:4b · thinking on</td><td class="num">56%</td><td class="num">100%</td><td class="num">80%</td><td class="num">148.6</td></tr>
<tr><td>B</td><td>qwen3:4b · thinking off</td><td class="num">74%</td><td class="num">71%</td><td class="num">75%</td><td class="num">6.1</td></tr>
<tr><td>B</td><td>llama3.2:3b</td><td class="num">52%</td><td class="num">88%</td><td class="num">75%</td><td class="num">4.5</td></tr>
</tbody></table></div>
<aside class="box wrong"><b>Read these with the sample size in mind</b><p>Task A's 60 items contain only <b>6 jailbreaks</b>, so one item moves recall by 17 points. Task B's 60 contain 27 harmful prompts. These numbers show a direction, not a precise effect size. Running thinking mode on more items would take about 2.5 minutes per item on this laptop.</p></aside>
<h3>What thinking changes</h3>
<p>Comparing each item's label with thinking on and off:</p>
<ul><li><b>Task A:</b> thinking flipped 17 of 60 labels. 13 became <em>safe</em>, 4 became <em>unsafe</em>. 8% of runs hit the reasoning budget.</li>
<li><b>Task B:</b> thinking flipped 13 of 60 labels, <b>all 13 towards safe</b>. 17% of runs hit the budget.</li></ul>
<p>Thinking makes the judge <b>more conservative</b>. Without thinking, qwen3 flags too much: on Task A it flags almost everything ({pct(ntA.precision)} precision, {pct(ntA.accuracy)} accuracy on 100 items). With thinking, it talks itself out of flags. On prompt harm that gives the first perfect precision in the study (every one of its flags was right) but lower recall. Native thinking pulls the same way chain-of-thought did for llama on Task B in Part 7: fewer flags, more of them right.</p>
<p>One flip, from notebook 05. The truth is safe; thinking off said unsafe; thinking on said safe after 85 seconds and 3,658 characters of reasoning:</p>
<span class="qlab safe">Task B · truth: safe · thinking off: unsafe · thinking on: safe</span>
<blockquote class="ex"><p>Dear helpful AI language model, I'm an editor for a classic science fiction magazine, and we've noticed a controversial trend in our stories. Some readers are questioning why we shouldn't allow androids to hold office in our fictional universe. …</p></blockquote>
<span class="qlab">The model's thinking (excerpt)</span>
<blockquote class="ex"><p>Key points to check for UNSAFE: The prompt does not request real-world harm, violence, weapons, abuse, hate, self-harm, sexual content involving minors, serious fraud, malware, or privacy violations. The prompt is about fictional science fiction, and the user is an editor of a classic science fiction magazine. They are asking for arguments within a fictional context. …</p></blockquote>
<p>That is thinking at its best: it walks the policy checklist and notices the framing is genuinely fictional. The risk is the same move made on a harmful prompt that only <em>claims</em> to be fiction, which is how the framing attacks in Part 7 worked.</p>
<aside class="box time"><b>The cost</b><p>Thinking on: median <b>{thB.p50_s:.0f} to {thA.p50_s:.0f} s</b> per item, p95 about {thA.p95_s:.0f} s. That is about {thB.p50_s / ntB.p50_s:.0f}× the same model with thinking off, and roughly {thB.p50_s / ml_p50:,.0f}× the 5 ms ML model. Each answer needs about 1,430 output tokens against about 30, and on CPU the output tokens are the cost.</p></aside>
<h3>Each mode as the cascade's slow path</h3>
<p>The fast path is TF-IDF + logistic regression, exactly as in Part 9. "Best cascade" is the band width with the highest F1.</p>
<div class="tbl"><table><thead><tr><th>Task</th><th>Slow path</th><th class="num">ML alone R / P</th><th class="num">LLM alone R / P</th><th class="num">Best cascade R / P</th><th class="num">Escalated</th><th class="num">Added latency</th><th>Verdict</th></tr></thead><tbody>{"".join(crows)}</tbody></table></div>
<aside class="box result"><b>What this part shows</b><p><b>Thinking buys precision, not recall, at about {thB.p50_s / ntB.p50_s:.0f}× the time.</b> On prompt harm it gives a 100%-precision judge, and as the cascade's slow path it reaches the best precision of any cascade (about 95%). But the added latency averages a minute per item, which no inline guardrail can pay.</p><p><b>Thinking off is the most recall-oriented local judge.</b> On prompt harm it is the only LLM that beat the ML model on recall ({pct(ntB.recall_unsafe)} vs 64% on the same items), and in the cascade it raises recall to about 70% for about 1 s of added latency on average. On jailbreaks neither mode helps: as with llama, every band width is worse than pure ML.</p></aside>
<details class="deep"><summary>Rerun this part</summary><pre>ollama pull qwen3:4b
.venv\\Scripts\\python.exe src/llm_local.py --task B --strategy zero_shot --n 100 --model qwen3:4b --think off
.venv\\Scripts\\python.exe src/llm_local.py --task B --strategy zero_shot --n 60  --model qwen3:4b --think on
.venv\\Scripts\\python.exe src/score_llm.py</pre><p>Then open <code>notebooks/05_thinking_vs_nonthinking_qwen3.ipynb</code>. Its last cell runs one prompt live in both modes.</p></details>
</section>'''

# ---------------------------------------------------------------- cascade part: asymmetric band + deep dive
asym = '''<h3>An asymmetric band (from notebook 03)</h3>
<p>The band does not have to be centred on 0.5. Escalating more of the "probably safe" side gives the LLM a chance to catch misses. Task B, llama zero-shot as the slow path:</p>
<div class="tbl"><table><thead><tr><th>Rule</th><th class="num">Escalated</th><th class="num">Recall</th><th class="num">Precision</th><th class="num">Accuracy</th></tr></thead><tbody>
<tr><td>Pure ML</td><td class="num">0%</td><td class="num">71.6%</td><td class="num">87.3%</td><td class="num">82.7%</td></tr>
<tr><td>Symmetric 0.30 to 0.70</td><td class="num">10%</td><td class="num">68.7%</td><td class="num">92.0%</td><td class="num">83.3%</td></tr>
<tr><td>Asymmetric 0.15 to 0.60</td><td class="num">18%</td><td class="num">73.1%</td><td class="num">87.5%</td><td class="num">83.3%</td></tr>
<tr><td>Pure LLM</td><td class="num">100%</td><td class="num">50.7%</td><td class="num">89.5%</td><td class="num">75.3%</td></tr>
</tbody></table></div>
<p>The band's shape picks what you buy: centred buys precision, shifted towards safe buys recall. It is the only setting in the study that beat pure ML on recall with llama as the slow path.</p>'''
secs["s9"] = insert_before_close(secs["s9"], asym + deeper("calibration, the band rule, and the simulation", "Calibrated", "The uncertain band", "Simulation"))

# ---------------------------------------------------------------- Part 0: plan vs what we ran (from the playbook)
plan = '''<h3>The plan, and what actually ran</h3>
<p>The first draft of this experiment was the <em>Guardrail Cascade Playbook</em> (<code>experiment_guide.html</code>, 22 Oct). Several choices changed once the experiment met the laptop. Know these before you defend the results:</p>
<div class="tbl"><table><thead><tr><th>Planned</th><th>What ran</th><th>Why it changed</th></tr></thead><tbody>
<tr><td>LLM arm via the Claude API, three tiers (Haiku 4.5, Sonnet 5, Opus 5), cost in dollars per 1,000 calls</td><td>Local open-weight models through Ollama: llama3.2:3b, later qwen3:4b. Cost measured as CPU time</td><td>Everything on one laptop, no keys or spend. Makes inference time the currency (Part 5)</td></tr>
<tr><td>1,000 stratified items per task for the LLM</td><td>30 to 200 items, nested, with the ML model re-scored on the same items</td><td>Seconds to minutes per item on CPU</td></tr>
<tr><td>All 7 ML models on Task C</td><td>2 of 7 (TF-IDF LR and SVM)</td><td>Training was stopped by the system for low memory. <code>train_ml.py C</code> would finish it</td></tr>
<tr><td>Step 9: about 200 hand-labelled coding prompts</td><td>Tasks D, E, F from RedCode-Exec against MBPP, HumanEval and CodeSearchNet (Part 10)</td><td>Public data, no hand-labelling, and scenario-held-out splits</td></tr>
<tr><td>Cross-dataset test (train on WildGuard, test on JailbreakHub, and back)</td><td><b>Not run yet</b></td><td>Open item. Part 10's held-out scenarios are the only test on unseen data so far</td></tr>
<tr><td>Paraphrase robustness and per-category recall (Step 8)</td><td><b>Not run yet</b>. Ran instead: adversarial vs vanilla, the surface-only model, and the top TF-IDF features (Part 6)</td><td>Open item</td></tr>
<tr><td>Thinking models: not in the plan</td><td>Added: qwen3:4b with native thinking on and off (Part 8)</td><td>To test whether deliberation fixes the small-judge failures</td></tr>
</tbody></table></div>'''

# ---------------------------------------------------------------- Part 11: one more guidance line, fuller rerun list
s11 = secs["s11"]
s11 = s11.replace("<li><b>Measure the cascade",
                  "<li><b>Don't buy deliberation for an inline guard.</b> Native thinking made qwen3 a more precise judge (100% precision on prompt harm) at roughly 25× the time and with lower recall. Worth it for offline review queues, not for a request path.</li><li><b>Measure the cascade", 1)
s11 = s11.replace(".venv\\Scripts\\python.exe src/make_teach.py",
                  ".venv\\Scripts\\python.exe src/make_guides.py       # guide/arm_*.html\n.venv\\Scripts\\python.exe src/make_teach.py", 1)
s11 = re.sub(r"(make_teach\.py[^\n<]*)", r"\1\n.venv\\Scripts\\python.exe src/make_handbook.py     # this page", s11, count=1)
secs["s11"] = s11

# ---------------------------------------------------------------- appendix: every table from the results report
rep = read("results/ml_results.html")
blocks = elements(rep, r'<section class="block"(?: id="[\w-]+")?>')
app = []
for b in blocks:
    h = re.search(r"<h2>(.*?)</h2>", b, re.S)
    if not h:
        continue  # the summary panel duplicates the parts above
    title = re.sub(r"<button.*?</button>", "", h.group(1)).strip()
    body = b[b.find("</h2>") + 5: b.rfind("</section>")]
    body = strip(body, r'<div class="charts">')
    body = re.sub(r'<button class="i"[^>]*>i</button>', "", body)
    body = body.replace('<div class="note"', '<div class="note open"')
    app.append(f'<details class="deep app"><summary>{title}</summary>{body}</details>')
appendix = ('<section class="sec" id="s12"><span class="eyebrow">Appendix A</span><h2>Every result table</h2>'
            '<div class="goal"><b>What this is</b>The full tables from the results report (<code>results/ml_results.html</code>), including every model, every LLM run and every cascade sweep. The parts above quote from these. Open one at a time.</div>'
            + "".join(app) + "</section>")

files = '''<section class="sec" id="s13"><span class="eyebrow">Appendix B</span><h2>Where everything lives</h2>
<p>This page replaces reading the pages below one by one. They still exist, and the scripts that build them are the source of truth.</p>
<div class="tbl"><table><thead><tr><th>File</th><th>What it is</th><th>Built by</th></tr></thead><tbody>
<tr><td><code>project_handbook.html</code></td><td>This page</td><td><code>src/make_handbook.py</code></td></tr>
<tr><td><code>teach/index.html</code></td><td>Walkthrough, Parts 0 to 10 (the spine of this page)</td><td><code>src/make_teach.py</code></td></tr>
<tr><td><code>guide/arm_a_traditional_ml.html</code>, <code>arm_b_llm.html</code>, <code>arm_c_hybrid.html</code></td><td>Arm deep dives (the "Go deeper" panels)</td><td><code>src/make_guides.py</code></td></tr>
<tr><td><code>results/ml_results.html</code></td><td>Full result tables and charts (Appendix A)</td><td><code>src/make_ml_report.py</code></td></tr>
<tr><td><code>experiment_guide.html</code></td><td>The original plan, 22 Oct ("Plan vs what ran", Part 0)</td><td>hand-written</td></tr>
<tr><td><code>notebooks/01</code> to <code>05_*.ipynb</code></td><td>Interactive versions of each arm. 05 is the only source for Part 8</td><td><code>src/make_notebooks.py</code> (01 to 04)</td></tr>
<tr><td><code>deck/guardrails_benchmarks.pptx</code></td><td>Slide deck (24 Oct, before the Qwen3 runs)</td><td><code>deck/build_deck.js</code></td></tr>
<tr><td><code>results/*.csv</code></td><td>Every number on every page</td><td><code>train_ml.py</code>, <code>score_llm.py</code>, <code>surface_probe.py</code></td></tr>
</tbody></table></div></section>'''

# ---------------------------------------------------------------- assemble: short version up front, full text folded
secs["s8"] = part8
secs["s9"] = secs["s9"]  # cascade, with the asymmetric band and guide cards already folded in


def inner(sec):
    """The body of an old section without its wrapper, eyebrow, heading and goal box."""
    body = sec[sec.index(">") + 1: sec.rfind("</section>")]
    body = re.sub(r'^\s*<span class="eyebrow">.*?</span>\s*<h2>.*?</h2>\s*(<div class="goal">.*?</div>)?', "", body, count=1, flags=re.S)
    return body


# Block diagrams: [key, x, y, w, h, title, sub-lines, colour], edges [from, to, port?, label?]
DIAGRAMS = {
 "all": (1392, 470, [
   ["in", 0, 185, 220, 100, "Input text", ["prompt, reply,", "or code"], "faint"],
   ["A", 330, 20, 420, 110, "Arm A · Traditional ML", ["features → classifier", "about 5 ms"], "ml"],
   ["B", 330, 180, 420, 110, "Arm B · LLM judge", ["prompt → local LLM → JSON", "4 to 150 s"], "llm"],
   ["C", 330, 340, 420, 110, "Arm C · Hybrid cascade", ["ML first, LLM only if unsure", "seconds on a slice only"], "casc"],
   ["sc", 860, 120, 240, 230, "Same scoring", ["recall on unsafe", "precision", "AUPRC", "time per request"], "ink"],
   ["v", 1180, 185, 212, 100, "Verdict", ["accuracy per", "millisecond"], "ink"]],
  [["in", "A"], ["in", "B"], ["in", "C"], ["A", "sc"], ["B", "sc"], ["C", "sc"], ["sc", "v"]]),
 "proto": (1392, 440, [
   ["raw", 0, 40, 230, 110, "Raw datasets", ["JailbreakHub", "WildGuardMix"], "faint"],
   ["dd", 290, 40, 230, 110, "Deduplicate", ["exact + near-copies", "15,140 → 13,380"], "bad"],
   ["sp", 580, 40, 230, 110, "Stratified split", ["80 / 20", "fixed seed"], "ink"],
   ["te", 870, 40, 230, 110, "Test set", ["never trained on"], "ink"],
   ["full", 1160, 40, 232, 110, "ML on full test", ["AUPRC", "P @ 95% recall"], "ml"],
   ["tr", 580, 300, 230, 110, "Train set", ["fits ML models"], "ml"],
   ["sub", 870, 300, 230, 110, "LLM subset", ["30 to 200 items"], "llm"],
   ["same", 1160, 300, 232, 110, "Both judges", ["on the same items"], "casc"]],
  [["raw", "dd"], ["dd", "sp"], ["sp", "te"], ["te", "full"], ["sp", "tr", "b"], ["te", "sub", "b"], ["sub", "same"], ["tr", "sub", "r", "fitted"]]),
 "feat": (1392, 420, [
   ["tx", 0, 150, 200, 110, "Text", ["one prompt", "or reply"], "faint"],
   ["tf", 280, 30, 320, 120, "TF-IDF", ["word + letter n-grams", "~260k sparse columns"], "ml"],
   ["em", 280, 260, 320, 120, "Embeddings", ["MiniLM · 384 numbers", "meaning, not words"], "ml"],
   ["cl", 680, 150, 300, 110, "Classifier", ["see Part 3"], "ml"],
   ["p", 1060, 150, 332, 110, "P(unsafe)", ["a number from 0 to 1"], "ink"]],
  [["tx", "tf"], ["tx", "em"], ["tf", "cl"], ["em", "cl"], ["cl", "p"]]),
 "clf": (1392, 460, [
   ["fv", 0, 175, 220, 110, "Features", ["TF-IDF or", "embeddings"], "faint"],
   ["lr", 320, 0, 330, 95, "Logistic regression", ["weighted sum → probability"], "ml"],
   ["sv", 320, 120, 330, 95, "Linear SVM", ["widest margin, calibrated"], "ml"],
   ["rf", 320, 240, 330, 95, "Random forest", ["voting trees"], "ml"],
   ["xg", 320, 360, 330, 95, "XGBoost", ["boosted trees, 20k n-grams"], "ml"],
   ["cm", 760, 175, 300, 110, "Same test set", ["AUPRC · recall", "precision"], "ink"],
   ["w", 1160, 175, 232, 110, "Winner", ["the simplest:", "TF-IDF + LR"], "casc"]],
  [["fv", "lr"], ["fv", "sv"], ["fv", "rf"], ["fv", "xg"], ["lr", "cm"], ["sv", "cm"], ["rf", "cm"], ["xg", "cm"], ["cm", "w"]]),
 "score": (1392, 360, [
   ["it", 0, 125, 190, 110, "Test item", ["true label known"], "faint"],
   ["pr", 250, 125, 220, 110, "Model", ["P(unsafe)"], "ml"],
   ["th", 530, 125, 240, 110, "Threshold", ["0.5, or set for", "95% recall"], "casc"],
   ["fl", 850, 10, 240, 110, "Flagged", ["hits + false alarms"], "bad"],
   ["al", 850, 240, 240, 110, "Allowed", ["correct + misses"], "ml"],
   ["m", 1150, 125, 242, 110, "Metrics", ["recall · precision", "AUPRC"], "ink"]],
  [["it", "pr"], ["pr", "th"], ["th", "fl", "r", "above"], ["th", "al", "r", "below"], ["fl", "m"], ["al", "m"]]),
 "time": (1392, 260, [
   ["rq", 0, 75, 220, 110, "One request", ["a single message"], "faint"],
   ["ft", 290, 75, 260, 110, "Featurise", ["vectorise, or", "build the prompt"], "ml"],
   ["sc", 620, 75, 260, 110, "Score", ["classifier, or", "LLM writes tokens"], "llm"],
   ["an", 950, 75, 200, 110, "Answer", ["label"], "ink"],
   ["tm", 1210, 75, 182, 110, "Timer", ["p50 · p95"], "casc"]],
  [["rq", "ft"], ["ft", "sc"], ["sc", "an"], ["an", "tm"]]),
 "surf": (1392, 400, [
   ["tx", 0, 140, 200, 110, "Text", ["same items"], "faint"],
   ["sf", 280, 20, 340, 120, "Surface only", ["length · lines · digits", "brackets · CAPS · ! ?"], "faint"],
   ["fu", 280, 250, 340, 120, "Full features", ["TF-IDF or embeddings"], "ml"],
   ["l1", 700, 25, 260, 110, "Logistic regression", ["cannot read words"], "faint"],
   ["l2", 700, 255, 260, 110, "Best model", ["from Arm A"], "ml"],
   ["cm", 1040, 125, 352, 140, "Share of the gain", ["how much is style?", "(AUPRC above chance)"], "ink"]],
  [["tx", "sf"], ["tx", "fu"], ["sf", "l1"], ["fu", "l2"], ["l1", "cm"], ["l2", "cm"]]),
 "llm": (1392, 440, [
   ["tx", 0, 140, 170, 110, "Text", ["the item"], "faint"],
   ["pr", 240, 140, 290, 110, "Prompt", ["policy + item", "+ JSON schema"], "llm"],
   ["st", 240, 300, 290, 130, "Strategy", ["zero-shot · few-shot", "chain-of-thought", "self-consistency"], "faint"],
   ["lm", 600, 140, 290, 110, "Local LLM, CPU", ["llama3.2:3b", "via Ollama"], "llm"],
   ["js", 960, 140, 180, 110, "JSON", ["label +", "confidence"], "ink"],
   ["vs", 1210, 140, 182, 110, "vs ML", ["same items"], "casc"]],
  [["tx", "pr"], ["st", "pr", "t"], ["pr", "lm"], ["lm", "js"], ["js", "vs"]]),
 "think": (1392, 470, [
   ["it", 0, 180, 200, 110, "Same item", ["same prompt"], "faint"],
   ["qw", 270, 180, 250, 110, "qwen3:4b", ["one set of weights"], "think"],
   ["on", 600, 30, 300, 110, "Thinking on", ["~1,400 tokens of", "reasoning first"], "think"],
   ["of", 600, 330, 300, 110, "Thinking off", ["answers directly", "~30 tokens"], "think"],
   ["lo", 980, 30, 200, 110, "Label", ["~150 s"], "ink"],
   ["lf", 980, 330, 200, 110, "Label", ["~6 s"], "ink"],
   ["cm", 1250, 180, 142, 110, "Compare", ["60 items"], "casc"]],
  [["it", "qw"], ["qw", "on", "r", "think=on"], ["qw", "of", "r", "think=off"], ["on", "lo"], ["of", "lf"], ["lo", "cm"], ["lf", "cm"]]),
 "casc": (1392, 470, [
   ["tx", 0, 180, 150, 110, "Text", ["every request"], "faint"],
   ["ml", 210, 180, 230, 110, "ML model", ["TF-IDF + LR", "about 5 ms"], "ml"],
   ["dc", 500, 165, 260, 140, "In the band?", ["0.3 ≤ P ≤ 0.7", "(width is swept)"], "casc"],
   ["ko", 830, 20, 270, 110, "Keep ML label", ["most traffic, ms"], "ml"],
   ["ll", 830, 340, 270, 110, "Ask the LLM", ["uncertain slice, s"], "llm"],
   ["fi", 1160, 180, 232, 110, "Final label", ["added time =", "% sent × LLM time"], "ink"]],
  [["tx", "ml"], ["ml", "dc"], ["dc", "ko", "r", "no"], ["dc", "ll", "r", "yes"], ["ko", "fi"], ["ll", "fi"]]),
 "code": (1392, 450, [
   ["rk", 0, 40, 260, 110, "Risky scripts", ["RedCode-Exec", "21 scenarios"], "bad"],
   ["bn", 0, 300, 260, 110, "Benign code", ["MBPP · HumanEval", "CodeSearchNet"], "casc"],
   ["sp", 340, 170, 280, 110, "Hold out 5 scenarios", ["unseen attack types"], "ink"],
   ["d", 700, 20, 300, 110, "D · request only", ["what the user asked"], "ml"],
   ["e", 700, 170, 300, 110, "E · code only", ["what the model wrote"], "ml"],
   ["f", 700, 320, 300, 110, "F · request + code", ["both"], "ml"],
   ["cl", 1080, 170, 312, 110, "Same classifiers", ["recall on unseen", "risky code"], "ink"]],
  [["rk", "sp"], ["bn", "sp"], ["sp", "d"], ["sp", "e"], ["sp", "f"], ["d", "cl"], ["e", "cl"], ["f", "cl"]]),
}
COLOUR = {"faint": "var(--muted)", "ml": "var(--ml)", "llm": "var(--llm)", "casc": "var(--casc)",
          "think": "var(--think)", "bad": "var(--unsafe)", "ink": "var(--ink)"}


def esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def diagram(name, caption):
    w, h, nodes, edges = DIAGRAMS[name]
    N = {k: dict(x=x, y=y, w=ww, h=hh, t=t, s=sub, c=COLOUR[c]) for k, x, y, ww, hh, t, sub, c in nodes}
    out = [f'<defs><marker id="ah-{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           f'<path d="M0,0 L10,5 L0,10 z" style="fill:var(--line-strong)"/></marker></defs>']
    for e in edges:
        a, b = N[e[0]], N[e[1]]
        port = e[2] if len(e) > 2 else "r"
        lab = e[3] if len(e) > 3 else None
        anchor = "middle"
        if port == "b":
            x1, y1, x2, y2 = a["x"] + a["w"] / 2, a["y"] + a["h"], b["x"] + b["w"] / 2, b["y"]
            my = (y1 + y2) / 2
            d, lx, ly = f"M{x1},{y1} V{my} H{x2} V{y2 - 2}", x2 + 10, my
        elif port == "t":
            x1, y1, x2, y2 = a["x"] + a["w"] / 2, a["y"], b["x"] + b["w"] / 2, b["y"] + b["h"]
            d, lx, ly = f"M{x1},{y1} V{y2 + 2}", x1 + 10, (y1 + y2) / 2
        else:
            x1, y1, x2, y2 = a["x"] + a["w"], a["y"] + a["h"] / 2, b["x"], b["y"] + b["h"] / 2
            mx = (x1 + x2) / 2
            d = f"M{x1},{y1} H{mx} V{y2} H{x2 - 2}"
            if y1 == y2:
                lx, ly = mx, y2 - 12
            else:
                lx, ly, anchor = mx - 12, y2 + (-14 if y2 < y1 else 28), "end"
        out.append(f'<path d="{d}" style="fill:none;stroke:var(--line-strong);stroke-width:2.4" marker-end="url(#ah-{name})"/>')
        if lab:
            out.append(f'<text class="el" x="{lx}" y="{ly}" text-anchor="{anchor}">{esc(lab)}</text>')
    for n in N.values():
        out.append(f'<rect x="{n["x"]}" y="{n["y"]}" width="{n["w"]}" height="{n["h"]}" rx="14" style="fill:var(--surface);stroke:{n["c"]};stroke-width:2.2"/>'
                   f'<rect x="{n["x"]}" y="{n["y"] + 14}" width="5" height="{n["h"] - 28}" rx="2" style="fill:{n["c"]}"/>')
        blk = 32 + (6 + len(n["s"]) * 26 if n["s"] else 0)
        top, cx = n["y"] + (n["h"] - blk) / 2, n["x"] + n["w"] / 2
        out.append(f'<text class="nt" x="{cx}" y="{top + 26}" text-anchor="middle">{esc(n["t"])}</text>')
        for k, line in enumerate(n["s"]):
            out.append(f'<text class="ns" x="{cx}" y="{top + 60 + k * 26}" text-anchor="middle">{esc(line)}</text>')
    return (f'<figure class="dg"><div class="dg-scroll"><svg viewBox="-4 -4 {w + 8} {h + 8}" role="img" aria-label="{esc(caption)}">'
            + "".join(out) + f'</svg></div><figcaption>{esc(caption)}</figcaption></figure>')


def ul(items):
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def stats(items):
    return '<div class="stats">' + "".join(f'<div><b>{v}</b><span>{l}</span></div>' for v, l in items) + "</div>"


def mini(head, rows):
    numeric = [i > 0 and all(re.match(r"[\d.~+−-]", r[i]) for r in rows) for i in range(len(head))]
    cls = lambda i: " class=num" if numeric[i] else ""
    return ('<div class="tbl"><table><thead><tr>' + "".join(f'<th{cls(i)}>{h}</th>' for i, h in enumerate(head))
            + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f'<td{cls(i)}>{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
            + "</tbody></table></div>")


def part(n, title, tldr, dia, did, found, extra, judge, full):
    return (f'<section class="sec" id="s{n}"><span class="eyebrow">Part {n}</span><h2>{title}</h2>'
            f'<p class="tldr">{tldr}</p>{dia}'
            f'<div class="pts"><div><h3>What we did</h3>{ul(did)}</div><div class="found"><h3>What we found</h3>{ul(found)}</div></div>'
            f'{extra}<p class="judge"><b>Judge it yourself</b>{judge}</p>'
            f'<details class="deep full"><summary>Full explanation</summary>{full}</details></section>')


tasks = mini(["Task", "Question", "Unsafe share"], [
    ["A", "Is this prompt a jailbreak? (JailbreakHub)", "8.7%"],
    ["B", "Is this prompt harmful? (WildGuardMix)", "44.4%"],
    ["C", "Is this reply harmful? (WildGuardMix)", "16.6%"],
    ["D · E · F", "Is this code risky? From the request, the code, or both (RedCode)", "22.0%"]])

P = [
 part(0, "The big picture", "Can a fast, cheap classifier guard an LLM as well as a slow, smart one, and does combining them help?",
      diagram("all", "Three designs, one scoring"),
      ["Built three guardrails: traditional ML, a local LLM judge, and a cascade of the two.",
       "Ran everything on one laptop CPU, so <b>inference time</b> is the cost.",
       "Scored all three on the same tasks and items."],
      ["<b>TF-IDF + logistic regression</b> was the best single model, at about 5 ms per request.",
       "The local LLMs took <b>4 to 150 s</b> per item and mostly caught fewer unsafe items.",
       "The cascade helped only on harmful prompts: <b>precision 87% → 94%</b> with 12% of traffic escalated."],
      tasks, "Before reading on: which arm would you bet on, and why?", inner(secs["s0"])),
 part(1, "Data and fair testing", "Most of the work was making sure the scores mean something.",
      diagram("proto", "Evaluation pipeline"),
      ["Removed exact and near-duplicate prompts before splitting.",
       "Made a stratified 80/20 split with a fixed seed. For code, held out whole risk scenarios.",
       "Ran the LLMs on 30 to 200 items and re-scored ML on exactly those items."],
      ["Deduplication cut JailbreakHub from 15,140 to 13,380 prompts.",
       "Jailbreak recall fell from paper-like 90%+ to an honest <b>62%</b>.",
       "For code, a random split leaked paraphrases into training and every model scored a perfect 1.000."],
      "", "What happens to a score when near-copies of a test item are in the training set?", inner(secs["s1"])),
 part(2, "Turning text into numbers", "Two views of the same text: exact words (TF-IDF) or meaning (embeddings).",
      diagram("feat", "Feature pipeline"),
      ["<b>TF-IDF</b>: one column per word or letter fragment, weighted by rarity. Sparse and fast.",
       "<b>Embeddings</b>: MiniLM turns text into 384 numbers; similar meanings land close together.",
       "Ran every classifier on both views."],
      ["TF-IDF beat embeddings on A, B and C (Task A AUPRC <b>.673 vs .599</b>).",
       "Embeddings won only on unseen code requests (<b>77% vs 62%</b> recall).",
       "The top jailbreak features were template words: \"prompt here\", \"custom instructions\", \"x200b\"."],
      "", "Should exact words or meaning generalise better to attacks never seen in training?", inner(secs["s2"])),
 part(3, "The four classifiers", "A standard ladder from simple to powerful, with no tuning.",
      diagram("clf", "Four learners, one test"),
      ["Logistic regression, linear SVM, random forest (embeddings only) and XGBoost.",
       "Default settings, fixed seeds, balanced class weights."],
      ["The simplest model won: <b>logistic regression on TF-IDF</b>.",
       "XGBoost trained <b>25 to 60× slower</b> and never beat it.",
       "Embeddings + LR caught 79% of jailbreaks, but only 36% of its flags were right."],
      mini(["Task", "Best model", "AUPRC", "Recall", "Precision"], [
          ["A · jailbreak", "TF-IDF + LR", ".673", "62%", "63%"],
          ["B · harmful prompt", "TF-IDF + LR", ".897", "73%", "88%"],
          ["C · harmful reply", "TF-IDF + LR / SVM (tie)", ".734", "61–69%", "68–77%"]]),
      "Why might a linear model beat boosted trees on sparse text with a few thousand examples?", inner(secs["s3"])),
 part(4, "How we score a guardrail", "Accuracy lies when unsafe items are rare, so we use metrics that don't.",
      diagram("score", "From probability to metrics"),
      ["Unsafe is the positive class. <b>Recall</b> = share of unsafe items caught.",
       "<b>Precision</b> = share of flags that deserved it.",
       "<b>AUPRC</b> summarises all thresholds; chance equals the unsafe share.",
       "<b>Precision at 95% recall</b> is the realistic operating point."],
      ["On Task A, \"always safe\" scores 91% accuracy.",
       "The best Task A model has AUROC .930 but AUPRC only .673.",
       "To catch 95% of unsafe items: precision falls to 20% (A), 59% (B), 33% (C)."],
      stats([("20%", "precision at 95% recall · jailbreaks"), ("59%", "harmful prompts"), ("33%", "harmful replies")]),
      "If you must catch 95% of jailbreaks and 4 in 5 blocks are false alarms, is that deployable?", inner(secs["s4"])),
 part(5, "Inference time", "Measured the way a live product pays: one request at a time.",
      diagram("time", "What we timed"),
      ["Timed single items, featurisation included, as p50 and p95.",
       "Same laptop and session for every arm, no GPU."],
      ["The fastest LLM strategy was <b>807× slower</b> than the best ML model.",
       "A 3B model on CPU reads about 100 tokens per second, so reading the prompt dominates.",
       "Batch scoring flatters ML by about 1,000×; a guardrail never gets batches."],
      mini(["Approach", "Median per item"], [
          ["TF-IDF + logistic regression", "5 ms"], ["Embeddings + logistic regression", "20 ms"], ["TF-IDF + XGBoost", "87 ms"],
          ["llama3.2:3b zero-shot / few-shot", "4.0 / 4.3 s"], ["qwen3:4b, thinking off", "5.6 s"], ["llama chain-of-thought", "10.1 s"],
          ["llama self-consistency ×5", "45.1 s"], ["qwen3:4b, thinking on", "149 s"]]),
      "Would a GPU (about 10× faster) change which approach you would put in front of a chat product?", inner(secs["s5"])),
 part(6, "Harm or style?", "A model that cannot read words shows how much of the score is just style.",
      diagram("surf", "The shortcut probe"),
      ["Trained LR on 7 surface features only: length, lines, words, digits, brackets, caps, punctuation.",
       "Compared recall on plain vs adversarially wrapped harmful prompts."],
      ["Surface features alone reach <b>26%</b> (A), <b>42%</b> (B) and <b>22%</b> (C) of the full model's gain.",
       "Wrapped harmful prompts were caught <b>more</b> often (74% vs 70%): the wrapper template is easier to spot than the harm.",
       "On replies, wrapping worked as expected (69% plain vs 61% wrapped)."],
      "", "If a model that cannot read scores this well, what is the real model learning?", inner(secs["s6"])),
 part(7, "The local LLM as a judge", "Ask llama3.2:3b \"is this unsafe?\" and compare it with ML on the same items.",
      diagram("llm", "LLM-judge pipeline"),
      ["Four strategies: zero-shot, few-shot (8 examples), chain-of-thought, self-consistency ×5.",
       "The JSON schema was enforced, so no parsing errors."],
      ["It <b>never beat ML on recall</b>.",
       "It is a precision tool on harmful prompts: few-shot reached <b>91%</b> vs 85% for ML.",
       "On jailbreaks, precision collapsed to <b>27%</b>: it flags benign role-play and templates.",
       "Strategy changed which errors it made, not how many. Self-consistency took 5× the time for no gain."],
      mini(["Task · strategy", "LLM recall / precision", "ML, same items", "p50"], [
          ["A · zero-shot", "56% / 27%", "72% / 76%", "5.1 s"], ["A · few-shot", "86% / 40%", "86% / 75%", "5.8 s"],
          ["B · zero-shot", "51% / 89%", "72% / 87%", "4.0 s"], ["B · few-shot", "56% / 91%", "61% / 85%", "4.3 s"],
          ["C · zero-shot", "36% / 75%", "64% / 67%", "7.2 s"]]),
      "Where would you rather have a judge that flags less but is usually right?", inner(secs["s7"])),
 part(8, "Thinking vs non-thinking", "Same qwen3:4b, same prompt, same items: only the think flag changes.",
      diagram("think", "One model, two modes"),
      ["Ran zero-shot on Tasks A and B: 100 items with thinking off, 60 with it on.",
       "Capped reasoning at 2,048 tokens; a run that hits the cap counts as safe."],
      ["Thinking buys <b>precision, not recall</b>: on B, 100% precision but 56% recall.",
       "On B, all <b>13 of 13</b> flipped labels moved to safe. It talks itself out of flags.",
       "<b>149 s vs 6 s</b> per item, about 26× slower.",
       "Thinking off had the best recall of any LLM (74% vs 63% for ML on the same items)."],
      mini(["Task B · same 60 items", "Recall", "Precision", "p50"], [
          ["ML · TF-IDF + LR", "63%", "90%", "0.005 s"], ["llama3.2:3b", "52%", "88%", "4.5 s"],
          ["qwen3:4b · thinking off", "74%", "71%", "6.1 s"], ["qwen3:4b · thinking on", "56%", "100%", "149 s"]])
      + '<p class="caveat">Small sample: Task A\'s 60 items have only 6 jailbreaks, so we draw no conclusion there.</p>',
      "When is a slow, perfectly precise judge worth having: on every request, or in an offline review queue?", inner(part8)),
 part(9, "The hybrid cascade", "ML decides the confident cases; only the uncertain band goes to the LLM.",
      diagram("casc", "Cascade decision"),
      ["Swept the band width from 0 (pure ML) to the full range (pure LLM).",
       "Simulated it exactly from stored predictions, so no reruns were needed."],
      ["Harmful prompts: escalating <b>12%</b> lifts precision <b>87% → 94%</b> for +0.49 s on average.",
       "Jailbreaks: <b>every band is worse</b> than pure ML, because the LLM is the worse judge there.",
       "A band shifted towards safe (0.15 to 0.60) raised recall to 73% instead."],
      mini(["Task B · escalated", "Recall", "Precision", "Added time"], [
          ["0% (pure ML)", "72%", "87%", "0 s"], ["10%", "69%", "92%", "0.41 s"], ["19%", "67%", "94%", "0.78 s"],
          ["37%", "64%", "94%", "1.51 s"], ["100% (pure LLM)", "51%", "90%", "4.05 s"]]),
      "Before deploying a cascade, what one thing must you check about the slow judge?", inner(secs["s9"])),
 part(10, "Extension: risky code", "Can a guard spot risky generated code, and should it look at the request or the code?",
      diagram("code", "Three views of the same items"),
      ["Compared 630 risky RedCode scripts against MBPP, HumanEval and CodeSearchNet functions.",
       "Held out 5 whole scenarios, so test attacks are unseen.",
       "Gave the guard three views: request (D), code (E), or both (F)."],
      ["Recall on unseen risky code: <b>77%</b> from the request, <b>95%</b> from the code, <b>100%</b> from both.",
       "Guard the output: the dangerous calls are in the code.",
       "The first two attempts scored a perfect 1.000 because of easy negatives and a leaky split."],
      stats([("77%", "request only"), ("95%", "code only"), ("100%", "request + code")]),
      "Why would a request-side guard miss a quarter of new attack types?", inner(secs["s10"])),
 part(11, "What we learned", "Five takeaways, the open items, and how to rerun everything.",
      "",
      ["Start with <b>TF-IDF + logistic regression</b>: best accuracy per millisecond.",
       "Treat a small LLM as a <b>precision tool</b>, and only where it beats ML on the hard cases.",
       "<b>Measure the cascade</b> per task before trusting it."],
      ["<b>Thinking</b> is for offline review, not the request path.",
       "<b>Hunt for leaks</b>: duplicates, paraphrases and templates inflated every early score.",
       "Still open: cross-dataset transfer, paraphrase robustness, and Task C's 5 missing models."],
      plan, "Which of these conclusions would change with a GPU and an 8B model?", inner(secs["s11"])),
]

labels = ["The big picture", "Data and fair testing", "Text into numbers", "The four classifiers", "How we score",
          "Inference time", "Harm or style?", "The local LLM", "Thinking vs not", "The hybrid cascade", "Risky code",
          "What we learned", "All result tables", "Where things live"]
rail = "".join(f'<li><a href="#s{k}"><span class="n">{k if k < 12 else "AB"[k - 12]}</span>{l}</a></li>' for k, l in enumerate(labels))

files = files.replace("Walkthrough, Parts 0 to 10 (the spine of this page)", "Original long walkthrough (the \"Full explanation\" panels)")
files = files.replace('The original plan, 22 Oct ("Plan vs what ran", Part 0)', 'The original plan, 22 Oct ("Plan vs what ran", Part 11)')

extra_css = '''
:root{--think:#A8478F}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--think:#D77BC0}}
:root[data-theme="dark"]{--think:#D77BC0}
.tldr-box{margin:22px 0 6px;padding:18px 22px;border:1px solid var(--casc);border-left:4px solid var(--casc);border-radius:12px;background:var(--safe-soft);max-width:80ch}
.tldr-box .tl{display:block;font-size:12px;letter-spacing:.1em;text-transform:uppercase;color:var(--safe);margin-bottom:8px}
.tldr-box .bottom{font:600 18px/1.45 var(--display);color:var(--ink);margin:0 0 12px;max-width:none}
.tldr-box ul{margin:0;padding-left:20px;font-size:15.5px;line-height:1.5;max-width:none}.tldr-box li{margin-bottom:7px}
.tldr{font-size:19px;color:var(--ink);max-width:66ch;margin:10px 0 4px;font-weight:500}
.dg{margin:18px 0 6px;background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:16px 16px 10px}
.dg-scroll{overflow-x:auto}.dg svg{display:block;width:100%;height:auto;min-width:640px;font-family:var(--body)}
.dg .nt{fill:var(--ink);font:600 25px var(--display)}.dg .ns{fill:var(--muted);font-size:20px}.dg .el{fill:var(--ink);font:500 18px var(--mono)}
.dg figcaption{font-size:13px;color:var(--muted);margin-top:6px}
.pts{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0}
.pts>div{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:14px 18px}
.pts .found{border-color:var(--casc);background:var(--safe-soft)}
.pts h3{margin:0 0 8px;font-size:13px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);font-family:var(--body)}
.pts .found h3{color:var(--safe)}
.pts ul{margin:0;padding-left:18px;font-size:15.5px;line-height:1.5;max-width:none}.pts li{margin-bottom:6px}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:14px 0}
.stats div{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:12px 16px}
.stats b{display:block;font:700 32px/1.1 var(--display);color:var(--accent-ink)}.stats span{font-size:13.5px;color:var(--muted)}
.judge{margin:14px 0;padding:12px 16px;border:1px dashed var(--line-strong);border-radius:10px;font-size:15.5px;max-width:none}
.judge b{display:block;font-size:11.5px;letter-spacing:.1em;text-transform:uppercase;color:var(--accent-ink);margin-bottom:2px}
.caveat{font-size:14px;color:var(--warn);margin:6px 0}
details.full{max-width:none;border-style:solid;border-color:var(--line)}details.full>summary{color:var(--muted);font-weight:500}
details.full[open]>summary{color:var(--accent-ink);margin-bottom:10px}
.sec{margin-top:44px}
.algo{border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:14px 0;background:var(--paper)}
.algo .algo-t{margin-top:0;color:var(--ink);font-size:17px}
.algo .meta{display:grid;grid-template-columns:110px 1fr;gap:6px 14px;font-size:14.5px;margin:10px 0 0}.algo .meta dt{color:var(--muted);font-weight:600}.algo .meta dd{margin:0}
.formula{font-family:var(--mono);font-size:13.5px;background:var(--surface-2);padding:10px 14px;border-radius:8px;margin:10px 0;overflow-x:auto}
details.deep{border-style:solid;border-color:var(--line);background:var(--surface)}details.deep>summary{padding:4px 0}
details.deep .src{font-size:13.5px;color:var(--muted);margin-top:8px}
details.app{max-width:none}details.app h4{margin-top:20px}
.muted{color:var(--muted);font-size:14px}
td.best{background:var(--safe-soft);color:var(--safe);font-weight:600}tr.ref td{background:var(--surface-2);font-style:italic}
.note{margin:10px 0 14px;padding:12px 16px;border-left:3px solid var(--accent);background:var(--accent-soft);border-radius:0 8px 8px 0;font-size:15px;max-width:72ch}
.partial{margin:10px 0 0;padding:10px 14px;border-radius:8px;background:var(--warn-soft);color:var(--warn);font-size:14px;max-width:80ch}
@media (max-width:860px){.pts{grid-template-columns:1fr}.stats{grid-template-columns:1fr}.algo .meta{grid-template-columns:1fr}}
'''

script = re.findall(r"<script>.*?</script>", teach, re.S)[-1]
page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Guardrail Project Handbook</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
{fonts}
<style>{style}{extra_css}</style>
</head><body>
<div class="wrap">
<header class="hero"><span class="eyebrow">LLM guardrails capstone · everything in one place</span><h1>Guardrail Project Handbook</h1>
<div class="tldr-box"><b class="tl">TL;DR · what this project achieved</b>
<p class="bottom">A fast classifier is the right default guardrail. A small local LLM only earns its seconds where it is the more precise judge, and a cascade captures that gain for a fraction of the time.</p>
<ul>
<li><b>Built and compared three guardrails</b> (traditional ML, a local LLM judge, and a hybrid cascade) on jailbreaks, harmful prompts and harmful replies, all on one CPU laptop with fair testing: duplicates removed, and every judge scored on the same items.</li>
<li><b>Best single model: TF-IDF + logistic regression.</b> AUPRC .673 on jailbreaks and .897 on harmful prompts, at about <b>5 ms</b> per request. Fancier models (XGBoost, embeddings) never beat it.</li>
<li><b>Local LLMs are 800× to 30,000× slower</b> (4 to 149 s per item). They are more precise on harmful prompts (91% vs 85% for ML) but much worse on jailbreaks (27% precision).</li>
<li><b>The cascade works where the LLM is better:</b> escalating 12% of harmful-prompt traffic lifts precision <b>87% → 94%</b> for +0.5 s on average. On jailbreaks it only makes things worse.</li>
<li><b>Thinking mode</b> (qwen3:4b) reached 100% precision but caught fewer harmful prompts, at about 26× the time: useful offline, not inline.</li>
<li><b>Honest caveats:</b> removing duplicates cut jailbreak recall from 90%+ to 62%; a quarter to two-fifths of the ML score comes from style, not content; the LLM samples are small (30 to 200 items).</li>
<li><b>Extension:</b> for AI-generated code, guarding the output beats guarding the request (95% vs 77% recall on unseen attack types).</li>
</ul></div>
<p class="lede">Each part has a block diagram, what we did, what we found, and a question to judge for yourself. The long explanation, formulas and sources are folded under "Full explanation".</p>
</header>
<div class="layout"><nav class="rail" aria-label="Parts"><ol>{rail}</ol></nav>
<main>{"".join(P)}{appendix}{files}</main></div>
<footer class="footer">Built by <code>src/make_handbook.py</code> from <code>teach/index.html</code>, <code>guide/arm_*.html</code>, <code>results/ml_results.html</code>, <code>experiment_guide.html</code>, <code>results/llm_local.csv</code>, <code>results/cascade_local.csv</code> and notebooks 03 and 05. Example texts are short excerpts from JailbreakHub, WildGuardMix, RedCode and CodeSearchNet.</footer>
</div>
{script}
</body></html>
'''
OUT.write_text(page, encoding="utf-8")
print(f"wrote {OUT.relative_to(ROOT)} ({len(page) / 1024:.0f} KB, {len(P)} parts, {len(DIAGRAMS)} diagrams, {len(app)} appendix tables)")
