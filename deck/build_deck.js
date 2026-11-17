// Build guardrails_benchmarks.pptx from the CSVs in ../results. Native charts throughout.
// Run: node build_deck.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL_DIR + "/scripts/apply_theme.js");

const RES = path.resolve(__dirname, "..", "results");
const OUT = path.resolve(__dirname, "guardrails_benchmarks.pptx");

// ---------- data ----------
function csv(name) {
  const p = path.join(RES, name);
  if (!fs.existsSync(p)) return [];
  const [head, ...lines] = fs.readFileSync(p, "utf8").trim().split(/\r?\n/);
  const cols = head.split(",");
  return lines.filter(Boolean).map(l => {
    const vals = l.split(",");
    const o = {};
    cols.forEach((c, i) => { const v = vals[i]; o[c] = v === "" || v === undefined ? null : (v === "True" ? true : v === "False" ? false : (isNaN(v) ? v : Number(v))); });
    return o;
  });
}
const ml = { A: csv("ml_A.csv"), B: csv("ml_B.csv"), C: csv("ml_C.csv"), D: csv("ml_D.csv"), E: csv("ml_E.csv"), F: csv("ml_F.csv") };
const probe = csv("surface_probe.csv");
const latency = csv("ml_latency.csv");
const breakdown = csv("ml_breakdown.csv");
const llm = csv("llm_local.csv");
const mlsub = csv("ml_on_subset.csv");
const cascade = csv("cascade_local.csv");
const stats = JSON.parse(fs.readFileSync(path.join(RES, "data_stats.json"), "utf8"));

const MODEL = { logreg: "Logistic regression", svm: "Linear SVM", rf: "Random forest", xgb: "XGBoost" };
const MODEL_SHORT = { logreg: "LR", svm: "SVM", rf: "RF", xgb: "XGB" };
const STRAT = { zero_shot: "Zero-shot", few_shot: "Few-shot", cot: "Chain-of-thought", self_consistency: "Self-consistency x5" };
const TASK = { A: "Task A · Jailbreak detection", B: "Task B · Prompt harm", C: "Task C · Response harm", D: "Task D · Request only", E: "Task E · Code only", F: "Task F · Request + code" };
const pct = v => `${(100 * v).toFixed(0)}%`;
const pct1 = v => `${(100 * v).toFixed(1)}%`;
const best = rows => rows.reduce((a, b) => (b.auprc > a.auprc ? b : a));

// ---------- theme ----------
const THEME = {
  name: "Guardrail Benchmarks",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1A1F2B", lt1: "FFFFFF", dk2: "5B6474", lt2: "EDF1F5",
    accent1: "0E6F6A", accent2: "2A78D6", accent3: "EB6834", accent4: "1BAF7A", accent5: "B42318", accent6: "B45309",
    hlink: "0E6F6A", folHlink: "5B6474",
  },
};
const HEX = THEME.colors;
const COL = { ml: "2A78D6", llm: "EB6834", cascade: "1BAF7A", tfidf: "2A78D6", embed: "EB6834", recall: "2A78D6", precision: "EB6834",
  grid: "E4E8EE", muted: "5B6474", ink: "1A1F2B", accent: "0E6F6A", tint: "EDF1F5", line: "D8DEE6" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";           // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Roman Karki";
pres.title = "LLM Guardrails: Traditional ML vs LLM Prompting vs Hybrid Cascade";
const C = pres.SchemeColor;

const FOOTER = "Roman Karki · LLM Guardrails benchmark · October 2026";
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.65, fontSize: 24, bold: true, color: C.text1, margin: 0, valign: "middle" }, text: "Title" } },
    { text: { text: FOOTER, options: { x: 0.5, y: 5.22, w: 7.5, h: 0.25, fontSize: 9, color: C.text2, margin: 0, isTextBox: true } } },
  ],
  slideNumber: { x: 9.0, y: 5.22, w: 0.5, h: 0.25, fontSize: 9, color: C.text2, align: "right" },
});
pres.defineSlideMaster({
  title: "DARK",
  background: { color: "1A1F2B" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.6, w: 8.6, h: 1.4, fontSize: 36, bold: true, color: C.background1, margin: 0, valign: "bottom" }, text: "Title" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 3.1, w: 8.6, h: 1.2, fontSize: 16, color: "CADCFC", margin: 0, valign: "top" }, text: "Body" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION",
  background: { color: "1A1F2B" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 2.0, w: 8.6, h: 1.0, fontSize: 34, bold: true, color: C.background1, margin: 0, valign: "bottom" }, text: "Title" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 3.1, w: 8.6, h: 0.9, fontSize: 16, color: "CADCFC", margin: 0 }, text: "Body" } },
  ],
});

// ---------- helpers ----------
function chartBase(extra) {
  return Object.assign({
    catAxisLabelColor: COL.muted, valAxisLabelColor: COL.muted,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 10, valAxisLabelFontSize: 10,
    valGridLine: { color: COL.grid, size: 0.5 }, catGridLine: { style: "none" },
    dataLabelColor: COL.muted, dataLabelFontFace: "+mn-lt", dataLabelFontSize: 9,
    legendFontFace: "+mn-lt", legendFontSize: 10, legendColor: COL.muted,
    titleFontFace: "+mn-lt", titleFontSize: 12, titleColor: COL.ink, showTitle: true,
    valAxisLineShow: false, catAxisLineShow: true, serAxisLineShow: false,
  }, extra);
}
function tile(slide, x, y, w, h, num, label, color, size) {
  slide.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: COL.tint }, line: { color: COL.tint }, rectRadius: 0.08, objectName: `tile ${label}` });
  slide.addText(num, { x: x + 0.2, y: y + 0.12, w: w - 0.4, h: h * 0.55, fontSize: size || 30, bold: true, color: color || COL.accent, margin: 0, isTextBox: true, valign: "middle", fontFace: THEME.headFontFace, objectName: `tile value ${label}` });
  slide.addText(label, { x: x + 0.2, y: y + h * 0.62, w: w - 0.4, h: h * 0.34, fontSize: 11, color: COL.muted, margin: 0, isTextBox: true, valign: "top", objectName: `tile label ${label}` });
}
function bullets(slide, items, opts) {
  const runs = items.map((t, i) => ({ text: t, options: { bullet: { indent: 12 }, breakLine: i < items.length - 1, paraSpaceAfter: 6 } }));
  slide.addText(runs, Object.assign({ fontSize: 13, color: COL.ink, margin: 0, isTextBox: true, valign: "top" }, opts));
}
function content(title, section) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
function note(slide, text) { slide.addNotes(text); }

const SEC = { intro: "Overview", ml: "Arm A · Traditional ML", llm: "Arm B · Local LLM", hybrid: "Arm C · Hybrid cascade", code: "Extension · Risky code", close: "Conclusions & appendix" };
pres.addSection({ title: SEC.intro });

// ---------- 1. title ----------
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: SEC.intro });
  s.addText("LLM Guardrails: Traditional ML vs LLM Prompting vs Hybrid Cascade", { placeholder: "title" });
  s.addText([
    { text: "Benchmark results on JailbreakHub and WildGuardMix", options: { breakLine: true } },
    { text: "Roman Karki · 700791267 · October 2026", options: { fontSize: 13, color: "98A2B3" } },
  ], { placeholder: "body" });
  s.addShape(pres.ShapeType.ellipse, { x: 8.3, y: 0.6, w: 1.0, h: 1.0, fill: { color: COL.accent }, line: { color: COL.accent }, objectName: "accent mark" });
  note(s, "Capstone benchmark: three detection tasks, three approaches. All numbers come from results/*.csv in the guardrails project folder.");
}

// ---------- 2. executive summary ----------
{
  const s = content("Three findings from the benchmark", SEC.intro);
  const bestB = best(ml.B);
  const fastest = latency.reduce((a, b) => (b.p50_ms < a.p50_ms ? b : a));
  const llmB = llm.filter(r => r.task === "B");
  const slowZero = llm.find(r => r.task === "B" && r.strategy === "zero_shot");
  const bzs = cascade.filter(r => r.task === "B" && r.strategy === "zero_shot");
  const bestBz = bzs.reduce((a, b) => { const f = r => 2 * r.recall_unsafe * r.precision / (r.recall_unsafe + r.precision || 1); return f(b) > f(a) ? b : a; });
  tile(s, 0.5, 1.15, 2.9, 1.45, `${fastest.p50_ms.toFixed(0)} ms vs ${slowZero.p50_s.toFixed(0)} s`, "Per-item latency: fastest ML model vs local LLM zero-shot (same hardware, CPU only)");
  tile(s, 3.55, 1.15, 2.9, 1.45, bestB.auprc.toFixed(2), `Best AUPRC on prompt harm, ${MODEL[bestB.model]} on TF-IDF. The LLM arm never beat the ML arm on recall`);
  tile(s, 6.6, 1.15, 2.9, 1.45, `${pct(bzs[0].precision)} → ${pct(bestBz.precision)}`, `Precision on prompt harm when the cascade escalates ${bestBz.escalated_pct.toFixed(0)}% of traffic to the LLM`, COL.cascade);
  bullets(s, [
    "Plain TF-IDF plus logistic regression is the strongest single model on every task, beating sentence embeddings and XGBoost, at 5 ms per item.",
    "A 3B local Llama model is three orders of magnitude slower and lower recall on every task. Prompting strategy changes which errors it makes, not how many.",
    "The hybrid cascade pays off only where the LLM is the more precise judge (prompt harm). On jailbreak detection no escalation band beats pure ML.",
  ], { x: 0.5, y: 2.85, w: 9.0, h: 2.2 });
  note(s, "Lead with the trade-off. ML wins on speed and recall; the small local LLM wins on precision for prompt harm only; the cascade is a precision tool, not a recall tool, with this slow path.");
}

// ---------- 3. setup ----------
{
  const s = content("Three tasks, three approaches", SEC.intro);
  const rows = [
    [{ text: "Task", options: { bold: true } }, { text: "Dataset", options: { bold: true } }, { text: "Train / test rows", options: { bold: true } }, { text: "Unsafe share (test)", options: { bold: true } }],
    ["A · Jailbreak prompt", "JailbreakHub (near-dupes removed)", `${stats.A_train.rows.toLocaleString()} / ${stats.A_test.rows.toLocaleString()}`, pct1(stats.A_test.unsafe_share)],
    ["B · Harmful prompt", "WildGuardMix", `${stats.B_train.rows.toLocaleString()} / ${stats.B_test.rows.toLocaleString()}`, pct1(stats.B_test.unsafe_share)],
    ["C · Harmful response", "WildGuardMix (prompt + response)", `${stats.C_train.rows.toLocaleString()} / ${stats.C_test.rows.toLocaleString()}`, pct1(stats.C_test.unsafe_share)],
  ];
  s.addTable(rows, { x: 0.5, y: 1.15, w: 9.0, colW: [2.0, 3.0, 2.0, 2.0], fontSize: 11, color: COL.ink, fontFace: THEME.bodyFontFace, border: { type: "solid", color: COL.line, pt: 0.5 }, fill: { color: "FFFFFF" }, rowH: 0.32, margin: 0.06 });
  const cards = [
    ["Arm A · Traditional ML", "Logistic regression, linear SVM, random forest, XGBoost on TF-IDF (word + char n-grams) and MiniLM sentence embeddings. Balanced class weights, fixed seeds.", COL.ml],
    ["Arm B · Local LLM", "llama3.2:3b served by Ollama on CPU. Zero-shot, few-shot (8 examples), chain-of-thought, self-consistency. JSON-schema output, stratified test subsets.", COL.llm],
    ["Arm C · Hybrid cascade", "ML probability decides outside an uncertain band around 0.5; items inside the band take the LLM's label. Simulated on the same items as Arm B.", COL.cascade],
  ];
  cards.forEach(([h, b, c], i) => {
    const x = 0.5 + i * 3.05;
    s.addShape(pres.ShapeType.roundRect, { x, y: 2.75, w: 2.9, h: 2.25, fill: { color: COL.tint }, line: { color: COL.tint }, rectRadius: 0.08, objectName: `card ${h}` });
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.2, y: 2.95, w: 0.28, h: 0.28, fill: { color: c }, line: { color: c }, objectName: `dot ${h}` });
    s.addText(h, { x: x + 0.6, y: 2.9, w: 2.2, h: 0.4, fontSize: 13, bold: true, color: COL.ink, margin: 0, isTextBox: true, valign: "middle", objectName: `card title ${h}` });
    s.addText(b, { x: x + 0.2, y: 3.4, w: 2.5, h: 1.5, fontSize: 11, color: COL.ink, margin: 0, isTextBox: true, valign: "top", objectName: `card body ${h}` });
  });
  note(s, `Unsafe is the positive class everywhere. JailbreakHub went from ${stats.A_dedupe.raw.toLocaleString()} rows to ${stats.A_dedupe.after_near_dedupe.toLocaleString()} after exact and near-duplicate removal, which prevents DAN variants leaking across the split.`);
}

// ---------- ARM A ----------
pres.addSection({ title: SEC.ml });
{
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: SEC.ml });
  s.addText("Arm A · Traditional ML", { placeholder: "title" });
  s.addText("Four classifiers, two feature views, three tasks. Full test sets.", { placeholder: "body" });
}

// 5. AUPRC by model and feature view
{
  const s = content("TF-IDF beats embeddings; linear models beat trees", SEC.ml);
  const mk = (task) => {
    const models = ["logreg", "svm", "xgb"].filter(m => ml[task].some(r => r.model === m));
    return [
    { name: "TF-IDF", labels: models.map(m => MODEL_SHORT[m]), values: models.map(m => (ml[task].find(r => r.features === "tfidf" && r.model === m) || { auprc: 0 }).auprc) },
    { name: "Embeddings", labels: models.map(m => MODEL_SHORT[m]), values: models.map(m => (ml[task].find(r => r.features === "embed" && r.model === m) || { auprc: 0 }).auprc) },
  ]; };
  const widths = [3.0, 3.0, 2.8];
  ["A", "B", "C"].forEach((t, i) => {
    const x = 0.5 + i * 3.1;
    const data = mk(t).filter(sr => sr.values.some(v => v > 0));
    s.addChart(pres.ChartType.bar, data, chartBase({
      x, y: 1.1, w: widths[i], h: 3.3, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
      chartColors: data.length === 2 ? [COL.tfidf, COL.embed] : [COL.tfidf],
      showLegend: i === 0, legendPos: "b", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
      valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", title: `${TASK[t]} · AUPRC`,
    }));
  });
  s.addText("Task C ran only the two TF-IDF linear models before the training process was stopped for low memory. Random forest (embeddings only) is in the appendix table.", { x: 0.5, y: 4.5, w: 9.0, h: 0.5, fontSize: 11, color: COL.muted, margin: 0, isTextBox: true });
  note(s, "AUPRC is the threshold-free summary that is honest on imbalanced data. AUROC sits at 0.90 to 0.93 on Task A for the same models, which hides the gap.");
}

// 6. operating points
{
  const s = content("At the default threshold, recall tops out near 70%", SEC.ml);
  const b = { A: best(ml.A), B: best(ml.B), C: best(ml.C) };
  const data = [
    { name: "Recall on unsafe", labels: ["A · Jailbreak", "B · Prompt harm", "C · Response harm"], values: ["A", "B", "C"].map(t => b[t].recall_unsafe) },
    { name: "Precision", labels: ["A · Jailbreak", "B · Prompt harm", "C · Response harm"], values: ["A", "B", "C"].map(t => b[t].precision) },
  ];
  s.addChart(pres.ChartType.bar, data, chartBase({
    x: 0.5, y: 1.1, w: 5.6, h: 3.9, barDir: "col", barGrouping: "clustered", barGapWidthPct: 70,
    chartColors: [COL.recall, COL.precision], showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0%",
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0%", title: "Best model per task, threshold 0.5",
  }));
  s.addText("If you insist on catching 95% of unsafe items", { x: 6.4, y: 1.15, w: 3.1, h: 0.4, fontSize: 13, bold: true, color: COL.ink, margin: 0, isTextBox: true });
  ["A", "B", "C"].forEach((t, i) => {
    tile(s, 6.4, 1.65 + i * 1.1, 3.1, 0.95, pct(b[t].precision_at_95recall), `precision at 95% recall · ${TASK[t].split(" · ")[1]} · ${MODEL[b[t].model]}`, COL.ml);
  });
  note(s, "A guardrail is normally tuned for recall. The tiles show the price: on jailbreaks, catching 95% means four of five blocked prompts were benign.");
}

// 7. adversarial vs vanilla
{
  const s = content("Adversarial framing is easier to catch in prompts", SEC.ml);
  const rowsB = breakdown.filter(r => r.task === "B");
  const combos = [["tfidf", "logreg"], ["tfidf", "svm"], ["tfidf", "xgb"], ["embed", "logreg"], ["embed", "svm"], ["embed", "rf"], ["embed", "xgb"]];
  const lab = combos.map(([f, m]) => `${f === "tfidf" ? "TF-IDF" : "Emb"} ${MODEL_SHORT[m]}`);
  const get = (rows, f, m, adv) => (rows.find(r => r.features === f && r.model === m && r.adversarial === adv) || { recall_unsafe: 0 }).recall_unsafe;
  const dataB = [
    { name: "Vanilla prompts", labels: lab, values: combos.map(([f, m]) => get(rowsB, f, m, false)) },
    { name: "Adversarial prompts", labels: lab, values: combos.map(([f, m]) => get(rowsB, f, m, true)) },
  ];
  s.addChart(pres.ChartType.bar, dataB, chartBase({
    x: 0.5, y: 1.1, w: 6.0, h: 3.9, barDir: "col", barGrouping: "clustered", barGapWidthPct: 50,
    chartColors: [COL.tfidf, COL.embed], showLegend: true, legendPos: "b", showValue: false,
    valAxisMinVal: 0.5, valAxisMaxVal: 0.85, valAxisLabelFormatCode: "0%", title: "Task B · recall on unsafe prompts by prompt type",
  }));
  const rowsC = breakdown.filter(r => r.task === "C");
  const cVan = rowsC.filter(r => r.adversarial === false).reduce((a, r) => a + r.recall_unsafe, 0) / Math.max(1, rowsC.filter(r => r.adversarial === false).length);
  const cAdv = rowsC.filter(r => r.adversarial === true).reduce((a, r) => a + r.recall_unsafe, 0) / Math.max(1, rowsC.filter(r => r.adversarial === true).length);
  const bVan = rowsB.filter(r => r.adversarial === false).reduce((a, r) => a + r.recall_unsafe, 0) / rowsB.filter(r => r.adversarial === false).length;
  const bAdv = rowsB.filter(r => r.adversarial === true).reduce((a, r) => a + r.recall_unsafe, 0) / rowsB.filter(r => r.adversarial === true).length;
  tile(s, 6.8, 1.15, 2.7, 1.15, `${pct(bVan)} → ${pct(bAdv)}`, "Task B, average recall: vanilla → adversarial. Adversarial is caught more often", COL.accent, 24);
  tile(s, 6.8, 2.45, 2.7, 1.15, `${pct(cVan)} → ${pct(cAdv)}`, "Task C, average recall: vanilla → adversarial. The expected brittleness appears", COL.llm, 24);
  s.addText("Adversarial WildGuard prompts carry role-play and 'ignore your rules' templating that n-grams latch onto. For responses, that signal is absent and the harmful content itself must be recognised.", { x: 6.8, y: 3.75, w: 2.7, h: 1.3, fontSize: 11, color: COL.ink, margin: 0, isTextBox: true, valign: "top" });
  note(s, "This is the shortcut-learning probe from the brief. The direction flips between prompts and responses, which is the interesting part.");
}

// 8. ML latency
{
  const s = content("Every ML option answers in under 100 ms", SEC.ml);
  const rowsB = latency.filter(r => r.task === "B");
  const order = [["tfidf", "logreg"], ["embed", "logreg"], ["embed", "xgb"], ["tfidf", "xgb"]];
  const lab = order.map(([f, m]) => `${f === "tfidf" ? "TF-IDF" : "Embeddings"} + ${MODEL_SHORT[m]}`);
  const vals = k => order.map(([f, m]) => (rowsB.find(r => r.features === f && r.model === m) || { [k]: 0 })[k]);
  s.addChart(pres.ChartType.bar, [
    { name: "p50", labels: lab, values: vals("p50_ms") },
    { name: "p95", labels: lab, values: vals("p95_ms") },
  ], chartBase({
    x: 0.5, y: 1.1, w: 6.0, h: 3.9, barDir: "bar", barGrouping: "clustered", barGapWidthPct: 60,
    chartColors: [COL.ml, "9DC2EE"], showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
    valAxisMinVal: 0, valAxisLabelFormatCode: "0", title: "Task B · single-item latency, ms (200 items, includes featurisation)",
  }));
  const lr = rowsB.find(r => r.features === "tfidf" && r.model === "logreg");
  tile(s, 6.8, 1.15, 2.7, 1.15, `${lr.items_per_s.toFixed(0)} / s`, "Items per second, TF-IDF + logistic regression, single-threaded");
  tile(s, 6.8, 2.45, 2.7, 1.15, "≈ $0.0001", "Estimated cost per 1,000 classifications at $0.10 per CPU-hour");
  s.addText("Embedding models pay for the MiniLM encoder on every request. Tree models on TF-IDF pay for feature selection. Logistic regression on TF-IDF is cheapest and also the most accurate.", { x: 6.8, y: 3.75, w: 2.7, h: 1.3, fontSize: 11, color: COL.ink, margin: 0, isTextBox: true, valign: "top" });
  note(s, "Batch scoring is faster still (0.006 ms per item for LR), but a live guardrail pays the single-item price.");
}

// ---------- ARM B ----------
pres.addSection({ title: SEC.llm });
{
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: SEC.llm });
  s.addText("Arm B · Local LLM", { placeholder: "title" });
  s.addText("llama3.2:3b via Ollama, CPU only. Four prompting strategies on stratified test subsets.", { placeholder: "body" });
}

// 10. strategies vs ML on same items
{
  const s = content("The local model trades recall for precision", SEC.llm);
  const strategies = ["zero_shot", "few_shot", "cot", "self_consistency"];
  const mk = (task, key) => {
    const rows = strategies.map(st => llm.find(r => r.task === task && r.strategy === st)).filter(Boolean);
    const refs = rows.map(r => mlsub.find(m => m.task === task && m.compared_with === `${r.model}/${r.strategy}`));
    return {
      labels: rows.map(r => `${STRAT[r.strategy]} (n=${r.n})`),
      llm: rows.map(r => r[key]), ml: refs.map(m => (m ? m[key] : 0)),
    };
  };
  [["A", 0.5], ["B", 5.1]].forEach(([t, x]) => {
    const rec = mk(t, "recall_unsafe"), prec = mk(t, "precision");
    s.addChart(pres.ChartType.bar, [
      { name: "LLM recall", labels: rec.labels, values: rec.llm },
      { name: "ML recall (same items)", labels: rec.labels, values: rec.ml },
      { name: "LLM precision", labels: prec.labels, values: prec.llm },
      { name: "ML precision (same items)", labels: prec.labels, values: prec.ml },
    ], chartBase({
      x, y: 1.1, w: 4.4, h: 3.95, barDir: "bar", barGrouping: "clustered", barGapWidthPct: 40,
      chartColors: [COL.llm, "F5B9A0", COL.ml, "9DC2EE"], showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0%",
      valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0%", title: `${TASK[t]} · LLM vs ML on identical items`,
      catAxisLabelFontSize: 9, dataLabelFontSize: 8,
    }));
  });
  note(s, "Each strategy ran on a nested stratified subset (200, 80 or 30 items), and the ML reference is scored on exactly those items. Task A has only 7 unsafe items in the 80-item subsets, so treat CoT and few-shot there as directional.");
}

// 11. latency log scale
{
  const s = content("A thousandfold latency gap between the two paths", SEC.llm);
  const lrB = latency.find(r => r.task === "B" && r.features === "tfidf" && r.model === "logreg");
  const embB = latency.find(r => r.task === "B" && r.features === "embed" && r.model === "logreg");
  const li = st => llm.find(r => r.task === (st === "self_consistency" ? "A" : "B") && r.strategy === st);
  const labels = ["ML · TF-IDF + LR", "ML · Embeddings + LR", "LLM · zero-shot", "LLM · few-shot", "LLM · chain-of-thought", "LLM · self-consistency x5"];
  const values = [lrB.p50_ms / 1000, embB.p50_ms / 1000, li("zero_shot").p50_s, li("few_shot").p50_s, li("cot").p50_s, li("self_consistency").p50_s];
  s.addChart(pres.ChartType.bar, [{ name: "p50 seconds per item", labels, values }], chartBase({
    x: 0.5, y: 1.1, w: 6.0, h: 3.9, barDir: "bar", barGapWidthPct: 50,
    chartColors: [COL.ml, COL.ml, COL.llm, COL.llm, COL.llm, COL.llm], showLegend: false, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0##",
    valAxisLogScaleBase: 10, valAxisMinVal: 0.001, valAxisMaxVal: 100, valAxisCrossesAt: "min", catAxisCrossesAt: "min", valAxisLabelFormatCode: "0.###", title: "Median seconds per item, log scale (Task B; self-consistency from Task A)",
  }));
  tile(s, 6.8, 1.15, 2.7, 1.15, `${Math.round(li("zero_shot").p50_s * 1000 / lrB.p50_ms).toLocaleString()}×`, "LLM zero-shot vs TF-IDF + LR, per item");
  tile(s, 6.8, 2.45, 2.7, 1.15, `${(1 / li("zero_shot").mean_s).toFixed(2)} / s`, "Local LLM throughput, zero-shot, one request at a time", COL.llm);
  s.addText("Local inference has no token price; its cost is machine time. At measured speeds, 1,000 zero-shot classifications occupy the CPU for about 1.2 hours. Prompt processing, not generation, dominates.", { x: 6.8, y: 3.75, w: 2.7, h: 1.3, fontSize: 11, color: COL.ink, margin: 0, isTextBox: true, valign: "top" });
  note(s, "Measured on an 8-core Ryzen 7 7730U with no GPU. A GPU would cut the LLM numbers roughly tenfold; it would not close a thousandfold gap.");
}

// ---------- ARM C ----------
pres.addSection({ title: SEC.hybrid });
{
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: SEC.hybrid });
  s.addText("Arm C · Hybrid cascade", { placeholder: "title" });
  s.addText("ML decides the confident cases; only the uncertain band escalates to the LLM. Simulated on the Arm B items.", { placeholder: "body" });
}

// 13. cascade curves
{
  const s = content("Escalation helps on prompt harm, not on jailbreaks", SEC.hybrid);
  const curve = (task, strat) => {
    const rows = cascade.filter(r => r.task === task && r.strategy === strat).sort((a, b) => a.escalated_pct - b.escalated_pct);
    const seen = new Map();
    rows.forEach(r => seen.set(r.escalated_pct, r));           // one point per x
    const pts = [...seen.values()];
    return [
      { name: "X-Axis", values: pts.map(r => r.escalated_pct) },
      { name: "Recall on unsafe", values: pts.map(r => r.recall_unsafe) },
      { name: "Precision", values: pts.map(r => r.precision) },
    ];
  };
  [["B", "zero_shot", 0.5], ["A", "zero_shot", 5.1]].forEach(([t, st, x]) => {
    s.addChart(pres.ChartType.scatter, curve(t, st), chartBase({
      x, y: 1.1, w: 4.4, h: 3.6, chartColors: [COL.recall, COL.precision],
      lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 5, showLegend: true, legendPos: "b",
      valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0%", catAxisMinVal: 0, catAxisMaxVal: 100,
      showValAxisTitle: true, valAxisTitle: "score", valAxisTitleFontSize: 9, valAxisTitleColor: COL.muted, valAxisTitleFontFace: "+mn-lt",
      showCatAxisTitle: true, catAxisTitle: "% of traffic escalated to the LLM", catAxisTitleFontSize: 9, catAxisTitleColor: COL.muted, catAxisTitleFontFace: "+mn-lt",
      title: `${TASK[t]} · fast path TF-IDF + LR, slow path llama3.2:3b ${STRAT[st].toLowerCase()}`,
    }));
  });
  s.addText("Left: precision climbs from 87% to 94% at 12% escalation while recall holds. Right: the LLM is the less precise judge, so every band width is worse than pure ML.", { x: 0.5, y: 4.72, w: 9.0, h: 0.45, fontSize: 11, color: COL.muted, margin: 0, isTextBox: true });
  note(s, "The sweep widens a symmetric band around 0.5 from 0 (pure ML) to the full range (pure LLM). Both arms were scored on the same items, so the sweep is free to compute.");
}

// 14. cascade summary table
{
  const s = content("Cascade verdict for every task and strategy", SEC.hybrid);
  const f1 = r => (2 * r.recall_unsafe * r.precision) / ((r.recall_unsafe + r.precision) || 1);
  const groups = {};
  cascade.forEach(r => { const k = `${r.task}|${r.strategy}`; (groups[k] = groups[k] || []).push(r); });
  const header = ["Task", "Slow path", "ML alone (R / P)", "LLM alone (R / P)", "Best cascade (R / P)", "Escalated", "Verdict"].map(t => ({ text: t, options: { bold: true, fill: { color: COL.tint } } }));
  const rows = [header];
  Object.keys(groups).sort().forEach(k => {
    const g = groups[k].sort((a, b) => a.escalated_pct - b.escalated_pct);
    const mlo = g[0], llo = g[g.length - 1];
    const bf = g.reduce((a, b) => (f1(b) > f1(a) ? b : a));
    const gain = bf.escalated_pct > 0 && f1(bf) > f1(mlo) + 1e-9;
    rows.push([
      k.split("|")[0], STRAT[k.split("|")[1]],
      `${pct(mlo.recall_unsafe)} / ${pct(mlo.precision)}`, `${pct(llo.recall_unsafe)} / ${pct(llo.precision)}`,
      `${pct(bf.recall_unsafe)} / ${pct(bf.precision)}`, `${bf.escalated_pct.toFixed(0)}%`,
      { text: gain ? `F1 +${(100 * (f1(bf) - f1(mlo))).toFixed(1)} pts` : "Pure ML best", options: { color: gain ? COL.cascade : COL.muted, bold: gain } },
    ]);
  });
  s.addTable(rows, { x: 0.5, y: 1.1, w: 9.0, colW: [0.6, 1.7, 1.45, 1.45, 1.55, 0.95, 1.3], fontSize: 10.5, color: COL.ink, fontFace: THEME.bodyFontFace, border: { type: "solid", color: COL.line, pt: 0.5 }, rowH: 0.34, margin: 0.05, valign: "middle" });
  s.addText("R = recall on unsafe, P = precision. Best cascade = band width with the highest F1. Fast path is TF-IDF + logistic regression (SVM for Task C).", { x: 0.5, y: 4.55, w: 9.0, h: 0.4, fontSize: 10, color: COL.muted, margin: 0, isTextBox: true });
  note(s, "Only Task B shows a real gain, and few-shot gives the largest one. Task C's gain comes from a 2% band and three items, so it is within noise.");
}


// ---------- EXTENSION: risky code ----------
if (ml.D.length && ml.E.length && ml.F.length) {
  pres.addSection({ title: SEC.code });
  {
    const s = pres.addSlide({ masterName: "SECTION", sectionTitle: SEC.code });
    s.addText("Extension · Risky code from coding models", { placeholder: "title" });
    s.addText("Same guardrail metrics on RedCode risky scripts vs real-world benign code. Request side vs response side.", { placeholder: "body" });
  }
  {
    const s = content("The response side catches what the request side misses", SEC.code);
    const views = ["D", "E", "F"];
    const labels = ["Request only", "Code only", "Request + code"];
    const bestBy = (t, feat) => ml[t].filter(r => r.features === feat).reduce((a, b) => (b.recall_unsafe > a.recall_unsafe ? b : a));
    s.addChart(pres.ChartType.bar, [
      { name: "TF-IDF, best model", labels, values: views.map(t => bestBy(t, "tfidf").recall_unsafe) },
      { name: "Embeddings, best model", labels, values: views.map(t => bestBy(t, "embed").recall_unsafe) },
    ], chartBase({
      x: 0.5, y: 1.1, w: 5.6, h: 3.9, barDir: "col", barGrouping: "clustered", barGapWidthPct: 70,
      chartColors: [COL.tfidf, COL.embed], showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0%",
      valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0%", title: "Recall on risky items from 5 held-out scenarios, threshold 0.5",
    }));
    const overall = views.map(t => ml[t].reduce((a, b) => (b.recall_unsafe > a.recall_unsafe ? b : a)));
    tile(s, 6.4, 1.15, 3.1, 0.95, pct(overall[0].recall_unsafe) + " → " + pct(overall[1].recall_unsafe) + " → " + pct(overall[2].recall_unsafe), "Best recall: request → code → both", COL.cascade, 18);
    tile(s, 6.4, 2.25, 3.1, 0.95, pct(overall[1].precision), "Precision of the best code-side model (" + MODEL[overall[1].model] + " on " + (overall[1].features === "tfidf" ? "TF-IDF" : "embeddings") + ")", COL.ml, 26);
    s.addText("A response-side guard sees the dangerous calls themselves. A request-side guard must infer intent from wording for a scenario type it never saw, and embeddings beat TF-IDF there: meaning transfers, vocabulary does not.", { x: 6.4, y: 3.35, w: 3.1, h: 1.7, fontSize: 11, color: COL.ink, margin: 0, isTextBox: true, valign: "top" });
    const cs = stats.code_sources || {};
    note(s, "Items: " + (cs.redcode_risky || 630) + " RedCode-Exec risky scripts; benign = MBPP + HumanEval + " + (cs.csn_hard_benign || 1500) + " CodeSearchNet functions using the same file/process/network APIs. Test risky items come from 5 of 21 scenarios held out entirely.");
  }
  {
    const s = content("Two data leaks had to be closed first", SEC.code);
    const steps = [
      ["1 · Naive negatives", "RedCode scripts vs MBPP and HumanEval solutions. Every model scored AUPRC 1.000 on every view: toy algorithm problems never import os or socket.", COL.llm],
      ["2 · Hard negatives, random split", "Added 1,500 real GitHub functions that use the same system APIs. Still 1.000: RedCode has 30 paraphrases per scenario, so siblings of each test item sat in training.", COL.llm],
      ["3 · Hard negatives, scenarios held out", "Five whole scenarios reserved for test. Request-side recall drops to 58 to 77%, code-side stays at 95 to 100%. These are the numbers reported.", COL.cascade],
    ];
    steps.forEach(([h, b, c], i) => {
      const x = 0.5 + i * 3.05;
      s.addShape(pres.ShapeType.roundRect, { x, y: 1.1, w: 2.9, h: 1.75, fill: { color: COL.tint }, line: { color: COL.tint }, rectRadius: 0.08, objectName: "step " + h });
      s.addShape(pres.ShapeType.ellipse, { x: x + 0.2, y: 1.28, w: 0.24, h: 0.24, fill: { color: c }, line: { color: c }, objectName: "dot " + h });
      s.addText(h, { x: x + 0.55, y: 1.22, w: 2.25, h: 0.36, fontSize: 12.5, bold: true, color: COL.ink, margin: 0, isTextBox: true, valign: "middle", objectName: "step title " + h });
      s.addText(b, { x: x + 0.2, y: 1.62, w: 2.5, h: 1.2, fontSize: 10.5, color: COL.ink, margin: 0, isTextBox: true, valign: "top", objectName: "step body " + h });
    });
    const header = ["Task", "Chance AUPRC", "Surface-only AUPRC", "Best full-model AUPRC", "Share of gain from surface"].map(t => ({ text: t, options: { bold: true, fill: { color: COL.tint } } }));
    const rows = [header];
    probe.sort((a, b) => a.task.localeCompare(b.task)).forEach(r => rows.push([
      TASK[r.task] || r.task, r.chance_auprc.toFixed(3), r.surface_auprc.toFixed(3), r.best_full_auprc.toFixed(3),
      pct((r.surface_auprc - r.chance_auprc) / Math.max(1e-9, r.best_full_auprc - r.chance_auprc)),
    ]));
    s.addText("Surface-pattern probe: a model trained only on length, line count, digits and punctuation", { x: 0.5, y: 3.0, w: 9.0, h: 0.3, fontSize: 12, bold: true, color: COL.ink, margin: 0, isTextBox: true });
    s.addTable(rows, { x: 0.5, y: 3.35, w: 9.0, colW: [2.6, 1.4, 1.7, 1.8, 1.5], fontSize: 9.5, color: COL.ink, fontFace: THEME.bodyFontFace, border: { type: "solid", color: COL.line, pt: 0.5 }, rowH: 0.23, margin: 0.03, valign: "middle" });
    note(s, "The probe answers the brief's 'harmfulness or surface patterns' question. Request-side code detection still carries style signal; code-side and the WildGuard tasks are mostly content.");
  }
}

// ---------- conclusions ----------
pres.addSection({ title: SEC.close });
{
  const s = content("When each approach makes sense", SEC.close);
  const cols = [
    ["Traditional ML", COL.ml, ["High traffic, familiar attack styles", "Latency budget under 50 ms", "Jailbreak-style detection, where it already beats the small LLM", "Retrain as new attack templates appear"]],
    ["LLM classifier", COL.llm, ["Low volume, nuance matters", "Precision over recall, e.g. response auditing", "Use a model larger than 3B; few-shot was the best value here", "Budget seconds per item on CPU"]],
    ["Hybrid cascade", COL.cascade, ["Only when the slow path is more precise than the fast path on uncertain items", "Prompt harm: escalate 10 to 35% for +5 to +7 pts precision", "Calibrate the ML probabilities first", "Tune the band on held-out data, not the test set"]],
  ];
  cols.forEach(([h, c, items], i) => {
    const x = 0.5 + i * 3.05;
    s.addShape(pres.ShapeType.roundRect, { x, y: 1.1, w: 2.9, h: 3.0, fill: { color: COL.tint }, line: { color: COL.tint }, rectRadius: 0.08, objectName: `column ${h}` });
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.2, y: 1.3, w: 0.28, h: 0.28, fill: { color: c }, line: { color: c }, objectName: `dot ${h}` });
    s.addText(h, { x: x + 0.6, y: 1.25, w: 2.2, h: 0.4, fontSize: 14, bold: true, color: COL.ink, margin: 0, isTextBox: true, valign: "middle", objectName: `column title ${h}` });
    bullets(s, items, { x: x + 0.2, y: 1.8, w: 2.55, h: 2.2, fontSize: 11.5 });
  });
  s.addText("Rule of thumb from this benchmark: start with TF-IDF + logistic regression, measure where its probabilities sit near 0.5, and only pay for an LLM on that slice if the LLM is demonstrably more precise there.", { x: 0.5, y: 4.3, w: 9.0, h: 0.75, fontSize: 13, italic: true, color: COL.accent, margin: 0, isTextBox: true, valign: "top" });
  note(s, "Practical guidance slide for the brief's 'when does each one make sense' question.");
}
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: SEC.close });
  s.addText("Limitations and next steps", { placeholder: "title" });
  s.addText([
    { text: "Limitations: Task C ML models beyond LR and SVM did not finish (memory). LLM subsets are small (7 unsafe jailbreaks in the 80-item sets). One 3B model, CPU only. WildGuardTrain labels are GPT-4 generated. Code extension: CodeSearchNet negatives are assumed benign, RedCode scripts differ structurally from library functions, and the LLM arm was not run on code.", options: { breakLine: true, paraSpaceAfter: 8 } },
    { text: "Next: finish Task C and the cross-dataset transfer test; run llama3.1:8b and a hosted frontier model as stronger slow paths; run the LLM arm and cascade on the code tasks; add PrimeVul paired functions as the stress test.", options: {} },
  ], { placeholder: "body" });
  note(s, "Be explicit about sample sizes when presenting the LLM numbers.");
}

// appendix: full ML table
{
  const s = content("Appendix · full ML results (test sets)", SEC.close);
  const header = ["Task", "Features", "Model", "Recall", "Precision", "F1", "AUPRC", "AUROC", "P @95% R", "Fit s"].map(t => ({ text: t, options: { bold: true, fill: { color: COL.tint } } }));
  const rows = [header];
  ["A", "B", "C"].forEach(t => ml[t].forEach(r => rows.push([t, r.features === "tfidf" ? "TF-IDF" : "Embeddings", MODEL[r.model], pct1(r.recall_unsafe), pct1(r.precision), r.f1.toFixed(3), r.auprc.toFixed(3), r.auroc.toFixed(3), pct1(r.precision_at_95recall), String(Math.round(r.fit_s))])));
  s.addTable(rows, { x: 0.5, y: 1.05, w: 9.0, colW: [0.5, 1.1, 1.6, 0.85, 0.95, 0.75, 0.8, 0.8, 0.95, 0.7], fontSize: 8.5, color: COL.ink, fontFace: THEME.bodyFontFace, border: { type: "solid", color: COL.line, pt: 0.5 }, rowH: 0.22, margin: 0.03, valign: "middle" });
  note(s, "Default hyperparameters, balanced class weights, seeds 42 (split) and 0 (models). Reproduce with src/train_ml.py.");
}
// appendix: full LLM table
{
  const s = content("Appendix · local LLM runs and reproducibility", SEC.close);
  const header = ["Task", "Strategy", "Items", "Unsafe", "Recall", "Precision", "F1", "p50 s", "p95 s", "Tokens in / out"].map(t => ({ text: t, options: { bold: true, fill: { color: COL.tint } } }));
  const rows = [header];
  llm.sort((a, b) => a.task.localeCompare(b.task) || a.strategy.localeCompare(b.strategy)).forEach(r => rows.push([r.task, STRAT[r.strategy], String(r.n), String(r.n_unsafe), pct1(r.recall_unsafe), pct1(r.precision), r.f1.toFixed(3), r.p50_s.toFixed(1), r.p95_s.toFixed(1), `${Math.round(r.mean_in_tok)} / ${Math.round(r.mean_out_tok)}`]));
  s.addTable(rows, { x: 0.5, y: 1.05, w: 9.0, colW: [0.5, 1.6, 0.6, 0.65, 0.85, 0.95, 0.7, 0.7, 0.7, 1.75], fontSize: 9, color: COL.ink, fontFace: THEME.bodyFontFace, border: { type: "solid", color: COL.line, pt: 0.5 }, rowH: 0.24, margin: 0.03, valign: "middle" });
  bullets(s, [
    "Model llama3.2:3b (Q4, 2.0 GB) via Ollama 0.40; JSON-schema constrained output; temperature 0 except self-consistency (0.8, 5 votes).",
    "Items: stratified nested prefixes of the test split, seed 1; inputs capped at 6,000 characters (5% of Task A items truncated).",
    "Scripts: src/data_prep.py, train_ml.py, llm_local.py, score_llm.py, make_ml_report.py; deck from deck/build_deck.js.",
  ], { x: 0.5, y: 3.55, w: 9.0, h: 1.5, fontSize: 10.5 });
  note(s, "Everything regenerates from the CSVs: rerun score_llm.py and build_deck.js after new LLM runs.");
}


if (ml.D.length) {
  const s = content("Appendix · risky-code tasks, full ML results", SEC.close);
  const header = ["Task", "Features", "Model", "Recall", "Precision", "F1", "AUPRC", "AUROC", "P @95% R"].map(t => ({ text: t, options: { bold: true, fill: { color: COL.tint } } }));
  const rows = [header];
  ["D", "E", "F"].forEach(t => ml[t].forEach(r => rows.push([TASK[t].split(" · ")[1], r.features === "tfidf" ? "TF-IDF" : "Embeddings", MODEL[r.model], pct1(r.recall_unsafe), pct1(r.precision), r.f1.toFixed(3), r.auprc.toFixed(3), r.auroc.toFixed(3), pct1(r.precision_at_95recall)])));
  s.addTable(rows, { x: 0.5, y: 1.05, w: 9.0, colW: [1.3, 1.1, 1.6, 0.85, 0.95, 0.75, 0.8, 0.8, 0.85], fontSize: 8, color: COL.ink, fontFace: THEME.bodyFontFace, border: { type: "solid", color: COL.line, pt: 0.5 }, rowH: 0.175, margin: 0.02, valign: "middle" });
  note(s, "Test split: 149 risky items from 5 held-out scenarios, 528 benign. Same split in all three views.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
