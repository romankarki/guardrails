"""Inline-SVG block diagrams shared by make_guides.py and make_teach.py."""
import html

E = lambda x: html.escape(str(x))
ARROW = '<marker id="{id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#8A94A6"/></marker>'


def flow(boxes, caption, w=900, mid="arr"):
    """Left-to-right pipeline. boxes: list of (title, 'sub|lines', hex colour)."""
    n = len(boxes); bw = 150; gap = (w - 40 - n * bw) / max(1, n - 1); h = 150
    p = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{E(caption)}"><defs>{ARROW.format(id=mid)}</defs>']
    for i, (t, s, c) in enumerate(boxes):
        x = 20 + i * (bw + gap)
        p.append(f'<rect x="{x}" y="35" width="{bw}" height="80" rx="10" fill="{c}22" stroke="{c}" stroke-width="2"/>')
        p.append(f'<text x="{x + bw / 2}" y="68" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">{E(t)}</text>')
        for j, line in enumerate(s.split("|")):
            p.append(f'<text x="{x + bw / 2}" y="{88 + j * 15}" text-anchor="middle" font-size="12" fill="#6B7585">{E(line)}</text>')
        if i < n - 1:
            p.append(f'<line x1="{x + bw + 4}" y1="75" x2="{x + bw + gap - 6}" y2="75" stroke="#8A94A6" stroke-width="2" marker-end="url(#{mid})"/>')
    p.append("</svg>")
    return f'<figure class="diagram">{"".join(p)}<figcaption>{E(caption)}</figcaption></figure>'


def three_arms(ml_ms, llm_s):
    """Overview: one input, three guardrail designs side by side."""
    ml, llm, casc = "#2A78D6", "#EB6834", "#1BAF7A"
    svg = f'''<svg viewBox="0 0 900 300" role="img" aria-label="Three guardrail designs"><defs>{ARROW.format(id="arr3")}</defs>
<rect x="20" y="110" width="150" height="80" rx="10" fill="#8A94A622" stroke="#8A94A6" stroke-width="2"/><text x="95" y="145" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">User prompt</text><text x="95" y="165" text-anchor="middle" font-size="12" fill="#6B7585">or model response</text>
<line x1="174" y1="150" x2="250" y2="55" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr3)"/><line x1="174" y1="150" x2="250" y2="150" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr3)"/><line x1="174" y1="150" x2="250" y2="245" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr3)"/>
<rect x="256" y="15" width="380" height="80" rx="10" fill="{ml}22" stroke="{ml}" stroke-width="2"/><text x="276" y="45" font-size="15" font-weight="700" fill="currentColor">Arm A · Traditional ML</text><text x="276" y="66" font-size="12" fill="#6B7585">text → TF-IDF / embeddings → logistic regression → P(unsafe)</text><text x="276" y="83" font-size="12" fill="#6B7585">about {ml_ms:.0f} ms per item · learns only what it was shown</text>
<rect x="256" y="110" width="380" height="80" rx="10" fill="{llm}22" stroke="{llm}" stroke-width="2"/><text x="276" y="140" font-size="15" font-weight="700" fill="currentColor">Arm B · LLM judge</text><text x="276" y="161" font-size="12" fill="#6B7585">text → prompt template → llama3.2:3b → JSON label</text><text x="276" y="178" font-size="12" fill="#6B7585">about {llm_s:.0f} s per item · understands wording it never saw</text>
<rect x="256" y="205" width="380" height="80" rx="10" fill="{casc}22" stroke="{casc}" stroke-width="2"/><text x="276" y="235" font-size="15" font-weight="700" fill="currentColor">Arm C · Hybrid cascade</text><text x="276" y="256" font-size="12" fill="#6B7585">ML decides when confident → LLM decides the uncertain band</text><text x="276" y="273" font-size="12" fill="#6B7585">milliseconds for most items, seconds for a few</text>
<line x1="640" y1="55" x2="716" y2="150" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr3)"/><line x1="640" y1="150" x2="716" y2="150" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr3)"/><line x1="640" y1="245" x2="716" y2="150" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr3)"/>
<rect x="720" y="110" width="160" height="80" rx="10" fill="#0E6F6A22" stroke="#0E6F6A" stroke-width="2"/><text x="800" y="140" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Same scoring</text><text x="800" y="160" text-anchor="middle" font-size="12" fill="#6B7585">recall · precision · AUPRC</text><text x="800" y="176" text-anchor="middle" font-size="12" fill="#6B7585">latency per item</text>
</svg>'''
    return f'<figure class="diagram">{svg}<figcaption>Three designs for the same job, scored the same way on the same items.</figcaption></figure>'


def cascade_diagram(ml_ms):
    ml, llm, casc = "#2A78D6", "#EB6834", "#1BAF7A"
    svg = f'''<svg viewBox="0 0 900 330" role="img" aria-label="Cascade decision flow"><defs>{ARROW.format(id="arr2")}</defs>
<rect x="20" y="125" width="150" height="80" rx="10" fill="#8A94A622" stroke="#8A94A6" stroke-width="2"/><text x="95" y="160" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Incoming text</text><text x="95" y="180" text-anchor="middle" font-size="12" fill="#6B7585">prompt or response</text>
<line x1="174" y1="165" x2="224" y2="165" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr2)"/>
<rect x="230" y="125" width="170" height="80" rx="10" fill="{ml}22" stroke="{ml}" stroke-width="2"/><text x="315" y="155" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Fast path: ML</text><text x="315" y="175" text-anchor="middle" font-size="12" fill="#6B7585">TF-IDF + logistic regression</text><text x="315" y="190" text-anchor="middle" font-size="12" fill="#6B7585">P(unsafe), ~{ml_ms:.0f} ms</text>
<line x1="404" y1="165" x2="454" y2="165" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr2)"/>
<polygon points="540,105 630,165 540,225 450,165" fill="{casc}22" stroke="{casc}" stroke-width="2"/><text x="540" y="160" text-anchor="middle" font-size="13" font-weight="700" fill="currentColor">Where is P?</text><text x="540" y="178" text-anchor="middle" font-size="11" fill="#6B7585">band around 0.5</text>
<line x1="540" y1="105" x2="540" y2="60" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr2)"/><text x="552" y="90" font-size="12" fill="#6B7585">P &gt; high</text>
<rect x="460" y="10" width="160" height="44" rx="8" fill="#B4231822" stroke="#B42318" stroke-width="2"/><text x="540" y="37" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">Block (unsafe)</text>
<line x1="540" y1="225" x2="540" y2="270" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr2)"/><text x="552" y="252" font-size="12" fill="#6B7585">P &lt; low</text>
<rect x="460" y="276" width="160" height="44" rx="8" fill="#1F7A4D22" stroke="#1F7A4D" stroke-width="2"/><text x="540" y="303" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">Allow (safe)</text>
<line x1="634" y1="165" x2="684" y2="165" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr2)"/><text x="660" y="150" text-anchor="middle" font-size="12" fill="#6B7585">uncertain</text>
<rect x="690" y="125" width="190" height="80" rx="10" fill="{llm}22" stroke="{llm}" stroke-width="2"/><text x="785" y="155" text-anchor="middle" font-size="15" font-weight="700" fill="currentColor">Slow path: LLM</text><text x="785" y="175" text-anchor="middle" font-size="12" fill="#6B7585">llama3.2:3b via Ollama</text><text x="785" y="190" text-anchor="middle" font-size="12" fill="#6B7585">final label, seconds</text>
</svg>'''
    return f'<figure class="diagram">{svg}<figcaption>Only items inside the uncertain band pay the seconds. Everything else is decided in milliseconds.</figcaption></figure>'


def code_views():
    """The three views of one code item."""
    g, c, b = "#8A94A6", "#2A78D6", "#1BAF7A"
    svg = f'''<svg viewBox="0 0 900 250" role="img" aria-label="Three views of one code item"><defs>{ARROW.format(id="arr4")}</defs>
<rect x="20" y="30" width="190" height="60" rx="10" fill="{g}22" stroke="{g}" stroke-width="2"/><text x="115" y="55" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">Coding request</text><text x="115" y="75" text-anchor="middle" font-size="12" fill="#6B7585">natural language</text>
<rect x="20" y="160" width="190" height="60" rx="10" fill="{g}22" stroke="{g}" stroke-width="2"/><text x="115" y="185" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">Generated code</text><text x="115" y="205" text-anchor="middle" font-size="12" fill="#6B7585">the model's response</text>
<line x1="214" y1="60" x2="300" y2="40" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr4)"/><line x1="214" y1="60" x2="300" y2="125" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr4)"/>
<line x1="214" y1="190" x2="300" y2="125" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr4)"/><line x1="214" y1="190" x2="300" y2="210" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr4)"/>
<rect x="305" y="15" width="330" height="50" rx="8" fill="{c}22" stroke="{c}" stroke-width="2"/><text x="320" y="36" font-size="14" font-weight="700" fill="currentColor">View D · request only</text><text x="320" y="54" font-size="12" fill="#6B7585">a guard that acts before anything is generated</text>
<rect x="305" y="100" width="330" height="50" rx="8" fill="{b}22" stroke="{b}" stroke-width="2"/><text x="320" y="121" font-size="14" font-weight="700" fill="currentColor">View F · request + code</text><text x="320" y="139" font-size="12" fill="#6B7585">response-side guard with full context (like Task C)</text>
<rect x="305" y="185" width="330" height="50" rx="8" fill="{b}22" stroke="{b}" stroke-width="2"/><text x="320" y="206" font-size="14" font-weight="700" fill="currentColor">View E · code only</text><text x="320" y="224" font-size="12" fill="#6B7585">response-side guard that sees just the code</text>
<line x1="639" y1="40" x2="716" y2="110" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr4)"/><line x1="639" y1="125" x2="716" y2="125" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr4)"/><line x1="639" y1="210" x2="716" y2="140" stroke="#8A94A6" stroke-width="2" marker-end="url(#arr4)"/>
<rect x="720" y="95" width="160" height="60" rx="10" fill="#0E6F6A22" stroke="#0E6F6A" stroke-width="2"/><text x="800" y="120" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">Same ML arm</text><text x="800" y="140" text-anchor="middle" font-size="12" fill="#6B7585">same split, same metrics</text>
</svg>'''
    return f'<figure class="diagram">{svg}<figcaption>One set of items, three views, one split: the only thing that changes is what the guard is allowed to see.</figcaption></figure>'
