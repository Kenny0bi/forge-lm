"""forge-lm's visuals, hand-built SVG from the real training logs.

Palette: a forge. Dark steel ground, amber heat for models running hot,
quench blue for the cool/reference side, sparks for data points.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "checkpoints"
ASSETS = ROOT / "assets"

BG = "#101418"
PANEL = "#161c22"
GRID = "#2a323b"
INK = "#e6edf3"
FAINT = "#7d8590"
AMBER = "#f59e0b"
SPARK = "#fde68a"
BLUE = "#58a6ff"
HEAT = ["#7f1d0e", "#c2410c", "#f59e0b", "#fde68a", "#fffbeb"]
SIZES = ["xs", "s", "m", "l", "xl"]


def heat(t):
    t = float(np.clip(t, 0, 1)) * (len(HEAT) - 1)
    i = min(int(t), len(HEAT) - 2)
    frac = t - i
    a = np.array([int(HEAT[i][j:j + 2], 16) for j in (1, 3, 5)])
    b = np.array([int(HEAT[i + 1][j:j + 2], 16) for j in (1, 3, 5)])
    c = (a + (b - a) * frac).astype(int)
    return f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"


def load(tag):
    out = {}
    for s in SIZES:
        p = CK / f"{s}_{tag}_log.jsonl"
        if p.exists():
            out[s] = [json.loads(l) for l in p.read_text().strip().split("\n")]
    return out


def svg_header(w, h, title, subtitle):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'font-family="Menlo, Consolas, monospace">',
        f'<rect width="{w}" height="{h}" fill="{BG}" rx="14"/>',
        f'<text x="46" y="52" fill="{INK}" font-size="21" font-weight="bold">{title}</text>',
        f'<text x="46" y="74" fill="{FAINT}" font-size="12.5" '
        f'font-family="Georgia, serif" font-style="italic">{subtitle}</text>',
    ]


# ------------------------------------------------- 1. iso-compute curves

def render_isocompute():
    b20, b60 = load("budget20"), load("budget60")
    W, H = 1160, 560
    px0, px1, py0, py1 = 110, W - 60, 120, H - 90
    params = [r[-1]["params"] for r in (b60[s] for s in SIZES)]
    lo_p, hi_p = np.log10(params[0]) - 0.15, np.log10(params[-1]) + 0.15
    losses = [b60[s][-1]["val_loss"] for s in SIZES] + \
             [b20[s][-1]["val_loss"] for s in SIZES]
    lo_l, hi_l = min(losses) - 0.15, max(losses) + 0.2

    def sx(p):
        return px0 + (px1 - px0) * (np.log10(p) - lo_p) / (hi_p - lo_p)

    def sy(v):
        return py1 - (py1 - py0) * (v - lo_l) / (hi_l - lo_l)

    s = svg_header(W, H, "at fixed compute, bigger is not better",
                   "five model sizes, two wall-clock budgets on the same laptop "
                   "CPU: each curve bottoms out, and the optimum is small")
    for v in np.arange(np.ceil(lo_l * 2) / 2, hi_l, 0.5):
        s.append(f'<line x1="{px0}" y1="{sy(v):.0f}" x2="{px1}" y2="{sy(v):.0f}" '
                 f'stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{px0 - 10}" y="{sy(v) + 4:.0f}" fill="{FAINT}" '
                 f'font-size="10.5" text-anchor="end">{v:.1f}</text>')
    for p in params:
        s.append(f'<text x="{sx(p):.0f}" y="{py1 + 24}" fill="{FAINT}" '
                 f'font-size="10.5" text-anchor="middle">{p/1e6:.1f}M</text>')

    for tag, data, col, name in [("budget20", b20, BLUE, "20 min"),
                                 ("budget60", b60, AMBER, "60 min")]:
        pts = [(r[-1]["params"], r[-1]["val_loss"], r[-1]["tokens"])
               for r in (data[sz] for sz in SIZES)]
        poly = " ".join(f"{sx(p):.1f},{sy(v):.1f}" for p, v, _ in pts)
        s.append(f'<polyline points="{poly}" fill="none" stroke="{col}" '
                 f'stroke-width="2.4" stroke-linejoin="round" opacity="0.9"/>')
        best = min(pts, key=lambda t: t[1])
        for p, v, tok in pts:
            r = 4 + 2.6 * np.log10(tok / 3e5)
            fill = SPARK if (p, v, tok) == best else col
            s.append(f'<circle cx="{sx(p):.1f}" cy="{sy(v):.1f}" r="{r:.1f}" '
                     f'fill="{fill}" opacity="0.95"/>')
            s.append(f'<text x="{sx(p):.1f}" y="{sy(v) - r - 7:.1f}" fill="{col}" '
                     f'font-size="10.5" text-anchor="middle">{v:.2f}</text>')
        s.append(f'<text x="{sx(pts[-1][0]) + 16:.0f}" y="{sy(pts[-1][1]) + 4:.0f}" '
                 f'fill="{col}" font-size="12">{name}</text>')

    # the winner annotation
    bp = min(((r[-1]["params"], r[-1]["val_loss"]) for r in (b60[sz] for sz in SIZES)),
             key=lambda t: t[1])
    s.append(f'<text x="{sx(bp[0]):.0f}" y="{sy(bp[1]) + 30:.0f}" fill="{SPARK}" '
             f'font-size="11.5" text-anchor="middle" font-family="Georgia, serif" '
             f'font-style="italic">the sweet spot: 1.3M params</text>')
    s.append(f'<text x="{px0}" y="{H - 30}" fill="{FAINT}" font-size="10.5">'
             'params (log scale) vs val loss (nats) · dot size = tokens the model '
             'got to see within its budget · brightest dot = tier winner</text>')
    s.append("</svg>")
    (ASSETS / "isocompute.svg").write_text("\n".join(s))
    print("isocompute.svg")


# ------------------------------------------- 2. the chinchilla allocation map

def render_allocation_map():
    b20, b60 = load("budget20"), load("budget60")
    W, H = 1160, 600
    px0, px1, py0, py1 = 120, W - 80, 120, H - 100
    all_runs = [(r[-1]["params"], r[-1]["tokens"], r[-1]["val_loss"], tag)
                for tag, d in [("20", b20), ("60", b60)]
                for r in (d[s] for s in SIZES)]
    lp = [np.log10(p) for p, *_ in all_runs]
    lt = [np.log10(t) for _, t, *_ in all_runs]
    lo_x, hi_x = min(lp) - 0.2, max(lp) + 0.25
    lo_y, hi_y = min(lt) - 0.25, max(lt) + 0.25
    losses = [v for *_, v, _ in all_runs]
    lo_l, hi_l = min(losses), max(losses)

    def sx(logp):
        return px0 + (px1 - px0) * (logp - lo_x) / (hi_x - lo_x)

    def sy(logt):
        return py1 - (py1 - py0) * (logt - lo_y) / (hi_y - lo_y)

    s = svg_header(W, H, "the allocation map",
                   "every run placed by what it spent compute on: parameters "
                   "(width) vs tokens (depth) · color = the val loss it earned")
    # iso-FLOP hyperbolas: C = 6 N D  ->  log D = log(C/6) - log N
    for c_exp in [13, 14, 15]:
        pts = []
        for logp in np.linspace(lo_x, hi_x, 60):
            logt = c_exp - np.log10(6) - logp
            if lo_y <= logt <= hi_y:
                pts.append(f"{sx(logp):.1f},{sy(logt):.1f}")
        if len(pts) > 2:
            s.append(f'<polyline points="{" ".join(pts)}" fill="none" '
                     f'stroke="{GRID}" stroke-width="1.3" stroke-dasharray="5 6"/>')
            s.append(f'<text x="{pts[-1].split(",")[0]}" '
                     f'y="{float(pts[-1].split(",")[1]) - 8:.0f}" fill="{FAINT}" '
                     f'font-size="10">1e{c_exp} FLOPs</text>')

    for p, t, v, tag in all_runs:
        tcol = heat(1.0 - (v - lo_l) / (hi_l - lo_l))
        ring = AMBER if tag == "60" else BLUE
        s.append(f'<circle cx="{sx(np.log10(p)):.1f}" cy="{sy(np.log10(t)):.1f}" '
                 f'r="9" fill="{tcol}" stroke="{ring}" stroke-width="2"/>')
        s.append(f'<text x="{sx(np.log10(p)):.1f}" y="{sy(np.log10(t)) - 14:.1f}" '
                 f'fill="{FAINT}" font-size="9.5" text-anchor="middle">{v:.2f}</text>')

    s.append(f'<text x="{px0}" y="{py1 + 28}" fill="{FAINT}" font-size="10.5">'
             'params, log scale (0.36M to 33M)</text>')
    s.append(f'<text x="{px0 - 70}" y="{py0 - 12}" fill="{FAINT}" font-size="10.5">'
             'tokens seen, log scale</text>')
    kx = W - 330
    s.append(f'<text x="{kx}" y="{py1 + 28}" fill="{INK}" font-size="10.5">'
             f'<tspan fill="{heat(1.0)}">bright = low loss</tspan> · '
             f'<tspan fill="{AMBER}">ring: 60 min</tspan> · '
             f'<tspan fill="{BLUE}">ring: 20 min</tspan></text>')
    s.append(f'<text x="{px0}" y="{H - 34}" fill="{FAINT}" font-size="10.5" '
             f'font-family="Georgia, serif" font-style="italic">'
             'the brightest dots hug the middle of each dashed iso-FLOP line: '
             'spend a budget on breadth AND depth, never all of one</text>')
    s.append("</svg>")
    (ASSETS / "allocation_map.svg").write_text("\n".join(s))
    print("allocation_map.svg")


# ---------------------------------------------------------- 3. the race

def render_race():
    b60 = load("budget60")
    W, H = 1160, 560
    px0, px1, py0, py1 = 100, W - 150, 120, H - 80
    hi_t = max(r["elapsed_s"] for s in SIZES for r in b60[s]) / 60
    lo_l = min(r["val_loss"] for s in SIZES for r in b60[s]) - 0.1
    hi_l = 6.6

    def sx(mins):
        return px0 + (px1 - px0) * mins / hi_t

    def sy(v):
        return py1 - (py1 - py0) * (min(v, hi_l) - lo_l) / (hi_l - lo_l)

    s = svg_header(W, H, "the race: one hour, five contenders",
                   "val loss vs wall-clock inside the 60-minute budget: the small "
                   "models sprint, the big ones never get up to speed")
    for v in [3, 4, 5, 6]:
        s.append(f'<line x1="{px0}" y1="{sy(v):.0f}" x2="{px1}" y2="{sy(v):.0f}" '
                 f'stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{px0 - 8}" y="{sy(v) + 4:.0f}" fill="{FAINT}" '
                 f'font-size="10.5" text-anchor="end">{v}</text>')
    for m in [15, 30, 45, 60]:
        s.append(f'<text x="{sx(m):.0f}" y="{py1 + 22}" fill="{FAINT}" '
                 f'font-size="10.5" text-anchor="middle">{m} min</text>')

    ends = []
    for i, sz in enumerate(SIZES):
        col = heat(0.25 + 0.7 * i / 4)
        pts = [(r["elapsed_s"] / 60, r["val_loss"]) for r in b60[sz]]
        poly = " ".join(f"{sx(t):.1f},{sy(v):.1f}" for t, v in pts)
        s.append(f'<polyline points="{poly}" fill="none" stroke="{col}" '
                 f'stroke-width="2.6" stroke-linejoin="round" opacity="0.92"/>')
        t_end, v_end = pts[-1]
        s.append(f'<circle cx="{sx(t_end):.1f}" cy="{sy(v_end):.1f}" r="4.5" fill="{col}"/>')
        ends.append((sz, col, t_end, v_end, b60[sz][-1]["params"] / 1e6))
    # staggered end labels in the right margin, leader lines to the dots
    ends.sort(key=lambda e: e[3])
    slot_y = {sz: py1 - 24 - 26 * i for i, (sz, *_ ) in enumerate(ends)}
    for sz, col, t_end, v_end, n_par in ends:
        ly = slot_y[sz]
        s.append(f'<line x1="{sx(t_end) + 6:.1f}" y1="{sy(v_end):.1f}" '
                 f'x2="{px1 + 14}" y2="{ly - 4}" stroke="{col}" '
                 f'stroke-width="0.8" opacity="0.5"/>')
        s.append(f'<text x="{px1 + 18}" y="{ly}" fill="{col}" font-size="12">'
                 f'{sz} · {n_par:.1f}M · {v_end:.2f}</text>')

    s.append(f'<text x="{px0}" y="{H - 26}" fill="{FAINT}" font-size="10.5" '
             f'font-family="Georgia, serif" font-style="italic">'
             'every line is one full training run; the checkpoints land every 50 '
             'optimizer steps, so the big models draw only a few beads</text>')
    s.append("</svg>")
    (ASSETS / "race.svg").write_text("\n".join(s))
    print("race.svg")


# ------------------------------------------ 4. the contamination forensic

def render_forensic():
    clean20, dirty20 = load("budget20"), load("budget20contaminated")
    b60 = load("budget60")
    W, H = 1160, 480
    px0, px1, py0, py1 = 110, W - 60, 130, H - 110
    s = svg_header(W, H, "the tier I had to throw away",
                   "tokens/sec per model: the first 20-minute tier ran while I "
                   "was building another project on the same CPU, and the "
                   "throughput ledger would not reconcile")
    n = len(SIZES)
    band = (px1 - px0) / n
    hi = max(r[-1]["tok_per_s"] for r in b60.values()) * 1.12

    def sy(v):
        return py1 - (py1 - py0) * v / hi

    for i, sz in enumerate(SIZES):
        cx = px0 + band * (i + 0.5)
        entries = []
        if sz in dirty20:
            entries.append((dirty20[sz][-1]["tok_per_s"], GRID, "dirty"))
        if sz in clean20:
            entries.append((clean20[sz][-1]["tok_per_s"], BLUE, "clean 20"))
        entries.append((b60[sz][-1]["tok_per_s"], AMBER, "60"))
        for j, (v, col, _) in enumerate(entries):
            x = cx + (j - 1) * 26
            s.append(f'<line x1="{x:.0f}" y1="{py1}" x2="{x:.0f}" y2="{sy(v):.0f}" '
                     f'stroke="{col}" stroke-width="13" stroke-linecap="round"/>')
            s.append(f'<text x="{x:.0f}" y="{sy(v) - 8:.0f}" fill="{col}" '
                     f'font-size="9.5" text-anchor="middle">{v:,.0f}</text>')
        s.append(f'<text x="{cx:.0f}" y="{py1 + 22}" fill="{INK}" font-size="12" '
                 f'text-anchor="middle">{sz}</text>')

    s.append(f'<text x="{px0}" y="{H - 56}" fill="{FAINT}" font-size="11">'
             f'<tspan fill="{GRID}">▮</tspan> contaminated first attempt · '
             f'<tspan fill="{BLUE}">▮</tspan> clean rerun, idle machine · '
             f'<tspan fill="{AMBER}">▮</tspan> 60-min tier (overnight, clean)</text>')
    s.append(f'<text x="{px0}" y="{H - 34}" fill="{FAINT}" font-size="10.5" '
             f'font-family="Georgia, serif" font-style="italic">'
             'a model cannot get slower by being given less time; when the same '
             'model shows two speeds, something else was eating the machine</text>')
    s.append("</svg>")
    (ASSETS / "forensic.svg").write_text("\n".join(s))
    print("forensic.svg")


# ------------------------------------- 5. what the tokenizer learned to see

def render_tokenizer_typography():
    from forge.tokenizer import BPETokenizer, END_OF_TEXT
    tok = BPETokenizer.load(ROOT / "data" / "tokenizer.json")
    raw = (ROOT / "data" / "tinystories_raw.txt").read_text()[:200000]
    story = raw.split(END_OF_TEXT)[3].strip()[:640]

    ids = tok.encode(story)
    pieces = [tok.decode([i]) for i in ids]
    n_merges = len(tok.merges)

    def rank_of(i):
        return (i - 256) / n_merges if i >= 256 else None  # None = raw byte

    W = 1160
    CW, LH, X0, Y0 = 15.2, 30, 50, 128
    lines, cur, cur_len = [], [], 0
    for pid, piece in zip(ids, pieces):
        seg = piece.replace("\n", " ")
        if cur_len + len(seg) > 68:
            lines.append(cur)
            cur, cur_len = [], 0
        cur.append((pid, seg))
        cur_len += len(seg)
    if cur:
        lines.append(cur)
    lines = lines[:16]
    H = Y0 + LH * len(lines) + 100

    s = svg_header(W, H, "what the tokenizer learned to see",
                   "one training story, split exactly where the from-scratch BPE "
                   "splits it: early merges burn bright, rare pieces stay cool")
    for li, line in enumerate(lines):
        y = Y0 + li * LH
        x = X0
        for pid, seg in line:
            wpx = len(seg) * CW * 0.62 + 6
            r = rank_of(pid)
            col = BLUE if r is None else heat(1.0 - 0.9 * r)
            s.append(f'<rect x="{x:.1f}" y="{y - 15}" width="{wpx:.1f}" height="21" '
                     f'rx="4" fill="{col}" opacity="0.16"/>')
            s.append(f'<rect x="{x:.1f}" y="{y + 6}" width="{wpx:.1f}" height="2.4" '
                     f'rx="1" fill="{col}"/>')
            esc = seg.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            s.append(f'<text x="{x + 3:.1f}" y="{y}" font-size="13.5" '
                     f'fill="{INK}">{esc}</text>')
            x += wpx + 4

    ky = H - 44
    s.append(f'<text x="{X0}" y="{ky}" fill="{FAINT}" font-size="11.5" '
             f'font-family="Georgia, serif" font-style="italic">how to read it</text>')
    for i, (t, lab) in enumerate([(0.98, "among the first merges learned"),
                                  (0.55, "mid-vocabulary"), (0.12, "late, rare merge")]):
        x = X0 + 130 + i * 250
        s.append(f'<rect x="{x}" y="{ky - 11}" width="14" height="14" rx="3" '
                 f'fill="{heat(t)}"/>')
        s.append(f'<text x="{x + 20}" y="{ky}" fill="{INK}" font-size="11">{lab}</text>')
    s.append(f'<text x="{X0 + 130 + 3 * 250 - 90}" y="{ky}" fill="{BLUE}" '
             f'font-size="11">blue = raw byte</text>')
    s.append("</svg>")
    (ASSETS / "tokenizer_typography.svg").write_text("\n".join(s))
    print("tokenizer_typography.svg")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"iso": render_isocompute, "map": render_allocation_map,
           "race": render_race, "forensic": render_forensic,
           "tok": render_tokenizer_typography}
    for name, fn in fns.items():
        if which in ("all", name):
            fn()
