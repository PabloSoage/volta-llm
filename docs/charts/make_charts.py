#!/usr/bin/env python3
"""Generate the README charts (light and dark SVG) from the measured numbers below.

    python docs/charts/make_charts.py
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent

THEMES = {
    "light": dict(surface="#fcfcfb", text="#0b0b0b", text2="#52514e", grid="#e4e3df", axis="#bdbcb6",
                  s1="#2a78d6", s2="#eb6834"),
    "dark":  dict(surface="#1a1a19", text="#f0efec", text2="#c3c2b7", grid="#33332f", axis="#55544f",
                  s1="#3987e5", s2="#d95926"),
}
FONT = "font-family=\"-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif\""

# Measured with llama-bench (-p 2048 -n 64), GLM-5.3-Flash UD-IQ3_XXS, -sm layer with auto fit.
GLM = {
    "contexts": ["0", "128K", "254K"],
    "prefill": {"upstream": [217, 60, 36], "volta-llm": [211, 156, 135]},
    "decode":  {"upstream": [10.1, 7.7, 6.7], "volta-llm": [11.1, 9.7, 9.0]},
}
# Measured prefill (pp2048, empty context), Qwen3.8-Flash-Next UD-Q4_K_XL (104 GiB) with experts in system RAM.
FLASH_NEXT = [
    ("tensor split, upstream", 177, "s2"),
    ("layer split, upstream", 499, "s2"),
    ("tensor split, volta-llm", 583, "s1"),
]


def bar_path(x, y, w, h, r=4):
    """Bar with rounded data end (top) and square baseline."""
    r = min(r, w / 2, h)
    return (f"M{x:.1f},{y + h:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
            f"H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h:.1f} Z")


def hbar_path(x, y, w, h, r=4):
    """Horizontal bar with rounded data end (right) and square baseline."""
    r = min(r, h / 2, w)
    return (f"M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} "
            f"V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z")


def nice_max(v):
    for step in (1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500):
        top = step * 5
        if top >= v * 1.08:
            return top, step
    return v * 1.1, v / 5


def fmt(v):
    return f"{v:g}"


def glm_chart(t):
    W, H = 880, 360
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" {FONT}>',
         f'<rect width="{W}" height="{H}" rx="8" fill="{t["surface"]}"/>',
         f'<text x="24" y="34" font-size="17" font-weight="600" fill="{t["text"]}">GLM-5.3-Flash (320B MoE) on 4× V100: speed vs. context length</text>',
         f'<text x="24" y="56" font-size="13" fill="{t["text2"]}">tokens/s, higher is better · sparse indexer attention now runs sparse on Volta</text>']
    # legend
    lx = 24
    for key, col in (("upstream llama.cpp", "s2"), ("volta-llm", "s1")):
        s.append(f'<rect x="{lx}" y="70" width="12" height="12" rx="3" fill="{t[col]}"/>')
        s.append(f'<text x="{lx + 18}" y="80.5" font-size="13" fill="{t["text2"]}">{key}</text>')
        lx += 160
    panels = [("Prefill", GLM["prefill"]), ("Decode", GLM["decode"])]
    pw, gap, top, bottom = 390, 52, 128, 296
    for pi, (title, data) in enumerate(panels):
        x0 = 56 + pi * (pw + gap)
        vmax, step = nice_max(max(max(v) for v in data.values()))
        ph = bottom - top
        s.append(f'<text x="{x0}" y="{top - 16}" font-size="14" font-weight="600" fill="{t["text"]}">{title}</text>')
        k = 0
        while k * step <= vmax + 1e-9:
            y = bottom - (k * step) / vmax * ph
            s.append(f'<line x1="{x0}" x2="{x0 + pw - 20}" y1="{y:.1f}" y2="{y:.1f}" stroke="{t["grid"] if k else t["axis"]}" stroke-width="1"/>')
            s.append(f'<text x="{x0 - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="{t["text2"]}">{fmt(k * step)}</text>')
            k += 1
        group_w = (pw - 20) / 3
        bw = 34
        for ci, ctx in enumerate(GLM["contexts"]):
            gx = x0 + ci * group_w + group_w / 2
            up, ours = data["upstream"][ci], data["volta-llm"][ci]
            for j, (v, col) in enumerate(((up, "s2"), (ours, "s1"))):
                bx = gx - bw - 1 + j * (bw + 2)
                h = v / vmax * ph
                s.append(f'<path d="{bar_path(bx, bottom - h, bw, h)}" fill="{t[col]}"/>')
            # direct label on the patched bar only
            h = ours / vmax * ph
            gain = ours / up
            label = (f"{ours:.1f}" if ours < 20 else fmt(ours)) + (f"  ×{gain:.1f}" if gain >= 1.15 else "")
            s.append(f'<text x="{gx + 1 + bw / 2:.1f}" y="{bottom - h - 7:.1f}" font-size="12" font-weight="600" text-anchor="middle" fill="{t["text"]}">{label}</text>')
            s.append(f'<text x="{gx:.1f}" y="{bottom + 18}" font-size="12" text-anchor="middle" fill="{t["text2"]}">{ctx} ctx</text>')
    s.append(f'<text x="24" y="{H - 12}" font-size="11" fill="{t["text2"]}">llama-bench -p 2048 -n 64, UD-IQ3_XXS (112 GiB), layer split with experts in RAM</text>')
    s.append("</svg>")
    return "\n".join(s)


def flash_next_chart(t):
    W, H = 880, 282
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" {FONT}>',
         f'<rect width="{W}" height="{H}" rx="8" fill="{t["surface"]}"/>',
         f'<text x="24" y="34" font-size="17" font-weight="600" fill="{t["text"]}">MoE bigger than VRAM: all 4 GPUs at once</text>',
         f'<text x="24" y="56" font-size="13" fill="{t["text2"]}">Qwen3.8-Flash-Next (177B MoE, 104 GiB, experts in system RAM) · prefill tokens/s, higher is better</text>']
    x0, xr, y0, bh, bgap = 230, W - 90, 84, 34, 14
    vmax = 650
    for v in range(0, vmax + 1, 100):
        x = x0 + v / vmax * (xr - x0)
        s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y0 - 6}" y2="{y0 + 3 * (bh + bgap) - bgap + 6}" stroke="{t["grid"] if v else t["axis"]}" stroke-width="1"/>')
        s.append(f'<text x="{x:.1f}" y="{y0 + 3 * (bh + bgap) - bgap + 22}" font-size="11" text-anchor="middle" fill="{t["text2"]}">{v}</text>')
    for i, (name, v, col) in enumerate(FLASH_NEXT):
        y = y0 + i * (bh + bgap)
        w = v / vmax * (xr - x0)
        s.append(f'<text x="{x0 - 12}" y="{y + bh / 2 + 4.5:.1f}" font-size="13" text-anchor="end" fill="{t["text"] if col == "s1" else t["text2"]}" {"font-weight=\"600\"" if col == "s1" else ""}>{name}</text>')
        s.append(f'<path d="{hbar_path(x0, y, w, bh)}" fill="{t[col]}"/>')
        s.append(f'<text x="{x0 + w + 8:.1f}" y="{y + bh / 2 + 4.5:.1f}" font-size="13" font-weight="600" fill="{t["text"]}">{v}</text>')
    s.append(f'<text x="24" y="{H - 12}" font-size="11" fill="{t["text2"]}">llama-bench pp2048 at empty context · layer split shown at its best ubatch (4096)</text>')
    s.append("</svg>")
    return "\n".join(s)


for name, t in THEMES.items():
    (OUT / f"glm-context-{name}.svg").write_text(glm_chart(t), encoding="utf-8")
    (OUT / f"moe-tensor-split-{name}.svg").write_text(flash_next_chart(t), encoding="utf-8")
print("charts written to", OUT)
