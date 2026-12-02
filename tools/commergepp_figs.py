"""Commerge++ README art: logo and pipeline figure, light and dark (Commerge's palette)."""
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
FONT = "Inter, 'Segoe UI', Helvetica, Arial, sans-serif"
PAL = {
    "light": dict(A="#3F51B5", B="#00897B", C="#F9A825", M="#D81B60", fg="#1f2328", mute="#59636e", edge="#ffffff",
                  bg="#ffffff", panel="#f6f8fa", line="#d0d7de", cell="#e8eaf6"),
    "dark": dict(A="#7986CB", B="#4DB6AC", C="#FFD54F", M="#F06292", fg="#e6edf3", mute="#9198a1", edge="#0d1117",
                 bg="#0d1117", panel="#161b22", line="#30363d", cell="#21262d"),
}


def logo(p):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="150" viewBox="0 0 1000 150">
  <path d="M18 52 Q95 -6 172 52" fill="none" stroke="{p['mute']}" stroke-width="1.6" stroke-dasharray="3 6" opacity="0.6"/>
  <g transform="rotate(-9 62 92)">
    <rect x="14" y="48" width="96" height="88" rx="12" fill="{p['A']}" opacity="0.85" stroke="{p['edge']}" stroke-width="2.5"/>
    <path d="M28 120 L28 98 L54 98 L54 70 L92 70" fill="none" stroke="{p['edge']}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" opacity="0.9"/>
  </g>
  <g transform="rotate(9 128 92)">
    <rect x="80" y="48" width="96" height="88" rx="12" fill="{p['B']}" opacity="0.8" stroke="{p['edge']}" stroke-width="2.5"/>
    <path d="M98 66 L136 66 L136 98 L162 98 L162 122" fill="none" stroke="{p['edge']}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" opacity="0.9"/>
  </g>
  <!-- the anchors: one node per robot over the maps, tied by the merge -->
  <line x1="40" y1="22" x2="95" y2="10" stroke="{p['M']}" stroke-width="2.5"/>
  <line x1="95" y1="10" x2="150" y2="22" stroke="{p['M']}" stroke-width="2.5"/>
  <rect x="32" y="14" width="16" height="16" rx="3" fill="{p['A']}" stroke="{p['edge']}" stroke-width="2"/>
  <rect x="142" y="14" width="16" height="16" rx="3" fill="{p['B']}" stroke="{p['edge']}" stroke-width="2"/>
  <circle cx="95" cy="10" r="6" fill="{p['M']}" stroke="{p['edge']}" stroke-width="2"/>
  <circle cx="95" cy="70" r="8" fill="{p['M']}" stroke="{p['edge']}" stroke-width="2.5"/>
  <circle cx="95" cy="96" r="8" fill="{p['M']}" stroke="{p['edge']}" stroke-width="2.5"/>
  <circle cx="95" cy="122" r="8" fill="{p['M']}" stroke="{p['edge']}" stroke-width="2.5"/>
  <text x="205" y="88" font-family="{FONT}" font-size="72" font-weight="800" letter-spacing="-1" fill="{p['fg']}"><tspan fill="{p['A']}">Com</tspan><tspan fill="{p['M']}">m</tspan><tspan fill="{p['B']}">erge</tspan><tspan fill="{p['M']}">++</tspan></text>
  <text x="208" y="126" font-family="{FONT}" font-size="21" font-weight="500" fill="{p['mute']}"><tspan fill="{p['A']}" font-weight="800">Online</tspan> map merging with <tspan fill="{p['M']}" font-weight="800">scaled covariances</tspan> and an <tspan fill="{p['B']}" font-weight="800">anchor pose graph</tspan></text>
</svg>
'''


def arrow(x1, y, x2, p):
    return (f'<line x1="{x1}" y1="{y}" x2="{x2 - 8}" y2="{y}" stroke="{p["mute"]}" stroke-width="2"/>'
            f'<polygon points="{x2},{y} {x2 - 10},{y - 5} {x2 - 10},{y + 5}" fill="{p["mute"]}"/>')


def panel(x, w, n, title, sub, p):
    return (f'<rect x="{x}" y="40" width="{w}" height="330" rx="14" fill="{p["panel"]}" stroke="{p["line"]}"/>'
            f'<circle cx="{x + 24}" cy="66" r="13" fill="{p["M"]}"/>'
            f'<text x="{x + 24}" y="71" text-anchor="middle" font-family="{FONT}" font-size="14" font-weight="800" fill="#ffffff">{n}</text>'
            f'<text x="{x + 46}" y="71" font-family="{FONT}" font-size="16" font-weight="800" fill="{p["fg"]}">{title}</text>'
            f'<text x="{x + w / 2}" y="352" text-anchor="middle" font-family="{FONT}" font-size="13" fill="{p["mute"]}">{sub}</text>')


def pipeline(p):
    s = []
    W, H = 1280, 400
    s.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">')
    s.append(f'<rect width="{W}" height="{H}" rx="18" fill="{p["bg"]}"/>')
    s.append(f'<text x="{W / 2}" y="26" text-anchor="middle" font-size="15" font-weight="700" fill="{p["mute"]}">'
             f'every step runs online, while the robots are still moving</text>')

    # ---- 1. robots stream keyframes
    x0 = 20
    s.append(panel(x0, 220, 1, "Robots stream", "poses + descriptors", p))
    paths = {"A": "M50 300 C 80 240, 120 250, 140 200 S 190 130, 215 110",
             "B": "M60 140 C 100 150, 130 170, 150 210 S 200 280, 225 300",
             "C": "M45 220 C 90 215, 120 190, 160 180 S 210 190, 228 170"}
    for r, d in paths.items():
        s.append(f'<path d="{d}" fill="none" stroke="{p[r]}" stroke-width="4" stroke-linecap="round" opacity="0.9"/>')
    kf = {"A": [(50, 300), (92, 252), (140, 200), (180, 140), (215, 110)],
          "B": [(60, 140), (110, 158), (150, 210), (190, 262), (225, 300)],
          "C": [(45, 220), (95, 213), (160, 180), (228, 170)]}
    for r, pts in kf.items():
        for x, y in pts:
            s.append(f'<rect x="{x - 5}" y="{y - 5}" width="10" height="10" rx="2" fill="{p[r]}" stroke="{p["edge"]}" stroke-width="1.5"/>')
    for r, (x, y) in {"A": (40, 322), "B": (52, 128), "C": (28, 238)}.items():
        s.append(f'<text x="{x}" y="{y}" font-size="15" font-weight="800" fill="{p[r]}">{r}</text>')
    s.append(arrow(242, 205, 270, p))

    # ---- 2. affinity, cut into tiles, regions as the robots leave them
    x1 = 272
    s.append(panel(x1, 230, 2, "Regions, online", "tiles taken as robots leave", p))
    mx, my, n, c = x1 + 32, 112, 12, 14
    s.append(f'<rect x="{mx}" y="{my}" width="{n * c}" height="{n * c}" fill="{p["cell"]}" stroke="{p["line"]}"/>')
    for i in range(n):
        for j in range(n):
            d = abs((i - j) - 0)
            if d <= 1 and i < 10:
                s.append(f'<rect x="{mx + j * c}" y="{my + i * c}" width="{c}" height="{c}" fill="{p["A"]}" opacity="{0.75 if d == 0 else 0.35}"/>')
    for t in (4, 8):
        s.append(f'<line x1="{mx + t * c}" y1="{my}" x2="{mx + t * c}" y2="{my + n * c}" stroke="{p["mute"]}" stroke-dasharray="4 3"/>')
        s.append(f'<line x1="{mx}" y1="{my + t * c}" x2="{mx + n * c}" y2="{my + t * c}" stroke="{p["mute"]}" stroke-dasharray="4 3"/>')
    for t0 in (0, 4):
        s.append(f'<rect x="{mx + t0 * c + 1}" y="{my + t0 * c + 1}" width="{4 * c - 2}" height="{4 * c - 2}" fill="none" stroke="{p["M"]}" stroke-width="3" rx="3"/>')
    s.append(f'<rect x="{mx}" y="{my + 10 * c}" width="{n * c}" height="{2 * c}" fill="{p["bg"]}" opacity="0.55"/>')
    s.append(f'<text x="{mx + n * c / 2}" y="{my + 11 * c + 5}" text-anchor="middle" font-size="12" fill="{p["mute"]}">still arriving</text>')
    s.append(f'<text x="{mx - 8}" y="{my + n * c / 2}" text-anchor="middle" font-size="13" font-weight="800" fill="{p["A"]}" transform="rotate(-90 {mx - 8} {my + n * c / 2})">A keyframes</text>')
    s.append(f'<text x="{mx + n * c / 2}" y="{my - 6}" text-anchor="middle" font-size="13" font-weight="800" fill="{p["B"]}">B keyframes</text>')
    s.append(f'<text x="{mx + 6 * c}" y="{my + n * c + 16}" text-anchor="middle" font-size="11" fill="{p["mute"]}">- - tiles every max_span m</text>')
    s.append(arrow(504, 205, 532, p))

    # ---- 3. MEWC pairs -> one registration -> hypothesis with scaled covariance
    x2 = 534
    s.append(panel(x2, 240, 3, "One registration", "Σ = k · Σ_Hessian", p))
    # two submaps
    s.append(f'<rect x="{x2 + 22}" y="100" width="88" height="88" rx="10" fill="{p["A"]}" opacity="0.8" stroke="{p["edge"]}" stroke-width="2"/>')
    s.append(f'<rect x="{x2 + 130}" y="100" width="88" height="88" rx="10" fill="{p["B"]}" opacity="0.8" stroke="{p["edge"]}" stroke-width="2"/>')
    for k, (dx, dy) in enumerate([(30, 25), (50, 50), (64, 70)]):
        s.append(f'<circle cx="{x2 + 22 + dx}" cy="{100 + dy}" r="7" fill="{p["M"]}" stroke="{p["edge"]}" stroke-width="2"/>')
        s.append(f'<circle cx="{x2 + 130 + dx - 8}" cy="{100 + dy + 6}" r="7" fill="{p["M"]}" stroke="{p["edge"]}" stroke-width="2"/>')
    s.append(f'<text x="{x2 + 66}" y="208" text-anchor="middle" font-size="12" font-weight="700" fill="{p["A"]}">A submap</text>')
    s.append(f'<text x="{x2 + 174}" y="208" text-anchor="middle" font-size="12" font-weight="700" fill="{p["B"]}">B submap</text>')
    s.append(f'<path d="M{x2 + 110} 144 L{x2 + 130} 144" stroke="{p["fg"]}" stroke-width="2"/>')
    s.append(f'<text x="{x2 + 120}" y="232" text-anchor="middle" font-size="14" font-weight="800" fill="{p["fg"]}">T_AB  +  Σ</text>')
    # covariance ellipse on a hypothesis
    s.append(f'<ellipse cx="{x2 + 120}" cy="290" rx="62" ry="22" fill="{p["M"]}" opacity="0.15" stroke="{p["M"]}" stroke-width="2" transform="rotate(-12 {x2 + 120} 290)"/>')
    s.append(f'<ellipse cx="{x2 + 120}" cy="290" rx="30" ry="11" fill="{p["M"]}" opacity="0.3" transform="rotate(-12 {x2 + 120} 290)"/>')
    s.append(f'<circle cx="{x2 + 120}" cy="290" r="5" fill="{p["M"]}"/>')
    s.append(f'<text x="{x2 + 120}" y="328" text-anchor="middle" font-size="12" fill="{p["mute"]}">scaled covariance</text>')
    s.append(arrow(776, 205, 804, p))

    # ---- 4. PCM -> join
    x3 = 806
    s.append(panel(x3, 190, 4, "PCM, then join", "min_clique, min_span", p))
    hy = [(x3 + 50, 130), (x3 + 140, 120), (x3 + 95, 200), (x3 + 45, 270), (x3 + 150, 255)]
    for i, j in [(0, 1), (0, 2), (1, 2), (2, 4)]:
        s.append(f'<line x1="{hy[i][0]}" y1="{hy[i][1]}" x2="{hy[j][0]}" y2="{hy[j][1]}" stroke="{p["M"] if (i, j) != (2, 4) else p["line"]}" stroke-width="{3 if (i, j) != (2, 4) else 2}"/>')
    for k, (x, y) in enumerate(hy):
        inn = k < 3
        s.append(f'<circle cx="{x}" cy="{y}" r="13" fill="{p["M"] if inn else p["cell"]}" stroke="{p["edge"] if inn else p["mute"]}" stroke-width="2"/>')
    s.append(f'<text x="{x3 + 95}" y="108" text-anchor="middle" font-size="12" font-weight="700" fill="{p["M"]}">consistent clique</text>')
    s.append(f'<text x="{x3 + 95}" y="315" text-anchor="middle" font-size="12" fill="{p["mute"]}">the rest wait</text>')
    s.append(arrow(998, 205, 1026, p))

    # ---- 5. anchor pose graph
    x4 = 1028
    s.append(panel(x4, 232, 5, "Anchor pose graph", "iSAM2, refined per region", p))
    rows = {"A": 140, "B": 210, "C": 280}
    X = lambda i: x4 + 70 + 36 * i                     # noqa: E731
    for r, y in rows.items():
        s.append(f'<line x1="{x4 + 30}" y1="{y}" x2="{X(0)}" y2="{y}" stroke="{p[r]}" stroke-width="1.5" stroke-dasharray="3 3"/>')
        s.append(f'<line x1="{X(0)}" y1="{y}" x2="{X(4)}" y2="{y}" stroke="{p[r]}" stroke-width="3"/>')
    for (ra, ia), (rb, ib) in [(("A", 1), ("B", 1)), (("A", 3), ("B", 4)), (("B", 2), ("C", 2)), (("B", 4), ("C", 3))]:
        x_a, x_b = X(ia), X(ib)
        s.append(f'<path d="M{x_a} {rows[ra] + 7} Q {(x_a + x_b) / 2 + 14} {(rows[ra] + rows[rb]) / 2} {x_b} {rows[rb] - 7}" fill="none" stroke="{p["M"]}" stroke-width="2.5" stroke-dasharray="5 3"/>')
    for r, y in rows.items():
        for i in range(5):
            s.append(f'<circle cx="{X(i)}" cy="{y}" r="7" fill="{p[r]}" stroke="{p["edge"]}" stroke-width="1.5"/>')
        s.append(f'<rect x="{x4 + 19}" y="{y - 11}" width="22" height="22" rx="4" fill="{p[r]}" stroke="{p["edge"]}" stroke-width="2"/>')
        s.append(f'<text x="{x4 + 30}" y="{y + 5}" text-anchor="middle" font-size="13" font-weight="800" fill="#ffffff">{r}</text>')
    s.append(f'<text x="{x4 + 30}" y="108" text-anchor="middle" font-size="11" fill="{p["mute"]}">anchors</text>')
    s.append(f'<text x="{x4 + 142}" y="108" text-anchor="middle" font-size="11" fill="{p["mute"]}">keyframes</text>')
    s.append(f'<text x="{x4 + 116}" y="320" text-anchor="middle" font-size="12" fill="{p["M"]}">- - cross factors with Σ</text>')
    s.append("</svg>\n")
    return "\n".join(s)


for mode, p in PAL.items():
    (OUT / f"commergepp_logo_{mode}.svg").write_text(logo(p))
    (OUT / f"commergepp_pipeline_{mode}.svg").write_text(pipeline(p))
print("ok")
