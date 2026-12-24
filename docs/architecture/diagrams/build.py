"""Generate the architecture diagrams in docs/architecture/diagrams/*.svg.

Hand-written SVG, no dependencies:  python docs/architecture/diagrams/build.py
Every shape, name and number in the drawings comes from the code (ferrite-nn/src/gpt.rs,
kv_cache.rs, ferrite-core) and GPT-2 small's configuration; edit here, not in the .svg files.
"""
from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent

# light card that reads well in both GitHub themes
BG, BORDER, INK, SOFT, FAINT = "#FFFFFF", "#D0D7DE", "#1F2328", "#59636E", "#EEF1F4"
C = {  # (fill, stroke) per role
    "io": ("#F6F8FA", "#59636E"),
    "embed": ("#DDF4FF", "#0969DA"),
    "norm": ("#F3F4F6", "#6E7781"),
    "attn": ("#FFF1E5", "#BC4C00"),
    "mlp": ("#DAFBE1", "#1A7F37"),
    "resid": ("#FBEFFF", "#8250DF"),
    "head": ("#FFEBE9", "#CF222E"),
    "core": ("#FFF8C5", "#9A6700"),
}
SANS = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'Cascadia Mono', Consolas, monospace"
GPT2 = dict(V=50257, T=1024, C=768, H=12, L=12)


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg(w: int, h: int, body: list[str], title: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}">
<title>{esc(title)}</title>
<defs>
  <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{INK}"/></marker>
  <marker id="ahr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#CF222E"/></marker>
  <marker id="ahp" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#8250DF"/></marker>
</defs>
<rect x="0.5" y="0.5" width="{w-1}" height="{h-1}" rx="12" fill="{BG}" stroke="{BORDER}"/>
{chr(10).join(body)}
</svg>
"""


def text(x, y, s, size=14, color=INK, weight=400, anchor="start", mono=False, italic=False):
    fam = MONO if mono else SANS
    st = ' font-style="italic"' if italic else ""
    return (f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}" text-anchor="{anchor}" xml:space="preserve" style="white-space:pre"{st}>{esc(s)}</text>')


def box(x, y, w, h, title, role="io", sub=None, sub2=None, rx=8, title_size=15):
    f, s = C[role]
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{s}" stroke-width="1.5"/>']
    lines = [t for t in (sub, sub2) if t]
    ty = y + h / 2 + (5 if not lines else -4 - 8 * (len(lines) - 1))
    out.append(text(x + w / 2, ty, title, title_size, INK, 600, "middle"))
    for i, ln in enumerate(lines):
        out.append(text(x + w / 2, ty + 18 + 16 * i, ln, 12, SOFT, 400, "middle", mono=True))
    return "\n".join(out)


def arrow(points, color=INK, marker="ah", dash=False, width=1.5):
    d = "M" + " L".join(f"{x} {y}" for x, y in points)
    da = ' stroke-dasharray="5 4"' if dash else ""
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{da} marker-end="url(#{marker})"/>'


def plus(x, y, r=13, color="#8250DF"):
    return (f'<circle cx="{x}" cy="{y}" r="{r}" fill="{C["resid"][0]}" stroke="{color}" stroke-width="1.5"/>'
            f'<path d="M{x-6} {y}H{x+6}M{x} {y-6}V{y+6}" stroke="{color}" stroke-width="2"/>')


def heading(title, sub):
    return [text(32, 44, title, 22, INK, 700), text(32, 68, sub, 14, SOFT)]


def note_label(x, y, s, color=SOFT, anchor="start"):
    return text(x, y, s, 12, color, 400, anchor, mono=True)


# ------------------------------------------------------------------------------------------ system

def system() -> str:
    w, h = 1000, 560
    b = heading("Ferrite: the pieces and how data moves through them",
                "Three Rust crates, plus PyTorch used only as an answer key")
    # crates
    b.append(box(40, 110, 260, 110, "ferrite-tok", "embed", "byte-level BPE (GPT-2 exact)", "encode · decode · train"))
    b.append(box(370, 110, 260, 110, "ferrite-nn", "attn", "Gpt · AdamW · cosine LR", "KV cache · checkpoints"))
    b.append(box(370, 330, 260, 110, "ferrite-core", "core", "Tensor + reverse-mode autograd", "29 op kinds · kernels · safetensors"))
    b.append(box(700, 330, 260, 110, "reference/ (Python)", "head", "PyTorch formulas → golden files", "cross-checked vs Hugging Face"))
    b.append(box(700, 110, 260, 110, "examples & runs", "io", "train_char · bench_matmul", "log.csv · samples · ckpt"))
    # dependencies
    b.append(arrow([(500, 220), (500, 328)]))
    b.append(note_label(510, 280, "depends on"))
    b.append(arrow([(630, 165), (698, 165)]))
    b.append(arrow([(698, 385), (632, 385)], color="#CF222E", marker="ahr", dash=True))
    b.append(note_label(665, 374, "golden", "#CF222E", "middle"))
    b.append(note_label(665, 404, "tests", "#CF222E", "middle"))
    # data flow
    b.append(arrow([(300, 165), (368, 165)]))
    b.append(note_label(306, 156, "token ids"))
    y0 = 480
    steps = ["text", "token ids", "embeddings", "12 blocks", "logits", "loss", "backward", "AdamW step"]
    x = 40
    for i, s in enumerate(steps):
        wd = 100
        role = ["io", "embed", "embed", "attn", "head", "head", "core", "mlp"][i]
        b.append(box(x, y0, wd, 40, s, role, title_size=13))
        if i < len(steps) - 1:
            b.append(arrow([(x + wd, y0 + 20), (x + wd + 18, y0 + 20)]))
        x += wd + 18
    b.append(text(40, y0 - 14, "One training step", 13, SOFT, 600))
    return svg(w, h, b, "Ferrite system overview: ferrite-tok, ferrite-nn and ferrite-core crates, PyTorch reference golden tests, and the training data flow.")


# ------------------------------------------------------------------------------------------- model

def model() -> str:
    w, h = 1000, 1080
    V, T, Cc, H, L = (GPT2[k] for k in "VTCHL")
    b = heading("The GPT model (Gpt::forward)",
                "GPT-2 architecture: decoder-only, pre-LayerNorm, learned positions, tied output head")
    cx, bw = 360, 300  # main column centre and box width
    x0 = cx - bw / 2

    b.append(box(x0, 100, bw, 46, "Token ids", "io", "ids: [B, T]"))
    b.append(arrow([(cx - 70, 146), (cx - 70, 186)]))
    b.append(box(170, 188, 240, 58, "Token embedding", "embed", "wte [V, C]  · gather rows"))
    b.append(box(430, 188, 220, 58, "Position embedding", "embed", "wpe [ctx, C] · rows 0..T"))
    b.append(note_label(430, 178, "positions 0, 1, …, T-1"))
    b.append(arrow([(290, 246), (cx - 8, 296)]))
    b.append(arrow([(540, 246), (cx + 8, 296)]))
    b.append(plus(cx, 308))
    b.append(note_label(cx + 22, 312, "x: [B, T, C]"))
    b.append(arrow([(cx, 321), (cx, 356)]))

    # block container
    b.append(f'<rect x="{x0-60}" y="358" width="{bw+120}" height="350" rx="14" fill="none" stroke="#8250DF" stroke-width="1.5" stroke-dasharray="7 5"/>')
    b.append(text(x0 - 46, 382, f"Transformer block  × n_layer  ({L} in GPT-2 small)", 14, "#8250DF", 700))
    b.append(box(x0 + 30, 400, bw - 60, 40, "LayerNorm 1", "norm", title_size=14))
    b.append(box(x0 + 30, 466, bw - 60, 54, "Causal self-attention", "attn", f"{H} heads · D = C/H"))
    b.append(plus(cx, 556))
    b.append(box(x0 + 30, 590, bw - 60, 40, "LayerNorm 2", "norm", title_size=14))
    b.append(box(x0 + 30, 640, bw - 60, 40, "MLP  C → 4C → C (GELU)", "mlp", title_size=14))
    b.append(plus(cx, 694 - 0))
    for y1, y2 in [(390, 400), (440, 466), (520, 543), (569, 590), (630, 640), (680, 681)]:
        b.append(arrow([(cx, y1), (cx, y2)]))
    # residual skips
    b.append(arrow([(cx, 392), (x0 - 20, 392), (x0 - 20, 556), (cx - 15, 556)], color="#8250DF", marker="ahp"))
    b.append(arrow([(cx, 578), (x0 - 20, 578), (x0 - 20, 694), (cx - 15, 694)], color="#8250DF", marker="ahp"))
    b.append(note_label(x0 - 52, 480, "residual", "#8250DF"))
    b.append(text(cx + bw / 2 + 74, 694, "→ details: block.svg", 12, SOFT, 400, "start", italic=True))
    b.append(arrow([(cx, 707), (cx, 738)]))

    b.append(box(x0, 740, bw, 40, "Final LayerNorm  ·  lnf.w, lnf.b", "norm", title_size=14))
    b.append(arrow([(cx, 780), (cx, 806)]))
    b.append(box(x0, 808, bw, 58, "LM head:  x · wteᵀ", "head", "tied to the token embedding"))
    b.append(arrow([(170, 220), (110, 220), (110, 836), (x0 - 2, 836)], color="#0969DA", dash=True))
    b.append(text(98, 540, "same matrix (weight tying)", 12, "#0969DA", 600, "middle").replace(
        "<text ", '<text transform="rotate(-90 98 540)" '))
    b.append(arrow([(cx, 866), (cx, 892)]))
    b.append(box(x0, 894, bw, 46, "Logits", "head", "[B·T, V]"))
    b.append(arrow([(cx, 940), (cx, 966)]))
    b.append(box(x0, 968, bw, 58, "Cross-entropy (fused softmax)", "head", "loss: scalar, mean over B·T"))
    b.append(box(x0 + bw + 50, 975, 210, 46, "Targets", "io", "ids shifted left by 1"))
    b.append(arrow([(x0 + bw + 48, 998), (x0 + bw + 2, 998)]))

    # parameter panel
    px, py, pw = 690, 100, 280
    b.append(f'<rect x="{px}" y="{py}" width="{pw}" height="560" rx="10" fill="{FAINT}" stroke="{BORDER}"/>')
    b.append(text(px + 16, py + 30, "GPT-2 small, exactly", 15, INK, 700))
    per_block = 2 * Cc + Cc * 3 * Cc + 3 * Cc + Cc * Cc + Cc + 2 * Cc + Cc * 4 * Cc + 4 * Cc + 4 * Cc * Cc + Cc
    rows = [("B", "batch size"), ("T", f"sequence length ≤ {T}"), ("C", f"width = {Cc}"),
            ("H", f"heads = {H}"), ("D", f"head size = C/H = {Cc // H}"), ("V", f"vocab = {V:,}"),
            ("L", f"layers = {L}")]
    for i, (k, v) in enumerate(rows):
        b.append(text(px + 16, py + 62 + i * 22, k, 13, INK, 700, mono=True))
        b.append(text(px + 44, py + 62 + i * 22, v, 13, SOFT))
    yy = py + 62 + len(rows) * 22 + 18
    b.append(text(px + 16, yy, "Parameters", 14, INK, 700))
    prow = [("wte  V×C", V * Cc), ("wpe  ctx×C", T * Cc), (f"blocks  {L} × {per_block:,}", L * per_block),
            ("lnf  2C", 2 * Cc)]
    total = sum(n for _, n in prow)
    for i, (k, n) in enumerate(prow):
        y = yy + 26 + i * 22
        b.append(text(px + 16, y, k, 12, SOFT, mono=True))
        b.append(text(px + pw - 16, y, f"{n:,}", 12, INK, 600, "end", mono=True))
    y = yy + 26 + len(prow) * 22 + 6
    b.append(f'<path d="M{px+16} {y-10}H{px+pw-16}" stroke="{BORDER}"/>')
    b.append(text(px + 16, y + 8, "total", 13, INK, 700, mono=True))
    b.append(text(px + pw - 16, y + 8, f"{total:,}", 13, INK, 700, "end", mono=True))
    yb = y + 40
    b.append(text(px + 16, yb, "Per block", 14, INK, 700))
    brow = [("ln1, ln2", 4 * Cc), ("attn.qkv  C×3C+3C", Cc * 3 * Cc + 3 * Cc), ("attn.proj  C×C+C", Cc * Cc + Cc),
            ("mlp.fc  C×4C+4C", Cc * 4 * Cc + 4 * Cc), ("mlp.proj  4C×C+C", 4 * Cc * Cc + Cc)]
    for i, (k, n) in enumerate(brow):
        y = yb + 26 + i * 22
        b.append(text(px + 16, y, k, 12, SOFT, mono=True))
        b.append(text(px + pw - 16, y, f"{n:,}", 12, INK, 600, "end", mono=True))
    b.append(text(px + 16, yb + 26 + len(brow) * 22 + 10, "Same count as OpenAI's GPT-2;", 12, SOFT, italic=True))
    b.append(text(px + 16, yb + 26 + len(brow) * 22 + 28, "checked by parameter_count_matches_gpt2.", 12, SOFT, italic=True))
    assert total == 124_439_808
    return svg(w, h, b, "GPT model: token and position embeddings, n_layer pre-LayerNorm transformer blocks with residual connections, final LayerNorm, tied LM head, cross-entropy loss. GPT-2 small has 124,439,808 parameters.")


# ------------------------------------------------------------------------------------------- block

def block() -> str:
    w, h = 1000, 700
    b = heading("One transformer block (pre-LayerNorm)",
                "The residual stream runs straight through; each sub-layer reads a normalised copy and adds its result back")
    sx = 120  # residual stream x
    b.append(f'<path d="M{sx} 96V560" stroke="#8250DF" stroke-width="5" stroke-linecap="round" opacity=".85"/>')
    b.append(text(sx, 588, "residual stream  x : [B, T, C]", 13, "#8250DF", 700, "middle"))

    def branch(y, items, label, back_y):
        out = [text(200, y - 44, label, 14, INK, 700)]
        out.append(arrow([(sx, y), (196, y)]))
        x = 200
        for i, (t, role, s1, s2) in enumerate(items):
            bw = 168
            out.append(box(x, y - 34, bw, 68, t, role, s1, s2, title_size=14))
            if i < len(items) - 1:
                out.append(arrow([(x + bw, y), (x + bw + 22, y)]))
            x += bw + 24
        end = x - 24
        out.append(arrow([(end, y), (end + 30, y), (end + 30, back_y), (sx + 15, back_y)], color="#8250DF", marker="ahp"))
        out.append(plus(sx, back_y))
        return out

    b += branch(150, [("LayerNorm 1", "norm", "ln1.w, ln1.b [C]", "eps = 1e-5"),
                      ("Linear C → 3C", "attn", "attn.qkv.w [C, 3C]", "attn.qkv.b [3C]"),
                      ("Causal attention", "attn", "H heads, D = C/H", "see attention.svg"),
                      ("Linear C → C", "attn", "attn.proj.w [C, C]", "init σ = .02/√(2L)")],
                "Attention sub-layer", 250)
    b += branch(360, [("LayerNorm 2", "norm", "ln2.w, ln2.b [C]", "eps = 1e-5"),
                      ("Linear C → 4C", "mlp", "mlp.fc.w [C, 4C]", "mlp.fc.b [4C]"),
                      ("GELU (tanh)", "mlp", "elementwise", "[B, T, 4C]"),
                      ("Linear 4C → C", "mlp", "mlp.proj.w [4C, C]", "init σ = .02/√(2L)")],
                "MLP sub-layer", 460)

    # equations panel
    px, py = 200, 500
    b.append(f'<rect x="{px}" y="{py}" width="770" height="176" rx="10" fill="{FAINT}" stroke="{BORDER}"/>')
    eq = ["x ← x + Proj( Attention( LN₁(x) ) )",
          "x ← x + W_proj · GELU( W_fc · LN₂(x) + b_fc ) + b_proj",
          "LN(x) = γ ⊙ (x − μ) / √(σ² + ε) + β        (μ, σ² over the C features of each token)",
          "GELU(u) ≈ ½·u·(1 + tanh( √(2/π)·(u + 0.044715·u³) ))"]
    for i, e in enumerate(eq):
        b.append(text(px + 20, py + 32 + i * 26, e, 14, INK, 500, mono=True))
    b.append(text(px + 20, py + 150, "Why pre-LN: the path from input to output is a pure sum, so gradients reach early layers", 12, SOFT, italic=True))
    b.append(text(px + 20, py + 166, "undamped; the two projections are initialised small so the stream's variance stays flat with depth.", 12, SOFT, italic=True))
    return svg(w, h, b, "Transformer block: residual stream with an attention sub-layer (LayerNorm, Linear C to 3C, causal attention, Linear C to C) and an MLP sub-layer (LayerNorm, Linear C to 4C, GELU, Linear 4C to C), each added back to the stream.")


# --------------------------------------------------------------------------------------- attention

def attention() -> str:
    w, h = 1000, 700
    b = heading("Causal self-attention, shape by shape (Gpt::attention)",
                "One matmul makes q, k and v for all heads; heads are a reshape, not separate layers")

    def row(y, items):
        out, x = [], 32
        for i, (t, s, role) in enumerate(items):
            bw = 172
            out.append(box(x, y, bw, 70, t, role, s, title_size=13))
            if i < len(items) - 1:
                out.append(arrow([(x + bw, y + 35), (x + bw + 20, y + 35)]))
            x += bw + 22
        return out

    b += row(100, [("input (after LN1)", "[B, T, C]", "norm"),
                   ("x · W_qkv + b", "[B, T, 3C]", "attn"),
                   ("reshape", "[B, T, 3, H, D]", "io"),
                   ("permute (2,0,3,1,4)", "[3, B, H, T, D]", "io"),
                   ("narrow → q, k, v", "each [B, H, T, D]", "attn")])
    b.append(arrow([(894, 170), (894, 200), (118, 200), (118, 228)]))
    b += row(230, [("scores = q · kᵀ", "[B, H, T, T]", "attn"),
                   ("causal_softmax", "scale 1/√D, mask j > i", "attn"),
                   ("weights · v", "[B, H, T, D]", "attn"),
                   ("permute + reshape", "[B, T, H, D] → [B, T, C]", "io"),
                   ("· W_proj + b", "[B, T, C]", "attn")])

    # causal mask grid
    gx, gy, n, cs = 70, 380, 6, 34
    b.append(text(gx, gy - 14, "The causal mask (T = 6)", 14, INK, 700))
    for i in range(n):
        for j in range(n):
            on = j <= i
            fill = "#FFD8B5" if on else FAINT
            op = 0.35 + 0.65 * ((j + 1) / (i + 1)) if on else 1
            b.append(f'<rect x="{gx + j*cs}" y="{gy + i*cs}" width="{cs-2}" height="{cs-2}" rx="3" fill="{fill}" opacity="{op:.2f}" stroke="{"#BC4C00" if on else BORDER}" stroke-width=".8"/>')
            if not on:
                b.append(text(gx + j * cs + cs / 2 - 1, gy + i * cs + cs / 2 + 4, "0", 11, "#8C959F", 400, "middle", mono=True))
    b.append(text(gx + n * cs / 2, gy + n * cs + 22, "key position j →", 12, SOFT, 400, "middle"))
    b.append(text(gx - 12, gy + n * cs / 2, "query i →", 12, SOFT, 400, "middle").replace(
        "<text ", f'<text transform="rotate(-90 {gx - 12} {gy + n * cs / 2})" '))
    b.append(text(gx + n * cs + 16, gy + 20, "Row i is a probability distribution", 12, SOFT))
    b.append(text(gx + n * cs + 16, gy + 38, "over positions 0..i only: token i", 12, SOFT))
    b.append(text(gx + n * cs + 16, gy + 56, "cannot see the future, so every", 12, SOFT))
    b.append(text(gx + n * cs + 16, gy + 74, "position trains as next-token", 12, SOFT))
    b.append(text(gx + n * cs + 16, gy + 92, "prediction at once.", 12, SOFT))
    b.append(text(gx + n * cs + 16, gy + 124, "Masked scores are set before the", 12, SOFT))
    b.append(text(gx + n * cs + 16, gy + 142, "softmax, so they become exactly 0", 12, SOFT))
    b.append(text(gx + n * cs + 16, gy + 160, "and pass no gradient back.", 12, SOFT))

    # heads
    hx, hy = 560, 380
    b.append(text(hx, hy - 14, "How the 3C columns split into heads", 14, INK, 700))
    cols = [("q", "#FFD8B5"), ("k", "#FFE7C2"), ("v", "#FFF1E5")]
    bw = 128
    for t, (nm, col) in enumerate(cols):
        x = hx + t * (bw + 6)
        b.append(f'<rect x="{x}" y="{hy}" width="{bw}" height="44" rx="4" fill="{col}" stroke="#BC4C00"/>')
        for k in range(1, 4):
            b.append(f'<path d="M{x + k*bw/4} {hy}V{hy+44}" stroke="#BC4C00" stroke-width=".8"/>')
        b.append(text(x + bw / 2, hy + 62, f"{nm}: columns {t}C … {t+1}C", 11, SOFT, 400, "middle", mono=True))
        for k in range(4):
            b.append(text(x + k * bw / 4 + bw / 8, hy + 27, f"h{k}" if k < 3 else "…", 11, INK, 600, "middle", mono=True))
    b.append(text(hx, hy + 100, "Head h uses columns h·D … (h+1)·D of each third,", 12, SOFT))
    b.append(text(hx, hy + 118, "so all H heads run as one batched matmul", 12, SOFT))
    b.append(text(hx, hy + 136, "over the [B, H] dimensions.", 12, SOFT))
    b.append(f'<rect x="{hx}" y="{hy + 158}" width="400" height="62" rx="8" fill="{FAINT}" stroke="{BORDER}"/>')
    b.append(text(hx + 200, hy + 185, "Attention(Q, K, V) = softmax( QKᵀ / √D + M ) · V", 13, INK, 600, "middle", mono=True))
    b.append(text(hx + 200, hy + 206, "M[i, j] = −∞ if j > i, else 0", 12, SOFT, 400, "middle", mono=True))
    return svg(w, h, b, "Causal self-attention: input times W_qkv, reshape and permute into q, k, v per head, scores q times k transpose, causal softmax with 1 over root D scaling, weights times v, merge heads, output projection. Includes the lower-triangular causal mask.")


# ---------------------------------------------------------------------------------------- autograd

def autograd() -> str:
    w, h = 1000, 640
    b = heading("Autograd: how gradients are computed (ferrite-core)",
                "Worked example L = (a·b + a)² at a = 2, b = 3   ·   black = forward value, red = gradient ∂L/∂·")

    def node(x, y, label, val, grad, role="core", r=34):
        f, s = C[role]
        return "\n".join([
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="{f}" stroke="{s}" stroke-width="1.6"/>',
            text(x, y + 5, label, 15, INK, 700, "middle", mono=True),
            text(x, y - r - 10, val, 13, INK, 600, "middle", mono=True),
            text(x, y + r + 20, grad, 13, "#CF222E", 700, "middle", mono=True)])

    a, bb, mul, add, sq = (100, 200), (100, 380), (290, 330), (470, 230), (650, 230)
    b.append(arrow([(a[0] + 34, a[1] + 14), (mul[0] - 30, mul[1] - 18)]))
    b.append(arrow([(bb[0] + 34, bb[1] - 8), (mul[0] - 32, mul[1] + 6)]))
    b.append(arrow([(mul[0] + 30, mul[1] - 18), (add[0] - 30, add[1] + 18)]))
    b.append(arrow([(a[0] + 34, a[1] + 2), (add[0] - 34, add[1] - 4)]))
    b.append(arrow([(add[0] + 34, add[1]), (sq[0] - 34, sq[1])]))
    b.append(node(*a, "a", "2", "ā = 64", "embed"))
    b.append(node(*bb, "b", "3", "b̄ = 32", "embed"))
    b.append(node(*mul, "×", "c = 6", "c̄ = 16"))
    b.append(node(*add, "+", "d = 8", "d̄ = 16"))
    b.append(node(*sq, "x²", "L = 64", "L̄ = 1", "head"))
    # backward annotations
    notes = [(560, 300, "d̄ = 2·d·L̄ = 16"), (380, 330, "c̄ = d̄ = 16"), (380, 158, "ā += d̄ = 16"),
             (150, 300, "ā += c̄·b = 48  → 64"), (190, 455, "b̄ = c̄·a = 32")]
    for x, y, s in notes:
        b.append(text(x, y, s, 12, "#CF222E", 500, "middle", mono=True))
    b.append(text(100, 520, "Check by algebra: ∂L/∂a = 2(ab+a)(b+1) = 64,  ∂L/∂b = 2(ab+a)·a = 32.", 13, SOFT))
    b.append(text(100, 542, "a feeds two ops, so its gradient is the SUM of both paths (16 + 48).", 13, SOFT))

    # right panel
    px, py, pw = 740, 96, 236
    b.append(f'<rect x="{px}" y="{py}" width="{pw}" height="512" rx="10" fill="{FAINT}" stroke="{BORDER}"/>')
    lines = [("What a Tensor is", 15, INK, 700, False),
             ("Tensor(Rc<Inner>)", 12, INK, 600, True),
             ("Inner {", 12, INK, 400, True),
             ("  shape, data: Vec<f32>", 12, SOFT, 400, True),
             ("  grad: Option<Vec<f32>>", 12, SOFT, 400, True),
             ("  requires_grad: bool", 12, SOFT, 400, True),
             ("  op: Option<Op>", 12, SOFT, 400, True),
             ("}", 12, INK, 400, True),
             ("", 8, INK, 400, False),
             ("Op::Mul { a, b } holds its", 12, SOFT, 400, False),
             ("inputs, so the graph is just", 12, SOFT, 400, False),
             ("pointers between tensors.", 12, SOFT, 400, False),
             ("", 8, INK, 400, False),
             ("backward()", 15, INK, 700, False),
             ("1. Forward ops record the graph", 12, SOFT, 400, False),
             ("   as they run (define-by-run).", 12, SOFT, 400, False),
             ("2. Topological sort, iterative", 12, SOFT, 400, False),
             ("   (no recursion: 20k-deep ok).", 12, SOFT, 400, False),
             ("3. Seed L̄ = 1, then visit nodes", 12, SOFT, 400, False),
             ("   in reverse order: each Op's", 12, SOFT, 400, False),
             ("   hand-written backward adds", 12, SOFT, 400, False),
             ("   into its inputs' grads (+=).", 12, SOFT, 400, False),
             ("4. no_grad(|| …) skips graph", 12, SOFT, 400, False),
             ("   building for inference.", 12, SOFT, 400, False)]
    y = py + 30
    for s, size, col, wt, mono in lines:
        b.append(text(px + 16, y, s, size, col, wt, mono=mono))
        y += 20 if size > 8 else 8
    return svg(w, h, b, "Autograd worked example: L equals (a times b plus a) squared at a = 2 and b = 3 gives L = 64, gradient of a = 64, gradient of b = 32. Side panel explains the Tensor structure and the backward algorithm.")


# ---------------------------------------------------------------------------------------- kv cache

def kv_cache() -> str:
    w, h = 1000, 566
    b = heading("Generation with a KV cache (kv_cache.rs)",
                "Keys and values of past positions never change under a causal mask, so compute them once")

    def tokens(x, y, n, new=None):
        out = []
        for i in range(n):
            hi = new is not None and i == new
            out.append(f'<rect x="{x + i*48}" y="{y}" width="42" height="32" rx="5" fill="{C["head"][0] if hi else C["embed"][0]}" stroke="{C["head"][1] if hi else C["embed"][1]}"/>')
            out.append(text(x + i * 48 + 21, y + 21, f"t{i}", 12, INK, 600, "middle", mono=True))
        return out

    def cache(x, y, n, new=None, label="layer l"):
        out = [text(x, y - 30, f"K, V cache · {label}", 12, SOFT, 600)]
        for row, nm in enumerate("KV"):
            for i in range(n):
                hi = new is not None and i == new
                f, s = (C["head"] if hi else C["attn"])
                out.append(f'<rect x="{x + 26 + i*48}" y="{y + row*40}" width="42" height="32" rx="4" fill="{f}" stroke="{s}"/>')
                out.append(text(x + 26 + i * 48 + 21, y + row * 40 + 21, f"{nm.lower()}{i}", 11, INK, 500, "middle", mono=True))
            out.append(text(x + 8, y + row * 40 + 21, nm, 13, INK, 700, "middle", mono=True))
        return out

    # prefill
    b.append(text(40, 112, "1 · Prefill: the prompt, all positions at once", 15, INK, 700))
    b += tokens(40, 130, 5)
    b.append(arrow([(150, 166), (150, 196)]))
    b.append(box(40, 198, 240, 40, f"all L blocks", "attn", title_size=13))
    b.append(arrow([(150, 238), (150, 262)]))
    b += cache(40, 300, 5)
    b.append(text(40, 402, "→ logits for the last position → sample t5", 12, SOFT, italic=True))

    # decode
    dx = 520
    b.append(text(dx, 112, "2 · Decode: one new token per step", 15, INK, 700))
    b += tokens(dx, 130, 6, new=5)
    b.append(arrow([(dx + 261, 166), (dx + 261, 196)]))
    b.append(box(dx + 150, 198, 222, 40, "q5, k5, v5 (one row)", "head", title_size=13))
    b.append(arrow([(dx + 261, 238), (dx + 261, 262)]))
    b += cache(dx, 300, 6, new=5)
    x1, x2 = dx + 26, dx + 26 + 5 * 48 + 42
    b.append(f'<path d="M{x1} 292V286H{x2}V292" fill="none" stroke="#CF222E" stroke-width="1.4"/>')
    b.append(text(x2 + 8, 290, "q5 · kⱼ, j ≤ 5", 12, "#CF222E", 600, mono=True))
    b.append(text(dx, 402, "q5 attends over k0…k5; k5, v5 are appended", 12, SOFT, italic=True))

    # cost panel
    py = 426
    b.append(f'<rect x="40" y="{py}" width="920" height="116" rx="10" fill="{FAINT}" stroke="{BORDER}"/>')
    lines = ["Without a cache, step n re-runs the whole network on all n positions. With it, each step pushes ONE row through every",
             "matmul and does O(n) attention work, reusing the cached keys and values.",
             "Memory: 2 · L · ctx · C floats per sequence = 2 · 12 · 1024 · 768 · 4 bytes ≈ 75 MB for GPT-2 small.",
             "Correctness: tests/kv_cache.rs checks the cached logits against Gpt::forward at every position (1e-5 relative)."]
    for i, s in enumerate(lines):
        b.append(text(60, py + 28 + i * 24, s, 13, INK if i < 2 else SOFT))
    return svg(w, h, b, "KV cache: prefill runs the prompt once and stores keys and values per layer; each decode step computes one new query, key and value, appends them, and attends over the cache. About 75 MB for GPT-2 small.")


def main() -> None:
    files = {"system.svg": system(), "model.svg": model(), "block.svg": block(),
             "attention.svg": attention(), "autograd.svg": autograd(), "kv-cache.svg": kv_cache()}
    for name, content in files.items():
        (OUT / name).write_text(content, encoding="utf-8")
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
