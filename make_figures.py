"""EdgeLayer K5 · Store it smaller: draws every figure and table in the post.

Run:  python make_figures.py        (writes PNGs to ./figures)
Needs: numpy, scipy, matplotlib. Uses load_vs_recompute.py and pca_toy.py from this folder.
All numbers are arithmetic or synthetic; no model is run.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

import load_vs_recompute as lvr
import pca_toy

OUT = "figures"
os.makedirs(OUT, exist_ok=True)

# ---------- shared style ----------
NAVY, TEAL, ORANGE, RED, GREY, LIGHT, INK = "#1f4e79", "#2a9d8f", "#e76f51", "#c0392b", "#8d99ae", "#eef2f6", "#222222"
plt.rcParams.update({
    "font.family": "Inter", "font.size": 11, "axes.edgecolor": "#555555",
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 12.5, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white", "mathtext.fontset": "dejavusans",
})

def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)

def box(ax, x, y, w, h, text, fc=LIGHT, ec=NAVY, fs=10.5, bold=False, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, linespacing=1.35)

def arrow(ax, x0, y0, x1, y1, color=NAVY, lw=1.6, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=14,
                                 color=color, lw=lw, linestyle=ls))

# ---------- numbers shared by several figures ----------
A = lvr.analyse()   # Llama 3.1 8B @ 32,768 tokens


# ---------- F1: prefill once ----------
def f1():
    fig, ax = plt.subplots(figsize=(10, 5.0))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.0); ax.axis("off")
    ax.text(0.1, 4.75, "Question 1: read the report once", fontsize=11.5, fontweight="bold", color=NAVY)
    box(ax, 0.1, 3.35, 1.9, 1.0, "40-page report\n~32k tokens")
    arrow(ax, 2.05, 3.85, 2.75, 3.85)
    box(ax, 2.8, 3.35, 2.0, 1.0, "Prefill\nwrite the notes", fc="#fde8e2", ec=ORANGE)
    arrow(ax, 4.85, 3.85, 5.55, 3.85)
    box(ax, 5.6, 3.35, 2.1, 1.0, "Notebook\n(KV cache, 4.3 GB)")
    arrow(ax, 7.75, 3.85, 8.15, 3.85)
    box(ax, 8.2, 3.35, 1.7, 1.0, "Answer 1")
    # file it away
    arrow(ax, 6.65, 3.3, 6.65, 2.62, color=TEAL)
    ax.text(6.8, 2.9, "file it away", fontsize=10, color=TEAL)
    box(ax, 5.6, 1.85, 2.1, 0.75, "Shelf\nRAM · SSD · network", fc="#e3f4f1", ec=TEAL, fs=10)
    arrow(ax, 6.65, 1.8, 6.65, 1.12, color=TEAL)
    ax.text(6.8, 1.4, "reload", fontsize=10, color=TEAL)
    # questions 2 to 5
    ax.text(0.1, 1.45, "Questions 2 to 5: skip the reread", fontsize=11.5, fontweight="bold", color=TEAL)
    box(ax, 0.1, 0.3, 1.9, 0.8, "New question")
    ax.annotate("", xy=(5.55, 0.7), xytext=(2.05, 0.7),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.5, ls="--"))
    ax.text(3.8, 0.82, "no prefill needed", ha="center", fontsize=10, color=TEAL)
    box(ax, 5.6, 0.3, 2.1, 0.8, "Notebook\nrestored", fc="#e3f4f1", ec=TEAL)
    arrow(ax, 7.75, 0.7, 8.15, 0.7, color=TEAL)
    box(ax, 8.2, 0.3, 1.7, 0.8, "Answers 2 to 5")
    save(fig, "f1_prefill_once.png")


# ---------- F2: load vs recompute, server and laptop ----------
def f2():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    tiers = A["tiers"]
    names = [t[0] for t in tiers]; secs = [A["cache_GB"] / t[1] for t in tiers]
    lo, hi = A["recompute_s"]
    cols = [TEAL if s < lo else (ORANGE if s <= hi else RED) for s in secs]
    y = np.arange(len(names))[::-1]
    a1.barh(y, secs, color=cols, height=0.62)
    a1.axvspan(lo, hi, color=ORANGE, alpha=0.15, lw=0)
    a1.text(np.sqrt(lo * hi), len(names) - 0.35, f"recompute\n{lo:.1f}–{hi:.1f} s".replace("–", " to "),
            ha="center", va="bottom", fontsize=9.5, color=ORANGE, fontweight="bold")
    for yi, s in zip(y, secs):
        a1.text(s * 1.12, yi, f"{s:.2f} s" if s < 1 else f"{s:.1f} s", va="center", fontsize=9.5)
    a1.set_yticks(y, names); a1.set_xscale("log"); a1.set_xlim(0.05, 30)
    a1.set_xlabel("seconds to get the notebook back (log scale)")
    a1.set_title("H100 server: a slow shelf can lose", loc="left")
    a1.set_ylim(-0.6, len(names) + 0.4)

    lap = [("Recompute on laptop CPU\n(50 to 150 tok/s)", A["laptop_recompute_s"], ORANGE),
           ("Load from laptop SSD\n(3 to 7 GB/s)", A["laptop_load_s"], TEAL)]
    for i, (lab, (l, h), c) in enumerate(lap[::-1]):
        a2.barh(i, h - l, left=l, color=c, height=0.5)
        txt = f"{l/60:.0f} to {h/60:.0f} min" if l > 60 else f"{l:.1f} to {h:.1f} s"
        a2.text(h * 1.25, i, txt, va="center", fontsize=10, fontweight="bold", color=c)
    a2.set_yticks([0, 1], [lap[1][0], lap[0][0]])
    a2.set_xscale("log"); a2.set_xlim(0.3, 5000)
    a2.set_xlabel("seconds (log scale)")
    a2.set_title("Laptop: loading wins by hundreds of times", loc="left")
    a2.set_ylim(-0.7, 1.7)
    fig.text(0.01, -0.03, "Llama 3.1 8B, 32,768 tokens, BF16 cache (4.3 GB). Arithmetic, not measurements; "
             "laptop rates from public llama.cpp CPU results.", fontsize=9, color="#555555")
    fig.tight_layout()
    save(fig, "f2_load_vs_recompute.png")


# ---------- F3: KVTC pipeline ----------
def f3():
    fig, ax = plt.subplots(figsize=(12.7, 3.8))
    ax.set_xlim(0, 12.7); ax.set_ylim(0, 3.8); ax.axis("off")
    ax.text(0.1, 3.5, "KV cache for one prompt", fontsize=10.5, fontweight="bold", color=NAVY)
    ax.add_patch(Rectangle((0.1, 2.45), 0.35, 0.7, fc=NAVY, ec="white"))
    ax.add_patch(Rectangle((0.45, 2.45), 1.85, 0.7, fc="#b9cde2", ec="white"))
    ax.add_patch(Rectangle((2.3, 2.45), 0.55, 0.7, fc=NAVY, ec="white"))
    ax.text(0.27, 2.32, "first 4\n(sinks)", ha="center", va="top", fontsize=8.5, color=NAVY)
    ax.text(1.37, 2.8, "middle tokens", ha="center", va="center", fontsize=9.5, color=INK)
    ax.text(2.57, 2.32, "last 128\n(window)", ha="center", va="top", fontsize=8.5, color=NAVY)
    ax.text(1.47, 1.5, "dark = kept exact", ha="center", fontsize=9, color="#555555")
    steps = ["1. PCA\nlearned rotation\n(fit once per model)",
             "2. Bits by importance\nmore for big parts,\nnone for tiny ones",
             "3. DEFLATE\nlossless packing\n(on the GPU)"]
    x0, w, gap = 3.35, 2.15, 0.45
    arrow(ax, 2.95, 2.8, x0 - 0.05, 2.8)
    x = x0
    for i, t in enumerate(steps):
        box(ax, x, 2.15, w, 1.3, t, fs=9.6)
        arrow(ax, x + w + 0.03, 2.8, x + w + gap - 0.03, 2.8)
        x += w + gap
    box(ax, x, 2.15, 1.25, 1.3, "Stored\n~20×\nsmaller", fc="#e3f4f1", ec=TEAL, fs=10, bold=True, tc=TEAL)
    xr = x + 1.25
    ax.annotate("", xy=(x0, 0.95), xytext=(xr, 0.95),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.5, ls="--"))
    ax.text((x0 + xr) / 2, 1.15, "Reload: unpack → undo bits → rotate back → reattach sinks and window",
            ha="center", fontsize=9.8, color=TEAL)
    ax.text((x0 + xr) / 2, 0.55, "Unpacking costs time too (paper: ~267 ms for eight 8k-token caches on an H100)",
            ha="center", fontsize=9, color="#555555")
    save(fig, "f3_kvtc_pipeline.png")


# ---------- F4: load time at 1x vs 20x ----------
def f4():
    fig, ax = plt.subplots(figsize=(10, 4.6))
    tiers = A["tiers"]
    names = [t[0] for t in tiers]
    raw = np.array([A["cache_GB"] / t[1] for t in tiers])
    comp = np.array([A["cache_GB"] / 20 / t[1] + A["kvtc_decode_s"] for t in tiers])
    y = np.arange(len(names))[::-1]
    ax.barh(y + 0.19, raw, height=0.36, color=GREY, label="uncompressed")
    ax.barh(y - 0.19, comp, height=0.36, color=TEAL, label="KVTC ~20× (incl. ~0.11 s unpack)")
    lo, hi = A["recompute_s"]
    ax.axvspan(lo, hi, color=ORANGE, alpha=0.15, lw=0)
    ax.text(np.sqrt(lo * hi), len(names) - 0.3, "recompute\n1.3 to 2.0 s", ha="center", va="bottom",
            fontsize=9.5, color=ORANGE, fontweight="bold")
    for yi, s in zip(y, raw):
        ax.text(s * 1.1, yi + 0.19, f"{s:.2f}" if s < 1 else f"{s:.1f}", va="center", fontsize=8.5, color="#555555")
    for yi, s in zip(y, comp):
        ax.text(s * 1.1, yi - 0.19, f"{s:.2f}", va="center", fontsize=8.5, color=TEAL)
    ax.set_yticks(y, names); ax.set_xscale("log"); ax.set_xlim(0.05, 30)
    ax.set_ylim(-0.7, len(names) + 0.5)
    ax.set_xlabel("seconds to get the notebook back (log scale)")
    ax.set_title("Compressed 20×, every shelf beats recomputing", loc="left")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9.5)
    fig.text(0.01, -0.03, "Llama 3.1 8B, 32,768 tokens. Unpack time scaled from the KVTC paper; my arithmetic.",
             fontsize=9, color="#555555")
    save(fig, "f4_load_1x_vs_20x.png")


# ---------- E1: equations ----------
def e1():
    fig = plt.figure(figsize=(8, 1.9))
    fig.text(0.02, 0.72, r"$k \;\approx\; \mu + c_1 v_1 + c_2 v_2 + \cdots + c_{128}\, v_{128}$", fontsize=19)
    fig.text(0.02, 0.22, r"$\mathrm{error}_i \;\approx\; \lambda_i \cdot 4^{-b_i}$", fontsize=18)
    fig.text(0.262, 0.22, "  →  next bit goes to the component with the largest  " + r"$\lambda_i \cdot 4^{-b_i}$",
             fontsize=15.5)
    save(fig, "e1_bit_allocation.png")


# ---------- F5: PCA energy curve (toy) ----------
def f5(res):
    e = res["energy_curve"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    k = np.arange(1, len(e) + 1)
    ax.plot(k, 100 * e, color=NAVY, lw=2.2)
    ax.fill_between(k, 0, 100 * e, color=NAVY, alpha=0.07)
    for kk, c in ((8, TEAL), (32, ORANGE)):
        v = 100 * e[kk - 1]
        ax.plot([kk, kk], [0, v], ls="--", color=c, lw=1.2); ax.plot([1, kk], [v, v], ls="--", color=c, lw=1.2)
        ax.scatter([kk], [v], color=c, zorder=3, s=36)
        ax.text(kk + 2.5, v - 5.5, f"top {kk}: {v:.0f}%", color=c, fontsize=10.5, fontweight="bold")
    ax.set_xlim(1, 128); ax.set_ylim(0, 102)
    ax.set_xlabel("number of PCA components kept (out of 128)")
    ax.set_ylabel("share of the variance (%)")
    ax.set_title("A few directions hold most of the information", loc="left")
    fig.text(0.01, -0.08, "Synthetic keys (toy demo), average of 3 seeds. Not a model result.", fontsize=9, color="#555555")
    save(fig, "f5_pca_energy.png")


# ---------- F6: prefix vs non-prefix reuse ----------
def f6():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11); ax.set_ylim(0, 5.2); ax.axis("off")
    W = 1.05
    def seg(x, y, label, state):
        fc = {"reuse": "#e3f4f1", "redo": "#fde8e2", "part": "#e3f4f1", "q": LIGHT}[state]
        ec = {"reuse": TEAL, "redo": ORANGE, "part": TEAL, "q": NAVY}[state]
        ax.add_patch(Rectangle((x, y), W, 0.62, fc=fc, ec=ec, lw=1.4))
        ax.text(x + W / 2, y + 0.31, label, ha="center", va="center", fontsize=10)
        if state == "part":
            for dx in (0.25, 0.7):
                ax.add_patch(Rectangle((x + dx, y + 0.06), 0.1, 0.5, fc=ORANGE, ec="none"))
    rows = [
        ("Prefix caching", "stored: System · A · B     new prompt: System · B · A",
         [("System", "reuse"), ("B", "redo"), ("A", "redo"), ("Question", "q")],
         "only the matching start is reused"),
        ("Block-Attention", "each passage stored on its own, shifted to its new position",
         [("System", "reuse"), ("B", "reuse"), ("A", "reuse"), ("Question", "q")],
         "needs a fine-tune: 66.1% → 49.9% without one"),
        ("CacheBlend", "reuse every passage, recompute a few tokens to repair the links",
         [("System", "reuse"), ("B", "part"), ("A", "part"), ("Question", "q")],
         "no fine-tune; 2.2 to 3.3× faster first token"),
    ]
    y = 4.05
    for title, sub, segs, note in rows:
        ax.text(0.1, y + 0.72, title, fontsize=11.5, fontweight="bold", color=NAVY)
        ax.text(2.2, y + 0.75, sub, fontsize=9.5, color="#555555")
        x = 0.1
        for lab, st in segs:
            seg(x, y, lab, st); x += W + 0.08
        ax.text(x + 0.25, y + 0.31, note, va="center", fontsize=10, color=INK)
        y -= 1.5
    # legend
    lx = 0.1
    for fc, ec, lab, step in (("#e3f4f1", TEAL, "reused", 1.4), ("#fde8e2", ORANGE, "recomputed", 1.8),
                              (LIGHT, NAVY, "new question, reads everything", 3.4)):
        ax.add_patch(Rectangle((lx, 0.12), 0.32, 0.25, fc=fc, ec=ec, lw=1.3))
        ax.text(lx + 0.4, 0.245, lab, va="center", fontsize=9.5); lx += step
    ax.add_patch(Rectangle((lx, 0.12), 0.1, 0.25, fc=ORANGE, ec="none"))
    ax.text(lx + 0.2, 0.245, "few tokens recomputed", va="center", fontsize=9.5)
    save(fig, "f6_prefix_vs_nonprefix.png")


# ---------- tables ----------
def table_png(name, header, rows, col_w, title=None, note=None, bold_cells=(), group_rows=(), fs=10.5, row_h=0.42):
    n = len(rows)
    W = sum(col_w)
    H = row_h * (n + 1) + (0.5 if title else 0.1) + (0.45 if note else 0.1)
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    top = H - (0.5 if title else 0.1)
    if title:
        ax.text(0.08, H - 0.28, title, fontsize=12, fontweight="bold", color=NAVY, va="center")
    ax.add_patch(Rectangle((0, top - row_h), W, row_h, fc=NAVY, ec="none"))
    x = 0
    for h, w in zip(header, col_w):
        ax.text(x + 0.1, top - row_h / 2, h, color="white", fontsize=fs, fontweight="bold", va="center")
        x += w
    for r, row in enumerate(rows):
        yb = top - row_h * (r + 2)
        if r in group_rows:
            ax.add_patch(Rectangle((0, yb), W, row_h, fc="#dfe7f0", ec="none"))
            ax.text(0.1, yb + row_h / 2, row[0], fontsize=fs - 0.5, fontweight="bold", va="center", color=NAVY)
            continue
        if r % 2 == 1:
            ax.add_patch(Rectangle((0, yb), W, row_h, fc="#f6f8fa", ec="none"))
        x = 0
        for c, (cell, w) in enumerate(zip(row, col_w)):
            b = (r, c) in bold_cells or c == 0
            ax.text(x + 0.1, yb + row_h / 2, cell, fontsize=fs, va="center",
                    fontweight="bold" if b else "normal", color=TEAL if (r, c) in bold_cells else INK)
            x += w
        ax.plot([0, W], [yb, yb], color="#d5dbe1", lw=0.8)
    if note:
        ax.text(0.08, 0.22, note, fontsize=9, color="#555555", va="center")
    save(fig, name)


def t1():
    g = A["cache_GB"]
    t = lambda bw: f"{g/bw:.2f}" if g / bw < 1 else (f"{g/bw:.1f}" if g / bw >= 5 else f"{g/bw:.2f}")
    rows = [["CPU memory over PCIe 5 / PCIe 4", "~50 / ~25 GB/s", f"{t(50)} / {t(25)} s"],
            ["Local NVMe SSD, Gen 5 / Gen 4", "~14 / ~7 GB/s", f"{t(14)} / {t(7)} s"],
            ["Network storage", "5 / 2 / 0.5 GB/s", f"{t(5)} / {t(2)} / {t(0.5)} s"]]
    table_png("t1_tiers.png", ["Shelf", "Typical speed", "Time to load 4.3 GB"], rows, [3.6, 1.8, 2.2],
              title="Where the notebook lives, and how long it takes to fetch",
              note="Llama 3.1 8B, 32,768 tokens, BF16. Recompute on an H100: 1.3 to 2.0 s. Break-even: 2.2 to 3.3 GB/s. My arithmetic.")


def t2(res):
    names = {"plain": "Plain rounding, per token", "rot": "Rotate, then round (last post)",
             "pca_eq": "PCA, same bits for every component", "pca_imp": "PCA, bits by importance (KVTC's idea)"}
    rows = [[names[k]] + [f"{100*np.mean(res['rows'][k][b]):.0f}%" for b in (1, 2, 3, 4)] for k in names]
    table_png("t2_pca_toy.png", ["Method", "16× (1 bit)", "8× (2 bits)", "5.3× (3 bits)", "4× (4 bits)"], rows,
              [3.9, 1.35, 1.35, 1.45, 1.35], title="Toy demo: error in attention scores at the same size",
              bold_cells={(3, 1), (3, 2), (3, 3), (3, 4)},
              note="% of the scores' spread, lower is better; 3 seeds. Synthetic keys, not a model result.")


def t3():
    hdr = ["Runtime", "Recent caches\nin memory", "Saves to disk", "Quantized\nactive cache",
           "Extra compression\nfor stored pages", "Non-prefix\nreuse"]
    rows = [
        ["llama.cpp", "Yes, --cache-ram", "Manual slots; auto disk\ncache just landed", "q8_0 / q4_0", "No", "No"],
        ["Ollama", "While loaded", "No endpoint", "q8_0 / q4_0", "No", "No"],
        ["vLLM + LMCache", "Yes", "CPU and disk tiers", "FP8", "No", "Yes, CacheBlend"],
        ["SGLang", "Yes", "With LMCache", "FP8, NVFP4", "No", "With LMCache"],
        ["TensorRT-LLM\n+ Dynamo", "Yes", "CPU and disk (KVBM)", "FP8, NVFP4", "NVFP4 cold pages", "No"],
        ["KVTC", "n/a", "n/a", "n/a", "Research code only", "n/a"],
    ]
    _wide_table("t3_runtimes.png", hdr, rows, [1.75, 1.55, 2.25, 1.45, 1.85, 1.5],
                title="What can I use today? (December 2026)",
                note="NVFP4 needs a Blackwell GPU. \"Quantized active cache\" = what the model reads while it generates.")


def t4():
    hdr = ["Option", "Stored size\n(BF16 = 100%)", "Quality risk", "What it saves", "Needs", "Where"]
    rows = [
        ["Prompt cache in RAM", "100%", "None", "Recompute, while it fits", "Nothing", "llama.cpp, vLLM, SGLang"],
        ["Save to SSD,\nuncompressed", "100%", "None", "Recompute after\na restart", "Disk space", "llama.cpp, LMCache,\nDynamo"],
        ["NVFP4 cold pages", "~28%", "Low", "Storage and load time", "Blackwell GPU", "TensorRT-LLM"],
        ["KVTC", "~5% (20×)", "Low; some loss on\nsmall reasoning models", "Storage and load time", "One-time PCA\ncalibration", "Research"],
        ["CacheBlend", "100%", "Low", "Recompute for\nreordered passages", "Recompute a\nfew tokens", "LMCache + vLLM"],
        ["Block-Attention", "100%", "None after\nfine-tuning", "Recompute for\nreordered passages", "A fine-tune", "Research"],
    ]
    _wide_table("t4_compare.png", hdr, rows, [1.85, 1.35, 2.1, 1.95, 1.45, 1.95], title="How it compares",
                note="~28% = 0.5625 ÷ 2 bytes per number. Sizes and risks from the sources in the post.")


def _wide_table(name, header, rows, col_w, title, note, fs=9.8):
    # rows with line breaks get extra height
    hs = [0.36 + 0.2 * max(c.count("\n") for c in r) for r in rows]
    hh = 0.36 + 0.2 * max(h.count("\n") for h in header)
    W = sum(col_w); H = 0.5 + hh + sum(hs) + 0.45
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ax.text(0.08, H - 0.28, title, fontsize=12, fontweight="bold", color=NAVY, va="center")
    top = H - 0.5
    ax.add_patch(Rectangle((0, top - hh), W, hh, fc=NAVY, ec="none"))
    x = 0
    for h, w in zip(header, col_w):
        ax.text(x + 0.1, top - hh / 2, h, color="white", fontsize=fs, fontweight="bold", va="center", linespacing=1.2)
        x += w
    y = top - hh
    for r, (row, h) in enumerate(zip(rows, hs)):
        if r % 2 == 1:
            ax.add_patch(Rectangle((0, y - h), W, h, fc="#f6f8fa", ec="none"))
        x = 0
        for c, (cell, w) in enumerate(zip(row, col_w)):
            ax.text(x + 0.1, y - h / 2, cell, fontsize=fs, va="center", linespacing=1.2,
                    fontweight="bold" if c == 0 else "normal", color=INK)
            x += w
        y -= h
        ax.plot([0, W], [y, y], color="#d5dbe1", lw=0.8)
    ax.text(0.08, 0.22, note, fontsize=9, color="#555555", va="center")
    save(fig, name)


if __name__ == "__main__":
    res = pca_toy.run()
    f1(); f2(); f3(); f4(); e1(); f5(res); f6()
    t1(); t2(res); t3(); t4()
