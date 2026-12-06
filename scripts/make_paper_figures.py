"""Figures for the final report (paper/figures/*.pdf), all from saved raw results.

  python scripts/make_paper_figures.py
"""
import collections
import json
import re
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
C_ADAM, C_ADAM100, C_XL = "#9aa5b1", "#4c6a8a", "#d1495b"
# Method name, shared with the paper and slides (paper/toolname.tex).
TOOL = re.search(r"\\newcommand\{\\toolname\}\{([^}]*)\}", (ROOT / "paper" / "toolname.tex").read_text()).group(1)

NETS = [  # (label, piece_compare tag)
    ("MNIST 256x2", "run10_mnist_256x2"), ("MNIST 256x4", "run10_mnist_256x4_alpha_30"),
    ("MNIST 256x6", "run10_mnist_256x6_alpha_wide"), ("CORA MNIST", "run11_cora_mnist-set"),
    ("ReLUSplitter 4L", "run11_relusplitter_4layer"), ("ReLUSplitter 5L", "run11_relusplitter_model_1_1"),
    ("oval21 base", "run10_oval21_base"), ("oval21 wide", "run10_oval21_wide"), ("oval21 deep", "run10_oval21_deep"),
    ("CORA CIFAR10", "run11_cora_cifar10-set"),
]


def pieces(tag):
    return json.load(open(RAW / f"piece_compare_{tag}.json"))["rows"]


def piece_stats():
    out = []
    for label, tag in NETS:
        R = pieces(tag)
        n = len(R)
        cl = {m: sum(r[m]["closed"] for r in R) for m in ("adam_abcrown", "adam_abcrown_it100_nopat", "xlevel_f32")}
        head = st.median(r["adam_abcrown_it100_nopat"]["best_g"] - r["adam_abcrown"]["best_g"] for r in R)
        out.append(dict(label=label, n=n, closed=cl, headroom=head))
    return out


def fig_pieces(S):
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    x = np.arange(len(S))
    w = 0.27
    for k, (m, c, lab) in enumerate((("adam_abcrown", C_ADAM, "Adam, 20 it (verifier default)"),
                                      ("adam_abcrown_it100_nopat", C_ADAM100, "Adam, 100 it, no early stop"),
                                      ("xlevel_f32", C_XL, f"{TOOL}, 20 it (ours)"))):
        ax.bar(x + (k - 1) * w, [s["closed"][m] / s["n"] for s in S], w, color=c, label=lab)
    ax.set_xticks(x, [s["label"] for s in S], rotation=25, ha="right")
    ax.set_ylabel("fraction of subdomains closed")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=3, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "pieces_closed.pdf")
    plt.close(fig)


def fig_headroom(S):
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    for s in S:
        h = max(s["headroom"], 1e-7)
        r = (s["closed"]["xlevel_f32"] + 1) / (s["closed"]["adam_abcrown"] + 1)
        ax.scatter(h, r, color=C_XL if r > 1.5 else C_ADAM100, s=22, zorder=3)
        if h > 1e-3 or r < 0.7:
            ax.annotate(s["label"], (h, r), fontsize=6.5, xytext=(3, 2), textcoords="offset points")
    ax.annotate("oval21 (3 nets),\nReLUSplitter (2 nets)", (1.5e-5, 1.25), fontsize=6.5, xytext=(-4, 14),
                textcoords="offset points")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhline(1, color="0.6", lw=0.8, ls="--")
    ax.set_xlabel("Adam headroom: median bound gain\nof 100 it over 20 it")
    ax.set_ylabel(f"{TOOL} closed / Adam closed")
    fig.tight_layout()
    fig.savefig(OUT / "headroom.pdf")
    plt.close(fig)


def load_jsonl(tag):
    by = collections.defaultdict(dict)
    for line in open(RAW / f"gpubab_{tag}.jsonl"):
        r = json.loads(line)
        by[r["method"]][r["instance"]] = r
    return by


def fig_cactus():
    """Two panels, each from a single run (methods interleaved per instance, same machine state)."""
    v8 = load_jsonl("gpu_e2e_v8_alpha_interm")
    v10 = load_jsonl("gpu_e2e_v10_adam_iters")
    panels = [("(a) verifier presets (run 8)",
               [("Adam, NeuralSAT preset", v8["badam_neuralsat_cg"], C_ADAM, ":"),
                ("Adam, abcrown preset", v8["badam_abcrown_mnistfc_cg"], C_ADAM, "-"),
                (f"{TOOL} (ours)", v8["bxlevel_best_m10_f32_lines_cg"], C_XL, "-")]),
              ("(b) more Adam iterations (run 10)",
               [("Adam, 50 it", v10["badam_abcrown_mnistfc_it50_cg"], C_ADAM, "-"),
                ("Adam, 100 it, no early stop", v10["badam_abcrown_mnistfc_it100_nopat_cg"], C_ADAM100, "-"),
                (f"{TOOL} (ours)", v10["bxlevel_best_m10_f32_lines_cg"], C_XL, "-")])]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for ax, (title, series) in zip(axs, panels):
        for lab, d, c, ls in series:
            ts = sorted(r["time"] for r in d.values() if r["result"] in ("verified", "falsified"))
            ax.step([0] + ts + [60], list(range(len(ts) + 1)) + [len(ts)], where="post", color=c, ls=ls, label=lab)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(0, 60)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("time limit per instance (s)")
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    axs[0].set_ylabel("instances solved (of 54)")
    fig.tight_layout()
    fig.savefig(OUT / "cactus_mnist256x2.pdf")
    plt.close(fig)


def fig_depth():
    rows = [("0-3", 8, 8, 8), ("4-7", 31, 22, 31), ("8-11", 55, 20, 53), ("12+", 9, 6, 8)]  # adam_gap_vs_depth table
    fig, ax = plt.subplots(figsize=(3.0, 2.3))
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [a / n for _, n, a, _ in rows], 0.4, color=C_ADAM, label="Adam")
    ax.bar(x + 0.2, [b / n for _, n, _, b in rows], 0.4, color=C_XL, label=TOOL)
    ax.set_xticks(x, [f"{r[0]}\n(n={r[1]})" for r in rows])
    ax.set_xlabel("number of splits in the subdomain")
    ax.set_ylabel("closable subdomains closed")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "depth.pdf")
    plt.close(fig)


def fig_level():
    """1-D sketch of one xlevel step: two cuts, their minimum (the model), the level, the projection."""
    b = np.linspace(0, 4, 400)
    g = -0.7 + 1.0 * b - 0.25 * b ** 2
    cuts = [(0.3, 1.0 - 0.5 * 0.3), (3.6, 1.0 - 0.5 * 3.6)]  # (point, slope) of two supergradient cuts
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    model = np.minimum.reduce([np.interp(p, b, g) + s * (b - p) for p, s in cuts])
    ax.plot(b, model, color=C_ADAM100, lw=1.0, ls="--", label="cut model (min of cuts)")
    ax.plot(b, g, color="k", lw=1.6, label=r"bound $g(\beta)$")
    for p, _ in cuts:
        ax.plot(p, np.interp(p, b, g), "o", color=C_ADAM100, ms=4)
    ax.axhline(0, color="0.4", lw=0.8)
    ax.text(0.02, 0.02, r"$\tau=0$", va="bottom", fontsize=8)
    t = 0.15
    ax.axhline(t, color=C_XL, lw=0.9, ls=":")
    ax.text(0.02, t + 0.02, "level $t$", va="bottom", fontsize=8, color=C_XL)
    lo = 0.3 + (t - np.interp(0.3, b, g)) / cuts[0][1]  # model >= t on [lo, hi]; project the best point onto it
    ax.annotate("", xy=(lo, t), xytext=(0.3, np.interp(0.3, b, g)),
                arrowprops=dict(arrowstyle="->", color=C_XL, lw=1.2))
    ax.plot(lo, t, "o", color=C_XL, ms=4)
    ax.text(lo + 0.1, t - 0.15, "next iterate", fontsize=7, color=C_XL)
    ax.set_ylim(-1.1, 0.9)
    ax.set_xlabel(r"$\beta$")
    ax.set_yticks([])
    ax.legend(frameon=False, loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "level_sketch.pdf")
    plt.close(fig)


if __name__ == "__main__":
    S = piece_stats()
    for s in S:
        print(s)
    fig_pieces(S)
    fig_headroom(S)
    fig_cactus()

    fig_level()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
