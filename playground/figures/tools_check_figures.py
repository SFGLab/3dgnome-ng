"""Figures of the check of the tools comparison of 2026-12-17.

    python playground/figures/tools_check_figures.py [TABLES] [OUT]

Reads the tables of `data/figures/hicrep-2026-12-17/` and writes four figures to
`design/figures/tools-check-2026-12-17/`:

- `tools_hicrep.png`: the SCC of the hicrep package, h 5 at 25 kb, of the pooled map of each tool per run, against
  Hi-C half b and Micro-C, raw and balanced.
- `anchor_classes.png`: the cells of chr1 0 to 60 Mb by the loops and anchors at their two bins, as the mean of a class
  over the mean of its diagonal, for the maps and the tools.
- `node_trace.png`: the anchor pairs without a loop and the SCC against balanced Micro-C per run of 5 Mb, for the arms
  of the trace.
- `overlap_stages.png`: the overlaps of the chain at the start of the smooth stage, at its end and after the
  relaxation, on chr1 20 to 25 Mb of GM12878.
- `both_keys.png`: the change of the SCC per run with `background_draw` and `coil_clear`, on the uniform config and on
  the loops alone, by the size of the run.
- `microc_loops.png`: the share of the Micro-C loops of chr1 0 to 60 Mb that each tool and arm places, above the share
  of moved loops.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/figures/hicrep-2026-12-17"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "design/figures/tools-check-2026-12-17"
NG = "3D-GNOME\u1d3a\u1d33"

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TOOL_COLOR = {"cudammc": VIOLET, "multimm_md": ORANGE, "loops": AQUA, "ours": BLUE}
TOOL_NAME = {"cudammc": "cudaMMC", "multimm_md": "MultiMM", "loops": f"{NG}, loops only", "ours": NG}

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def strip(
    ax: plt.Axes, groups: list[np.ndarray], colors: list[str], labels: list[str], seed: int = 0, rotation: int = 0
) -> None:
    """Draws the runs of each group as dots with a short bar at their mean."""
    rng = np.random.default_rng(seed)
    for k, (v, c) in enumerate(zip(groups, colors, strict=True)):
        x = k + rng.uniform(-0.16, 0.16, len(v))
        ax.scatter(x, v, s=16, color=c, edgecolor="white", linewidth=0.6, zorder=3)
        ax.plot([k - 0.28, k + 0.28], [np.mean(v)] * 2, color=INK, linewidth=2, zorder=4, solid_capstyle="round")
    ax.set_xticks(range(len(groups)), labels, rotation=rotation, ha="right" if rotation else "center")
    ax.set_xlim(-0.6, len(groups) - 0.4)


def tools_hicrep() -> None:
    d = pd.read_csv(TABLES / "score_all5.tsv", sep="\t")
    d = d[d.res == 25000]
    panels = [
        ("hic", "raw", "Hi-C half b, raw counts"),
        ("hic", "balanced", "Hi-C half b, balanced"),
        ("microc", "raw", "Micro-C, raw counts"),
        ("microc", "balanced", "Micro-C, balanced"),
    ]
    order = ["cudammc", "multimm_md", "loops", "ours"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, (ref, counts, title) in zip(axes, panels, strict=True):
        g = d[(d.ref == ref) & (d.counts == counts)]
        groups = [g[g.arm == a].hicrep_h5.to_numpy() for a in order]
        strip(ax, groups, [TOOL_COLOR[a] for a in order], [TOOL_NAME[a] for a in order], rotation=30)
        n = len(groups[0])
        ax.set_title(f"{title}\n{n} runs", color=INK, fontsize=9)
        ax.axhline(0, color=INK2, linewidth=0.8)
    axes[0].set_ylabel("SCC of hicrep, h 5, 25 kb")
    fig.suptitle(
        "Agreement of the pooled ensembles with maps no tool read. Dots are runs, bars are means.",
        y=1.08,
        x=0.01,
        ha="left",
        color=INK,
        fontsize=10,
    )
    fig.savefig(OUT / "tools_hicrep.png")
    plt.close(fig)


def anchor_classes() -> None:
    d = pd.read_csv(TABLES / "class_table.tsv", sep="\t")
    sources = [
        "ChIA-PET singletons",
        "Hi-C half b, balanced",
        "Micro-C, balanced",
        "3D-GNOME NG",
        "3D-GNOME NG, loops only",
        "3D-GNOME NG, loops at contact",
        "MultiMM",
        "cudaMMC",
    ]
    shown = {s: s.replace("3D-GNOME NG", NG) for s in sources}
    color = {
        "ChIA-PET singletons": INK2,
        "Hi-C half b, balanced": INK,
        "Micro-C, balanced": INK,
        "3D-GNOME NG": BLUE,
        "3D-GNOME NG, loops only": AQUA,
        "3D-GNOME NG, loops at contact": BLUE,
        "MultiMM": ORANGE,
        "cudaMMC": VIOLET,
    }
    marker = {"GM12878": "o", "H1ESC": "s", "HFFC6": "^"}
    classes = ["loop", "anchors without a loop", "no anchor"]
    titles = ["Cells of a CTCF loop", "Cells of two anchors without a loop", "Cells without an anchor"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    y = np.arange(len(sources))[::-1]
    for ax, cls, title in zip(axes, classes, titles, strict=True):
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", visible=False)
        ax.axvline(1.0, color=INK2, linewidth=0.8, linestyle="--")
        for yy, src in zip(y, sources, strict=True):
            for cell, mk in marker.items():
                v = d[(d.source == src) & (d.cells == cls) & (d.cell == cell)].enrichment
                if v.empty:
                    continue
                val = max(float(v.iloc[0]), 0.02)
                ax.scatter(val, yy, marker=mk, s=26, color=color[src], edgecolor="white", linewidth=0.6, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(0.02, 40)
        ax.set_title(title, color=INK, fontsize=9)
        ax.set_xlabel("mean over the mean of the diagonal")
        ax.axhline(4.5, color=GRID, linewidth=1)
    axes[0].set_yticks(y, [shown[s] for s in sources])
    handles = [
        plt.Line2D([], [], marker=m, linestyle="", color=INK2, markersize=5, label=c) for c, m in marker.items()
    ]
    axes[2].legend(handles=handles, frameon=False, loc="lower right", fontsize=8)
    fig.suptitle(
        "chr1 0 to 60 Mb at 25 kb, pairs 50 kb to 5 Mb apart. A value of 1 is the mean at the separation."
        " A value of 0 is drawn at 0.02.",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=10,
    )
    fig.savefig(OUT / "anchor_classes.png")
    plt.close(fig)


def node_trace() -> None:
    five = pd.read_csv(TABLES / "node_readout_5.tsv", sep="\t")
    twenty_path = TABLES / "node_readout_20.tsv"
    twenty = pd.read_csv(twenty_path, sep="\t") if twenty_path.exists() else pd.DataFrame()
    arms5 = [("cpu", "control"), ("r1", "excluded volume\nat 1 bead"), ("bg0", "no background\nspring"), ("draw", "drawn targets")]
    arms20 = [
        ("cpu20", "control"),
        ("draw20", "drawn targets"),
        ("clear20", "clear start"),
        ("cleardraw20", "clear start,\ndrawn targets"),
    ]
    arms20 = [a for a in arms20 if not twenty.empty and a[0] in set(twenty.arm)]
    fig, axes = plt.subplots(
        2, 2, figsize=(14, 6.4), gridspec_kw={"width_ratios": [len(arms5), max(len(arms20), 1)]}
    )
    for col, (table, arms, n) in enumerate(((five, arms5, 5), (twenty, arms20, 20))):
        for row, (key, label) in enumerate(
            (("anchors", "anchor pairs without a loop,\nmean over the diagonal"), ("hicrep_microc", "SCC of hicrep against\nbalanced Micro-C, 25 kb"))
        ):
            ax = axes[row, col]
            if not arms:
                ax.set_visible(False)
                continue
            groups = [table[table.arm == a].sort_values(["cell", "region"])[key].to_numpy() for a, _ in arms]
            for k in range(len(groups[0])):
                ax.plot(range(len(groups)), [g[k] for g in groups], color=GRID, linewidth=0.8, zorder=1)
            strip(ax, groups, [BLUE] * len(groups), [lab for _, lab in arms], seed=row)
            if key == "anchors":
                ax.axhspan(0.95, 1.05, color="#efefef", zorder=0)
                ax.text(len(groups) - 0.45, 1.0, "maps", color=INK2, va="center", ha="right", fontsize=8)
            if row == 0:
                ax.set_title(f"nine runs of 5 Mb, {n} structures", color=INK, fontsize=9)
                ax.set_xticklabels([])
            if col == 0:
                ax.set_ylabel(label)
    fig.suptitle(
        "Trace of the anchor pairs without a loop. Grey lines join the arms of one run.",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=10,
    )
    fig.savefig(OUT / "node_trace.png")
    plt.close(fig)


def overlap_stages() -> None:
    d = pd.read_csv(TABLES / "overlap_stages_gm12878_chr1_20_25.tsv", sep="\t")
    stages = ["start of the smooth stage", "end of the smooth stage", "end of the relaxation"]
    arms = [("coil start", INK2, "-"), ("coil start, drawn targets", INK2, "--"), ("clear start", BLUE, "-"), ("clear start, drawn targets", BLUE, "--")]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for arm, c, ls in arms:
        v = [float(d[(d.arm == arm) & (d.stage == s)].overlaps_per_1000.iloc[0]) for s in stages]
        ax.plot(range(3), v, color=c, linestyle=ls, linewidth=2, marker="o", markersize=5)
        ax.text(2.08, v[-1], f"{arm}, {v[-1]:.0f}" if v[-1] >= 10 else f"{arm}, {v[-1]:.1f}", color=INK, va="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(range(3), ["start of the\nsmooth stage", "end of the\nsmooth stage", "end of the\nrelaxation"])
    ax.set_xlim(-0.2, 3.3)
    ax.set_ylabel("overlapping bead pairs per 1,000 beads")
    ax.set_title(
        "Overlaps of the chain by stage, GM12878 chr1 20 to 25 Mb, four structures",
        loc="left",
        color=INK,
        fontsize=10,
    )
    fig.savefig(OUT / "overlap_stages.png")
    plt.close(fig)


def both_keys() -> None:
    d = pd.read_csv(TABLES / "score_all7.tsv", sep="\t")
    d = d[d.res == 25000]
    panels = [
        ("hic", "raw", "Hi-C half b, raw counts"),
        ("hic", "balanced", "Hi-C half b, balanced"),
        ("microc", "raw", "Micro-C, raw counts"),
        ("microc", "balanced", "Micro-C, balanced"),
    ]
    pairs = [("dc", "ours", f"{NG}"), ("loopsdc", "loops", f"{NG}, loops only")]
    marker = {"tools": ("o", "5 Mb, 5 structures"), "tools20": ("s", "20 Mb, 5 structures"), "toolpage60": ("^", "60 Mb, 10 structures")}
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (ref, counts, title) in zip(axes, panels, strict=True):
        g = d[(d.ref == ref) & (d.counts == counts)]
        p = g.pivot_table(index=["step", "cell", "region"], columns="arm", values="hicrep_h5")
        for k, (new, old, _label) in enumerate(pairs):
            x = (p[new] - p[old]).dropna()
            for step, (mk, _) in marker.items():
                v = x[x.index.get_level_values("step") == step]
                ax.scatter(k + rng.uniform(-0.16, 0.16, len(v)), v, marker=mk, s=22, color=[BLUE, AQUA][k], edgecolor="white", linewidth=0.6, zorder=3)
            ax.plot([k - 0.28, k + 0.28], [x.mean()] * 2, color=INK, linewidth=2, zorder=4, solid_capstyle="round")
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_xticks(range(len(pairs)), [lab for _, _, lab in pairs], rotation=20, ha="right")
        ax.set_xlim(-0.6, len(pairs) - 0.4)
        ax.set_title(title, color=INK, fontsize=9)
    axes[0].set_ylabel("change of the SCC with both keys")
    handles = [plt.Line2D([], [], marker=m, linestyle="", color=INK2, markersize=5, label=lab) for m, lab in marker.values()]
    axes[3].legend(handles=handles, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle(
        "background_draw with coil_clear against the same config without them, per run of the tools comparison."
        " Bars are means.",
        y=1.04,
        x=0.01,
        ha="left",
        color=INK,
        fontsize=10,
    )
    fig.savefig(OUT / "both_keys.png")
    plt.close(fig)


def microc_loops() -> None:
    d = pd.read_csv(TABLES / "microc_loops_placed.tsv", sep="\t")
    sources = [
        "cudaMMC",
        "MultiMM",
        "3D-GNOME NG",
        "3D-GNOME NG, both keys",
        "3D-GNOME NG, loops only",
        "3D-GNOME NG, loops only, both keys",
    ]
    color = {"cudaMMC": VIOLET, "MultiMM": ORANGE}
    marker = {"GM12878": "o", "H1ESC": "s", "HFFC6": "^"}
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for k, src in enumerate(sources):
        c = color.get(src, AQUA if "loops only" in src else BLUE)
        v = d[d.source == src]
        for cell, mk in marker.items():
            val = float(v[v.cell == cell].above_moved.iloc[0])
            ax.scatter(k + {"GM12878": -0.15, "H1ESC": 0.0, "HFFC6": 0.15}[cell], val, marker=mk, s=34, color=c, edgecolor="white", linewidth=0.6, zorder=3)
        ax.plot([k - 0.28, k + 0.28], [v.above_moved.mean()] * 2, color=INK, linewidth=2, zorder=4, solid_capstyle="round")
    ax.set_xticks(range(len(sources)), [s.replace("3D-GNOME NG", NG) for s in sources], rotation=20, ha="right")
    ax.set_ylabel("Micro-C loops placed,\nabove the share of moved loops")
    ax.set_ylim(0, 0.7)
    handles = [plt.Line2D([], [], marker=m, linestyle="", color=INK2, markersize=5, label=c) for c, m in marker.items()]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left")
    ax.set_title(
        "Loops called on Micro-C of chr1 0 to 60 Mb, a loop placed when its ends are at 0.8 of the distance at its"
        " separation or closer",
        loc="left",
        color=INK,
        fontsize=9,
    )
    fig.savefig(OUT / "microc_loops.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tools_hicrep()
    anchor_classes()
    node_trace()
    overlap_stages()
    both_keys()
    microc_loops()
    print(f"figures in {OUT}")
