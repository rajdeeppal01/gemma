"""Generate a clean, LinkedIn-ready table + bar chart image of benchmark results."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

plt.rcParams["text.parse_math"] = False

OUT_PATH = Path(__file__).resolve().parent.parent / "assets" / "linkedin_benchmark.png"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Palette (modern dark slate)
BG = "#0F172A"
CARD = "#1E293B"
BORDER = "#334155"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
C_GEMINI = "#60A5FA"     # blue
C_ZERO = "#94A3B8"       # slate gray
C_LORA = "#22C55E"       # bright green (winner)

fig = plt.figure(figsize=(12, 7.2), facecolor=BG)

# Title block
fig.text(0.05, 0.935, "fine tuned gemma 4 e4b vs gemini 3.5 flash lite",
         fontsize=20, fontweight="bold", color=TEXT, family="DejaVu Sans")
fig.text(0.05, 0.895, "ecommerce customer support benchmark  |  starter 10 case suite  |  real measured runs",
         fontsize=11, color=MUTED, family="DejaVu Sans")

# ── TOP: Clean Tabular Card ───────────────────────────────────────────────────
ax_tbl = fig.add_axes([0.05, 0.57, 0.90, 0.28])
ax_tbl.set_facecolor(CARD)
for sp in ax_tbl.spines.values():
    sp.set_edgecolor(BORDER)
    sp.set_linewidth(1.2)
ax_tbl.set_xticks([])
ax_tbl.set_yticks([])

columns = ["model", "stack", "accuracy", "output tokens", "latency p50", "note"]
col_x = [0.025, 0.24, 0.40, 0.56, 0.69, 0.79]

rows = [
    ["gemini 3.5 flash lite", "frontier api", "9 / 10 (90%)", "972", "4.9s", "refunded $320 (>$250)"],
    ["gemma 4 e4b zero shot", "4 bit hf on t4", "9 / 10 (90%)", "1,255", "15.7s", "skipped refund tool"],
    ["gemma 4 e4b + qlora", "4 bit hf on t4", "10 / 10 (100%)", "637", "13.3s", "fixed all, leanest"],
]

# Header row
header_y = 0.82
for x, h in zip(col_x, columns):
    ax_tbl.text(x, header_y, h, fontsize=10.5, fontweight="bold", color=MUTED,
                transform=ax_tbl.transAxes, va="center")
ax_tbl.plot([0.02, 0.98], [0.70, 0.70], color=BORDER, lw=1.0, transform=ax_tbl.transAxes)

row_ys = [0.53, 0.33, 0.13]
for idx, (y, r) in enumerate(zip(row_ys, rows)):
    is_winner = idx == 2
    if is_winner:
        rect = mpatches.FancyBboxPatch(
            (0.012, y - 0.085), 0.976, 0.17,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            facecolor="#14532D", edgecolor=C_LORA, linewidth=1.2, alpha=0.45,
            transform=ax_tbl.transAxes, zorder=1,
        )
        ax_tbl.add_patch(rect)
    for c_idx, (x, val) in enumerate(zip(col_x, r)):
        color = C_LORA if (is_winner and c_idx in (0, 2, 3)) else TEXT
        if c_idx == 5:
            color = "#86EFAC" if is_winner else ("#FCA5A5" if idx == 0 else MUTED)
        weight = "bold" if (is_winner and c_idx in (0, 2, 3)) else "normal"
        fs = 10.5 if c_idx < 5 else 9.0
        ax_tbl.text(x, y, val, fontsize=fs, fontweight=weight, color=color,
                    transform=ax_tbl.transAxes, va="center", zorder=2)

# ── BOTTOM: 3 Side-by-Side Metric Charts ──────────────────────────────────────
labels = ["gemini 3.5\nflash lite", "gemma 4\nzero shot", "gemma 4\n+ qlora"]
colors = [C_GEMINI, C_ZERO, C_LORA]
x = np.arange(len(labels))

panels = [
    ("accuracy  (higher is better)", [90, 90, 100], [0, 125], lambda v: f"{v}%", ""),
    ("output tokens  (lower is better)", [972, 1255, 637], [0, 1820], lambda v: f"{v:,}", "−49% vs zero shot\n−34% vs gemini"),
    ("latency p50  (lower is better)", [4.9, 15.7, 13.3], [0, 23.0], lambda v: f"{v:.1f}s", "next: vllm prefix\ncaching on 24gb gpu"),
]

positions = [
    [0.05, 0.13, 0.275, 0.37],
    [0.362, 0.13, 0.275, 0.37],
    [0.675, 0.13, 0.275, 0.37],
]

for pos, (title, vals, ylim, fmt, badge) in zip(positions, panels):
    ax = fig.add_axes(pos)
    ax.set_facecolor(CARD)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_edgecolor(BORDER)

    bars = ax.bar(x, vals, color=colors, width=0.58, edgecolor="none", zorder=3)
    ax.set_ylim(*ylim)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=TEXT, fontsize=9)
    ax.tick_params(axis="y", colors=MUTED, labelsize=8.5)
    ax.grid(axis="y", color=BORDER, linestyle="--", linewidth=0.6, alpha=0.6, zorder=0)
    ax.set_title(title, color=TEXT, fontsize=10.5, fontweight="bold", pad=10)

    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + (ylim[1] * 0.025),
            fmt(v),
            ha="center", va="bottom", color=TEXT, fontsize=10, fontweight="bold",
        )

    if badge:
        badge_color = C_LORA if "49%" in badge else MUTED
        ax.text(
            0.96, 0.94, badge,
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8.2, color=badge_color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor=badge_color, lw=0.9),
        )

# Footer note
fig.text(
    0.05, 0.035,
    "note: on harder unseen ood cases gemini dropped to 12/16 (auto refunded $250.01)  |  code: github.com/rajdeeppal01/gemma",
    fontsize=9.5, color=MUTED,
)

plt.savefig(OUT_PATH, dpi=150, facecolor=BG)
print(f"Saved chart to {OUT_PATH}")
