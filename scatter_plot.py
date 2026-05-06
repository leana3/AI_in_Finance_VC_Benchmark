"""
YCBatch — Scatter plot ECE vs NDCG@10
Saves in the current directory (figures/)
Run: python scatter_plot.py
"""
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

# Save in current directory under figures/
os.makedirs("figures", exist_ok=True)
OUTPUT_PDF = "figures/fig5_tradeoff_scatter.pdf"
OUTPUT_PNG = "figures/fig5_tradeoff_scatter.png"

fig, ax = plt.subplots(figsize=(7, 5.5))

models = {
    "Log. Regression":   {"ece": 0.238, "ndcg": 0.149, "group": "ml",     "marker": "s"},
    "Random Forest":     {"ece": 0.020, "ndcg": 0.208, "group": "ml",     "marker": "s"},
    "XGBoost":           {"ece": 0.105, "ndcg": 0.085, "group": "ml",     "marker": "s"},
    "GPT-OSS-120B":      {"ece": 0.597, "ndcg": 0.469, "group": "llm",    "marker": "o"},
    "Claude Sonnet":     {"ece": 0.607, "ndcg": 0.727, "group": "llm",    "marker": "o"},
    "Llama 3.1-8B":      {"ece": 0.379, "ndcg": 0.801, "group": "llm",    "marker": "o"},
    "GPT* (T=5.0)":      {"ece": 0.458, "ndcg": 0.469, "group": "scaled", "marker": "^"},
    "Claude* (T=5.0)":   {"ece": 0.462, "ndcg": 0.727, "group": "scaled", "marker": "^"},
    "Llama* (T=0.2)":    {"ece": 0.255, "ndcg": 0.801, "group": "scaled", "marker": "^"},
    "Random":            {"ece": 0.429, "ndcg": 0.234, "group": "base",   "marker": "D"},
    "Majority Class":    {"ece": 0.177, "ndcg": 0.000, "group": "base",   "marker": "D"},
}

colors  = {"ml": "#2980B9", "llm": "#E67E22", "scaled": "#27AE60", "base": "#95A5A6"}
labels_g = {
    "ml":     "Classical ML (N=500)",
    "llm":    "LLMs zero-shot",
    "scaled": "LLMs + Temp. Scaling",
    "base":   "Baselines",
}

# Arrows: LLM -> scaled version
arrow_pairs = [
    ("GPT-OSS-120B",  "GPT* (T=5.0)"),
    ("Claude Sonnet", "Claude* (T=5.0)"),
    ("Llama 3.1-8B",  "Llama* (T=0.2)"),
]
for a, b in arrow_pairs:
    x1, y1 = models[a]["ece"], models[a]["ndcg"]
    x2, y2 = models[b]["ece"], models[b]["ndcg"]
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color="#27AE60",
                                lw=1.8, linestyle="dashed"))

# Quadrant shading
ax.axvline(x=0.35, color="gray", linestyle=":", alpha=0.4, linewidth=1)
ax.axhline(y=0.35, color="gray", linestyle=":", alpha=0.4, linewidth=1)
ax.fill_between([0, 0.35],    [0.35, 0.35], [1.05, 1.05], alpha=0.06, color="green")
ax.fill_between([0.35, 0.75], [0,    0],    [0.35, 0.35], alpha=0.06, color="#2980B9")
ax.text(0.04, 0.95, "Ideal\n(calibrated + ranking)", fontsize=7.5,
        color="green", style="italic", alpha=0.75)
ax.text(0.36, 0.03, "ML zone\n(calibrated, poor ranking)", fontsize=7.5,
        color="#2980B9", style="italic", alpha=0.75)
ax.text(0.36, 0.55, "LLM zone\n(good ranking, overconfident)", fontsize=7.5,
        color="#E67E22", style="italic", alpha=0.75)

# Plot all points
offsets = {
    "Random Forest":   ( 0.012, -0.055),
    "Log. Regression": ( 0.012,  0.020),
    "XGBoost":         ( 0.012,  0.020),
    "GPT-OSS-120B":    ( 0.012, -0.055),
    "Claude Sonnet":   ( 0.012,  0.020),
    "Llama 3.1-8B":    (-0.235,  0.020),
    "Random":          ( 0.012,  0.020),
    "Majority Class":  ( 0.012,  0.020),
}

for name, d in models.items():
    color = colors[d["group"]]
    size  = 130 if d["group"] in ("llm", "ml") else 70
    alpha = 0.95 if d["group"] != "scaled" else 0.75
    ax.scatter(d["ece"], d["ndcg"], c=color, s=size, marker=d["marker"],
               zorder=5, alpha=alpha, linewidths=0.9)
    if d["group"] != "scaled" and name in offsets:
        ox, oy = offsets[name]
        ax.annotate(name, (d["ece"], d["ndcg"]),
                    xytext=(d["ece"] + ox, d["ndcg"] + oy),
                    fontsize=8, color=color, fontweight="bold")

# ECE reduction % labels on arrows
for llm, sc, label in [
    ("GPT-OSS-120B",  "GPT* (T=5.0)",   "-23%"),
    ("Claude Sonnet", "Claude* (T=5.0)", "-24%"),
    ("Llama 3.1-8B",  "Llama* (T=0.2)", "-33%"),
]:
    mx = (models[llm]["ece"] + models[sc]["ece"]) / 2
    my = models[llm]["ndcg"] + 0.032
    ax.text(mx, my, label, fontsize=7.5, color="#27AE60",
            ha="center", fontweight="bold")

# Legend
handles = [mpatches.Patch(color=colors[g], label=labels_g[g])
           for g in ("ml", "llm", "scaled", "base")]
ax.legend(handles=handles, loc="upper left", fontsize=8.5, framealpha=0.92)

ax.set_xlabel("Expected Calibration Error (ECE)  [lower = better]", fontsize=10.5)
ax.set_ylabel("NDCG@10  [higher = better]", fontsize=10.5)
ax.set_title(
    "Calibration-Ranking Trade-off in YCBatch\n"
    "Arrows: temperature scaling (NDCG preserved, ECE -23 to -33%)",
    fontsize=10.5, fontweight="bold"
)
ax.set_xlim(-0.02, 0.76)
ax.set_ylim(-0.06, 1.06)
ax.grid(True, alpha=0.22, linestyle=":")

plt.tight_layout()
plt.savefig(OUTPUT_PDF, bbox_inches="tight", dpi=200, facecolor="white")
plt.savefig(OUTPUT_PNG, bbox_inches="tight", dpi=200, facecolor="white")
print(f"Saved: {OUTPUT_PDF}")
print(f"Saved: {OUTPUT_PNG}")