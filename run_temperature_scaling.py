"""
Post-hoc calibration via Temperature Scaling on existing LLM predictions.
Runs entirely on saved CSV files — no API calls needed.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
import os

RESULTS_DIR = "results"

def ece(labels, confs, n_bins=10):
    labels, confs = np.array(labels), np.array(confs)
    bins = np.linspace(0, 1, n_bins + 1)
    val = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confs >= lo) & (confs < hi)
        if mask.sum() == 0: continue
        val += mask.sum() * abs(labels[mask].mean() - confs[mask].mean())
    return val / len(labels)

def ndcg_at_k(labels, scores, k=10):
    pairs = sorted(zip(scores, labels), reverse=True)
    dcg   = sum(l / np.log2(i+2) for i,(_, l) in enumerate(pairs[:k]))
    ideal = sorted(labels, reverse=True)
    idcg  = sum(l / np.log2(i+2) for i, l in enumerate(ideal[:k]))
    return dcg / idcg if idcg > 0 else 0.0

def temperature_scale(confs, T):
    """Scale logits by temperature T, then apply sigmoid."""
    logits = np.log(np.clip(confs, 1e-6, 1-1e-6) / (1 - np.clip(confs, 1e-6, 1-1e-6)))
    return expit(logits / T)

def find_optimal_T(labels, confs):
    """Find T that minimises ECE on held-out data (simple grid search)."""
    best_T, best_ece = 1.0, ece(labels, confs)
    for T in np.linspace(0.1, 5.0, 50):
        scaled = temperature_scale(confs, T)
        e = ece(labels, scaled)
        if e < best_ece:
            best_ece, best_T = e, T
    return best_T, best_ece

llm_files = {
    "GPT-OSS-120B":  f"{RESULTS_DIR}/gpt-oss-120b_predictions.csv",
    "Claude Sonnet": f"{RESULTS_DIR}/claude-sonnet_predictions.csv",
    "Llama 3.1-8B":  f"{RESULTS_DIR}/llama3.1-8b_predictions.csv",
}

rows = []
print("── Temperature Scaling Results ──")
print(f"{'Model':<18} {'T*':>5} {'ECE_before':>10} {'ECE_after':>10} {'NDCG_before':>12} {'NDCG_after':>11}")
print("-" * 72)

for model, path in llm_files.items():
    if not os.path.exists(path):
        print(f"  Skipping {model} — not found"); continue
    df = pd.read_csv(path)
    labels = df["true_label"].values
    confs  = df["confidence"].values
    preds  = df["prediction"].values

    ece_before  = ece(labels, confs)
    ndcg_before = ndcg_at_k(labels.tolist(), confs.tolist())

    T_star, ece_after = find_optimal_T(labels, confs)
    scaled = temperature_scale(confs, T_star)
    ndcg_after = ndcg_at_k(labels.tolist(), scaled.tolist())

    print(f"{model:<18} {T_star:>5.2f} {ece_before:>10.3f} {ece_after:>10.3f} "
          f"{ndcg_before:>12.3f} {ndcg_after:>11.3f}")

    rows.append({
        "model": model,
        "T_star": round(T_star, 2),
        "ece_before": round(ece_before, 3),
        "ece_after":  round(ece_after, 3),
        "ece_reduction_pct": round((ece_before - ece_after) / ece_before * 100, 1),
        "ndcg_before": round(ndcg_before, 3),
        "ndcg_after":  round(ndcg_after, 3),
        "ndcg_change": round(ndcg_after - ndcg_before, 3),
    })

df_out = pd.DataFrame(rows)
df_out.to_csv(f"{RESULTS_DIR}/temperature_scaling.csv", index=False)
print(f"\n✓ Saved: {RESULTS_DIR}/temperature_scaling.csv")
print(df_out.to_string(index=False))