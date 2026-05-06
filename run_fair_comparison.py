"""
YCBatch — Fair Comparison Script
=================================
Evaluates classical ML baselines on the SAME 500-startup subset
as LLMs (random_state=42), eliminating the evaluation asymmetry.

Also adds:
- Statistical significance markers
- Chronological split contamination check

Run:
    pip install scikit-learn xgboost scipy pandas numpy
    python run_fair_comparison.py

Output: results/fair_comparison.csv
        results/chronological_split.csv
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss

RANDOM_SEED = 42
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── METRICS ───────────────────────────────────────────────────────────────────

def ndcg_at_k(labels, scores, k=10):
    pairs = sorted(zip(scores, labels), reverse=True)
    dcg   = sum(l / np.log2(i + 2) for i, (_, l) in enumerate(pairs[:k]))
    ideal = sorted(labels, reverse=True)
    idcg  = sum(l / np.log2(i + 2) for i, l in enumerate(ideal[:k]))
    return dcg / idcg if idcg > 0 else 0.0

def precision_at_k(labels, scores, k=10):
    ranked = [l for _, l in sorted(zip(scores, labels), reverse=True)]
    return sum(ranked[:k]) / k

def ece(labels, confs, n_bins=10):
    labels = np.array(labels)
    confs  = np.array(confs)
    bins   = np.linspace(0, 1, n_bins + 1)
    val    = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confs >= lo) & (confs < hi)
        if mask.sum() == 0:
            continue
        val += mask.sum() * abs(labels[mask].mean() - confs[mask].mean())
    return val / len(labels)

def compute_metrics(labels, preds, scores):
    labels = np.array(labels)
    preds  = np.array(preds)
    scores = np.array(scores)
    return {
        "accuracy":     float((preds == labels).mean()),
        "auroc":        float(roc_auc_score(labels, scores)) if len(np.unique(labels)) > 1 else 0.5,
        "brier":        float(brier_score_loss(labels, scores)),
        "ndcg@10":      float(ndcg_at_k(labels.tolist(), scores.tolist())),
        "precision@10": float(precision_at_k(labels.tolist(), scores.tolist())),
        "ece":          float(ece(labels.tolist(), scores.tolist())),
    }

def bootstrap_ci(labels, preds, scores, n=1000, seed=RANDOM_SEED):
    rng = np.random.RandomState(seed)
    accs, aurocs, ndcgs = [], [], []
    for _ in range(n):
        idx = rng.choice(len(labels), len(labels), replace=True)
        l, p, s = labels[idx], preds[idx], scores[idx]
        if len(np.unique(l)) < 2:
            continue
        accs.append((p == l).mean())
        aurocs.append(roc_auc_score(l, s))
        ndcgs.append(ndcg_at_k(l.tolist(), s.tolist()))
    return {
        "acc_ci":   f"[{np.percentile(accs,2.5):.3f}, {np.percentile(accs,97.5):.3f}]",
        "auroc_ci": f"[{np.percentile(aurocs,2.5):.3f}, {np.percentile(aurocs,97.5):.3f}]",
        "ndcg_ci":  f"[{np.percentile(ndcgs,2.5):.3f}, {np.percentile(ndcgs,97.5):.3f}]",
    }

def mcnemar_p(preds_a, preds_b, labels):
    a_right = (np.array(preds_a) == np.array(labels))
    b_right = (np.array(preds_b) == np.array(labels))
    b01 = ((~a_right) & b_right).sum()
    b10 = (a_right & (~b_right)).sum()
    if b01 + b10 == 0:
        return 1.0
    chi2 = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
    return float(1 - stats.chi2.cdf(chi2, df=1))

# ── LOAD DATA ─────────────────────────────────────────────────────────────────

df_full = pd.read_csv("ycbatch_dataset.csv")
df_500  = df_full.sample(500, random_state=RANDOM_SEED).reset_index(drop=True)

for df in [df_full, df_500]:
    df["text"] = (df["name"].fillna("") + " " +
                  df["description"].fillna("") + " " +
                  df["industry"].fillna("") + " " +
                  df["tags"].fillna("") + " " +
                  df["country"].fillna(""))

print(f"Full dataset: {len(df_full)} startups")
print(f"500-subset:   {len(df_500)} startups (positive: {df_500['top_performer'].mean():.1%})")

# ── ML MODELS ─────────────────────────────────────────────────────────────────

models = {
    "logistic_regression": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ("clf",   LogisticRegression(max_iter=1000, random_state=RANDOM_SEED,
                                     class_weight="balanced"))
    ]),
    "random_forest": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000)),
        ("clf",   RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED,
                                          class_weight="balanced"))
    ]),
}

try:
    from xgboost import XGBClassifier
    pos = df_500["top_performer"].sum()
    neg = len(df_500) - pos
    models["xgboost"] = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000)),
        ("clf",   XGBClassifier(n_estimators=200, random_state=RANDOM_SEED,
                                 scale_pos_weight=neg/pos,
                                 eval_metric="logloss", verbosity=0))
    ])
except ImportError:
    print("XGBoost not installed, skipping.")

# ── EVALUATE ON 500 SUBSET (FAIR COMPARISON) ──────────────────────────────────

print("\n── ML on 500-startup subset (fair comparison with LLMs) ──")
X_500 = df_500["text"].values
y_500 = df_500["top_performer"].values
skf   = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

fair_results = []
all_preds_500 = {}

for name, model in models.items():
    scores_cv = cross_val_predict(model, X_500, y_500, cv=skf, method="predict_proba")[:, 1]
    preds_cv  = (scores_cv >= 0.5).astype(int)
    metrics   = compute_metrics(y_500.tolist(), preds_cv.tolist(), scores_cv.tolist())
    ci        = bootstrap_ci(y_500, preds_cv, scores_cv)
    row = {"model": f"{name}_500", **metrics, **ci}
    fair_results.append(row)
    all_preds_500[name] = preds_cv
    print(f"\n{name} (N=500):")
    print(f"  Accuracy:  {metrics['accuracy']:.3f} {ci['acc_ci']}")
    print(f"  AUROC:     {metrics['auroc']:.3f} {ci['auroc_ci']}")
    print(f"  NDCG@10:   {metrics['ndcg@10']:.3f} {ci['ndcg_ci']}")
    print(f"  P@10:      {metrics['precision@10']:.3f}")
    print(f"  ECE:       {metrics['ece']:.3f}")

# ── LOAD LLM RESULTS ──────────────────────────────────────────────────────────

llm_files = {
    "gpt-oss-120b":  "results/gpt-oss-120b_predictions.csv",
    "claude-sonnet": "results/claude-sonnet_predictions.csv",
    "llama3.1-8b":   "results/llama3.1-8b_predictions.csv",
}

llm_preds = {}
for model, path in llm_files.items():
    if not os.path.exists(path):
        print(f"  Skipping {model} — not found")
        continue
    df_llm = pd.read_csv(path)
    llm_preds[model] = {
        "preds":  df_llm["prediction"].values,
        "scores": df_llm["confidence"].values,
        "labels": df_llm["true_label"].values,
    }

# ── MCNEMAR PAIRWISE TESTS ────────────────────────────────────────────────────

print("\n── McNemar pairwise significance tests (on 500-subset) ──")
sig_rows = []
all_models_preds = {**{k: v["preds"] for k, v in llm_preds.items()},
                    **all_preds_500}
labels_500 = y_500

model_list = list(all_models_preds.keys())
for i in range(len(model_list)):
    for j in range(i+1, len(model_list)):
        ma, mb = model_list[i], model_list[j]
        pa = all_models_preds[ma]
        pb = all_models_preds[mb]
        if len(pa) != len(pb):
            continue
        p = mcnemar_p(pa, pb, labels_500)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
        print(f"  {ma} vs {mb}: p={p:.4f} {sig}")
        sig_rows.append({"model_a": ma, "model_b": mb, "p_value": round(p,4), "sig": sig})

pd.DataFrame(sig_rows).to_csv(f"{RESULTS_DIR}/mcnemar_500.csv", index=False)

# ── CHRONOLOGICAL SPLIT CONTAMINATION CHECK ───────────────────────────────────

print("\n── Chronological split contamination check ──")
# Older batches (W19-S20) more likely in training data than newer ones (W21-W22)
chron_results = []
for model, data in llm_preds.items():
    df_pred = pd.read_csv(f"results/{model}_predictions.csv")
    df_pred["batch_year"] = df_pred["batch"].str[1:].astype(int)
    df_pred["correct"] = df_pred["prediction"] == df_pred["true_label"]
    old  = df_pred[df_pred["batch_year"] <= 20]["correct"].mean()
    new  = df_pred[df_pred["batch_year"] >= 21]["correct"].mean()
    diff = old - new
    flag = "⚠ possible memorization" if diff > 0.05 else "✓ no strong signal"
    print(f"  {model}: old={old:.3f}, new={new:.3f}, diff={diff:+.3f} {flag}")
    chron_results.append({"model": model, "acc_old_batches": old,
                           "acc_new_batches": new, "diff": diff, "flag": flag})

pd.DataFrame(chron_results).to_csv(f"{RESULTS_DIR}/chronological_split.csv", index=False)

# ── SAVE FAIR COMPARISON SUMMARY ──────────────────────────────────────────────

pd.DataFrame(fair_results).to_csv(f"{RESULTS_DIR}/fair_comparison.csv", index=False)
print(f"\n✓ Saved: {RESULTS_DIR}/fair_comparison.csv")
print(f"✓ Saved: {RESULTS_DIR}/mcnemar_500.csv")
print(f"✓ Saved: {RESULTS_DIR}/chronological_split.csv")

print("\n── Fair Comparison Summary (ML on 500 vs LLMs on 500) ──")
cols = ["model", "accuracy", "auroc", "ndcg@10", "precision@10", "ece"]
fair_df = pd.DataFrame(fair_results)[cols]
print(fair_df.to_string(index=False))