"""
YCBatch — SBERT Embedding Baseline
====================================
Adds a stronger ML baseline using Sentence-BERT embeddings
instead of TF-IDF, directly addressing reviewer concerns.

Run:
    pip install sentence-transformers xgboost scikit-learn pandas numpy scipy
    python run_sbert_baseline.py

Output: results/sbert_results.csv
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss

RANDOM_SEED = 42
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── METRICS ───────────────────────────────────────────────────────────────────

def ndcg_at_k(labels, scores, k=10):
    pairs = sorted(zip(scores, labels), reverse=True)
    dcg   = sum(l/np.log2(i+2) for i,(_, l) in enumerate(pairs[:k]))
    ideal = sorted(labels, reverse=True)
    idcg  = sum(l/np.log2(i+2) for i,l in enumerate(ideal[:k]))
    return dcg/idcg if idcg > 0 else 0.0

def precision_at_k(labels, scores, k=10):
    ranked = [l for _,l in sorted(zip(scores,labels), reverse=True)]
    return sum(ranked[:k]) / k

def ece_score(labels, confs, n_bins=10):
    labels, confs = np.array(labels), np.array(confs)
    val = 0.0
    for lo,hi in zip(np.linspace(0,1,n_bins+1)[:-1], np.linspace(0,1,n_bins+1)[1:]):
        mask = (confs>=lo)&(confs<hi)
        if mask.sum()==0: continue
        val += mask.sum()*abs(labels[mask].mean()-confs[mask].mean())
    return val/len(labels)

def compute_metrics(labels, scores):
    preds = (np.array(scores)>=0.5).astype(int)
    l = np.array(labels)
    return {
        "accuracy":     float((preds==l).mean()),
        "auroc":        float(roc_auc_score(l,scores)) if len(np.unique(l))>1 else 0.5,
        "brier":        float(brier_score_loss(l,scores)),
        "ndcg@10":      float(ndcg_at_k(l.tolist(),list(scores))),
        "precision@10": float(precision_at_k(l.tolist(),list(scores))),
        "ece":          float(ece_score(l.tolist(),list(scores))),
    }

def bootstrap_ci(labels, scores, n=1000):
    rng = np.random.RandomState(RANDOM_SEED)
    accs, aurocs, ndcgs = [], [], []
    for _ in range(n):
        idx = rng.choice(len(labels), len(labels), replace=True)
        l, s = np.array(labels)[idx], np.array(scores)[idx]
        if len(np.unique(l))<2: continue
        accs.append(((s>=0.5)==l).mean())
        try: aurocs.append(roc_auc_score(l,s))
        except: pass
        ndcgs.append(ndcg_at_k(l.tolist(),s.tolist()))
    def ci(a): return f"[{np.percentile(a,2.5):.3f},{np.percentile(a,97.5):.3f}]"
    return ci(accs), ci(aurocs), ci(ndcgs)

# ── LOAD DATA ─────────────────────────────────────────────────────────────────

print("Loading data...")
df = pd.read_csv("ycbatch_dataset.csv").sample(500, random_state=RANDOM_SEED).reset_index(drop=True)
df["text"] = (df["name"].fillna("") + " " + df["description"].fillna("") + " " +
              df["industry"].fillna("") + " " + df["tags"].fillna("") + " " +
              df["country"].fillna(""))
labels = df["top_performer"].values
texts  = df["text"].tolist()
print(f"  {len(df)} startups, {labels.mean():.1%} positive")

# ── SBERT EMBEDDINGS ──────────────────────────────────────────────────────────

print("\nLoading SBERT model (downloading if needed ~90MB)...")
from sentence_transformers import SentenceTransformer

model_name = "all-MiniLM-L6-v2"   # Fast, 384-dim, strong baseline
sbert = SentenceTransformer(model_name)

print(f"  Encoding {len(texts)} startup profiles...")
embeddings = sbert.encode(texts, batch_size=64, show_progress_bar=True,
                           convert_to_numpy=True)
print(f"  Embeddings shape: {embeddings.shape}")

# ── CROSS-VALIDATED EVALUATION ────────────────────────────────────────────────

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
pos = labels.sum(); neg = len(labels)-pos

results = {}
print("\nRunning SBERT baselines (5-fold CV)...")

# Variant A: SBERT + Logistic Regression (balanced)
print("\n  A) SBERT + Logistic Regression")
oof_lr = np.zeros(len(labels))
for tr, te in skf.split(embeddings, labels):
    clf = LogisticRegression(max_iter=1000, class_weight="balanced",
                              random_state=RANDOM_SEED, C=1.0)
    clf.fit(embeddings[tr], labels[tr])
    oof_lr[te] = clf.predict_proba(embeddings[te])[:,1]

m_lr = compute_metrics(labels, oof_lr)
acc_ci, auroc_ci, ndcg_ci = bootstrap_ci(labels, oof_lr)
results["SBERT+LR"] = {**m_lr,
    "accuracy_ci": acc_ci, "auroc_ci": auroc_ci, "ndcg_ci": ndcg_ci}
print(f"    Accuracy: {m_lr['accuracy']:.3f} {acc_ci}")
print(f"    AUROC:    {m_lr['auroc']:.3f} {auroc_ci}")
print(f"    NDCG@10:  {m_lr['ndcg@10']:.3f} {ndcg_ci}")
print(f"    P@10:     {m_lr['precision@10']:.3f}")
print(f"    ECE:      {m_lr['ece']:.3f}")
print(f"    Brier:    {m_lr['brier']:.3f}")

# Variant B: SBERT + XGBoost (if available)
try:
    from xgboost import XGBClassifier
    print("\n  B) SBERT + XGBoost")
    oof_xgb = np.zeros(len(labels))
    for tr, te in skf.split(embeddings, labels):
        clf = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                             scale_pos_weight=neg/pos, random_state=RANDOM_SEED,
                             eval_metric="logloss", verbosity=0)
        clf.fit(embeddings[tr], labels[tr])
        oof_xgb[te] = clf.predict_proba(embeddings[te])[:,1]

    m_xgb = compute_metrics(labels, oof_xgb)
    acc_ci2, auroc_ci2, ndcg_ci2 = bootstrap_ci(labels, oof_xgb)
    results["SBERT+XGB"] = {**m_xgb,
        "accuracy_ci": acc_ci2, "auroc_ci": auroc_ci2, "ndcg_ci": ndcg_ci2}
    print(f"    Accuracy: {m_xgb['accuracy']:.3f} {acc_ci2}")
    print(f"    AUROC:    {m_xgb['auroc']:.3f} {auroc_ci2}")
    print(f"    NDCG@10:  {m_xgb['ndcg@10']:.3f} {ndcg_ci2}")
    print(f"    P@10:     {m_xgb['precision@10']:.3f}")
    print(f"    ECE:      {m_xgb['ece']:.3f}")
except ImportError:
    print("  XGBoost not installed, skipping variant B")

# ── SAVE RESULTS ──────────────────────────────────────────────────────────────

rows = [{"model": name, **metrics} for name, metrics in results.items()]
df_out = pd.DataFrame(rows)
out_path = f"{RESULTS_DIR}/sbert_results.csv"
df_out.to_csv(out_path, index=False)

print(f"\n{'='*55}")
print("── SBERT Baseline Summary ──")
print(df_out[["model","accuracy","auroc","ndcg@10","precision@10","ece","brier"]].to_string(index=False))
print(f"\n✓ Saved: {out_path}")
print("\nKey question: Does SBERT+LR beat TF-IDF+XGB on NDCG@10?")
print("If yes: LLM advantage is even clearer (beats a strong baseline)")
print("If no:  We need to add this as 'strong ML baseline' result")