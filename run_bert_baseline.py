"""
YCBatch — Fine-tuned BERT Baseline (Memory-efficient version)
==============================================================
Uses TinyBERT (14MB) instead of DistilBERT (268MB) to avoid RAM issues.
Falls back to ALBERT-base if TinyBERT unavailable.

Run:
    pip install transformers torch scikit-learn pandas numpy
    python run_bert_baseline.py
"""

import os, time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW

RANDOM_SEED = 42
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ── Use TinyBERT — only 14MB, runs easily on CPU ──────────────────────────────
MODEL_NAME  = "huawei-noah/TinyBERT_General_4L_312D"
MAX_LEN     = 64      # short = fast
BATCH_SIZE  = 32
EPOCHS      = 4
LR          = 3e-5
N_FOLDS     = 5
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE} | Model: {MODEL_NAME}")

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

def bootstrap_ci(labels, scores, n=500):
    rng = np.random.RandomState(RANDOM_SEED)
    ndcgs, eces = [], []
    for _ in range(n):
        idx = rng.choice(len(labels), len(labels), replace=True)
        l, s = np.array(labels)[idx], np.array(scores)[idx]
        if len(np.unique(l))<2: continue
        ndcgs.append(ndcg_at_k(l.tolist(),s.tolist()))
        eces.append(ece_score(l.tolist(),s.tolist()))
    def ci(a): return f"[{np.percentile(a,2.5):.3f},{np.percentile(a,97.5):.3f}]"
    return ci(ndcgs), ci(eces)

# ── DATASET ───────────────────────────────────────────────────────────────────

class StartupDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            texts, truncation=True, padding="max_length",
            max_length=MAX_LEN, return_tensors="pt"
        )
        self.labels = torch.tensor(labels, dtype=torch.long)
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        return {k: v[idx] for k,v in self.encodings.items()} | {"labels": self.labels[idx]}

# ── LOAD DATA ─────────────────────────────────────────────────────────────────

print("Loading data...")
df = pd.read_csv("ycbatch_dataset.csv").sample(500, random_state=RANDOM_SEED).reset_index(drop=True)
df["text"] = (df["name"].fillna("") + " [SEP] " +
              df["industry"].fillna("") + " [SEP] " +
              df["description"].fillna("").str[:200])
labels = df["top_performer"].values
texts  = df["text"].tolist()
pos = labels.sum(); neg = len(labels)-pos
pos_weight = torch.tensor([neg/pos], dtype=torch.float)
print(f"  {len(df)} startups | {labels.mean():.1%} positive | pos_weight={neg/pos:.1f}")

# ── TOKENIZER ─────────────────────────────────────────────────────────────────

print(f"\nLoading tokenizer (~14MB download)...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# ── CROSS-VALIDATED TRAINING ──────────────────────────────────────────────────

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
oof_scores = np.zeros(len(labels))
t_start = time.time()

print(f"\nRunning {N_FOLDS}-fold CV ({EPOCHS} epochs/fold)...")

for fold, (tr_idx, te_idx) in enumerate(skf.split(texts, labels)):
    print(f"\n  Fold {fold+1}/{N_FOLDS}")

    tr_texts  = [texts[i] for i in tr_idx]
    te_texts  = [texts[i] for i in te_idx]
    tr_labels = labels[tr_idx]
    te_labels = labels[te_idx]

    train_ds = StartupDataset(tr_texts, tr_labels, tokenizer)
    test_ds  = StartupDataset(te_texts, te_labels, tokenizer)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2
    ).to(DEVICE)

    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, float(pos_weight)]).to(DEVICE)
    )

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch in train_dl:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE)
            )
            loss = loss_fn(out.logits, batch["labels"].to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        print(f"    Epoch {epoch+1}: loss={total_loss/len(train_dl):.4f}")

    model.eval()
    fold_probs = []
    with torch.no_grad():
        for batch in test_dl:
            out = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE)
            )
            probs = torch.softmax(out.logits, dim=-1)[:,1].cpu().numpy()
            fold_probs.extend(probs.tolist())

    oof_scores[te_idx] = fold_probs
    fm = compute_metrics(te_labels, np.array(fold_probs))
    print(f"    NDCG={fm['ndcg@10']:.3f}, ECE={fm['ece']:.3f}, "
          f"AUROC={fm['auroc']:.3f}, Acc={fm['accuracy']:.3f}")

    del model
    if DEVICE == "cuda": torch.cuda.empty_cache()

# ── FINAL RESULTS ─────────────────────────────────────────────────────────────

elapsed = time.time()-t_start
m = compute_metrics(labels, oof_scores)
ndcg_ci, ece_ci = bootstrap_ci(labels, oof_scores)

print(f"\nTotal time: {elapsed/60:.1f} min")
print("\n" + "="*55)
print("── TinyBERT Fine-tuned Results (N=500, 5-fold CV) ──")
print(f"  Accuracy:  {m['accuracy']:.3f}")
print(f"  AUROC:     {m['auroc']:.3f}")
print(f"  NDCG@10:   {m['ndcg@10']:.3f} {ndcg_ci}")
print(f"  P@10:      {m['precision@10']:.3f}")
print(f"  ECE:       {m['ece']:.3f} {ece_ci}")
print(f"  Brier:     {m['brier']:.3f}")

pd.DataFrame([{"model":"TinyBERT (fine-tuned)", **m,
               "ndcg_ci":ndcg_ci, "ece_ci":ece_ci}]).to_csv(
    f"{RESULTS_DIR}/bert_results.csv", index=False)
print(f"\n✓ Saved: {RESULTS_DIR}/bert_results.csv")

print("\n── Gap Analysis ──")
print(f"  TF-IDF+LR NDCG:  0.149")
print(f"  SBERT+LR  NDCG:  0.095")
print(f"  LambdaMART NDCG: 0.069")
print(f"  TinyBERT   NDCG: {m['ndcg@10']:.3f}  ← new")
print(f"  Llama 3.1-8B:    0.801")
if m['ndcg@10'] < 0.25:
    print("  → Fine-tuning does NOT close gap → pretraining priors are key")
elif m['ndcg@10'] < 0.55:
    print("  → Partial improvement → both representation and scale matter")
else:
    print("  → Gap largely closed → revise LLM advantage claim")