# Run this AFTER a training run to inspect the embedding geometry.
# Place in your project root and run: python3 diagnose_embeddings.py

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import f1_score

from Scripts.prepare_graph import data
from Models.graphsage_model import GraphSAGE

CLASS_NAMES  = ["BENIGN", "DoS/DDoS", "PortScan", "BruteForce", "Botnet", "WebAttack"]
ATTACK_NAMES = ["DoS/DDoS", "PortScan", "BruteForce", "Botnet", "WebAttack"]

device = torch.device("cpu")
data   = data.to(device)

in_dim = 64 * 2 + data.edge_attr.shape[1]

# ── Load GNN ──────────────────────────────────────────────
from Models.graphsage_model import GraphSAGE
model = GraphSAGE(in_channels=data.num_node_features,
                  hidden_channels=64, out_channels=64).to(device)
model.load_state_dict(torch.load("Models/gnn_model_best.pt", map_location=device))
model.eval()

@torch.no_grad()
def get_embeddings():
    z   = model(data.x, data.edge_index)
    src = data.edge_index[0]
    dst = data.edge_index[1]
    return torch.cat([z[src], z[dst], data.edge_attr], dim=1)

print("Computing embeddings...")
emb = get_embeddings().numpy()
lbl = data.edge_label.numpy()

# ── 1. Per-class centroid cosine similarity ───────────────
print("\n=== Per-class centroid cosine similarity ===")
print("(Values close to 1.0 = classes are hard to separate)\n")
centroids = {}
for c in range(6):
    idx = np.where(lbl == c)[0]
    if len(idx) > 0:
        centroids[c] = emb[idx].mean(axis=0)

names_present = [c for c in range(6) if c in centroids]
print(f"{'':15s}", end="")
for c in names_present:
    print(f"{CLASS_NAMES[c]:>12s}", end="")
print()
for i in names_present:
    print(f"{CLASS_NAMES[i]:15s}", end="")
    for j in names_present:
        sim = cosine_similarity(
            centroids[i].reshape(1,-1),
            centroids[j].reshape(1,-1)
        )[0,0]
        print(f"{sim:>12.3f}", end="")
    print()

# ── 2. LDA separability on attack edges only ─────────────
print("\n=== LDA separability (attack edges only) ===")
print("(Fisher ratio per class: higher = more separable)\n")
atk_mask = lbl > 0
atk_emb  = emb[atk_mask]
atk_lbl  = lbl[atk_mask] - 1   # remap to 0-4

# Subsample for speed
if atk_emb.shape[0] > 20000:
    idx     = np.random.choice(atk_emb.shape[0], 20000, replace=False)
    atk_emb = atk_emb[idx]
    atk_lbl = atk_lbl[idx]

lda = LinearDiscriminantAnalysis(n_components=4)
try:
    lda.fit(atk_emb, atk_lbl)
    # Predict on same data as a proxy for separability
    pred    = lda.predict(atk_emb)
    lda_f1  = f1_score(atk_lbl, pred, average=None, zero_division=0)
    print("LDA in-sample F1 per attack class (proxy for linear separability):")
    for n, f in zip(ATTACK_NAMES, lda_f1):
        bar = "█" * int(f * 20)
        print(f"  {n:12s}: {f:.3f}  {bar}")
    print("\nIf any class is < 0.50, its embeddings overlap with another class.")
    print("If LDA in-sample F1 is high but model F1 is low → head is the problem.")
    print("If LDA in-sample F1 is low → embeddings are the problem (GNN/features).")
except Exception as e:
    print(f"LDA failed: {e}")

# ── 3. Raw edge feature separability (no GNN) ────────────
print("\n=== Raw edge feature separability (edge_attr only, no GNN) ===")
edge_only     = data.edge_attr.numpy()
atk_edge_only = edge_only[atk_mask]

if atk_edge_only.shape[0] > 20000:
    idx           = np.random.choice(atk_edge_only.shape[0], 20000, replace=False)
    atk_edge_only = atk_edge_only[idx]
    atk_lbl_raw   = lbl[atk_mask][idx] - 1
else:
    atk_lbl_raw = lbl[atk_mask] - 1

lda2 = LinearDiscriminantAnalysis(n_components=4)
try:
    lda2.fit(atk_edge_only, atk_lbl_raw)
    pred2   = lda2.predict(atk_edge_only)
    lda2_f1 = f1_score(atk_lbl_raw, pred2, average=None, zero_division=0)
    print("LDA in-sample F1 on raw edge features only:")
    for n, f in zip(ATTACK_NAMES, lda2_f1):
        bar = "█" * int(f * 20)
        print(f"  {n:12s}: {f:.3f}  {bar}")
    print("\nIf raw feature F1 > GNN embedding F1 → GNN is destroying useful signal.")
    print("If raw feature F1 is also low → need more/better features in prepare_graph.py.")
except Exception as e:
    print(f"LDA2 failed: {e}")

print("\nDiagnosis complete.")
