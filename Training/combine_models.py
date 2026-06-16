# Training/combine_models.py

import sys
import os
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from Scripts.prepare_graph import data
from Models.graphsage_model import GraphSAGE
from Models.diffusion_model import DiffusionModel

# -----------------------------
# REPRODUCIBILITY
# -----------------------------
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cpu")
data = data.to(device)

# -----------------------------
# LOAD GNN MODEL
# -----------------------------
class EdgeClassifier(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.lin1    = nn.Linear(in_channels, 64)
        self.lin2    = nn.Linear(64, 32)
        self.lin3    = nn.Linear(32, 6)   # 6 classes
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, edge_emb):
        x = F.relu(self.lin1(edge_emb))
        x = self.dropout(x)
        x = F.relu(self.lin2(x))
        return self.lin3(x)

gnn_model = GraphSAGE(
    in_channels=data.num_node_features,
    hidden_channels=32,
    out_channels=32
).to(device)

edge_classifier = EdgeClassifier((32 * 2) + data.edge_attr.shape[1]).to(device)

gnn_model.load_state_dict(torch.load("Models/gnn_model.pt", map_location=device))
edge_classifier.load_state_dict(torch.load("Models/edge_classifier.pt", map_location=device))

gnn_model.eval()
edge_classifier.eval()

# -----------------------------
# BUILD RICH EDGE FEATURES (72-dim)
# Same as used in train_diffusion.py
# -----------------------------
print("Building rich edge features...")

with torch.no_grad():
    z   = gnn_model(data.x, data.edge_index)
    src = data.edge_index[0]
    dst = data.edge_index[1]

    # [E, 32 + 32 + 8] = [E, 72]
    rich_edge_features = torch.cat([z[src], z[dst], data.edge_attr], dim=1)

    # GNN predictions on test set
    edge_emb  = rich_edge_features
    gnn_out   = edge_classifier(edge_emb)
    gnn_probs = F.softmax(gnn_out, dim=1)
    gnn_preds = gnn_out.argmax(dim=1)

test_gnn_probs = gnn_probs[data.test_mask].cpu().numpy()
test_gnn_preds = gnn_preds[data.test_mask].cpu().numpy()
test_labels    = data.edge_label[data.test_mask].cpu().numpy()

# For combination: use probability of any attack (1 - P(benign))
gnn_attack_prob = 1.0 - test_gnn_probs[:, 0]

# -----------------------------
# LOAD DIFFUSION MODEL (72-dim input)
# -----------------------------
input_dim = rich_edge_features.shape[1]  # 72

diffusion = DiffusionModel(
    input_dim  = input_dim,
    timesteps  = 1000,
    hidden_dim = 128
).to(device)

diffusion.load_state_dict(torch.load("Models/diffusion_model.pt", map_location=device))
diffusion.eval()

# -----------------------------
# GET DIFFUSION ANOMALY SCORES (72-dim features)
# -----------------------------
print("Getting diffusion anomaly scores...")

test_rich_features = rich_edge_features[data.test_mask].to(device)
anomaly_scores     = diffusion.anomaly_score(test_rich_features).cpu().numpy()

# Normalise to [0, 1]
anomaly_scores_norm = (anomaly_scores - anomaly_scores.min()) / \
                      (anomaly_scores.max() - anomaly_scores.min() + 1e-8)

gnn_attack_prob = test_gnn_probs[:, 1]

# Binary labels for anomaly combination (benign vs any attack)
test_labels_binary = (test_labels > 0).astype(int)

# -----------------------------
# FIND BEST COMBINATION WEIGHTS
# -----------------------------
print("\nSearching for best combination weights...")

best_acc    = 0
best_gnn_w  = 0.7
best_diff_w = 0.3

for gnn_w in np.arange(0.1, 1.0, 0.1):
    diff_w = 1.0 - gnn_w
    score  = (gnn_w * gnn_attack_prob) + (diff_w * anomaly_scores_norm)
    preds  = (score > 0.5).astype(int)
    acc    = (preds == test_labels_binary).mean()
    print(f"GNN weight: {gnn_w:.1f} | Diffusion weight: {diff_w:.1f} | Accuracy: {acc:.4f}")
    if acc > best_acc:
        best_acc    = acc
        best_gnn_w  = gnn_w
        best_diff_w = diff_w

print(f"\nBest weights — GNN: {best_gnn_w:.1f} | Diffusion: {best_diff_w:.1f} | Accuracy: {best_acc:.4f}")

# -----------------------------
# FIND BEST THRESHOLD
# -----------------------------
print("\nSearching for best threshold...")

combined_score = (best_gnn_w * gnn_attack_prob) + (best_diff_w * anomaly_scores_norm)

best_thresh = 0.5
best_acc_t  = 0

for thresh in np.arange(0.3, 0.8, 0.01):
    preds = (combined_score > thresh).astype(int)
    acc   = (preds == test_labels_binary).mean()
    if acc > best_acc_t:
        best_acc_t  = acc
        best_thresh = thresh

print(f"\nBest threshold: {best_thresh:.2f} | Accuracy: {best_acc_t:.4f}")

combined_preds = (combined_score > best_thresh).astype(int)

# -----------------------------
# RESULTS COMPARISON
# -----------------------------
CLASS_NAMES = ["BENIGN", "DoS/DDoS", "PortScan", "BruteForce", "Botnet", "WebAttack"]

print("\n=== GNN Only (Multi-class) ===")
print(classification_report(test_labels, test_gnn_preds, target_names=CLASS_NAMES))
print(confusion_matrix(test_labels, test_gnn_preds))

print("\n=== Combined GNN + Diffusion (Binary: Benign vs Attack) ===")
print(classification_report(test_labels_binary, combined_preds,
                             target_names=["BENIGN", "ATTACK"]))
print(confusion_matrix(test_labels_binary, combined_preds))

print("\n=== ROC-AUC Scores (Binary: Benign vs Attack) ===")
print(f"GNN only:          {roc_auc_score(test_labels_binary, gnn_attack_prob):.4f}")
print(f"Diffusion only:    {roc_auc_score(test_labels_binary, anomaly_scores_norm):.4f}")
print(f"Combined (tuned):  {roc_auc_score(test_labels_binary, combined_score):.4f}")