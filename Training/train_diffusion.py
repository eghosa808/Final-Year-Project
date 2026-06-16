# Training/train_diffusion.py

import sys, os, pickle
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from Scripts.prepare_graph import data
from Models.graphsage_model import GraphSAGE
from Models.diffusion_model import DiffusionModel

torch.manual_seed(42)
np.random.seed(42)

CLASS_NAMES  = ["BENIGN", "DoS/DDoS", "PortScan", "BruteForce", "Botnet", "WebAttack"]
ATTACK_NAMES = ["DoS/DDoS", "PortScan", "BruteForce", "Botnet", "WebAttack"]
num_attack   = 5

device = torch.device("cpu")
data   = data.to(device)

# ─────────────────────────────────────────────────────────
# LOAD TRAINED MODELS
# ─────────────────────────────────────────────────────────
gnn_model = GraphSAGE(
    in_channels=data.num_node_features,
    hidden_channels=64, out_channels=64,
).to(device)
gnn_model.load_state_dict(torch.load("Models/gnn_model.pt", map_location=device))
gnn_model.eval()

class BinaryHead(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_ch, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, 64),   nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32),    nn.ReLU(),
            nn.Linear(32, 2),
        )
    def forward(self, x): return self.net(x)

in_dim      = 64 * 2 + data.edge_attr.shape[1]   # 152
head_binary = BinaryHead(in_dim).to(device)
head_binary.load_state_dict(torch.load("Models/head_binary.pt", map_location=device))
head_binary.eval()

with open("Models/lda_attack.pkl", "rb") as f:
    lda_bundle = pickle.load(f)
scaler = lda_bundle['scaler']

print(f"Loaded GNN (dim={in_dim}), binary head, and LDA.")

# ─────────────────────────────────────────────────────────
# EXTRACT EMBEDDINGS
# ─────────────────────────────────────────────────────────
print("Extracting GNN embeddings...")
with torch.no_grad():
    z       = gnn_model(data.x, data.edge_index)
    src     = data.edge_index[0]
    dst     = data.edge_index[1]
    emb_all = torch.cat([z[src], z[dst], data.edge_attr], dim=1)

emb_np  = emb_all.cpu().numpy()
lbl_np  = data.edge_label.cpu().numpy()
atk_lbl = (data.edge_label - 1).clamp(min=0).cpu().numpy()

train_mask_np  = data.train_mask.cpu().numpy()
val_mask_np    = data.val_mask.cpu().numpy()
test_mask_np   = data.test_mask.cpu().numpy()
train_atk_mask = train_mask_np & (lbl_np > 0)

# Per-class real embeddings
MINORITY_CLASSES = {2: "BruteForce", 3: "Botnet", 4: "WebAttack"}
TARGET_N         = 1000
INPUT_DIM        = in_dim   # 152

per_class_emb = {}
for atk_c, name in MINORITY_CLASSES.items():
    mask = train_atk_mask & (atk_lbl == atk_c)
    per_class_emb[atk_c] = emb_np[mask]
    print(f"  {name}: {mask.sum()} real training embeddings")

# ─────────────────────────────────────────────────────────
# TRAIN DIFFUSION + GENERATE WITH QUALITY FILTER
# ─────────────────────────────────────────────────────────
EPOCHS     = 300   # more epochs — WebAttack needs longer to converge
BATCH_SIZE = 32    # smaller batch — better gradient signal for tiny datasets

def train_diffusion_for_class(class_emb, name):
    print(f"\n  Training diffusion for {name} "
          f"({class_emb.shape[0]} samples, {EPOCHS} epochs)...")

    X      = torch.tensor(class_emb, dtype=torch.float)
    loader = DataLoader(TensorDataset(X), batch_size=BATCH_SIZE, shuffle=True)

    diff = DiffusionModel(
        input_dim  = INPUT_DIM,
        timesteps  = 500,
        hidden_dim = 256,
    ).to(device)

    opt   = torch.optim.Adam(diff.parameters(), lr=5e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)

    best_loss  = float('inf')
    best_state = None

    for ep in range(1, EPOCHS + 1):
        diff.train()
        total = 0.0
        for (batch,) in loader:
            opt.zero_grad()
            t    = torch.randint(0, diff.timesteps, (batch.shape[0],), device=device)
            loss = diff.p_losses(batch, t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(diff.parameters(), 1.0)
            opt.step()
            total += loss.item()
        avg = total / len(loader)
        sched.step()
        if avg < best_loss:
            best_loss  = avg
            best_state = {k: v.clone() for k, v in diff.state_dict().items()}
        if ep % 50 == 0:
            print(f"    Ep {ep:>3} | Loss {avg:.4f} | Best {best_loss:.4f}")

    diff.load_state_dict(best_state)
    print(f"  Best loss: {best_loss:.4f}")
    return diff, best_loss

def generate_filtered(diff, real_emb, n_needed, name):
    """
    Generate synthetic samples and keep only those within 3 std of
    the real class centroid. Discards noise-like outputs from poorly
    converged models. Returns whatever was accepted (may be < n_needed).
    """
    real_mean      = real_emb.mean(axis=0)
    real_std_mean  = real_emb.std(axis=0).mean()
    threshold_dist = real_std_mean * 3.0

    accepted    = []
    n_generated = 0
    MAX_GEN     = n_needed * 30   # hard cap on total attempts

    diff.eval()
    with torch.no_grad():
        while len(accepted) < n_needed and n_generated < MAX_GEN:
            n_gen   = min(256, (n_needed - len(accepted)) * 5)
            samples = diff.sample(n_gen, device=device).cpu().numpy()
            n_generated += n_gen
            dists   = np.linalg.norm(samples - real_mean, axis=1)
            good    = samples[dists <= threshold_dist]
            accepted.extend(good.tolist())

    if len(accepted) == 0:
        print(f"  WARNING: quality filter rejected ALL samples for {name}. "
              f"Diffusion loss too high — distribution not learned. Skipping.")
        return np.empty((0, INPUT_DIM))

    synth = np.array(accepted[:n_needed])
    rate  = len(synth) / max(n_generated, 1) * 100
    print(f"  Accepted {len(synth)}/{n_generated} samples ({rate:.1f}% pass rate). "
          f"Total {name}: {real_emb.shape[0] + len(synth)}")
    return synth

synthetic_by_class = {}

for atk_c, name in MINORITY_CLASSES.items():
    real_emb = per_class_emb[atk_c]
    n_real   = real_emb.shape[0]
    n_needed = max(0, TARGET_N - n_real)

    if n_needed == 0:
        print(f"\n  {name}: {n_real} samples >= {TARGET_N}, skipping.")
        synthetic_by_class[atk_c] = np.empty((0, INPUT_DIM))
        continue

    diff, best_loss = train_diffusion_for_class(real_emb, name)

    os.makedirs("Models", exist_ok=True)
    torch.save(diff.state_dict(), f"Models/diffusion_{name.lower()}.pt")

    # Warn if loss is high — synthetic quality will be poor
    if best_loss > 0.7:
        print(f"  WARNING: best loss {best_loss:.4f} > 0.7 — "
              f"{name} diffusion may not have converged. "
              f"Quality filter will discard poor samples.")

    synth = generate_filtered(diff, real_emb, n_needed, name)
    synthetic_by_class[atk_c] = synth

# ─────────────────────────────────────────────────────────
# AUGMENT AND REFIT LDA
# ─────────────────────────────────────────────────────────
print("\n" + "="*60)
print("REFITTING LDA ON AUGMENTED TRAINING SET")
print("="*60)

tr_emb_orig = emb_np[train_atk_mask]
tr_lbl_orig = atk_lbl[train_atk_mask]

aug_emb_list = [tr_emb_orig]
aug_lbl_list = [tr_lbl_orig]

for atk_c, synth in synthetic_by_class.items():
    if synth.shape[0] > 0:
        aug_emb_list.append(synth)
        aug_lbl_list.append(np.full(synth.shape[0], atk_c))

tr_emb_aug = np.concatenate(aug_emb_list, axis=0)
tr_lbl_aug = np.concatenate(aug_lbl_list, axis=0)

print(f"\nAugmented training set: {tr_emb_aug.shape[0]} attack edges")
for c, name in enumerate(ATTACK_NAMES):
    print(f"  {name:12s}: {(tr_lbl_aug == c).sum()}")

scaler_aug    = StandardScaler()
tr_emb_aug_sc = scaler_aug.fit_transform(tr_emb_aug)

lda_aug = LinearDiscriminantAnalysis(solver='svd')
lda_aug.fit(tr_emb_aug_sc, tr_lbl_aug)
print("LDA refit complete.")

# ─────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────
with torch.no_grad():
    bin_pred_all = head_binary(emb_all).argmax(1).cpu().numpy()

all_emb_sc   = scaler_aug.transform(emb_np)
atk_type_all = lda_aug.predict(all_emb_sc)
final_pred   = np.where(bin_pred_all == 0, 0, atk_type_all + 1)

# ─────────────────────────────────────────────────────────
# RESULTS
# ─────────────────────────────────────────────────────────
print("\n=== VALIDATION ===")
va_lbl  = lbl_np[val_mask_np]
va_pred = final_pred[val_mask_np]
mf1     = f1_score(va_lbl, va_pred, average='macro', zero_division=0)
pcf     = f1_score(va_lbl, va_pred, average=None,    zero_division=0)
print(f"Macro-F1: {mf1:.4f}")
print(f"Per-class: {' | '.join(f'{n}={v:.2f}' for n, v in zip(CLASS_NAMES, pcf))}")

print("\n=== TEST ===")
te_lbl  = lbl_np[test_mask_np]
te_pred = final_pred[test_mask_np]
print(classification_report(te_lbl, te_pred, target_names=CLASS_NAMES, zero_division=0))
print(confusion_matrix(te_lbl, te_pred))

# ─────────────────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────────────────
with open("Models/lda_attack_augmented.pkl", "wb") as f:
    pickle.dump({'lda': lda_aug, 'scaler': scaler_aug}, f)
print("\nSaved: Models/lda_attack_augmented.pkl")