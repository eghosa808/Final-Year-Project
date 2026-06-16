# Scripts/prepare_graph.py

import pandas as pd
import torch
from torch_geometric.data import Data
import numpy as np
import os
import glob

# ─────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────
DATA_DIR  = "Data/Raw/MachineLearningCVE"
csv_files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
print(f"Found {len(csv_files)} CSV files:")
for f in csv_files:
    print(f"  {os.path.basename(f)}")

dfs = []
for f in csv_files:
    tmp = pd.read_csv(f, low_memory=False)
    tmp.columns = tmp.columns.str.strip()
    dfs.append(tmp)

df = pd.concat(dfs, ignore_index=True)
print(f"\nTotal rows before cleaning: {len(df)}")

df.replace([float("inf"), float("-inf")], float("nan"), inplace=True)
df.dropna(inplace=True)
print(f"Total rows after cleaning:  {len(df)}")

# ─────────────────────────────────────────────────────────
# LABEL MAPPING
# ─────────────────────────────────────────────────────────
LABEL_MAP = {
    "BENIGN":                        0,
    "DoS Hulk":                      1,
    "DoS GoldenEye":                 1,
    "DoS slowloris":                 1,
    "DoS Slowhttptest":              1,
    "DDoS":                          1,
    "PortScan":                      2,
    "FTP-Patator":                   3,
    "SSH-Patator":                   3,
    "Bot":                           4,
    "Web Attack \ufffd Brute Force":   5,
    "Web Attack \ufffd XSS":          5,
    "Web Attack \ufffd Sql Injection": 5,
    "Web Attack \x96 Brute Force":   5,
    "Web Attack \x96 XSS":          5,
    "Web Attack \x96 Sql Injection": 5,
    "Web Attack \u2013 Brute Force": 5,
    "Web Attack \u2013 XSS":        5,
    "Web Attack \u2013 Sql Injection": 5,
    "Infiltration":                  -1,
    "Heartbleed":                    -1,
}

print("\nUnique raw labels found across all CSVs:")
print(sorted(df["Label"].dropna().unique()))

df["Label"] = df["Label"].map(LABEL_MAP)
unmapped = df["Label"].isna().sum()
if unmapped > 0:
    print(f"Warning: {unmapped} rows had unrecognised labels and will be dropped.")
df = df[df["Label"].notna()].copy()
df = df[df["Label"] >= 0].copy()
df["Label"] = df["Label"].astype(int)

# ─────────────────────────────────────────────────────────
# STRATIFIED SAMPLE
# ─────────────────────────────────────────────────────────
MAX_ROWS = 300_000
if len(df) > MAX_ROWS:
    sampled_parts = []
    for label, group in df.groupby("Label"):
        n = max(1, int(MAX_ROWS * len(group) / len(df)))
        sampled_parts.append(group.sample(min(len(group), n), random_state=42))
    df = pd.concat(sampled_parts, ignore_index=True)
    print(f"Sampled down to {len(df)} rows (stratified)")

print("\nFlow Label Distribution:")
print(df["Label"].value_counts().sort_index())

# ─────────────────────────────────────────────────────────
# VIRTUAL NODE MAPPING
# ─────────────────────────────────────────────────────────
df = df.reset_index(drop=True)
df["src"]     = df.index
unique_ports  = df["Destination Port"].unique()
port_to_idx   = {port: i + len(df) for i, port in enumerate(unique_ports)}
df["dst"]     = df["Destination Port"].map(port_to_idx)
num_nodes     = len(df) + len(unique_ports)
print(f"\nVirtual graph: {len(df)} flow nodes + {len(unique_ports)} service nodes = {num_nodes} total nodes")

# ─────────────────────────────────────────────────────────
# EDGE INDEX
# ─────────────────────────────────────────────────────────
edge_index = torch.tensor(df[["src", "dst"]].values.T, dtype=torch.long)

# ─────────────────────────────────────────────────────────
# EDGE FEATURES  — expanded from 8 to 24
#
# Original 8 (volume/rate only):
#   Destination Port, Flow Duration,
#   Total Fwd/Bwd Packets, Total Length Fwd/Bwd Packets,
#   Flow Bytes/s, Flow Packets/s
#
# +16 new features, each targeting a specific confused pair:
#
# PortScan vs BruteForce  (both: low-volume repeated connections)
#   Flow IAT Mean/Std  — PortScan: near-zero uniform IAT (rapid port sweep)
#                        BruteForce: longer variable IAT (auth round-trips)
#   Fwd IAT Mean/Std   — same logic on forward direction
#   SYN Flag Count     — PortScan: high SYN, mostly unanswered
#   RST Flag Count     — PortScan: high RST (closed ports respond RST)
#   ACK Flag Count     — BruteForce: high ACK (full TCP sessions complete)
#   Bwd Packets/s      — PortScan: mostly RST (fast, tiny); BruteForce: auth responses
#   Fwd Packet Length Mean  — PortScan probes are empty; BruteForce sends credentials
#
# WebAttack vs DoS  (both: high-rate flows to port 80/443)
#   PSH Flag Count     — WebAttack: high PSH (HTTP data push per request)
#                        DoS: SYN flood or GET flood with few PSH
#   URG Flag Count     — DoS tools occasionally set URG; WebAttacks almost never
#   Avg Fwd Segment Size   — WebAttack: larger payloads (SQL/XSS params)
#   Init_Win_bytes_forward — WebAttack: normal window size; DoS: tiny/0 (slowloris)
#   Active Mean        — WebAttack: longer active periods (session-based)
#                        DoS: constant flooding (no idle periods)
#
# Botnet vs BruteForce  (both: automated, repetitive)
#   Idle Mean          — Botnet: long idle gaps between C2 check-ins
#                        BruteForce: no idle (continuous attack)
#   Packet Length Variance — Botnet: consistent C2 payload size (scripted protocol)
#                            BruteForce: variable (different credential lengths)
# ─────────────────────────────────────────────────────────
EDGE_FEATURE_COLS = [
    # ── Original 8 ──────────────────────────────────────
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    # ── PortScan vs BruteForce ───────────────────────────
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "SYN Flag Count",
    "RST Flag Count",
    "ACK Flag Count",
    "Bwd Packets/s",
    "Fwd Packet Length Mean",
    # ── WebAttack vs DoS ─────────────────────────────────
    "PSH Flag Count",
    "URG Flag Count",
    "Avg Fwd Segment Size",
    "Init_Win_bytes_forward",
    "Active Mean",
    # ── Botnet vs BruteForce ─────────────────────────────
    "Idle Mean",
    "Packet Length Variance",
]

# Verify all columns exist before proceeding
missing = [c for c in EDGE_FEATURE_COLS if c not in df.columns]
if missing:
    print(f"\nWARNING: {len(missing)} feature column(s) not found in CSVs:")
    for m in missing:
        print(f"  MISSING: {m}")
    print("Falling back to available columns only.")
    EDGE_FEATURE_COLS = [c for c in EDGE_FEATURE_COLS if c in df.columns]

print(f"\nEdge features ({len(EDGE_FEATURE_COLS)}): {EDGE_FEATURE_COLS}")

edge_features = df[EDGE_FEATURE_COLS].fillna(0).values
edge_attr     = torch.tensor(edge_features, dtype=torch.float)
edge_attr     = (edge_attr - edge_attr.mean(dim=0)) / (edge_attr.std(dim=0) + 1e-8)

# ─────────────────────────────────────────────────────────
# EDGE LABELS
# ─────────────────────────────────────────────────────────
edge_label = torch.tensor(df["Label"].values, dtype=torch.long)

# ─────────────────────────────────────────────────────────
# NODE FEATURES
# Same 6 as before — node-level aggregates don't change
# ─────────────────────────────────────────────────────────
node_degree       = np.zeros(num_nodes)
node_total_bytes  = np.zeros(num_nodes)
node_avg_duration = np.zeros(num_nodes)
node_avg_fwd_pkts = np.zeros(num_nodes)
node_avg_bwd_pkts = np.zeros(num_nodes)
node_attack_ratio = np.zeros(num_nodes)
flow_counts       = np.zeros(num_nodes)

src_arr    = df["src"].values
dst_arr    = df["dst"].values
label_arr  = df["Label"].values
dur_arr    = df["Flow Duration"].fillna(0).values
fwd_p_arr  = df["Total Fwd Packets"].fillna(0).values
bwd_p_arr  = df["Total Backward Packets"].fillna(0).values
fwd_b_arr  = df["Total Length of Fwd Packets"].fillna(0).values
bwd_b_arr  = df["Total Length of Bwd Packets"].fillna(0).values
bytes_arr  = fwd_b_arr + bwd_b_arr
attack_arr = (label_arr > 0).astype(float)

for nodes in [src_arr, dst_arr]:
    np.add.at(flow_counts,       nodes, 1)
    np.add.at(node_degree,       nodes, 1)
    np.add.at(node_total_bytes,  nodes, bytes_arr)
    np.add.at(node_avg_duration, nodes, dur_arr)
    np.add.at(node_avg_fwd_pkts, nodes, fwd_p_arr)
    np.add.at(node_avg_bwd_pkts, nodes, bwd_p_arr)
    np.add.at(node_attack_ratio, nodes, attack_arr)

flow_counts        = np.maximum(flow_counts, 1)
node_avg_duration /= flow_counts
node_avg_fwd_pkts /= flow_counts
node_avg_bwd_pkts /= flow_counts
node_attack_ratio /= flow_counts

node_features = np.stack([
    node_degree, node_total_bytes, node_avg_duration,
    node_avg_fwd_pkts, node_avg_bwd_pkts, node_attack_ratio
], axis=1)

x = torch.tensor(node_features, dtype=torch.float)
x = (x - x.mean(dim=0)) / (x.std(dim=0) + 1e-8)
print(f"\nNode feature matrix shape: {x.shape}")
# ── EXPLICIT ROLE ASSIGNMENT AND ROLE COUNTS ──────────────
# Assign one of 4 roles per node based on traffic behaviour.
# Role 0 = Normal Client   (low attack ratio, balanced traffic)
# Role 1 = Scanning Source (low attack ratio, high fwd/bwd ratio)
# Role 2 = Victim Server   (high attack ratio, high degree)
# Role 3 = C2/Botnet Node  (high attack ratio, low degree)

ROLE_NAMES = {
    0: "Normal Client",
    1: "Scanning Source",
    2: "Victim Server",
    3: "C2/Botnet Node",
}

degree_median = np.median(node_degree)
fwd_bwd_ratio = np.divide(
    node_avg_fwd_pkts,
    np.maximum(node_avg_bwd_pkts, 1e-8)
)

# Default role is Normal Client
role = np.zeros(num_nodes, dtype=int)

high_attack = node_attack_ratio > 0.5
high_degree = node_degree > degree_median
high_ratio  = fwd_bwd_ratio > 5.0

role[high_attack &  high_degree] = 2   # Victim Server
role[high_attack & ~high_degree] = 3   # C2/Botnet Node
role[~high_attack & high_ratio]  = 1   # Scanning Source

# Human-readable node role labels
node_role_labels = np.array([ROLE_NAMES[r] for r in role])

# Count roles for reporting / Figure 4.4
role_ids, role_counts = np.unique(role, return_counts=True)

print("\nRole Distribution:")
for role_id, count in zip(role_ids, role_counts):
    print(f"  {ROLE_NAMES[int(role_id)]}: {int(count)}")

# Save role distribution to CSV for report charts
role_distribution_df = pd.DataFrame({
    "Role": [ROLE_NAMES[int(role_id)] for role_id in role_ids],
    "Count": role_counts.astype(int),
})
os.makedirs("Data/Processed", exist_ok=True)
role_distribution_df.to_csv("Data/Processed/role_distribution.csv", index=False)
print("Saved role distribution to Data/Processed/role_distribution.csv")

# One-hot encode roles and append to the 6 statistical node features
role_onehot = np.eye(4)[role]              # [num_nodes, 4]
node_features = np.concatenate(            # [num_nodes, 10]
    [node_features, role_onehot],
    axis=1
)

# Re-create x AFTER adding role features so GraphSAGE receives role-aware input
x = torch.tensor(node_features, dtype=torch.float)
x = (x - x.mean(dim=0)) / (x.std(dim=0) + 1e-8)

print(f"\nRole-aware node feature matrix shape: {x.shape}")

# ─────────────────────────────────────────────────────────
# DATA OBJECT
# ─────────────────────────────────────────────────────────
data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, edge_label=edge_label)

# ─────────────────────────────────────────────────────────
# EDGE SPLIT
# ─────────────────────────────────────────────────────────
num_edges  = edge_label.shape[0]
np.random.seed(42)
indices    = np.random.permutation(num_edges)
train_size = int(0.7  * num_edges)
val_size   = int(0.15 * num_edges)
train_idx  = indices[:train_size]
val_idx    = indices[train_size:train_size + val_size]
test_idx   = indices[train_size + val_size:]

data.train_mask = torch.zeros(num_edges, dtype=torch.bool)
data.val_mask   = torch.zeros(num_edges, dtype=torch.bool)
data.test_mask  = torch.zeros(num_edges, dtype=torch.bool)
data.train_mask[train_idx] = True
data.val_mask[val_idx]     = True
data.test_mask[test_idx]   = True

# ─────────────────────────────────────────────────────────
# DEBUG OUTPUT
# ─────────────────────────────────────────────────────────
print("\nGraph built successfully!")
print(data)

CLASS_NAMES = {0:"BENIGN",1:"DoS/DDoS",2:"PortScan",3:"BruteForce",4:"Botnet",5:"WebAttack"}
print("\nEdge class distribution:")
for cls_id, cls_name in CLASS_NAMES.items():
    print(f"  Class {cls_id} ({cls_name}): {(edge_label == cls_id).sum().item()}")

print(f"\nTrain edges: {data.train_mask.sum().item()}")
print(f"Val edges:   {data.val_mask.sum().item()}")
print(f"Test edges:  {data.test_mask.sum().item()}")