# app.py
# Run from project root: streamlit run app.py

import sys, os, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import streamlit as st
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
import networkx as nx
import traceback

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from Scripts.prepare_graph import data
from Models.graphsage_model import GraphSAGE

# ─────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NIDS Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Syne', sans-serif; background-color: #0a0e1a; color: #e2e8f0; }
    .main { background-color: #0a0e1a; }
    .stApp { background-color: #0a0e1a; }
    h1, h2, h3 { font-family: 'Syne', sans-serif; font-weight: 800; }
    .metric-card {
        background: linear-gradient(135deg, #111827 0%, #1a2235 100%);
        border: 1px solid #1e3a5f; border-radius: 12px; padding: 20px;
        text-align: center; box-shadow: 0 4px 24px rgba(0,100,255,0.08);
        animation: cardFadeIn 0.6s ease-out both;
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        border-color: #38bdf8;
        box-shadow: 0 10px 32px rgba(56,189,248,0.18);
    }
    @keyframes cardFadeIn {
        from { opacity: 0; transform: translateY(10px) scale(0.97); }
        to   { opacity: 1; transform: translateY(0) scale(1); }
    }
    @property --num {
        syntax: '<integer>';
        initial-value: 0;
        inherits: false;
    }
    .metric-value.countup {
        counter-reset: num var(--num);
        animation: countup 1.4s ease-out forwards;
    }
    .metric-value.countup::after { content: counter(num); }
    @keyframes countup { from { --num: 0; } }
    .metric-value { font-family: 'JetBrains Mono', monospace; font-size: 2.2rem; font-weight: 700; color: #38bdf8; line-height: 1; }
    .metric-label { font-size: 0.75rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.1em; margin-top: 6px; }
    .metric-delta { font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; color: #4ade80; margin-top: 4px; }
    .section-header {
        font-family: 'Syne', sans-serif; font-size: 1.1rem; font-weight: 700;
        color: #94a3b8; text-transform: uppercase; letter-spacing: 0.15em;
        border-bottom: 1px solid #1e3a5f; padding-bottom: 8px; margin-bottom: 16px;
    }
    div[data-testid="stSidebar"] { background-color: #0d1220; border-right: 1px solid #1e3a5f; }
    .title-glow { text-shadow: 0 0 40px rgba(56, 189, 248, 0.4); color: #f0f9ff; }

    /* ── Top navigation bar ────────────────────────────── */
    .navbar-logo {
        font-family: 'Syne', sans-serif; font-weight: 800; font-size: 1.4rem;
        color: #f0f9ff; padding-top: 4px;
    }
    div[data-testid="stRadio"] > label { display: none; }
    div[role="radiogroup"] {
        flex-direction: row; flex-wrap: wrap; gap: 10px; justify-content: flex-end;
        padding-top: 4px;
    }
    div[role="radiogroup"] label {
        background-color: #111827; border: 1px solid #1e3a5f; border-radius: 999px;
        padding: 8px 22px; margin: 0; transition: all 0.15s ease;
    }
    div[role="radiogroup"] label > div:first-child { display: none; }
    div[role="radiogroup"] label > div:last-child {
        color: #94a3b8; font-family: 'Syne', sans-serif; font-weight: 700;
        font-size: 0.85rem; letter-spacing: 0.05em;
    }
    div[role="radiogroup"] label:hover {
        border-color: #38bdf8; background-color: #1a2235;
    }
    div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(135deg, #1e3a5f 0%, #38bdf8 160%);
        border-color: #38bdf8; box-shadow: 0 0 16px rgba(56,189,248,0.35);
    }
    div[role="radiogroup"] label:has(input:checked) > div:last-child { color: #f0f9ff; }
    .top-nav-divider { border-color: #1e3a5f; margin-top: 4px; margin-bottom: 18px; }

    /* ── Live status badge ─────────────────────────────── */
    .live-badge {
        display: inline-flex; align-items: center; gap: 6px;
        font-family: 'JetBrains Mono', monospace; font-size: 0.7rem;
        color: #4ade80; text-transform: uppercase; letter-spacing: 0.15em;
        font-weight: 700; margin-top: 4px;
    }
    .live-dot {
        width: 8px; height: 8px; border-radius: 50%; background: #4ade80;
        box-shadow: 0 0 6px #4ade80; animation: pulseDot 1.6s ease-in-out infinite;
    }
    @keyframes pulseDot {
        0%, 100% { opacity: 1; transform: scale(1); }
        50%      { opacity: 0.35; transform: scale(0.7); }
    }

    /* ── Upload zone ────────────────────────────────────── */
    .upload-card {
        background: linear-gradient(135deg, #111827 0%, #1a2235 100%);
        border: 1px solid #1e3a5f; border-radius: 12px;
        padding: 28px; text-align: center; margin-bottom: 4px;
        box-shadow: 0 4px 24px rgba(0,100,255,0.08);
        animation: cardFadeIn 0.6s ease-out both;
    }
    .upload-icon { font-size: 2.2rem; margin-bottom: 6px; }
    .upload-title {
        font-family: 'Syne', sans-serif; font-weight: 800; font-size: 1.15rem; color: #f0f9ff;
    }
    .upload-subtitle { font-size: 0.85rem; color: #64748b; margin-top: 4px; }
    [data-testid="stFileUploaderDropzone"] {
        background: linear-gradient(135deg, #0d1422 0%, #141b2e 100%) !important;
        border: 2px dashed #1e3a5f !important; border-radius: 12px !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 24px rgba(56,189,248,0.15);
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────
CLASS_NAMES  = ["BENIGN", "DoS/DDoS", "PortScan", "BruteForce", "Botnet", "WebAttack"]
ATTACK_NAMES = ["DoS/DDoS", "PortScan", "BruteForce", "Botnet", "WebAttack"]
CLASS_COLORS = {
    "BENIGN":     "#22c55e",
    "DoS/DDoS":   "#ef4444",
    "PortScan":   "#f97316",
    "BruteForce": "#eab308",
    "Botnet":     "#a78bfa",
    "WebAttack":  "#38bdf8",
}
# 24 edge features matching prepare_graph.py
FEATURE_COLS = [
    "Destination Port", "Flow Duration",
    "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Fwd IAT Mean", "Fwd IAT Std",
    "SYN Flag Count", "RST Flag Count", "ACK Flag Count",
    "Bwd Packets/s", "Fwd Packet Length Mean",
    "PSH Flag Count", "URG Flag Count", "Avg Fwd Segment Size",
    "Init_Win_bytes_forward", "Active Mean", "Idle Mean",
    "Packet Length Variance",
]

# ─────────────────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    device   = torch.device("cpu")
    data_obj = data.to(device)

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

    gnn = GraphSAGE(
        in_channels=data_obj.num_node_features,
        hidden_channels=64, out_channels=64,
    ).to(device)

    in_dim      = 64 * 2 + data_obj.edge_attr.shape[1]   # 152
    head_binary = BinaryHead(in_dim).to(device)

    gnn.load_state_dict(torch.load("Models/gnn_model.pt",    map_location=device))
    head_binary.load_state_dict(torch.load("Models/head_binary.pt", map_location=device))

    with open("Models/lda_attack.pkl", "rb") as f:
        lda_bundle = pickle.load(f)
    lda    = lda_bundle['lda']
    scaler = lda_bundle['scaler']

    gnn.eval(); head_binary.eval()
    return gnn, head_binary, lda, scaler, data_obj, device, in_dim


@st.cache_data
def get_predictions():
    gnn, head_binary, lda, scaler, data_obj, device, in_dim = load_models()

    with torch.no_grad():
        z       = gnn(data_obj.x, data_obj.edge_index)
        src     = data_obj.edge_index[0]
        dst     = data_obj.edge_index[1]
        emb     = torch.cat([z[src], z[dst], data_obj.edge_attr], dim=1)

        # Stage 1: binary
        bin_logits  = head_binary(emb)
        bin_probs   = F.softmax(bin_logits, dim=1)
        bin_pred    = bin_logits.argmax(dim=1)

    emb_np      = emb.cpu().numpy()
    bin_pred_np = bin_pred.cpu().numpy()
    attack_prob = bin_probs[:, 1].cpu().numpy()

    # Stage 2: LDA attack type
    all_emb_sc   = scaler.transform(emb_np)
    atk_type_all = lda.predict(all_emb_sc)            # 0-4 → attack class index
    final_pred   = np.where(bin_pred_np == 0, 0, atk_type_all + 1)  # 0-5

    # Test set
    te_mask      = data_obj.test_mask.cpu().numpy()
    te_labels    = data_obj.edge_label[data_obj.test_mask].cpu().numpy()
    te_pred      = final_pred[te_mask]
    te_prob      = attack_prob[te_mask]

    # Binary labels for ROC
    te_labels_bin = (te_labels > 0).astype(int)
    te_pred_bin   = (te_pred   > 0).astype(int)

    return {
        "test_labels":     te_labels,
        "test_labels_bin": te_labels_bin,
        "final_pred":      te_pred,
        "final_pred_bin":  te_pred_bin,
        "attack_prob":     te_prob,
    }


@st.cache_data
def load_landing_dataset():
    """Cached load of the static dataset used to build the landing-page graph."""
    df = pd.read_csv("Data/Raw/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
                     low_memory=False)
    df.columns = df.columns.str.strip()
    df = df[df["Label"].isin(["BENIGN", "DDoS"])].sample(min(6000, len(df)), random_state=42).copy()
    df["Label_enc"] = (df["Label"] == "DDoS").astype(int)
    df["cls"] = df["Label"].map({"BENIGN": "BENIGN", "DDoS": "DoS/DDoS"})
    return df


# ─────────────────────────────────────────────────────────
# TOP NAVIGATION
# ─────────────────────────────────────────────────────────
PAGE_OPTIONS = ["Graph Visualisation", "Model Performance", "Live Classifier", "Overview"]

nav_logo, nav_menu = st.columns([1, 2.6])
with nav_logo:
    st.markdown("""<div class='navbar-logo'>🛡️ NIDS</div>
    <div class='live-badge'><span class='live-dot'></span>System Online</div>""", unsafe_allow_html=True)
with nav_menu:
    page = st.radio(
        "Navigation", PAGE_OPTIONS, horizontal=True,
        label_visibility="collapsed", key="nav_page"
    )
st.markdown("<hr class='top-nav-divider'>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# PAGE: OVERVIEW
# ─────────────────────────────────────────────────────────
if page == "Overview":
    st.markdown("<h1 class='title-glow'>Network Intrusion Detection System</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#64748b;'>GraphSAGE GNN + LDA · Diffusion-Augmented · CICIDS 2017 · 6-Class Classification</p>", unsafe_allow_html=True)
    st.markdown("<p style='color:#64748b;font-size:0.8rem;'>Dataset: CICIDS 2017 &nbsp;·&nbsp; Classes: 6 (BENIGN + 5 attacks) &nbsp;·&nbsp; Total Flows: 299,997</p>", unsafe_allow_html=True)
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""<div class='metric-card'>
            <div class='metric-value'>300K</div>
            <div class='metric-label'>Network Flows</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""<div class='metric-card'>
            <div class='metric-value'>24,855</div>
            <div class='metric-label'>Service Nodes</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""<div class='metric-card'>
            <div class='metric-value'>0.91</div>
            <div class='metric-label'>Macro F1 Score</div>
            <div class='metric-delta'>6-class classification</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        st.markdown("""<div class='metric-card'>
            <div class='metric-value'>99%</div>
            <div class='metric-label'>Accuracy</div>
            <div class='metric-delta'>Test set</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>System Architecture</div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        **Stage 1 — GraphSAGE GNN + Binary Head**
        - 299,997 flows modelled as a graph
        - 24,855 virtual service nodes
        - 24 discriminative edge features
        - 64-dim node embeddings → 152-dim edge embeddings
        - Binary classifier: BENIGN vs ATTACK
        - **F1 = 1.00** on validation set
        """)
    with col2:
        st.markdown("""
        **Stage 2 — LDA Attack Classifier**
        - Operates on frozen GNN embeddings
        - Closed-form fit on full training set
        - Immune to batch-level class imbalance
        - Classifies: DoS · PortScan · BruteForce · Botnet · WebAttack
        - Diagnostic: LDA separability ≥ 0.95 for all classes
        - **Macro F1 = 0.91**
        """)
    with col3:
        st.markdown("""
        **Diffusion Model — Generative Augmentation**
        - Trained per minority class in embedding space
        - Quality-filtered synthetic generation
        - Botnet: 145 → 1,000 samples attempted
        - WebAttack: 153 → 1,000 samples attempted
        - Quality filter: samples within 3σ of real centroid
        - Result: filter correctly rejected noise samples; LDA retrained on real data only
        """)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>Class Distribution</div>", unsafe_allow_html=True)

    counts = [240960, 40285, 16847, 1467, 207, 231]
    colors = [CLASS_COLORS[c] for c in CLASS_NAMES]
    fig = go.Figure(go.Pie(
        labels=CLASS_NAMES, values=counts, hole=0.6,
        marker=dict(colors=colors),
        textfont=dict(family="JetBrains Mono", size=12),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8"), legend=dict(font=dict(color="#94a3b8")),
        margin=dict(t=20, b=20), height=320,
        annotations=[dict(text="299,997<br>flows", x=0.5, y=0.5,
                         font_size=14, font_color="#94a3b8", showarrow=False)]
    )
    st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────
# PAGE: MODEL PERFORMANCE
# ─────────────────────────────────────────────────────────
elif page == "Model Performance":
    st.markdown("<h1 class='title-glow'>Model Performance</h1>", unsafe_allow_html=True)
    st.markdown("---")

    with st.spinner("Computing predictions on test set..."):
        results = get_predictions()

    labels     = results["test_labels"]
    labels_bin = results["test_labels_bin"]
    pred       = results["final_pred"]
    pred_bin   = results["final_pred_bin"]
    atk_prob   = results["attack_prob"]

    acc      = (pred == labels).mean()
    macro_f1 = f1_score(labels, pred, average='macro', zero_division=0)
    per_cls  = f1_score(labels, pred, average=None,    zero_division=0)

    # ── Top metrics ──────────────────────────────────────
    st.markdown("<div class='section-header'>Test Set — Key Metrics</div>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class='metric-card' style='border-top:3px solid #38bdf8;'>
            <div class='metric-label' style='margin-bottom:10px;'>Overall Accuracy</div>
            <div class='metric-value'>{acc:.1%}</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class='metric-card' style='border-top:3px solid #4ade80;'>
            <div class='metric-label' style='margin-bottom:10px;'>Macro F1</div>
            <div class='metric-value' style='color:#4ade80;'>{macro_f1:.4f}</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        binary_f1 = f1_score(labels_bin, pred_bin, average='macro', zero_division=0)
        st.markdown(f"""<div class='metric-card' style='border-top:3px solid #a78bfa;'>
            <div class='metric-label' style='margin-bottom:10px;'>Binary F1 (BENIGN/ATTACK)</div>
            <div class='metric-value' style='color:#a78bfa;'>{binary_f1:.4f}</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        n_classes_detected = len(np.unique(pred))
        st.markdown(f"""<div class='metric-card' style='border-top:3px solid #fbbf24;'>
            <div class='metric-label' style='margin-bottom:10px;'>Classes Detected</div>
            <div class='metric-value' style='color:#fbbf24;'>{n_classes_detected}/6</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Per-class F1 bar chart ────────────────────────────
    st.markdown("<div class='section-header'>Per-Class F1 Score</div>", unsafe_allow_html=True)
    fig = go.Figure(go.Bar(
        x=CLASS_NAMES,
        y=per_cls,
        marker_color=[CLASS_COLORS[c] for c in CLASS_NAMES],
        text=[f"{v:.2f}" for v in per_cls],
        textposition="outside",
        textfont=dict(family="JetBrains Mono", color="#94a3b8"),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", family="Syne"),
        yaxis=dict(title="F1 Score", range=[0, 1.1], gridcolor="#1e3a5f", color="#64748b"),
        xaxis=dict(color="#64748b"),
        showlegend=False, height=350, margin=dict(t=40, b=20),
    )
    fig.add_hline(y=0.9, line_dash="dash", line_color="#475569",
                  annotation_text="0.90 target", annotation_font_color="#475569")
    st.plotly_chart(fig, use_container_width=True)

    # ── Confusion matrix ──────────────────────────────────
    st.markdown("<div class='section-header'>Confusion Matrix</div>", unsafe_allow_html=True)
    cm = confusion_matrix(labels, pred, labels=list(range(6)))
    fig = go.Figure(go.Heatmap(
        z=cm,
        x=CLASS_NAMES, y=CLASS_NAMES,
        colorscale=[[0, "#0a0e1a"], [0.5, "#1e3a5f"], [1, "#38bdf8"]],
        text=cm, texttemplate="%{text}",
        textfont=dict(family="JetBrains Mono", size=12),
        hovertemplate="True: %{y}<br>Pred: %{x}<br>Count: %{z}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", family="Syne"),
        xaxis=dict(title="Predicted", color="#64748b"),
        yaxis=dict(title="True", color="#64748b", autorange="reversed"),
        height=420, margin=dict(t=20, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Diffusion model section ───────────────────────────
    st.markdown("<div class='section-header'>Diffusion Model — Generative Augmentation Results</div>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""<div class='metric-card'>
            <div class='metric-value' style='color:#a78bfa;'>145→145</div>
            <div class='metric-label'>Botnet samples</div>
            <div class='metric-delta' style='color:#ef4444;'>Filter rejected synthetic</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""<div class='metric-card'>
            <div class='metric-value' style='color:#a78bfa;'>153→153</div>
            <div class='metric-label'>WebAttack samples</div>
            <div class='metric-delta' style='color:#ef4444;'>Filter rejected synthetic</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""<div class='metric-card'>
            <div class='metric-value' style='color:#4ade80;'>0.91</div>
            <div class='metric-label'>Final Macro F1</div>
            <div class='metric-delta'>Real data · LDA classifier</div>
        </div>""", unsafe_allow_html=True)

    st.info(
        "The diffusion model was trained on Botnet and WebAttack embeddings in 152-dim GNN space. "
        "A quality filter (3σ from class centroid) correctly identified that generated samples "
        "were noise rather than realistic attack flows — a known limitation when sample count "
        "(145–153) is close to embedding dimensionality (152). "
        "The LDA was refitted on real training data only, preserving the 0.91 macro-F1 result."
    )


# ─────────────────────────────────────────────────────────
# SHARED: build graph JSON for D3 force simulation
# ─────────────────────────────────────────────────────────
def build_graph_json(df_g, label_col="Label_enc", port_col="Destination Port",
                     class_col=None, max_nodes=100, window=40, max_edges=600):
    """
    Returns (nodes_json, edges_json, stats_dict) for the D3 force graph.
    Works with both the static dataset and uploaded CSVs.
    """
    import json
    df_g = df_g.copy()
    df_g[port_col] = pd.to_numeric(df_g[port_col], errors="coerce").fillna(0).astype(int)
    df_g = df_g.reset_index(drop=True)

    agg = {label_col: ["count", "mean"]}
    port_stats = df_g.groupby(port_col).agg(agg)
    port_stats.columns = ["flow_count", "attack_ratio"]
    port_stats = port_stats.reset_index()

    if class_col and class_col in df_g.columns:
        dom = (df_g.groupby(port_col)[class_col]
               .agg(lambda x: x.value_counts().index[0])
               .reset_index().rename(columns={class_col: "dominant"}))
        port_stats = port_stats.merge(dom, on=port_col, how="left")
    else:
        port_stats["dominant"] = port_stats[label_col if label_col in port_stats else "attack_ratio"].apply(
            lambda x: "DoS/DDoS" if x > 0.5 else "BENIGN"
        )

    # Forward/backward packet ratio per port (used for role assignment)
    fwd_col, bwd_col = "Total Fwd Packets", "Total Backward Packets"
    if fwd_col in df_g.columns and bwd_col in df_g.columns:
        fb = df_g[[port_col, fwd_col, bwd_col]].copy()
        fb[fwd_col] = pd.to_numeric(fb[fwd_col], errors="coerce").fillna(0)
        fb[bwd_col] = pd.to_numeric(fb[bwd_col], errors="coerce").fillna(0)
        fb_stats = fb.groupby(port_col).agg(
            fwd_sum=(fwd_col, "sum"), bwd_sum=(bwd_col, "sum")
        ).reset_index()
        fb_stats["fwd_bwd_ratio"] = fb_stats["fwd_sum"] / fb_stats["bwd_sum"].replace(0, 1e-8)
        port_stats = port_stats.merge(fb_stats[[port_col, "fwd_bwd_ratio"]], on=port_col, how="left")
    else:
        port_stats["fwd_bwd_ratio"] = 1.0
    port_stats["fwd_bwd_ratio"] = port_stats["fwd_bwd_ratio"].fillna(1.0)

    # Node degree (flow count) median, used as the threshold for role assignment
    degree_median = port_stats["flow_count"].median() if len(port_stats) else 1

    top = port_stats.nlargest(max_nodes, "flow_count")
    port_set = set(top[port_col].tolist())
    p2s = top.set_index(port_col)

    df_top = df_g[df_g[port_col].isin(port_set)].copy()
    df_top["_win"] = df_top.index // window

    edge_list = []
    for _, grp in df_top.groupby("_win")[port_col]:
        pts = list(grp.unique())
        for i in range(len(pts)):
            for j in range(i+1, len(pts)):
                edge_list.append((int(pts[i]), int(pts[j])))

    # Deduplicate edges and cap
    seen = set(); dedup = []
    for a, b in edge_list:
        k = (min(a,b), max(a,b))
        if k not in seen:
            seen.add(k); dedup.append({"source": a, "target": b})
        if len(dedup) >= max_edges:
            break

    nodes = []
    for _, row in top.iterrows():
        port = int(row[port_col])
        role = assign_node_role(
            attack_ratio=float(row["attack_ratio"]),
            degree=float(row["flow_count"]),
            fwd_bwd_ratio=float(row["fwd_bwd_ratio"]),
            degree_median=float(degree_median),
        )
        nodes.append({
            "id":    port,
            "label": str(port),
            "flows": int(row["flow_count"]),
            "ar":    float(row["attack_ratio"]),
            "cls":   str(row.get("dominant", "BENIGN")),
            "role":  role,
        })

    stats = {
        "n_ports":      len(nodes),
        "n_edges":      len(dedup),
        "attack_flows": int((df_g[label_col] > 0).sum()),
        "total_flows":  len(df_g),
    }
    return json.dumps(nodes), json.dumps(dedup), stats


def _safe_numeric_series(df, col, default=0.0):
    """Return a numeric pandas Series for a column, or a default-filled series if missing."""
    if col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
    else:
        s = pd.Series(default, index=df.index, dtype="float64")
    return s.replace([np.inf, -np.inf], np.nan).fillna(default)


def assign_node_role(attack_ratio, degree, fwd_bwd_ratio, degree_median):
    """
    Role heuristic aligned with Scripts/prepare_graph.py:
    0 = Normal Client
    1 = Scanning Source
    2 = Victim Server
    3 = C2/Botnet Node
    """
    high_attack = attack_ratio > 0.5
    high_degree = degree > degree_median
    high_ratio = fwd_bwd_ratio > 5.0

    if high_attack and high_degree:
        return "Victim Server"
    if high_attack and not high_degree:
        return "C2/Botnet Node"
    if (not high_attack) and high_ratio:
        return "Scanning Source"
    return "Normal Client"


def build_uploaded_node_role_tables(df_upload, final_pred, pred_labels):
    """
    Build role-aware node tables for the uploaded virtual graph.

    Virtual graph design:
    - Each uploaded flow row is treated as a flow node.
    - Each unique Destination Port is treated as a service node.
    - Each flow node connects to its destination service node.
    """
    df_r = df_upload.copy().reset_index(drop=True)
    df_r["_pred_id"] = np.array(final_pred, dtype=int)
    df_r["_pred_label"] = pred_labels
    df_r["_is_attack"] = (df_r["_pred_id"] > 0).astype(float)

    # Numeric columns used for role heuristics.
    df_r["_dst_port"] = _safe_numeric_series(df_r, "Destination Port").astype(int)
    df_r["_duration"] = _safe_numeric_series(df_r, "Flow Duration")
    df_r["_fwd_pkts"] = _safe_numeric_series(df_r, "Total Fwd Packets")
    df_r["_bwd_pkts"] = _safe_numeric_series(df_r, "Total Backward Packets")
    df_r["_fwd_bytes"] = _safe_numeric_series(df_r, "Total Length of Fwd Packets")
    df_r["_bwd_bytes"] = _safe_numeric_series(df_r, "Total Length of Bwd Packets")
    df_r["_total_bytes"] = df_r["_fwd_bytes"] + df_r["_bwd_bytes"]
    df_r["_fwd_bwd_ratio"] = df_r["_fwd_pkts"] / np.maximum(df_r["_bwd_pkts"], 1e-8)

    # Flow nodes: one node per uploaded row.
    flow_degree = 1
    service_degree_median = df_r.groupby("_dst_port").size().median() if len(df_r) else 1
    flow_roles = [
        assign_node_role(
            attack_ratio=float(a),
            degree=flow_degree,
            fwd_bwd_ratio=float(r),
            degree_median=service_degree_median
        )
        for a, r in zip(df_r["_is_attack"], df_r["_fwd_bwd_ratio"])
    ]

    flow_nodes = pd.DataFrame({
        "Node ID": ["flow_" + str(i) for i in df_r.index],
        "Node Type": "Flow Node",
        "Role": flow_roles,
        "Connected Service Port": df_r["_dst_port"],
        "Dominant Class": df_r["_pred_label"],
        "Attack Ratio": df_r["_is_attack"].round(3),
        "Degree": 1,
        "Total Bytes": df_r["_total_bytes"].round(2),
        "Avg Flow Duration": df_r["_duration"].round(2),
        "Avg Fwd Packets": df_r["_fwd_pkts"].round(2),
        "Avg Bwd Packets": df_r["_bwd_pkts"].round(2),
    })

    # Service nodes: one node per destination port.
    if len(df_r) == 0:
        service_nodes = pd.DataFrame(columns=flow_nodes.columns)
    else:
        grouped = df_r.groupby("_dst_port")
        service_nodes = grouped.agg(
            Degree=("_dst_port", "count"),
            Attack_Ratio=("_is_attack", "mean"),
            Total_Bytes=("_total_bytes", "sum"),
            Avg_Flow_Duration=("_duration", "mean"),
            Avg_Fwd_Packets=("_fwd_pkts", "mean"),
            Avg_Bwd_Packets=("_bwd_pkts", "mean"),
            Fwd_Bwd_Ratio=("_fwd_bwd_ratio", "mean"),
        ).reset_index()

        dominant = grouped["_pred_label"].agg(lambda x: x.value_counts().index[0]).reset_index()
        service_nodes = service_nodes.merge(dominant, on="_dst_port", how="left")

        deg_median = service_nodes["Degree"].median() if len(service_nodes) else 1
        service_nodes["Role"] = service_nodes.apply(
            lambda row: assign_node_role(
                attack_ratio=float(row["Attack_Ratio"]),
                degree=float(row["Degree"]),
                fwd_bwd_ratio=float(row["Fwd_Bwd_Ratio"]),
                degree_median=float(deg_median)
            ),
            axis=1
        )

        service_nodes = service_nodes.rename(columns={
            "_dst_port": "Connected Service Port",
            "_pred_label": "Dominant Class",
            "Attack_Ratio": "Attack Ratio",
            "Total_Bytes": "Total Bytes",
            "Avg_Flow_Duration": "Avg Flow Duration",
            "Avg_Fwd_Packets": "Avg Fwd Packets",
            "Avg_Bwd_Packets": "Avg Bwd Packets",
        })
        service_nodes.insert(0, "Node ID", "service_port_" + service_nodes["Connected Service Port"].astype(str))
        service_nodes.insert(1, "Node Type", "Service Node")
        service_nodes = service_nodes[
            [
                "Node ID", "Node Type", "Role", "Connected Service Port", "Dominant Class",
                "Attack Ratio", "Degree", "Total Bytes", "Avg Flow Duration",
                "Avg Fwd Packets", "Avg Bwd Packets"
            ]
        ]

    combined = pd.concat([service_nodes, flow_nodes], ignore_index=True)
    role_counts = combined["Role"].value_counts().reset_index()
    role_counts.columns = ["Role", "Node Count"]

    return combined, service_nodes, flow_nodes, role_counts


def render_d3_graph(nodes_json, edges_json, title="Network Graph", height=660):
    """Render an interactive D3 force-directed graph as an HTML component."""
    import streamlit.components.v1 as components

    html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {{ margin:0; background:#0a0e1a; font-family:'JetBrains Mono',monospace; overflow:hidden; }}
  #graph-wrap {{ position:relative; width:100%; height:{height}px; }}
  svg {{ width:100%; height:100%; }}
  .node circle {{ stroke-width:3px; cursor:pointer; transition:opacity .2s, stroke-width .15s; paint-order:stroke; }}
  .node circle:hover {{ stroke-width:5px; }}
  .node text {{ font-size:9px; fill:#64748b; pointer-events:none; }}
  .link {{ stroke:#1e3a5f; stroke-opacity:0.5; fill:none; }}
  .link.attack {{ stroke:#ef4444; stroke-opacity:0.6; }}
  #tooltip {{
    position:absolute; background:rgba(13,18,32,0.96); border:1px solid #1e3a5f;
    border-radius:8px; padding:10px 14px; color:#e2e8f0; font-size:12px;
    pointer-events:none; display:none; max-width:200px; line-height:1.6;
    box-shadow:0 4px 24px rgba(0,0,255,.15);
  }}
  #controls {{
    position:absolute; top:12px; right:12px; display:flex; flex-direction:column; gap:6px;
  }}
  .ctrl-btn {{
    background:rgba(13,18,32,0.9); border:1px solid #1e3a5f; color:#94a3b8;
    padding:6px 12px; border-radius:6px; cursor:pointer; font-size:11px;
    font-family:'JetBrains Mono',monospace; transition:all .15s;
  }}
  .ctrl-btn:hover {{ background:#1e3a5f; color:#e2e8f0; }}
  #legend {{
    position:absolute; bottom:12px; left:12px; display:flex; flex-wrap:wrap; gap:8px;
    align-items:center; max-width:60%;
  }}
  #role-legend {{
    position:absolute; bottom:12px; right:12px; display:flex; flex-wrap:wrap; gap:8px;
    align-items:center; max-width:38%; justify-content:flex-end;
  }}
  .legend-title {{
    width:100%; font-size:9px; color:#475569; text-transform:uppercase;
    letter-spacing:0.15em; margin-bottom:2px;
  }}
  #role-legend .legend-title {{ text-align:right; }}
  .legend-item {{
    display:flex; align-items:center; gap:5px;
    background:rgba(13,18,32,0.85); border:1px solid #1e3a5f;
    padding:3px 8px; border-radius:4px; font-size:10px; color:#94a3b8; cursor:pointer;
  }}
  .legend-dot {{ width:10px; height:10px; border-radius:50%; flex-shrink:0; }}
  .legend-ring {{ width:10px; height:10px; border-radius:50%; flex-shrink:0; background:transparent; border:2px solid #94a3b8; }}
  .legend-item.dimmed {{ opacity:0.3; }}
  #info-panel {{
    position:absolute; top:12px; left:12px;
    background:rgba(13,18,32,0.9); border:1px solid #1e3a5f;
    border-radius:8px; padding:10px 14px; color:#94a3b8; font-size:11px;
    line-height:1.8; min-width:160px; display:none;
  }}
  #info-panel h4 {{ margin:0 0 6px; color:#38bdf8; font-size:13px; }}
</style>
</head>
<body>
<div id="graph-wrap">
  <svg id="svg"></svg>
  <div id="tooltip"></div>
  <div id="info-panel"></div>
  <div id="controls">
    <button class="ctrl-btn" onclick="resetZoom()">⟳ Reset</button>
    <button class="ctrl-btn" onclick="toggleLabels()">🏷 Labels</button>
    <button class="ctrl-btn" onclick="togglePulse()">⚡ Pulse</button>
    <button class="ctrl-btn" onclick="freezeSim()">⏸ Freeze</button>
  </div>
  <div id="legend"><div class="legend-title">Traffic Class</div></div>
  <div id="role-legend"><div class="legend-title">Node Role</div></div>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.8.5/d3.min.js"></script>
<script>
const NODES = {nodes_json};
const EDGES = {edges_json};

const COLORS = {{
  "BENIGN":     "#22c55e",
  "DoS/DDoS":   "#ef4444",
  "PortScan":   "#f97316",
  "BruteForce": "#eab308",
  "Botnet":     "#a78bfa",
  "WebAttack":  "#38bdf8",
}};

const ROLE_COLORS = {{
  "Normal Client":   "#22c55e",
  "Scanning Source": "#f97316",
  "Victim Server":   "#ef4444",
  "C2/Botnet Node":  "#a78bfa",
}};

const W = document.getElementById("graph-wrap").clientWidth;
const H = {height};
let showLabels = true, pulseOn = true, frozen = false;

// ── SVG + zoom ──────────────────────────────────────────
const svg = d3.select("#svg");
const g   = svg.append("g");

const zoom = d3.zoom()
  .scaleExtent([0.2, 8])
  .on("zoom", e => g.attr("transform", e.transform));
svg.call(zoom);

// ── Legend ──────────────────────────────────────────────
const classes = [...new Set(NODES.map(n => n.cls))].sort();
const legend  = document.getElementById("legend");
classes.forEach(cls => {{
  const item = document.createElement("div");
  item.className = "legend-item";
  item.dataset.cls = cls;
  item.innerHTML = `<div class="legend-dot" style="background:${{COLORS[cls] || "#64748b"}}"></div>${{cls}}`;
  item.onclick = () => filterByClass(cls);
  legend.appendChild(item);
}});

const roles = [...new Set(NODES.map(n => n.role))].filter(Boolean).sort();
const roleLegend = document.getElementById("role-legend");
roles.forEach(role => {{
  const item = document.createElement("div");
  item.className = "legend-item";
  item.dataset.role = role;
  item.innerHTML = `<div class="legend-ring" style="border-color:${{ROLE_COLORS[role] || "#94a3b8"}}"></div>${{role}}`;
  item.onclick = () => filterByRole(role);
  roleLegend.appendChild(item);
}});

// ── Force simulation ────────────────────────────────────
const sim = d3.forceSimulation(NODES)
  .force("link",   d3.forceLink(EDGES).id(d => d.id).distance(d => 60))
  .force("charge", d3.forceManyBody().strength(-120))
  .force("center", d3.forceCenter(W/2, H/2))
  .force("collide", d3.forceCollide().radius(d => nodeR(d) + 4));

// ── Edges ────────────────────────────────────────────────
const link = g.append("g").selectAll("line")
  .data(EDGES).join("line")
  .attr("class", d => {{
    const s = NODES.find(n => n.id === (d.source.id ?? d.source));
    const t = NODES.find(n => n.id === (d.target.id ?? d.target));
    return "link" + (s && t && (s.ar > 0.3 || t.ar > 0.3) ? " attack" : "");
  }})
  .attr("stroke-width", 0.8);

// ── Nodes ────────────────────────────────────────────────
const node = g.append("g").selectAll("g")
  .data(NODES).join("g")
  .attr("class", "node")
  .call(d3.drag()
    .on("start", (e, d) => {{ if (!e.active) sim.alphaTarget(0.3).restart(); d.fx=d.x; d.fy=d.y; }})
    .on("drag",  (e, d) => {{ d.fx=e.x; d.fy=e.y; }})
    .on("end",   (e, d) => {{ if (!e.active) sim.alphaTarget(0); if(!frozen){{d.fx=null;d.fy=null;}} }}))
  .on("click",  (e, d) => showInfo(d))
  .on("mouseover", (e, d) => showTooltip(e, d))
  .on("mouseout",  ()    => hideTooltip());

node.append("circle")
  .attr("r",    d => nodeR(d))
  .attr("fill", d => COLORS[d.cls] || "#64748b")
  .attr("fill-opacity", 0.85)
  .attr("stroke", d => ROLE_COLORS[d.role] || "#475569");

const labels = node.append("text")
  .attr("dx", d => nodeR(d) + 3)
  .attr("dy", "0.35em")
  .text(d => d.label);

// ── Pulse rings on attack nodes ──────────────────────────
const pulseNodes = NODES.filter(n => n.ar > 0.5);
let pulseCircles = null;

function startPulse() {{
  if (pulseCircles) pulseCircles.remove();
  pulseCircles = g.append("g").selectAll("circle")
    .data(pulseNodes).join("circle")
    .attr("fill", "none")
    .attr("stroke", d => COLORS[d.cls] || "#ef4444")
    .attr("stroke-opacity", 0.6)
    .attr("r", d => nodeR(d));

  function pulseTick() {{
    if (!pulseOn) return;
    pulseCircles
      .attr("cx", d => d.x)
      .attr("cy", d => d.y)
      .transition().duration(1200).ease(d3.easeCubicOut)
      .attr("r",             d => nodeR(d) * 3)
      .attr("stroke-opacity", 0)
      .on("end", function() {{
        d3.select(this)
          .attr("r", d => nodeR(d))
          .attr("stroke-opacity", 0.6);
        if (pulseOn) setTimeout(pulseTick, Math.random() * 600);
      }});
  }}
  pulseTick();
}}
startPulse();

// ── Tick ────────────────────────────────────────────────
sim.on("tick", () => {{
  link
    .attr("x1", d => d.source.x).attr("y1", d => d.source.y)
    .attr("x2", d => d.target.x).attr("y2", d => d.target.y);
  node.attr("transform", d => `translate(${{d.x}},${{d.y}})`);
  if (pulseCircles) pulseCircles.attr("cx", d => d.x).attr("cy", d => d.y);
}});

// ── Helpers ─────────────────────────────────────────────
function nodeR(d) {{ return Math.max(6, Math.min(30, Math.sqrt(d.flows) * 1.4)); }}

function showTooltip(e, d) {{
  const t = document.getElementById("tooltip");
  t.innerHTML = `
    <b style="color:${{COLORS[d.cls]||'#fff'}}">${{d.cls}}</b><br>
    Port: <b>${{d.id}}</b><br>
    Role: <b style="color:${{ROLE_COLORS[d.role]||'#94a3b8'}}">${{d.role || 'N/A'}}</b><br>
    Flows: <b>${{d.flows.toLocaleString()}}</b><br>
    Attack ratio: <b>${{(d.ar*100).toFixed(1)}}%</b>
  `;
  t.style.display = "block";
  t.style.left = (e.offsetX + 14) + "px";
  t.style.top  = (e.offsetY - 10) + "px";
}}
function hideTooltip() {{ document.getElementById("tooltip").style.display="none"; }}

function showInfo(d) {{
  const p = document.getElementById("info-panel");
  p.style.display = "block";
  p.innerHTML = `
    <h4>Port ${{d.id}}</h4>
    Class: <span style="color:${{COLORS[d.cls]||'#fff'}}">${{d.cls}}</span><br>
    Role: <span style="color:${{ROLE_COLORS[d.role]||'#94a3b8'}}">${{d.role || 'N/A'}}</span><br>
    Flows: ${{d.flows.toLocaleString()}}<br>
    Attack ratio: ${{(d.ar*100).toFixed(1)}}%<br>
    <span style="color:#475569;font-size:10px">Click elsewhere to dismiss</span>
  `;
}}
svg.on("click", (e) => {{
  if (e.target === svg.node()) document.getElementById("info-panel").style.display="none";
}});

let activeClassFilter = null;
let activeRoleFilter  = null;

function applyFilters() {{
  node.style("opacity", d => {{
    const classOk = !activeClassFilter || d.cls === activeClassFilter;
    const roleOk  = !activeRoleFilter  || d.role === activeRoleFilter;
    return (classOk && roleOk) ? 1 : 0.08;
  }});
  link.style("opacity", d => {{
    const s = NODES.find(n => n.id === (d.source.id ?? d.source));
    const t = NODES.find(n => n.id === (d.target.id ?? d.target));
    const endOk = (n) => n && (!activeClassFilter || n.cls === activeClassFilter) && (!activeRoleFilter || n.role === activeRoleFilter);
    return (endOk(s) || endOk(t)) ? 0.7 : 0.03;
  }});
  document.querySelectorAll("#legend .legend-item").forEach(el => {{
    el.classList.toggle("dimmed", !!activeClassFilter && el.dataset.cls !== activeClassFilter);
  }});
  document.querySelectorAll("#role-legend .legend-item").forEach(el => {{
    el.classList.toggle("dimmed", !!activeRoleFilter && el.dataset.role !== activeRoleFilter);
  }});
}}

function filterByClass(cls) {{
  activeClassFilter = (activeClassFilter === cls) ? null : cls;
  applyFilters();
}}

function filterByRole(role) {{
  activeRoleFilter = (activeRoleFilter === role) ? null : role;
  applyFilters();
}}

function resetZoom() {{
  svg.transition().duration(500)
    .call(zoom.transform, d3.zoomIdentity.translate(0,0).scale(1));
  activeClassFilter = null;
  activeRoleFilter  = null;
  node.style("opacity", 1);
  link.style("opacity", 0.5);
  document.querySelectorAll(".legend-item").forEach(el => el.classList.remove("dimmed"));
}}

function toggleLabels() {{
  showLabels = !showLabels;
  labels.style("display", showLabels ? null : "none");
}}

function togglePulse() {{
  pulseOn = !pulseOn;
  if (pulseOn) startPulse();
  else if (pulseCircles) pulseCircles.attr("r", d => nodeR(d)).attr("stroke-opacity", 0.6);
}}

function freezeSim() {{
  frozen = !frozen;
  if (frozen) {{
    sim.stop();
    NODES.forEach(d => {{ d.fx=d.x; d.fy=d.y; }});
  }} else {{
    NODES.forEach(d => {{ d.fx=null; d.fy=null; }});
    sim.alpha(0.3).restart();
  }}
}}
</script>
</body>
</html>
"""
    components.html(html, height=height + 10, scrolling=False)


# ─────────────────────────────────────────────────────────
# PAGE: GRAPH VISUALISATION  (static dataset)
# ─────────────────────────────────────────────────────────
if page == "Graph Visualisation":
    st.markdown("<h1 class='title-glow'>Network Intrusion Detection System</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#64748b;'>Role-Aware NIDS · GraphSAGE GNN + LDA · Diffusion-Augmented · CICIDS 2017</p>", unsafe_allow_html=True)
    st.markdown("<p style='color:#64748b;'>Live network graph below — drag nodes · scroll to zoom · click legend to filter · click a node to see its role and stats</p>", unsafe_allow_html=True)
    st.markdown("---")

    try:
        with st.spinner("Building interactive graph..."):
            df = load_landing_dataset()

        nodes_json, edges_json, stats = build_graph_json(
            df, label_col="Label_enc", port_col="Destination Port",
            class_col="cls", max_nodes=100, window=40, max_edges=600
        )
        render_d3_graph(nodes_json, edges_json, height=660)

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""<div class='metric-card'>
                <div class='metric-value countup' style='--num:{stats["n_ports"]};'></div>
                <div class='metric-label'>Port Nodes</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"""<div class='metric-card'>
                <div class='metric-value countup' style='--num:{stats["n_edges"]};'></div>
                <div class='metric-label'>Edges</div>
            </div>""", unsafe_allow_html=True)
        with col3:
            st.markdown("""<div class='metric-card'>
                <div class='metric-value'>24,855</div>
                <div class='metric-label'>Total Service Nodes</div>
            </div>""", unsafe_allow_html=True)
        with col4:
            st.markdown("""<div class='metric-card'>
                <div class='metric-value'>🖱 Drag · Zoom</div>
                <div class='metric-label'>Interactive</div>
            </div>""", unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Error building graph: {e}")
        st.code(traceback.format_exc())


# ─────────────────────────────────────────────────────────
# PAGE: LIVE CLASSIFIER
# ─────────────────────────────────────────────────────────
elif page == "Live Classifier":
    st.markdown("<h1 class='title-glow'>Live Traffic Classifier</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#64748b;'>Upload a CSV of network flows. Each flow is classified into one of 6 categories.</p>", unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("""<div class='upload-card'>
        <div class='upload-icon'>📡</div>
        <div class='upload-title'>Drop a network flow CSV to begin</div>
        <div class='upload-subtitle'>Each row is classified, mapped onto the live graph, and assigned a network role</div>
    </div>""", unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")

    with st.expander("Required columns (minimum — extras are ignored)"):
        st.code(", ".join(FEATURE_COLS[:8]) + "\n+ 16 optional discriminative features", language="text")

    if uploaded:
        with st.spinner("Classifying flows..."):
            df_upload = pd.read_csv(uploaded)
            df_upload.columns = df_upload.columns.str.strip()

            # Dataset diagnostics
            st.info(f"Uploaded dataset contains {len(df_upload):,} flows.")


            # Use whichever feature cols are present; fill missing with 0
            available = [c for c in FEATURE_COLS if c in df_upload.columns]
            missing   = [c for c in FEATURE_COLS if c not in df_upload.columns]
            if missing:
                st.warning(f"{len(missing)} feature columns not found and will be zero-filled: {missing[:5]}{'...' if len(missing)>5 else ''}")

            gnn, head_binary, lda, scaler, data_obj, device, in_dim = load_models()

            # Build edge features safely
            feat_df = df_upload.reindex(columns=FEATURE_COLS, fill_value=0)

            # Convert all values to numeric
            feat_df = feat_df.apply(pd.to_numeric, errors="coerce")

            # Replace infinities with NaN
            feat_df.replace([np.inf, -np.inf], np.nan, inplace=True)

            # Warn user if invalid values were found
            invalid_count = feat_df.isna().sum().sum()
            if invalid_count > 0:
                st.warning(f"Detected and cleaned {invalid_count} invalid values (NaN/Infinity) in uploaded traffic data.")

            # Fill missing values
            feat_df.fillna(0, inplace=True)

            # Clip extreme outliers to prevent float32 overflow
            feat_df = feat_df.clip(-1e9, 1e9)

            # Convert to tensor
            edge_feat = torch.tensor(feat_df.values, dtype=torch.float32)

            # Normalise using training stats
            train_mean = data_obj.edge_attr.mean(dim=0)
            train_std  = data_obj.edge_attr.std(dim=0) + 1e-8
            edge_feat  = (edge_feat - train_mean) / train_std

            # Final cleanup after normalization
            edge_feat = torch.nan_to_num(edge_feat, nan=0.0, posinf=1e6, neginf=-1e6)

            with torch.no_grad():
                z        = gnn(data_obj.x, data_obj.edge_index)
                mean_emb = z.mean(dim=0, keepdim=True).expand(len(df_upload), -1)
                emb      = torch.cat([mean_emb, mean_emb, edge_feat], dim=1)

                # Stage 1: binary
                bin_probs = F.softmax(head_binary(emb), dim=1).cpu().numpy()
                bin_pred  = bin_probs.argmax(axis=1)
                atk_prob  = bin_probs[:, 1]

            # Stage 2: LDA
            emb_np = emb.cpu().numpy()

            # Final cleanup before scaler
            emb_np = np.nan_to_num(
                emb_np,
                nan=0.0,
                posinf=1e6,
                neginf=-1e6
            )

            # Additional safeguard against extreme values
            emb_np = np.clip(emb_np, -1e6, 1e6)

            emb_sc = scaler.transform(emb_np)
            atk_type = lda.predict(emb_sc)          # 0-4
            final_pred   = np.where(bin_pred == 0, 0, atk_type + 1)  # 0-5
            pred_labels  = [CLASS_NAMES[p] for p in final_pred]

            # Colour-coded status
            status_icons = {
                "BENIGN": "🟢 BENIGN", "DoS/DDoS": "🔴 DoS/DDoS",
                "PortScan": "🟠 PortScan", "BruteForce": "🟡 BruteForce",
                "Botnet": "🟣 Botnet", "WebAttack": "🔵 WebAttack",
            }

            df_upload["Attack Prob"]    = atk_prob.round(4)
            df_upload["Predicted Class"] = pred_labels
            df_upload["Status"]          = [status_icons[p] for p in pred_labels]

            # Role-aware node classification for uploaded virtual graph
            node_role_table, service_role_table, flow_role_table, role_counts = build_uploaded_node_role_tables(
                df_upload=df_upload,
                final_pred=final_pred,
                pred_labels=pred_labels
            )

            # Add the node roles back into the flow-level table.
            df_upload["Flow Node Role"] = flow_role_table["Role"].values
            df_upload["Service Node Role"] = df_upload["Destination Port"].map(
                service_role_table.set_index("Connected Service Port")["Role"]
            ) if "Destination Port" in df_upload.columns and len(service_role_table) > 0 else "Unknown"

            # Summary counts
            from collections import Counter
            counts = Counter(pred_labels)

            st.markdown("<div class='section-header'>Detection Summary</div>", unsafe_allow_html=True)
            cols = st.columns(6)
            for i, cls in enumerate(CLASS_NAMES):
                with cols[i]:
                    n = counts.get(cls, 0)
                    c = CLASS_COLORS[cls]
                    st.markdown(f"""<div class='metric-card'>
                        <div class='metric-value countup' style='color:{c};font-size:1.6rem;--num:{n};'></div>
                        <div class='metric-label'>{cls}</div>
                    </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Class breakdown donut
            if len(df_upload) > 0:
                fig = go.Figure(go.Pie(
                    labels=list(counts.keys()),
                    values=list(counts.values()),
                    hole=0.55,
                    marker=dict(colors=[CLASS_COLORS[k] for k in counts.keys()]),
                    textfont=dict(family="JetBrains Mono", size=12),
                ))
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#94a3b8"), legend=dict(font=dict(color="#94a3b8")),
                    height=280, margin=dict(t=10, b=10),
                )
                st.plotly_chart(fig, use_container_width=True)

            # Role-aware node table
            st.markdown("<div class='section-header'>Role-Aware Node Classification</div>", unsafe_allow_html=True)
            st.caption(
                "Each uploaded flow is treated as a flow node and each unique destination port is treated as a service node. "
                "Roles are assigned using attack ratio, node degree, and forward/backward packet behaviour."
            )

            role_cols = st.columns(4)
            role_order = ["Normal Client", "Scanning Source", "Victim Server", "C2/Botnet Node"]
            role_colors = {
                "Normal Client": "#22c55e",
                "Scanning Source": "#f97316",
                "Victim Server": "#ef4444",
                "C2/Botnet Node": "#a78bfa",
            }
            role_count_map = dict(zip(role_counts["Role"], role_counts["Node Count"]))
            for i, role_name in enumerate(role_order):
                with role_cols[i]:
                    st.markdown(f"""<div class='metric-card'>
                        <div class='metric-value countup' style='color:{role_colors[role_name]};font-size:1.4rem;--num:{role_count_map.get(role_name, 0)};'></div>
                        <div class='metric-label'>{role_name}</div>
                    </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Role distribution donut
            if role_counts["Node Count"].sum() > 0:
                fig_roles = go.Figure(go.Pie(
                    labels=role_counts["Role"], values=role_counts["Node Count"],
                    hole=0.55,
                    marker=dict(colors=[role_colors.get(r, "#64748b") for r in role_counts["Role"]]),
                    textfont=dict(family="JetBrains Mono", size=12),
                ))
                fig_roles.update_layout(
                    title=dict(text="Node Role Distribution", font=dict(color="#94a3b8", size=13)),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#94a3b8"), legend=dict(font=dict(color="#94a3b8")),
                    height=280, margin=dict(t=40, b=10),
                )
                st.plotly_chart(fig_roles, use_container_width=True)

            tab_all_nodes, tab_service_nodes, tab_flow_nodes = st.tabs([
                "All Classified Nodes", "Service Nodes", "Flow Nodes"
            ])
            with tab_all_nodes:
                st.dataframe(node_role_table, use_container_width=True, height=360)
            with tab_service_nodes:
                st.dataframe(service_role_table, use_container_width=True, height=360)
            with tab_flow_nodes:
                st.dataframe(flow_role_table, use_container_width=True, height=360)

            st.download_button(
                "Download node role classification table",
                data=node_role_table.to_csv(index=False).encode("utf-8"),
                file_name="node_role_classification.csv",
                mime="text/csv"
            )

            # Flow table
            st.markdown("<div class='section-header'>Flow-level Predictions</div>", unsafe_allow_html=True)
            display_cols = [
                "Attack Prob", "Predicted Class", "Status",
                "Flow Node Role", "Service Node Role"
            ] + available[:6]
            st.dataframe(df_upload[display_cols], use_container_width=True, height=400)

            # ── Network Graph — interactive D3 ─────────────────────
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("<div class='section-header'>Network Graph — Uploaded Flows</div>", unsafe_allow_html=True)
            st.caption("Drag nodes · Scroll to zoom · Click legend to filter by class · Click node for details · ⚡ Pulse = attack activity")
            try:
                if "Destination Port" not in df_upload.columns:
                    st.warning("No Destination Port column — cannot build graph.")
                else:
                    df_g = df_upload.copy()
                    df_g["Label_enc"] = (np.array(final_pred) > 0).astype(int)
                    df_g["cls"]       = [CLASS_NAMES[p] for p in final_pred]

                    nodes_json, edges_json, gstats = build_graph_json(
                        df_g, label_col="Label_enc", port_col="Destination Port",
                        class_col="cls", max_nodes=100, window=30, max_edges=700
                    )
                    render_d3_graph(nodes_json, edges_json, height=620)

                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.markdown(f"""<div class='metric-card'>
                            <div class='metric-value countup' style='--num:{gstats["n_ports"]};'></div>
                            <div class='metric-label'>Service Ports</div>
                        </div>""", unsafe_allow_html=True)
                    with c2:
                        st.markdown(f"""<div class='metric-card'>
                            <div class='metric-value countup' style='color:#ef4444;--num:{gstats["attack_flows"]};'></div>
                            <div class='metric-label'>Attack Flows</div>
                        </div>""", unsafe_allow_html=True)
                    with c3:
                        pct = (1 - gstats["attack_flows"]/max(gstats["total_flows"],1))*100
                        st.markdown(f"""<div class='metric-card'>
                            <div class='metric-value' style='color:#22c55e;'>{pct:.1f}%</div>
                            <div class='metric-label'>Clean Traffic</div>
                        </div>""", unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Graph error: {e}")
                st.code(traceback.format_exc())

    else:
        st.info("Upload a CSV file to classify network flows.")
        st.markdown("**Tip:** Export a sample from your CICIDS 2017 dataset to test the classifier.")