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
    initial_sidebar_state="expanded"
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
    }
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


# ─────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ NIDS")
    st.markdown("<p style='color:#64748b;font-size:0.8rem;'>Network Intrusion Detection System<br>GNN + Diffusion · Hierarchical Classifier</p>", unsafe_allow_html=True)
    st.markdown("---")
    page = st.selectbox("Navigation", ["Overview", "Model Performance", "Graph Visualisation", "Live Classifier"])
    st.markdown("---")
    st.markdown("<p style='color:#64748b;font-size:0.75rem;'>Dataset: CICIDS 2017<br>Classes: 6 (BENIGN + 5 attacks)<br>Total Flows: 299,997</p>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# PAGE: OVERVIEW
# ─────────────────────────────────────────────────────────
if page == "Overview":
    st.markdown("<h1 class='title-glow'>Network Intrusion Detection System</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#64748b;'>GraphSAGE GNN + LDA · Diffusion-Augmented · CICIDS 2017 · 6-Class Classification</p>", unsafe_allow_html=True)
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
# PAGE: GRAPH VISUALISATION
# ─────────────────────────────────────────────────────────
elif page == "Graph Visualisation":
    st.markdown("<h1 class='title-glow'>Network Graph</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#64748b;'>Top 150 most-connected service nodes. Node colour = attack ratio across all connected flows.</p>", unsafe_allow_html=True)
    st.markdown("---")

    try:
        with st.spinner("Building graph..."):
            df = pd.read_csv("Data/Raw/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
            df.columns = df.columns.str.strip()
            df = df[df["Label"].isin(["BENIGN", "DDoS"])].copy()
            df["Label_enc"] = (df["Label"] == "DDoS").astype(int)

            unique_ips = pd.unique(df[["Source IP", "Destination IP"]].values.ravel())
            ip_to_idx  = {ip: i for i, ip in enumerate(unique_ips)}
            idx_to_ip  = {i: ip for ip, i in ip_to_idx.items()}

            df["src"] = df["Source IP"].map(ip_to_idx)
            df["dst"] = df["Destination IP"].map(ip_to_idx)

            degree       = df["src"].value_counts().add(df["dst"].value_counts(), fill_value=0)
            attack_ratio = df.groupby("src")["Label_enc"].mean()

            top_nodes = degree.nlargest(150).index.tolist()
            top_set   = set(top_nodes)
            sub_edges = df[
                df["src"].isin(top_set) & df["dst"].isin(top_set)
            ][["src", "dst", "Label_enc"]].drop_duplicates().head(500)

            G   = nx.from_pandas_edgelist(sub_edges, "src", "dst", create_using=nx.DiGraph())
            pos = nx.spring_layout(G, seed=42, k=0.8)

            node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
            for node in G.nodes():
                x, y = pos[node]
                node_x.append(x); node_y.append(y)
                ip  = idx_to_ip.get(node, str(node))
                deg = degree.get(node, 0)
                ar  = attack_ratio.get(node, 0)
                node_text.append(f"IP: {ip}<br>Degree: {int(deg)}<br>Attack ratio: {ar:.2f}")
                node_color.append(ar)
                node_size.append(max(6, min(30, int(deg) / 50)))

            edge_x, edge_y = [], []
            for s, d in G.edges():
                x0, y0 = pos[s]; x1, y1 = pos[d]
                edge_x += [x0, x1, None]; edge_y += [y0, y1, None]

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines",
                                     line=dict(width=0.5, color="#1e3a5f"), hoverinfo="none"))
            fig.add_trace(go.Scatter(
                x=node_x, y=node_y, mode="markers",
                marker=dict(size=node_size, color=node_color,
                            colorscale=[[0, "#22c55e"], [0.5, "#fbbf24"], [1, "#ef4444"]],
                            colorbar=dict(title=dict(text="Attack Ratio", font=dict(color="#94a3b8")),
                                         tickfont=dict(color="#94a3b8")),
                            line=dict(width=1, color="#0a0e1a")),
                text=node_text, hovertemplate="%{text}<extra></extra>",
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                height=600, margin=dict(t=20, b=20), showlegend=False,
            )

        st.plotly_chart(fig, use_container_width=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""<div class='metric-card'>
                <div class='metric-value'>{len(unique_ips):,}</div>
                <div class='metric-label'>Unique IPs</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            st.markdown("""<div class='metric-card'>
                <div class='metric-value'>24,855</div>
                <div class='metric-label'>Service Nodes</div>
            </div>""", unsafe_allow_html=True)
        with col3:
            st.markdown("""<div class='metric-card'>
                <div class='metric-value'>🟢→🔴</div>
                <div class='metric-label'>Green = Benign · Red = Attacker</div>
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

    st.markdown("**Required columns (minimum — extras are ignored):**")
    st.code(", ".join(FEATURE_COLS[:8]) + "\n+ 16 optional discriminative features", language="text")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        with st.spinner("Classifying flows..."):
            df_upload = pd.read_csv(uploaded)
            df_upload.columns = df_upload.columns.str.strip()

            # Use whichever feature cols are present; fill missing with 0
            available = [c for c in FEATURE_COLS if c in df_upload.columns]
            missing   = [c for c in FEATURE_COLS if c not in df_upload.columns]
            if missing:
                st.warning(f"{len(missing)} feature columns not found and will be zero-filled: {missing[:5]}{'...' if len(missing)>5 else ''}")

            gnn, head_binary, lda, scaler, data_obj, device, in_dim = load_models()

            # Build edge features (fill missing cols with 0)
            feat_df   = df_upload.reindex(columns=FEATURE_COLS, fill_value=0).fillna(0)
            edge_feat = torch.tensor(feat_df.values, dtype=torch.float)

            # Normalise using training stats
            train_mean = data_obj.edge_attr.mean(dim=0)
            train_std  = data_obj.edge_attr.std(dim=0) + 1e-8
            edge_feat  = (edge_feat - train_mean) / train_std

            with torch.no_grad():
                z        = gnn(data_obj.x, data_obj.edge_index)
                mean_emb = z.mean(dim=0, keepdim=True).expand(len(df_upload), -1)
                emb      = torch.cat([mean_emb, mean_emb, edge_feat], dim=1)

                # Stage 1: binary
                bin_probs = F.softmax(head_binary(emb), dim=1).cpu().numpy()
                bin_pred  = bin_probs.argmax(axis=1)
                atk_prob  = bin_probs[:, 1]

            # Stage 2: LDA
            emb_np       = emb.cpu().numpy()
            emb_sc       = scaler.transform(emb_np)
            atk_type     = lda.predict(emb_sc)          # 0-4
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
                        <div class='metric-value' style='color:{c};font-size:1.6rem;'>{n}</div>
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

            # Flow table
            st.markdown("<div class='section-header'>Flow-level Predictions</div>", unsafe_allow_html=True)
            display_cols = ["Attack Prob", "Predicted Class", "Status"] + available[:6]
            st.dataframe(df_upload[display_cols], use_container_width=True, height=400)

            # Graph (if IP columns present)
            if "Source IP" in df_upload.columns and "Destination IP" in df_upload.columns:
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("<div class='section-header'>Network Graph — Uploaded Flows</div>", unsafe_allow_html=True)
                try:
                    with st.spinner("Building graph..."):
                        df_upload["pred_int"] = final_pred
                        df_upload["is_attack"] = (final_pred > 0).astype(int)

                        unique_ips = pd.unique(df_upload[["Source IP", "Destination IP"]].values.ravel())
                        ip_to_idx  = {ip: i for i, ip in enumerate(unique_ips)}
                        idx_to_ip  = {i: ip for ip, i in ip_to_idx.items()}
                        df_upload["src_idx"] = df_upload["Source IP"].map(ip_to_idx)
                        df_upload["dst_idx"] = df_upload["Destination IP"].map(ip_to_idx)

                        degree_u = (df_upload["src_idx"].value_counts()
                                    .add(df_upload["dst_idx"].value_counts(), fill_value=0))
                        ar_u     = df_upload.groupby("src_idx")["is_attack"].mean()

                        top_set  = set(degree_u.nlargest(150).index.tolist())
                        sub      = df_upload[
                            df_upload["src_idx"].isin(top_set) & df_upload["dst_idx"].isin(top_set)
                        ][["src_idx", "dst_idx", "is_attack"]].drop_duplicates().head(600)

                        G   = nx.from_pandas_edgelist(sub, "src_idx", "dst_idx",
                                                      edge_attr="is_attack", create_using=nx.DiGraph())
                        pos = nx.spring_layout(G, seed=42, k=0.8)

                        node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
                        for node in G.nodes():
                            x, y = pos[node]
                            node_x.append(x); node_y.append(y)
                            ip  = idx_to_ip.get(node, str(node))
                            deg = degree_u.get(node, 0)
                            ar  = ar_u.get(node, 0)
                            node_text.append(f"IP: {ip}<br>Flows: {int(deg)}<br>Attack ratio: {ar:.2f}")
                            node_color.append(ar)
                            node_size.append(max(6, min(25, int(deg) / 3)))

                        edge_x_b, edge_y_b, edge_x_a, edge_y_a = [], [], [], []
                        for s, d, attrs in G.edges(data=True):
                            x0, y0 = pos[s]; x1, y1 = pos[d]
                            if attrs.get("is_attack", 0):
                                edge_x_a += [x0, x1, None]; edge_y_a += [y0, y1, None]
                            else:
                                edge_x_b += [x0, x1, None]; edge_y_b += [y0, y1, None]

                        fig = go.Figure()
                        if edge_x_b:
                            fig.add_trace(go.Scatter(x=edge_x_b, y=edge_y_b, mode="lines",
                                                     line=dict(width=0.8, color="rgba(34,197,94,0.4)"),
                                                     name="BENIGN", hoverinfo="none"))
                        if edge_x_a:
                            fig.add_trace(go.Scatter(x=edge_x_a, y=edge_y_a, mode="lines",
                                                     line=dict(width=0.8, color="rgba(239,68,68,0.4)"),
                                                     name="ATTACK", hoverinfo="none"))
                        fig.add_trace(go.Scatter(
                            x=node_x, y=node_y, mode="markers",
                            marker=dict(size=node_size, color=node_color,
                                        colorscale=[[0,"#22c55e"],[0.5,"#fbbf24"],[1,"#ef4444"]],
                                        colorbar=dict(title=dict(text="Attack Ratio",
                                                                 font=dict(color="#94a3b8")),
                                                      tickfont=dict(color="#94a3b8")),
                                        line=dict(width=1, color="#0a0e1a")),
                            text=node_text, hovertemplate="%{text}<extra></extra>", name="IP node",
                        ))
                        fig.update_layout(
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
                            height=550, margin=dict(t=20, b=20),
                        )
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"Graph error: {e}")
                    st.code(traceback.format_exc())
    else:
        st.info("Upload a CSV file to classify network flows.")
        st.markdown("**Tip:** Export a sample from your CICIDS 2017 dataset to test the classifier.")