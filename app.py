import streamlit as st
import pandas as pd
import json
import zipfile
from pathlib import Path
from io import BytesIO
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="DR Federated Learning | FYP-II",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- Styling --------------------
st.markdown("""
<style>
.block-container {padding-top: 4rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {
    background: rgba(128,128,128,0.08); padding: 16px; border-radius: 12px;
    border: 1px solid rgba(128,128,128,0.25);
}
[data-testid="stMetricValue"] {font-size: 1.6rem;}
[data-testid="stMetricValue"] * {
    white-space: normal !important; overflow: visible !important;
    text-overflow: clip !important;
}
.hero {
    padding: 25px; border-radius: 16px;
    background: linear-gradient(120deg, #102a43, #176b87);
    color: white; margin-bottom: 20px;
}
.hero h1 {color: white; margin-bottom: 5px;}
.hero p {color: #e5f4fa; margin-bottom: 0;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>Quality-Aware Explainable Federated Learning</h1>
  <p>Diabetic Retinopathy Classification | APTOS 2019 | FYP-II Research Dashboard</p>
</div>
""", unsafe_allow_html=True)

# -------------------- Load results --------------------
@st.cache_data
def load_zip(uploaded_file, local_zip_path):
    data = {}
    if uploaded_file is not None:
        raw = uploaded_file.getvalue()
        zf = zipfile.ZipFile(BytesIO(raw))
    elif Path(local_zip_path).exists():
        zf = zipfile.ZipFile(local_zip_path)
    else:
        return data

    for name in zf.namelist():
        if name.startswith("outputs/") and not name.endswith("/"):
            data[name.replace("outputs/", "", 1)] = zf.read(name)
    return data

def get_bytes(files, name):
    return files.get(name)

def read_csv(files, name):
    raw = get_bytes(files, name)
    if raw is None:
        return pd.DataFrame()
    try:
        return pd.read_csv(BytesIO(raw))
    except Exception:
        return pd.DataFrame()

def read_json(files, name):
    raw = get_bytes(files, name)
    if raw is None:
        return {}
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return {}

def show_image(files, name, caption=None):
    raw = get_bytes(files, name)
    if raw:
        st.image(BytesIO(raw), caption=caption or name, use_container_width=True)
    else:
        st.info(f"{name} is not available in the uploaded results ZIP.")

with st.sidebar:
    st.title("🩺 FYP-II Dashboard")
    st.caption("Research presentation panel")
    uploaded_zip = st.file_uploader(
        "Upload your outputs (1).zip",
        type=["zip"],
        help="Upload the ZIP file containing the outputs folder."
    )
    files = load_zip(uploaded_zip, "outputs.zip")
    st.divider()
    page = st.radio(
        "Navigate dashboard",
        [
            "Overview",
            "Dataset & IQA",
            "Federated Learning",
            "Model Performance",
            "Explainable AI",
            "Robustness",
            "Research Findings"
        ]
    )
    st.divider()
    st.caption("Model: EfficientNet-B0")
    st.caption("Dataset: APTOS 2019")
    st.caption("Task: Binary classification")

summary = read_json(files, "summary.json")
results = read_csv(files, "results_mean_std.csv")
xai = read_csv(files, "xai_summary.csv")
efficiency = read_csv(files, "efficiency.csv")
robustness = read_csv(files, "robustness.csv")
iqa_bias = read_csv(files, "iqa_bias_heldout.csv")
rounds = read_csv(files, "round_selection.csv")
claims_raw = get_bytes(files, "claims_checker.txt")
claims_text = claims_raw.decode("utf-8", errors="ignore") if claims_raw else ""

if not files or not summary:
    st.warning("Results ZIP load nahi hui. Sidebar se apni outputs (1).zip upload karein. ZIP ke andar outputs/summary.json hona chahiye.")
    st.markdown("""
    **ZIP structure expected**
    ```text
    outputs (1).zip
    └── outputs/
        ├── summary.json
        ├── results_mean_std.csv
        ├── xai_summary.csv
        ├── efficiency.csv
        ├── robustness.csv
        └── *.png
    ```
    """)
    st.stop()

# Helpers
def metric_value(row, col):
    if results.empty or col not in results.columns:
        return "N/A"
    try:
        return str(results.loc[results["variant"] == row, col].iloc[0])
    except Exception:
        return "N/A"

proposed = "Proposed (FL + IQA + aug + balance)"
baseline = "FL baseline"
central = "Centralized (IQA + aug)"
proposed_acc = metric_value(proposed, "accuracy")
proposed_auc = metric_value(proposed, "auc")
proposed_f1 = metric_value(proposed, "macro_f1")
proposed_sens = metric_value(proposed, "sensitivity")
proposed_spec = metric_value(proposed, "specificity")

# -------------------- Overview --------------------
if page == "Overview":
    st.subheader("Project at a glance")
    st.write(
        "This research explores a quality-aware and explainable federated learning "
        "framework for binary diabetic retinopathy classification using APTOS 2019."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Proposed FL Accuracy", proposed_acc)
    c2.metric("Proposed AUC", proposed_auc)
    c3.metric("Macro F1-score", proposed_f1)
    c4.metric("Number of Seeds", str(len(summary.get("seeds", []))))
    st.markdown("### Research pipeline")
    st.code(
        "APTOS 2019 Images\n"
        "       ↓\n"
        "Preprocessing + Image Quality Assessment (IQA)\n"
        "       ↓\n"
        "Non-IID Client Data Partitioning\n"
        "       ↓\n"
        "Local Training on Federated Clients\n"
        "       ↓\n"
        "FedAvg Aggregation at Server\n"
        "       ↓\n"
        "DR / No-DR Prediction\n"
        "       ↓\n"
        "Grad-CAM / Grad-CAM++ / Score-CAM",
        language="text"
    )
    st.markdown("### Main experimental comparison")
    if not results.empty:
        chart_df = results[["variant", "accuracy"]].copy()
        chart_df["accuracy_mean"] = chart_df["accuracy"].str.extract(r"([0-9.]+)").astype(float)
        fig = px.bar(
            chart_df, x="variant", y="accuracy_mean", text="accuracy",
            labels={"variant": "Experiment", "accuracy_mean": "Accuracy (%)"},
            title="Accuracy across experimental settings"
        )
        fig.update_layout(xaxis_tickangle=-25, yaxis_range=[0, 100])
        st.plotly_chart(fig, use_container_width=True)
    st.info("These are experimental research results, not a clinically validated diagnostic system.")

# -------------------- Dataset & IQA --------------------
elif page == "Dataset & IQA":
    st.subheader("Dataset and Image Quality Assessment")
    st.markdown("""
    **Dataset:** APTOS 2019  
    **Image size:** 224 × 224  
    **Original labels:** No_DR, Mild, Moderate, Severe, Proliferate_DR  
    **Task used in this notebook:** Binary classification (No_DR vs DR).
    """)
    st.markdown("### Dataset distribution")
    show_image(files, "class_distribution.png", "APTOS 2019 class distribution")
    st.markdown("### Image quality assessment")
    st.write("The notebook calculates image-quality indicators on raw images and applies a selected quality gate.")
    gate = summary.get("selected_iqa_gate", {})
    a, b, c = st.columns(3)
    a.metric("Selected sharpness metric", str(gate.get("metric", "N/A")))
    b.metric("Sharpness percentile", str(gate.get("sharp_pct", "N/A")))
    c.metric("Minimum accepted area", str(summary.get("config", {}).get("IQA_MIN_AREA", "N/A")))
    show_image(files, "iqa_score_by_class.png", "IQA score by original disease class")
    show_image(files, "iqa_class_bias.png", "IQA class-bias audit")
    if not iqa_bias.empty:
        st.markdown("### IQA gate audit (train / validation / test)")
        st.dataframe(iqa_bias, use_container_width=True)
        if "gate" in iqa_bias.columns and "cramers_v" in iqa_bias.columns:
            fig = px.bar(iqa_bias, x="part", y="cramers_v", color="gate",
                         barmode="group", title="Disease-class dependence of IQA rejection (Cramér's V)")
            st.plotly_chart(fig, use_container_width=True)
    show_image(files, "iqa_rejected_examples.png", "Examples of images rejected by IQA")

# -------------------- Federated Learning --------------------
elif page == "Federated Learning":
    st.subheader("Federated Learning Architecture")
    cfg = summary.get("config", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total clients", cfg.get("NUM_CLIENTS", "N/A"))
    c2.metric("Clients per round", cfg.get("CLIENTS_PER_ROUND", "N/A"))
    c3.metric("Communication rounds", cfg.get("ROUNDS", "N/A"))
    c4.metric("Local epochs", cfg.get("LOCAL_EPOCHS", "N/A"))
    st.markdown("### How FedAvg works")
    st.code(
        "Central Server initializes global model\n"
        "        ↓\n"
        "Selected clients receive global weights\n"
        "        ↓\n"
        "Each client trains using its local data\n"
        "        ↓\n"
        "Clients send model updates to server\n"
        "        ↓\n"
        "Server aggregates updates using FedAvg\n"
        "        ↓\n"
        "Updated global model starts next round",
        language="text"
    )
    show_image(files, "clients_before.png", "Client data distribution before balancing")
    show_image(files, "clients_after.png", "Client data distribution after balancing")
    show_image(files, "training_curves.png", "Federated training curves")
    st.markdown("### Best validation round")
    if not rounds.empty:
        st.dataframe(rounds, use_container_width=True)

# -------------------- Model Performance --------------------
elif page == "Model Performance":
    st.subheader("Model Performance Evaluation")
    st.caption("Mean ± standard deviation across the five experimental seeds.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", proposed_acc)
    c2.metric("AUC", proposed_auc)
    c3.metric("Sensitivity", proposed_sens)
    c4.metric("Specificity", proposed_spec)
    if not results.empty:
        st.markdown("### All experimental variants")
        st.dataframe(results, use_container_width=True)
        metric = st.selectbox("Select metric", ["accuracy", "macro_f1", "auc", "sensitivity", "specificity", "qwk"])
        plot_df = results[["variant", metric]].copy()
        plot_df["mean"] = plot_df[metric].str.extract(r"([0-9.]+)").astype(float)
        fig = px.bar(plot_df, x="variant", y="mean", text=metric,
                     title=f"{metric.replace('_', ' ').title()} comparison",
                     labels={"mean": "Score (%)", "variant": "Experiment"})
        fig.update_layout(xaxis_tickangle=-25, yaxis_range=[0, 100])
        st.plotly_chart(fig, use_container_width=True)
    show_image(files, "confusion_roc.png", "Confusion matrix and ROC curve")
    show_image(files, "calibration.png", "Model calibration")
    show_image(files, "variants_boxplot.png", "Performance variation across seeds")
    show_image(files, "training_curves.png", "Training curves")

# -------------------- Explainable AI --------------------
elif page == "Explainable AI":
    st.subheader("Explainable Artificial Intelligence (XAI)")
    st.write("The notebook evaluates Grad-CAM, Grad-CAM++ and Score-CAM on 100 images.")
    show_image(files, "xai_examples.png", "Visual explanation examples")
    if not xai.empty:
        st.markdown("### Quantitative XAI evaluation")
        st.dataframe(xai, use_container_width=True)
        xai_metric = st.selectbox(
            "Choose XAI metric",
            ["retina_focus", "top10_in_retina", "deletion_auc", "insertion_auc"]
        )
        fig = px.bar(
            xai, x="method", y=xai_metric, text_auto=".3f",
            title=f"{xai_metric.replace('_', ' ').title()} by XAI method"
        )
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Interpretation")
    st.write(
        "Grad-CAM highlights image regions that influence the model prediction. "
        "Heatmaps are explanatory visualizations and should not be interpreted as "
        "proof that the model has identified a clinical lesion."
    )

# -------------------- Robustness --------------------
elif page == "Robustness":
    st.subheader("Robustness under Image Quality Changes")
    st.write("The experiments test model performance under blur, darkness, brightness, noise and low contrast.")
    show_image(files, "robustness.png", "Robustness comparison")
    if not robustness.empty:
        selected = st.multiselect(
            "Select experiments",
            sorted(robustness["variant"].dropna().unique()),
            default=[proposed, baseline] if proposed in robustness["variant"].values else list(robustness["variant"].unique())[:2]
        )
        filtered = robustness[robustness["variant"].isin(selected)]
        grouped = filtered.groupby(["variant", "corruption"], as_index=False)["accuracy"].mean()
        fig = px.bar(grouped, x="corruption", y="accuracy", color="variant", barmode="group",
                     title="Mean accuracy under image corruptions")
        fig.update_layout(xaxis_tickangle=-25, yaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(grouped, use_container_width=True)

# -------------------- Findings --------------------
elif page == "Research Findings":
    st.subheader("Research Findings and Limitations")
    st.markdown("### Efficiency")
    if not efficiency.empty:
        st.dataframe(efficiency, use_container_width=True)
    st.markdown("### Claims supported by the experiments")
    if claims_text:
        for line in claims_text.splitlines():
            if line.startswith("NOT"):
                st.warning(line)
            elif line.startswith("SUPPORTED"):
                st.success(line)
            else:
                st.write(line)
    else:
        st.info("claims_checker.txt is not included in this ZIP.")
    st.markdown("### Important research limitations")
    st.write("""
    - The current notebook evaluates binary DR classification using APTOS 2019.
    - Results from this experiment should not be described as cross-hospital validation.
    - The IQA class-bias audit indicates that the selected gate still has disease-class dependence.
    - The proposed FL result is lower than the centralized result in these experiments.
    - This dashboard is for academic demonstration and is not a medical diagnostic tool.
    """)

st.divider()
st.caption("FYP-II Research Demonstration | Quality-Aware Explainable Federated Learning | APTOS 2019")
