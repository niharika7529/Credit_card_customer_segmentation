
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Credit Card Customer Segmentation", layout="wide")

# -----------------------------
# Helper functions
# -----------------------------
NUMERIC_FEATURES_HINT = [
    "BALANCE","BALANCE_FREQUENCY","PURCHASES","ONEOFF_PURCHASES",
    "INSTALLMENTS_PURCHASES","CASH_ADVANCE","PURCHASES_FREQUENCY",
    "ONEOFF_PURCHASES_FREQUENCY","PURCHASES_INSTALLMENTS_FREQUENCY",
    "CASH_ADVANCE_FREQUENCY","CASH_ADVANCE_TRX","PURCHASES_TRX",
    "CREDIT_LIMIT","PAYMENTS","MINIMUM_PAYMENTS","PRC_FULL_PAYMENT","TENURE"
]

def clean_impute(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Try common column names for ID and drop if present
    for id_col in ["CUST_ID", "CustomerID", "ID"]:
        if id_col in df.columns:
            df[id_col] = df[id_col].astype(str)
            cust_id_col = id_col
            break
    else:
        cust_id_col = None

    # Keep only numeric features
    numeric_df = df.select_dtypes(include=[np.number]).copy()

    # If known numeric columns are missing due to dtype, coerce them
    for col in NUMERIC_FEATURES_HINT:
        if col in df.columns and col not in numeric_df.columns:
            numeric_df[col] = pd.to_numeric(df[col], errors="coerce")

    # Impute specific known columns if present
    if "CREDIT_LIMIT" in numeric_df.columns:
        numeric_df["CREDIT_LIMIT"] = numeric_df["CREDIT_LIMIT"].fillna(numeric_df["CREDIT_LIMIT"].median())
    if "MINIMUM_PAYMENTS" in numeric_df.columns:
        numeric_df["MINIMUM_PAYMENTS"] = numeric_df["MINIMUM_PAYMENTS"].fillna(numeric_df["MINIMUM_PAYMENTS"].median())

    # Generic impute for any remaining missing values
    numeric_df = numeric_df.fillna(numeric_df.median(numeric_only=True))

    return df, numeric_df, cust_id_col

def run_kmeans(X: pd.DataFrame, k: int, random_state: int = 42):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=k, n_init="auto", random_state=random_state)
    labels = kmeans.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels) if k > 1 else np.nan
    return labels, kmeans, scaler, X_scaled, sil

def compute_profiles(df_with_labels: pd.DataFrame, label_col: str = "Cluster"):
    profiles = df_with_labels.groupby(label_col).mean(numeric_only=True).reset_index()
    return profiles

def pca_scatter(df_scaled: np.ndarray, labels: np.ndarray):
    pca = PCA(n_components=2, random_state=42)
    pcs = pca.fit_transform(df_scaled)
    fig = px.scatter(
        x=pcs[:,0], y=pcs[:,1], color=labels.astype(str),
        labels={"x":"PCA1","y":"PCA2","color":"Cluster"},
        title="PCA (2D) of Customers"
    )
    return fig

def pca_scatter_3d(df_scaled: np.ndarray, labels: np.ndarray):
    pca = PCA(n_components=3, random_state=42)
    pcs = pca.fit_transform(df_scaled)
    fig = px.scatter_3d(
        x=pcs[:,0], y=pcs[:,1], z=pcs[:,2], color=labels.astype(str),
        labels={"x":"PCA1","y":"PCA2","z":"PCA3","color":"Cluster"},
        title="PCA (3D) of Customers"
    )
    return fig

def radar_chart(row: pd.Series, overall_mean: pd.Series, cluster_id: int):
    # Normalize by overall mean to tell a relative story
    vals = (row / (overall_mean.replace(0, np.nan))).fillna(0)
    labels = row.index.tolist()

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=vals.values.tolist() + [vals.values[0]],
        theta=labels + [labels[0]],
        name=f"Cluster {cluster_id} vs Overall",
        fill="toself"
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True)),
        showlegend=False,
        title=f"Cluster {cluster_id} – Relative Feature Profile (vs Overall Mean)"
    )
    return fig

def bar_profile(row: pd.Series, cluster_id: int):
    s = row.sort_values(ascending=False)
    fig = px.bar(
        x=s.index, y=s.values,
        labels={"x":"Feature","y":"Average Value"},
        title=f"Cluster {cluster_id} – Feature Averages"
    )
    fig.update_layout(xaxis_tickangle=45)
    return fig

def generate_text_insights(row: pd.Series, overall_mean: pd.Series) -> list:
    insights = []
    ratio = (row / (overall_mean.replace(0, np.nan))).fillna(0)

    def highlow(name, key, high_thr=1.4, low_thr=0.7):
        if key not in ratio.index:
            return
        if ratio[key] >= high_thr:
            insights.append(f"High {name} (≈{ratio[key]:.1f}× overall).")
        elif ratio[key] <= low_thr:
            insights.append(f"Low {name} (≈{ratio[key]:.1f}× overall).")

    highlow("purchases", "PURCHASES")
    highlow("one-off purchases", "ONEOFF_PURCHASES")
    highlow("installment purchases", "INSTALLMENTS_PURCHASES")
    highlow("purchase frequency", "PURCHASES_FREQUENCY")
    highlow("cash advances", "CASH_ADVANCE")
    highlow("cash-advance frequency", "CASH_ADVANCE_FREQUENCY")
    highlow("balance carried", "BALANCE")
    highlow("payments", "PAYMENTS")
    highlow("minimum payments", "MINIMUM_PAYMENTS")
    highlow("credit limit", "CREDIT_LIMIT")
    highlow("full-payment behavior", "PRC_FULL_PAYMENT")

    # Simple heuristics
    if ratio.get("CASH_ADVANCE", 0) > 1.5 and ratio.get("PURCHASES", 1) < 1.0:
        insights.append("Relies more on cash advances than purchases → potential risk / short-term credit need.")
    if ratio.get("PURCHASES", 0) > 1.5 and ratio.get("PRC_FULL_PAYMENT", 1) >= 1.0:
        insights.append("High spending with solid repayment → profitable, consider rewards/upsell.")
    if ratio.get("PURCHASES_FREQUENCY", 0) < 0.7 and ratio.get("PURCHASES", 0) < 0.7:
        insights.append("Low engagement → consider activation offers and education on card benefits.")
    if ratio.get("BALANCE", 0) > 1.5 and ratio.get("PRC_FULL_PAYMENT", 1) < 0.7:
        insights.append("High revolving balances with lower full-payment rates → monitor utilization and risk.")

    if not insights:
        insights.append("Balanced behavior relative to portfolio average.")
    return insights

# -----------------------------
# Sidebar – Upload & Parameters
# -----------------------------
st.sidebar.header("Data & Parameters")
uploaded = st.sidebar.file_uploader("Upload CSV (e.g., CC_GENERAL.csv)", type=["csv"])
k = st.sidebar.slider("Number of clusters (k)", min_value=2, max_value=8, value=4, step=1)
run_btn = st.sidebar.button("Run Clustering")

# -----------------------------
# Load data
# -----------------------------
if uploaded is not None:
    df = pd.read_csv(uploaded)
    st.success("Uploaded file loaded.")
else:
    # Try default file name (for local testing)
    try:
        df = pd.read_csv("CC_GENERAL.csv")
        st.info("Using default CC_GENERAL.csv from app directory.")
    except Exception:
        st.warning("Upload a CSV to begin.")
        st.stop()

# Clean & prepare
raw_df, X_numeric, cust_id_col = clean_impute(df)
non_numeric_cols = [c for c in raw_df.columns if c not in X_numeric.columns]

# -----------------------------
# Run clustering on demand
# -----------------------------
if run_btn:
    labels, kmeans, scaler, X_scaled, sil = run_kmeans(X_numeric, k)
    st.session_state["labels"] = labels
    st.session_state["kmeans"] = kmeans
    st.session_state["scaler"] = scaler
    st.session_state["X_scaled"] = X_scaled
    st.session_state["sil"] = sil

# If not run yet, do an initial run so app shows something
if "labels" not in st.session_state:
    labels, kmeans, scaler, X_scaled, sil = run_kmeans(X_numeric, k)
    st.session_state["labels"] = labels
    st.session_state["kmeans"] = kmeans
    st.session_state["scaler"] = scaler
    st.session_state["X_scaled"] = X_scaled
    st.session_state["sil"] = sil

labels = st.session_state["labels"]
X_scaled = st.session_state["X_scaled"]
sil = st.session_state["sil"]

# Attach labels
work_df = raw_df.copy()
work_df["Cluster"] = labels

# -----------------------------
# Overview Section
# -----------------------------
st.title("Customer Segmentation – Credit Card Usage")
st.caption("Upload a CSV, set k, and click **Run Clustering** to refresh segmentation.")

col1, col2, col3 = st.columns([1,1,1], gap="large")
with col1:
    st.metric("Customers", len(work_df))
with col2:
    st.metric("Clusters (k)", len(np.unique(labels)))
with col3:
    if not np.isnan(sil):
        st.metric("Silhouette Score", f"{sil:.3f}")
    else:
        st.metric("Silhouette Score", "N/A")

st.subheader("Cluster Size Distribution")
size_counts = work_df["Cluster"].value_counts().sort_index()
fig_size = px.bar(x=size_counts.index.astype(str), y=size_counts.values,
                  labels={"x":"Cluster","y":"Customers"},
                  title="Number of Customers per Cluster")
st.plotly_chart(fig_size, use_container_width=True)

# Profiles
profiles = compute_profiles(work_df, "Cluster")
st.subheader("Cluster Profiles (Mean of features)")
st.dataframe(profiles, use_container_width=True)

# Download profiles
csv_bytes = profiles.to_csv(index=False).encode("utf-8")
st.download_button("Download Cluster Profiles (CSV)", data=csv_bytes, file_name="cluster_profiles.csv", mime="text/csv")

# -----------------------------
# PCA Visualizations
# -----------------------------
st.subheader("Segmentation Maps")
tab2d, tab3d = st.tabs(["PCA – 2D", "PCA – 3D"])
with tab2d:
    fig2d = pca_scatter(X_scaled, labels)
    st.plotly_chart(fig2d, use_container_width=True)
with tab3d:
    fig3d = pca_scatter_3d(X_scaled, labels)
    st.plotly_chart(fig3d, use_container_width=True)

# -----------------------------
# Per-Cluster Storytelling
# -----------------------------
st.subheader("Cluster Storytelling")

# Normalize profiles for radar (avoid non-numeric columns)
numeric_cols = [c for c in profiles.columns if c != "Cluster"]
overall_mean = work_df[numeric_cols].mean(numeric_only=True)

cluster_buttons = st.columns(len(profiles))
selected_cluster = st.session_state.get("selected_cluster", int(profiles["Cluster"].min()))

for i, row in profiles.iterrows():
    cid = int(row["Cluster"])
    with cluster_buttons[i]:
        if st.button(f"Cluster {cid}"):
            selected_cluster = cid
            st.session_state["selected_cluster"] = cid

st.write(f"### Selected: Cluster {selected_cluster}")
row = profiles[profiles["Cluster"] == selected_cluster].iloc[0][numeric_cols]

# Insights
insights = generate_text_insights(row, overall_mean)
st.markdown("**Insights:**")
for tip in insights:
    st.write(f"- {tip}")

# Charts
ctab1, ctab2 = st.tabs(["Radar (Relative to Overall)", "Bar (Feature Averages)"])
with ctab1:
    fig_radar = radar_chart(row, overall_mean, selected_cluster)
    st.plotly_chart(fig_radar, use_container_width=True)
with ctab2:
    fig_bar = bar_profile(row, selected_cluster)
    st.plotly_chart(fig_bar, use_container_width=True)

# Optional: show top/bottom features
st.markdown("**Top & Bottom Features (relative to overall):**")
ratio = (row / (overall_mean.replace(0, np.nan))).fillna(0).sort_values(ascending=False)
col_a, col_b = st.columns(2)
with col_a:
    st.write("Top 5 above overall:")
    st.dataframe(ratio.head(5).to_frame("× Overall"))
with col_b:
    st.write("Bottom 5 below overall:")
    st.dataframe(ratio.tail(5).to_frame("× Overall"))
