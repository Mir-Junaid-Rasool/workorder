"""
AI-Driven Work-Order Risk Analytics Dashboard
Capstone Project — Dinesha H Anantharamu
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, f1_score, accuracy_score
)
from sklearn.preprocessing import StandardScaler
import os
import warnings
warnings.filterwarnings("ignore")

# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Work-Order Risk Analytics",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CONSTANTS & MAPPINGS ─────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_local_csv = os.path.join(BASE_DIR, "synthetic_work_orders.csv")
DATA_PATH = _local_csv if os.path.exists(_local_csv) else r"d:\fire detection\dinesh\synthetic_work_orders.csv"
PRIORITY_ORDER = ["Low", "Medium", "High", "Critical"]
PRIORITY_MAP   = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}
DEPT_MAP       = {"Electrical": 0, "Instrumentation": 1, "Mechanical": 2}
ASSET_MAP      = {"Compressor": 0, "Valve": 1, "Pump": 2,
                  "Analyzer": 3, "Turbine": 4, "Motor": 5}
FEATURE_LABELS = {
    "age_days": "Work Order Age",
    "open_work_orders_at_creation": "Backlog at Creation",
    "planned_duration_days": "Planned Duration",
    "priority_num": "Priority Level",
    "crew_available": "Crew Available",
    "asset_enc": "Asset Type",
    "dept_enc": "Department"
}

# ─── THEME CONFIGURATION ──────────────────────────────────────────────────────
def get_current_theme():
    mode = st.session_state.get("theme_choice", "Dark")
    is_dark = (mode == "Dark")
    if is_dark:
        return {
            "is_dark": True,
            "paper_bgcolor": "#0E1117",
            "plot_bgcolor":  "#161922",
            "font_color":    "#F0F2F6",
            "gridcolor":     "#262B36",
            "card_bg":       "#1E1E2E",
            "card_border":   "#2E3345",
            "card_subtext":  "#9CA3AF",
            "legend_bg":     "rgba(22, 25, 34, 0.85)",
            "legend_border": "#2E3345",
            "baseline_line": "#E0E0E0",
            "colorway":      ["#E84545", "#3D9BE9", "#2ECC71", "#F39C12", "#9B59B6", "#1ABC9C"]
        }
    else:
        return {
            "is_dark": False,
            "paper_bgcolor": "#FFFFFF",
            "plot_bgcolor":  "#F8FAFC",
            "font_color":    "#0F172A",
            "gridcolor":     "#E2E8F0",
            "card_bg":       "#FFFFFF",
            "card_border":   "#CBD5E1",
            "card_subtext":  "#475569",
            "legend_bg":     "rgba(255, 255, 255, 0.95)",
            "legend_border": "#CBD5E1",
            "baseline_line": "#334155",
            "colorway":      ["#E84545", "#3D9BE9", "#2ECC71", "#F39C12", "#9B59B6", "#1ABC9C"]
        }

THEME = {
    "colorway": ["#E84545", "#3D9BE9", "#2ECC71", "#F39C12", "#9B59B6", "#1ABC9C"]
}

def apply_theme(fig):
    t = get_current_theme()
    fig.update_layout(
        paper_bgcolor=t["paper_bgcolor"],
        plot_bgcolor=t["plot_bgcolor"],
        font=dict(color=t["font_color"], family="Inter, sans-serif"),
        margin=dict(t=50, l=15, r=15, b=15),
        legend=dict(
            bgcolor=t["legend_bg"],
            bordercolor=t["legend_border"],
            font=dict(color=t["font_color"])
        ),
    )
    fig.update_xaxes(
        gridcolor=t["gridcolor"],
        zerolinecolor=t["gridcolor"],
        tickfont=dict(color=t["font_color"]),
        title_font=dict(color=t["font_color"])
    )
    fig.update_yaxes(
        gridcolor=t["gridcolor"],
        zerolinecolor=t["gridcolor"],
        tickfont=dict(color=t["font_color"]),
        title_font=dict(color=t["font_color"])
    )
    return fig

def render_chart(fig, key=None):
    apply_theme(fig)
    return st.plotly_chart(fig, use_container_width=True, theme=None, key=key)

# ─── SIDEBAR & THEME SELECTION ────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/maintenance.png", width=64)
    st.markdown("## 🔧 Work-Order Analytics")
    st.markdown("**Capstone — Dinesha H Anantharamu**")
    st.divider()

    st.markdown("### 🎨 Visual Theme")
    theme_choice = st.radio("Graph & Dashboard Mode", ["Dark", "Light"], horizontal=True, key="theme_choice")
    st.divider()

curr_t = get_current_theme()

light_page_css = ""
if not curr_t["is_dark"]:
    light_page_css = """
    .stApp {
        background-color: #F8FAFC !important;
        color: #0F172A !important;
    }
    header[data-testid="stHeader"] {
        background-color: #F8FAFC !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E2E8F0 !important;
    }
    """

st.markdown(f'''
<style>
    {light_page_css}
    .main-header {{
        font-size: 2.2rem; font-weight: 700;
        background: linear-gradient(90deg, #E84545, #C23152);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }}
    .sub-header {{ color: {"#9CA3AF" if curr_t["is_dark"] else "#475569"}; font-size: 1rem; margin-bottom: 1.5rem; }}
    .metric-card {{
        background-color: {curr_t["card_bg"]} !important;
        border: 1px solid {curr_t["card_border"]} !important;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 0.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,{"0.3" if curr_t["is_dark"] else "0.06"});
    }}
    .metric-value {{ font-size: 2rem; font-weight: 700; }}
    .metric-label {{ font-size: 0.85rem; color: {curr_t["card_subtext"]} !important; font-weight: 500; margin-top: 0.2rem; }}
    .risk-low    {{ color: #2ecc71; font-weight: 700; font-size: 1.5rem; }}
    .risk-medium {{ color: #f39c12; font-weight: 700; font-size: 1.5rem; }}
    .risk-high   {{ color: #e74c3c; font-weight: 700; font-size: 1.5rem; }}
    .section-title {{
        font-size: 1.3rem; font-weight: 600; color: #E84545;
        border-bottom: 2px solid #E84545; padding-bottom: 0.3rem;
        margin: 1.5rem 0 1rem 0;
    }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 8px; }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 1.2rem;
        font-weight: 500;
    }}
</style>
''', unsafe_allow_html=True)
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["created_date"] = pd.to_datetime(df["created_date"])
    df["overdue_risk_label"] = df["overdue_risk_label"].astype(int)
    df["priority_num"] = df["priority"].map(PRIORITY_MAP)
    return df

@st.cache_resource
def train_models(df):
    feature_cols = [
        "priority_num", "age_days", "planned_duration_days",
        "crew_available", "open_work_orders_at_creation",
        "dept_enc", "asset_enc"
    ]
    df2 = df.copy()
    df2["dept_enc"]  = df2["department"].map(DEPT_MAP)
    df2["asset_enc"] = df2["asset_type"].map(ASSET_MAP)

    X = df2[feature_cols].values
    y = df2["overdue_risk_label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Random Forest ---
    rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred  = rf.predict(X_test)
    rf_prob  = rf.predict_proba(X_test)[:, 1]
    rf_auc   = roc_auc_score(y_test, rf_prob)
    rf_acc   = accuracy_score(y_test, rf_pred)
    rf_f1    = f1_score(y_test, rf_pred)
    rf_cm    = confusion_matrix(y_test, rf_pred)
    rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)
    rf_fi    = dict(zip(feature_cols, rf.feature_importances_))

    # --- Logistic Regression ---
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_s, y_train)
    lr_pred  = lr.predict(X_test_s)
    lr_prob  = lr.predict_proba(X_test_s)[:, 1]
    lr_auc   = roc_auc_score(y_test, lr_prob)
    lr_acc   = accuracy_score(y_test, lr_pred)
    lr_f1    = f1_score(y_test, lr_pred)
    lr_cm    = confusion_matrix(y_test, lr_pred)
    lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_prob)

    # 5-fold CV
    rf_cv = cross_val_score(rf, X, y, cv=5, scoring="roc_auc")

    return {
        "rf": rf, "lr": lr, "scaler": scaler,
        "feature_cols": feature_cols,
        "X_test": X_test, "y_test": y_test,
        "rf_pred": rf_pred, "rf_prob": rf_prob,
        "rf_auc": rf_auc, "rf_acc": rf_acc, "rf_f1": rf_f1,
        "rf_cm": rf_cm, "rf_fpr": rf_fpr, "rf_tpr": rf_tpr,
        "rf_fi": rf_fi, "rf_cv": rf_cv,
        "lr_pred": lr_pred, "lr_prob": lr_prob,
        "lr_auc": lr_auc, "lr_acc": lr_acc, "lr_f1": lr_f1,
        "lr_cm": lr_cm, "lr_fpr": lr_fpr, "lr_tpr": lr_tpr,
    }

# ─── LOAD ─────────────────────────────────────────────────────────────────────
df = load_data()

with st.sidebar:
    st.markdown("### 🔽 Global Filters")
    sel_dept = st.multiselect(
        "Department", options=sorted(df["department"].unique()),
        default=sorted(df["department"].unique())
    )
    sel_priority = st.multiselect(
        "Priority", options=PRIORITY_ORDER, default=PRIORITY_ORDER
    )
    sel_asset = st.multiselect(
        "Asset Type", options=sorted(df["asset_type"].unique()),
        default=sorted(df["asset_type"].unique())
    )
    st.divider()
    st.markdown(
        "<small>Dataset: 1,800 synthetic work orders<br>"
        "Target: Overdue Risk (binary)</small>",
        unsafe_allow_html=True
    )


# Inject dynamic theme styling
curr_t = get_current_theme()
st.markdown(f'''
<style>
    :root {{
        --card-bg: {curr_t["card_bg"]};
        --subtext-color: {"#aaa" if curr_t["is_dark"] else "#666"};
    }}
</style>
''', unsafe_allow_html=True)


# ─── SIDEBAR ──────────────────────────────────────────────────────────────────


# Apply filters
dff = df[
    df["department"].isin(sel_dept) &
    df["priority"].isin(sel_priority) &
    df["asset_type"].isin(sel_asset)
].copy()

# ─── HEADER ───────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🔧 AI-Driven Work-Order Risk Analytics</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Capstone Project · Dinesha H Anantharamu · '
    'Mentor: Prof. Moin Hasan</div>', unsafe_allow_html=True
)

# ─── KPI ROW ──────────────────────────────────────────────────────────────────
total      = len(dff)
overdue    = dff["overdue_risk_label"].sum()
safe       = total - overdue
rate       = overdue / total * 100 if total else 0
avg_age    = dff["age_days"].mean() if total else 0

k1, k2, k3, k4, k5 = st.columns(5)
for col, val, label, color in [
    (k1, f"{total:,}",         "Total Work Orders",   "#3D9BE9"),
    (k2, f"{overdue:,}",       "At-Risk (Overdue)",   "#E84545"),
    (k3, f"{safe:,}",          "On-Time",             "#2ECC71"),
    (k4, f"{rate:.1f}%",       "Overdue Rate",        "#F39C12"),
    (k5, f"{avg_age:.0f} days","Avg Work Order Age",  "#9B59B6"),
]:
    t = get_current_theme()
    col.markdown(
        f"""<div class="metric-card" style="border-left: 5px solid {color} !important; background-color: {t["card_bg"]} !important; border: 1px solid {t["card_border"]} !important;">"""
        f'<div class="metric-value" style="color:{color}">{val}</div>'
        f'<div class="metric-label" style="color:{t["card_subtext"]} !important;">{label}</div></div>',
        unsafe_allow_html=True
    )

st.divider()

# ─── TABS ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Exploratory Analysis",
    "🤖 Model Performance",
    "📌 Feature Importance",
    "🎯 Live Risk Predictor",
    "📋 Data Explorer"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — EXPLORATORY ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-title">📊 Exploratory Data Analysis & Maintenance Findings</div>',
                unsafe_allow_html=True)
    st.markdown(
        "Investigating operational drivers of work order delay risks across departments, assets, and scheduling constraints."
    )

    st.info(
        "💡 **Key Analytical Finding for Presentation:** **Priority alone does NOT prevent delays.** "
        "Nearly **70% of Critical work orders go overdue** (133 / 191). "
        "The primary operational drivers are **Work Order Age** (compounding queue delay) and **Backlog Pressure at Creation**."
    )

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### 1. Work Orders & Overdue Rate by Priority")
        prio_df = (
            dff.groupby("priority")["overdue_risk_label"]
            .agg(["sum", "count"])
            .rename(columns={"sum": "Overdue", "count": "Total"})
            .reset_index()
        )
        prio_df["On-Time"] = prio_df["Total"] - prio_df["Overdue"]
        prio_df["Overdue Rate %"] = (prio_df["Overdue"] / prio_df["Total"] * 100).round(1)
        # Sort in logical priority order: Low -> Medium -> High -> Critical
        prio_df["sort_order"] = prio_df["priority"].map(PRIORITY_MAP)
        prio_df = prio_df.sort_values("sort_order").drop(columns=["sort_order"]).reset_index(drop=True)
        # Clean grouped bar chart using pure python lists
        fig_p = go.Figure()
        fig_p.add_trace(go.Bar(
            name="On-Time",
            x=prio_df["priority"].tolist(),
            y=[int(v) for v in prio_df["On-Time"]],
            marker=dict(color="#2ECC71"),
            text=[str(int(v)) for v in prio_df["On-Time"]],
            textposition="auto"
        ))
        fig_p.add_trace(go.Bar(
            name="At-Risk (Overdue)",
            x=prio_df["priority"].tolist(),
            y=[int(v) for v in prio_df["Overdue"]],
            marker=dict(color="#E84545"),
            text=[str(int(o)) + " (" + str(r) + "%)" for o, r in zip(prio_df["Overdue"], prio_df["Overdue Rate %"])],
            textposition="auto"
        ))
        fig_p.update_layout(
            barmode="group",
            title="Volume Comparison by Priority (On-Time vs Overdue)",
            xaxis_title="Priority Level",
            yaxis_title="Work Order Count",
            legend=dict(x=0.02, y=0.98)
        )
        render_chart(fig_p)

        # Overdue rate bar chart with direct colors
        priority_colors = {"Low": "#2ECC71", "Medium": "#F39C12", "High": "#E67E22", "Critical": "#E84545"}
        bar_colors = [priority_colors.get(p, "#E84545") for p in prio_df["priority"]]

        fig_rate = go.Figure()
        fig_rate.add_trace(go.Bar(
            x=prio_df["priority"].tolist(),
            y=[float(v) for v in prio_df["Overdue Rate %"]],
            marker=dict(color=bar_colors),
            text=[str(r) + "%" for r in prio_df["Overdue Rate %"]],
            textposition="outside"
        ))
        fig_rate.add_hline(y=45.8, line_dash="dash", line_color=get_current_theme()["baseline_line"],
                           annotation_text="Avg Baseline (45.8%)", annotation_position="top left")
        fig_rate.update_layout(
            title="Overdue Risk Percentage by Priority",
            xaxis_title="Priority Level",
            yaxis=dict(title="Overdue Rate %", range=[0, 85])
        )
        render_chart(fig_rate)

    with col_b:
        st.markdown("### 2. Work Order Age (Strongest Predictor of Delay)")
        bins   = [0, 20, 40, 60, 80, 100, 121]
        labels = ["0-20", "20-40", "40-60", "60-80", "80-100", "100-120"]
        dff2   = dff.copy()
        dff2["age_bucket"] = pd.cut(dff2["age_days"], bins=bins, labels=labels, right=False)
        age_df = (
            dff2.groupby("age_bucket", observed=True)["overdue_risk_label"]
            .agg(["sum", "count"])
            .rename(columns={"sum": "Overdue", "count": "Total"})
            .reset_index()
        )
        age_df["Rate %"] = (age_df["Overdue"] / age_df["Total"] * 100).round(1)

        fig_age = go.Figure()
        fig_age.add_scatter(
            x=age_df["age_bucket"].astype(str), y=age_df["Rate %"],
            mode="lines+markers+text",
            line=dict(color="#E84545", width=3),
            marker=dict(size=10, color="#E84545", line=dict(color="#FAFAFA", width=2)),
            text=[f"{r}%" for r in age_df["Rate %"]],
            textposition="top center",
            name="Overdue Risk %"
        )
        fig_age.add_bar(
            x=age_df["age_bucket"].astype(str), y=age_df["Total"],
            yaxis="y2", name="Volume",
            marker_color="#3D9BE9", opacity=0.3
        )
        fig_age.update_layout(
            title="Delay Probability Escalates with Age (Monotonic Trend)",
            xaxis_title="Work Order Age Bucket (Days)",
            yaxis=dict(title="Overdue Risk %", range=[0, 105]),
            yaxis2=dict(title="Volume", overlaying="y", side="right"),
            legend=dict(x=0.02, y=0.98)
        )
        render_chart(fig_age)

        st.markdown("### 3. Backlog Pressure at Creation")
        bins2   = [0, 10, 20, 30, 40, 50, 60, 70]
        labels2 = ["0-10", "10-20", "20-30", "30-40", "40-50", "50-60", "60-70"]
        dff2["wo_bucket"] = pd.cut(
            dff2["open_work_orders_at_creation"], bins=bins2, labels=labels2, right=False
        )
        wo_df = (
            dff2.groupby("wo_bucket", observed=True)["overdue_risk_label"]
            .agg(["sum", "count"])
            .rename(columns={"sum": "Overdue", "count": "Total"})
            .reset_index()
        )
        wo_df["Rate %"] = (wo_df["Overdue"] / wo_df["Total"] * 100).round(1)
        fig_wo = px.bar(
            wo_df, x="wo_bucket", y="Rate %",
            color="Rate %",
            color_continuous_scale=["#2ECC71", "#F39C12", "#E84545"],
            text="Rate %",
            title="Plant Congestion at Creation vs Overdue %",
            labels={"wo_bucket": "Open WOs at Creation", "Rate %": "Overdue %"}
        )
        fig_wo.add_hline(y=45.8, line_dash="dash", line_color=get_current_theme()["baseline_line"],
                         annotation_text="Avg Baseline", annotation_position="top left")
        fig_wo.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_wo.update_layout(yaxis=dict(range=[0, 75]))
        render_chart(fig_wo)

    st.divider()

    st.markdown("### 4. Cross-Disciplinary & Resource Constraints")
    col_c, col_d, col_e = st.columns(3)

    with col_c:
        dept_df = (
            dff.groupby("department")["overdue_risk_label"]
            .agg(["sum", "count"])
            .rename(columns={"sum": "Overdue", "count": "Total"})
            .reset_index()
        )
        dept_df["Rate %"] = (dept_df["Overdue"] / dept_df["Total"] * 100).round(1)
        fig_dept = px.bar(
            dept_df, x="department", y="Rate %",
            color="department", text="Rate %",
            title="Overdue Risk by Department",
            color_discrete_sequence=THEME["colorway"]
        )
        fig_dept.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_dept.update_layout(showlegend=False, yaxis=dict(range=[0, 65]))
        render_chart(fig_dept)

    with col_d:
        crew_df = (
            dff.groupby("crew_available")["overdue_risk_label"]
            .agg(["sum", "count"])
            .rename(columns={"sum": "Overdue", "count": "Total"})
            .reset_index()
        )
        crew_df["Rate %"] = (crew_df["Overdue"] / crew_df["Total"] * 100).round(1)
        fig_crew = px.line(
            crew_df, x="crew_available", y="Rate %",
            markers=True, title="Overdue Risk vs Crew Available",
            labels={"crew_available": "Crew Available", "Rate %": "Overdue %"},
            color_discrete_sequence=["#F39C12"]
        )
        fig_crew.update_traces(line_width=3, marker_size=9)
        fig_crew.update_layout(yaxis=dict(range=[25, 65]))
        render_chart(fig_crew)

    with col_e:
        asset_df = (
            dff.groupby("asset_type")["overdue_risk_label"]
            .agg(["sum", "count"])
            .rename(columns={"sum": "Overdue", "count": "Total"})
            .reset_index()
        )
        asset_df["Rate %"] = (asset_df["Overdue"] / asset_df["Total"] * 100).round(1)
        fig_asset = px.bar(
            asset_df.sort_values("Rate %", ascending=True),
            x="Rate %", y="asset_type", orientation="h",
            color="Rate %",
            color_continuous_scale=["#2ECC71", "#F39C12", "#E84545"],
            text="Rate %", title="Overdue Risk by Equipment Type"
        )
        fig_asset.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_asset.update_layout(xaxis=dict(range=[0, 65]))
        render_chart(fig_asset)

    st.markdown('<div class="section-title">Risk Concentration Matrix: Department × Priority (%)</div>',
                unsafe_allow_html=True)
    heat_df = (
        dff.groupby(["department", "priority"])["overdue_risk_label"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "Overdue", "count": "Total"})
        .reset_index()
    )
    heat_df["Rate %"] = (heat_df["Overdue"] / heat_df["Total"] * 100).round(1)
    heat_pivot = heat_df.pivot(index="department", columns="priority", values="Rate %")
    heat_pivot = heat_pivot.reindex(columns=[p for p in PRIORITY_ORDER if p in heat_pivot.columns])

    fig_heat = px.imshow(
        heat_pivot, text_auto=".1f",
        color_continuous_scale=["#2ECC71", "#F39C12", "#E84545"],
        aspect="auto", title="Department vs Priority Risk Matrix",
        zmin=0, zmax=100
    )
    render_chart(fig_heat)




# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    with st.spinner("Training models on full dataset…"):
        m = train_models(df)

    st.markdown('<div class="section-title">Model Comparison</div>',
                unsafe_allow_html=True)

    # Score cards
    mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
    metrics = [
        ("LR Accuracy",  f"{m['lr_acc']*100:.1f}%", "#3D9BE9"),
        ("LR AUC-ROC",   f"{m['lr_auc']:.4f}",       "#3D9BE9"),
        ("LR F1-Score",  f"{m['lr_f1']:.4f}",        "#3D9BE9"),
        ("RF Accuracy",  f"{m['rf_acc']*100:.1f}%",  "#E84545"),
        ("RF AUC-ROC",   f"{m['rf_auc']:.4f}",       "#E84545"),
        ("RF F1-Score",  f"{m['rf_f1']:.4f}",        "#E84545"),
    ]
    for col, (label, val, color) in zip(
        [mc1, mc2, mc3, mc4, mc5, mc6], metrics
    ):
        t = get_current_theme()
        col.markdown(
            f"""<div class="metric-card" style="border-left: 5px solid {color} !important; background-color: {t["card_bg"]} !important; border: 1px solid {t["card_border"]} !important;">"""
            f'<div class="metric-value" style="color:{color}">{val}</div>'
            f'<div class="metric-label" style="color:{t["card_subtext"]} !important;">{label}</div></div>',
            unsafe_allow_html=True
        )

    col_roc, col_cm = st.columns(2)

    # --- ROC Curves ---
    with col_roc:
        fig_roc = go.Figure()
        fig_roc.add_scatter(
            x=m["lr_fpr"], y=m["lr_tpr"],
            name=f"Logistic Regression (AUC={m['lr_auc']:.3f})",
            line=dict(color="#3D9BE9", width=3)
        )
        fig_roc.add_scatter(
            x=m["rf_fpr"], y=m["rf_tpr"],
            name=f"Random Forest (AUC={m['rf_auc']:.3f})",
            line=dict(color="#E84545", width=3)
        )
        fig_roc.add_scatter(
            x=[0, 1], y=[0, 1],
            name="Random Baseline",
            line=dict(color="#888", width=1, dash="dash")
        )
        fig_roc.update_layout(
            title="ROC Curve Comparison",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate"
        )
        render_chart(fig_roc)

    # --- Confusion Matrices side by side ---
    with col_cm:
        fig_cm = make_subplots(
            rows=1, cols=2,
            subplot_titles=["Logistic Regression", "Random Forest"]
        )
        for idx, (cm_data, name, color) in enumerate([
            (m["lr_cm"], "LR", "#3D9BE9"),
            (m["rf_cm"], "RF", "#E84545"),
        ], 1):
            labels = ["On-Time (0)", "At-Risk (1)"]
            text   = [[f"{cm_data[i][j]}" for j in range(2)] for i in range(2)]
            fig_cm.add_heatmap(
                z=cm_data, x=labels, y=labels,
                text=text, texttemplate="%{text}",
                colorscale=[[0, get_current_theme()["card_bg"]], [1, color]],
                showscale=False,
                row=1, col=idx
            )
        fig_cm.update_layout(
            title_text="Confusion Matrices (Test Set — 360 rows)"
        )
        render_chart(fig_cm)

    # --- Summary Table ---
    st.markdown('<div class="section-title">Detailed Classification Report</div>',
                unsafe_allow_html=True)
    report_data = {
        "Model": ["Logistic Regression", "Random Forest"],
        "Accuracy": [f"{m['lr_acc']*100:.1f}%", f"{m['rf_acc']*100:.1f}%"],
        "AUC-ROC": [f"{m['lr_auc']:.4f}", f"{m['rf_auc']:.4f}"],
        "F1 (at-risk)": [f"{m['lr_f1']:.4f}", f"{m['rf_f1']:.4f}"],
        "5-Fold CV AUC": ["N/A", f"{m['rf_cv'].mean():.4f} ± {m['rf_cv'].std():.4f}"],
        "Winner 🏆": ["✅ Higher AUC", "✅ Feature Importance"]
    }
    st.dataframe(pd.DataFrame(report_data), use_container_width=True, hide_index=True)

    st.info(
        "💡 **Key Insight:** Logistic Regression achieves higher AUC-ROC (0.836 vs 0.796) "
        "despite being simpler — its coefficients are directly interpretable by maintenance planners. "
        "This aligns with Paper [18] (Cummins et al., 2024) on explainable predictive maintenance."
    )

    # Cross-val distribution
    fig_cv = go.Figure()
    fig_cv.add_bar(
        x=[f"Fold {i+1}" for i in range(5)],
        y=m["rf_cv"],
        marker_color="#E84545",
        text=[f"{v:.4f}" for v in m["rf_cv"]],
        textposition="outside"
    )
    fig_cv.add_hline(
        y=m["rf_cv"].mean(), line_dash="dash", line_color="#F39C12",
        annotation_text=f"Mean AUC = {m['rf_cv'].mean():.4f}",
        annotation_position="right"
    )
    fig_cv.update_layout(
        title="Random Forest — 5-Fold Cross-Validation AUC",
        yaxis=dict(title="AUC-ROC", range=[0.7, 0.9])
    )
    render_chart(fig_cv)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    with st.spinner("Loading feature analysis…"):
        m = train_models(df)

    st.markdown('<div class="section-title">Random Forest — Feature Importances</div>',
                unsafe_allow_html=True)

    FEATURE_LABELS = {
        "age_days":                     "Work Order Age (days)",
        "open_work_orders_at_creation": "Open WOs at Creation (Backlog)",
        "planned_duration_days":        "Planned Duration (days)",
        "priority_num":                 "Priority Level",
        "crew_available":               "Crew Available",
        "asset_enc":                    "Asset Type",
        "dept_enc":                     "Department",
    }

    fi_df = pd.DataFrame(
        list(m["rf_fi"].items()), columns=["feature", "importance"]
    ).sort_values("importance", ascending=True)
    fi_df["label"] = fi_df["feature"].map(FEATURE_LABELS)
    fi_df["pct"]   = (fi_df["importance"] * 100).round(1)

    fig_fi = px.bar(
        fi_df, x="pct", y="label", orientation="h",
        color="pct",
        color_continuous_scale=["#3D9BE9", "#F39C12", "#E84545"],
        text="pct", title="Feature Importance (%)",
        labels={"pct": "Importance (%)", "label": "Feature"}
    )
    fig_fi.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    render_chart(fig_fi)

    # Interpretation cards
    st.markdown('<div class="section-title">What Drives Overdue Risk?</div>',
                unsafe_allow_html=True)
    insights = [
        ("🕐 Age of Work Order",         "34.1%",
         "The single strongest predictor. WOs older than 100 days go overdue 80% of the time. "
         "Every day of delay compounds risk.",                      "#E84545"),
        ("📋 Backlog at Creation",        "19.0%",
         "Jobs created when 50+ other WOs are open face 56% overdue rate vs 32% when backlog is low. "
         "System congestion at birth.",                             "#F39C12"),
        ("📅 Planned Duration",           "14.8%",
         "Longer planned jobs (20–30 days) go overdue 51% of the time vs 38% for short jobs. "
         "Scope complexity matters.",                               "#9B59B6"),
        ("🚨 Priority Level",             "9.7%",
         "Critical WOs still go overdue 70% of the time — priority labels alone don't prevent delays. "
         "Resourcing must match priority.",                         "#E84545"),
        ("👷 Crew Available",             "9.4%",
         "More crew helps, but even a full team (7-8) sees 39% overdue rate. "
         "Not enough to override age and backlog.",                 "#2ECC71"),
        ("🔩 Asset Type",                 "8.5%",
         "Analyzers (49%) and Motors (48%) are highest-risk asset types, but variation is small — "
         "asset category is not a primary driver.",                 "#1ABC9C"),
        ("🏭 Department",                 "4.5%",
         "Electrical, Mechanical, and Instrumentation are nearly identical (44–48%). "
         "Department identity is least informative.",               "#3D9BE9"),
    ]
    cols_fi = st.columns(2)
    for i, (title, pct, desc, color) in enumerate(insights):
        with cols_fi[i % 2]:
            t = get_current_theme()
            st.markdown(
                f"""<div class="metric-card" style="border-left: 5px solid {color} !important; background-color: {t["card_bg"]} !important; border: 1px solid {t["card_border"]} !important;">"""
                f'<div style="font-weight:600;color:{color};font-size:1rem">{title}</div>'
                f'<div style="color:#F39C12;font-size:1.3rem;font-weight:700">{pct}</div>'
                f'<div style="color:{t["card_subtext"]} !important; font-size:0.85rem;margin-top:0.3rem">{desc}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

    # Scatter: Age vs Planned Duration, colored by label
    st.markdown('<div class="section-title">Age × Planned Duration (colored by risk)</div>',
                unsafe_allow_html=True)
    sample = df.sample(min(500, len(df)), random_state=42)
    fig_scatter = px.scatter(
        sample, x="age_days", y="planned_duration_days",
        color=sample["overdue_risk_label"].map({0: "On-Time", 1: "At-Risk"}),
        color_discrete_map={"On-Time": "#2ECC71", "At-Risk": "#E84545"},
        opacity=0.7, size_max=8,
        title="Scatter: Age vs Planned Duration (500 samples)",
        labels={"age_days": "Age (days)", "planned_duration_days": "Planned Duration (days)"}
    )
    render_chart(fig_scatter)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — LIVE RISK PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    with st.spinner("Loading predictor…"):
        m = train_models(df)

    st.markdown('<div class="section-title">🎯 Live Work-Order Risk Predictor</div>',
                unsafe_allow_html=True)
    st.markdown(
        "Adjust the sliders to match a work order's characteristics. "
        "Both models will instantly output the **probability of going overdue**."
    )

    pred_col, gauge_col = st.columns([1, 1])

    with pred_col:
        p_priority = st.select_slider(
            "Priority", options=PRIORITY_ORDER, value="Medium"
        )
        p_age = st.slider(
            "Work Order Age (days)", min_value=0, max_value=120, value=60, step=1
        )
        p_duration = st.slider(
            "Planned Duration (days)", min_value=2, max_value=30, value=15, step=1
        )
        p_crew = st.slider(
            "Crew Available", min_value=1, max_value=8, value=4, step=1
        )
        p_open_wo = st.slider(
            "Open Work Orders at Creation (Backlog)", min_value=5, max_value=69, value=35, step=1
        )
        p_dept = st.selectbox("Department", options=["Mechanical", "Electrical", "Instrumentation"])
        p_asset = st.selectbox(
            "Asset Type", options=["Pump", "Valve", "Compressor", "Analyzer", "Turbine", "Motor"]
        )

    # Build input vector
    X_input = np.array([[
        PRIORITY_MAP[p_priority],
        p_age, p_duration, p_crew, p_open_wo,
        DEPT_MAP[p_dept], ASSET_MAP[p_asset]
    ]])
    X_input_s = m["scaler"].transform(X_input)

    lr_risk = m["lr"].predict_proba(X_input_s)[0][1]
    rf_risk = m["rf"].predict_proba(X_input)[0][1]
    avg_risk = (lr_risk + rf_risk) / 2

    with gauge_col:
        # Gauge chart
        t_info = get_current_theme()
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=avg_risk * 100,
            title={"text": "Ensemble Overdue Risk %", "font": {"size": 18, "color": t_info["font_color"]}},
            delta={"reference": 45.8, "increasing": {"color": "#E84545"},
                   "decreasing": {"color": "#2ECC71"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": t_info["font_color"]},
                "bar": {"color": "#E84545" if avg_risk > 0.6 else
                               "#F39C12" if avg_risk > 0.4 else "#2ECC71"},
                "steps": [
                    {"range": [0, 40],  "color": "#1a3a1a" if t_info["is_dark"] else "#d4edda"},
                    {"range": [40, 65], "color": "#3a2a0a" if t_info["is_dark"] else "#fff3cd"},
                    {"range": [65, 100],"color": "#3a0a0a" if t_info["is_dark"] else "#f8d7da"},
                ],
                "threshold": {
                    "line": {"color": t_info["baseline_line"], "width": 3},
                    "thickness": 0.75,
                    "value": 45.8
                }
            },
            number={"suffix": "%", "font": {"color": t_info["font_color"]}}
        ))
        fig_gauge.update_layout(
            paper_bgcolor=t_info["paper_bgcolor"],
            font_color=t_info["font_color"],
            height=350
        )
        render_chart(fig_gauge)

        # Risk level badge
        if avg_risk < 0.40:
            st.markdown('<div class="risk-low">🟢 LOW RISK — Likely On-Time</div>',
                        unsafe_allow_html=True)
        elif avg_risk < 0.65:
            st.markdown('<div class="risk-medium">🟡 MEDIUM RISK — Monitor Closely</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="risk-high">🔴 HIGH RISK — Immediate Attention Needed</div>',
                        unsafe_allow_html=True)

        # Individual model scores
        st.markdown("---")
        m1c, m2c = st.columns(2)
        with m1c:
            st.metric("Logistic Regression", f"{lr_risk*100:.1f}%",
                      delta=f"{(lr_risk - 0.458)*100:+.1f}% vs baseline")
        with m2c:
            st.metric("Random Forest", f"{rf_risk*100:.1f}%",
                      delta=f"{(rf_risk - 0.458)*100:+.1f}% vs baseline")

    # --- Contributing factors bar ---
    st.markdown('<div class="section-title">What\'s driving this risk?</div>',
                unsafe_allow_html=True)

    fi_sorted = sorted(m["rf_fi"].items(), key=lambda x: -x[1])
    factor_labels = [FEATURE_LABELS.get(f, f) for f, _ in fi_sorted]
    factor_imps   = [v for _, v in fi_sorted]
    factor_colors = ["#E84545" if v > 0.15 else "#F39C12" if v > 0.08 else "#3D9BE9"
                     for v in factor_imps]

    fig_factors = go.Figure(go.Bar(
        x=factor_imps, y=factor_labels, orientation="h",
        marker_color=factor_colors,
        text=[f"{v*100:.1f}%" for v in factor_imps],
        textposition="outside"
    ))
    fig_factors.update_layout(
        title="Feature Contributions to Risk (Global RF Importances)",
        xaxis_title="Importance", yaxis=dict(autorange="reversed")
    )
    render_chart(fig_factors)

    st.info(
        f"📊 **Interpretation:** This work order has a **{avg_risk*100:.1f}% predicted overdue probability** "
        f"(dataset baseline: 45.8%). "
        f"The top driver is work order age ({p_age} days), "
        f"followed by backlog pressure at creation ({p_open_wo} open WOs). "
        f"Note: feature contributions shown are global model importances; "
        f"individual predictions may vary."
    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — DATA EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-title">📋 Raw Data Explorer</div>',
                unsafe_allow_html=True)
    st.markdown(
        f"Showing **{len(dff):,}** rows after applying sidebar filters "
        f"(of {len(df):,} total)."
    )

    # Distribution overview
    col_x, col_y = st.columns(2)
    with col_x:
        fig_hist_age = px.histogram(
            dff, x="age_days", color="overdue_risk_label",
            color_discrete_map={0: "#2ECC71", 1: "#E84545"},
            nbins=30, barmode="overlay", opacity=0.75,
            title="Distribution of Work Order Age",
            labels={"overdue_risk_label": "Risk"}
        )
        render_chart(fig_hist_age)

    with col_y:
        fig_box = px.box(
            dff, x="priority", y="age_days",
            color="overdue_risk_label",
            color_discrete_map={0: "#2ECC71", 1: "#E84545"},
            category_orders={"priority": PRIORITY_ORDER},
            title="Age Distribution by Priority & Risk",
            labels={"overdue_risk_label": "Risk"}
        )
        render_chart(fig_box)

    # Volume over time
    df_time = df.copy()
    df_time["month"] = df_time["created_date"].dt.to_period("M").astype(str)
    time_df = (
        df_time.groupby(["month", "overdue_risk_label"])
        .size().reset_index(name="count")
    )
    time_df["risk"] = time_df["overdue_risk_label"].map({0: "On-Time", 1: "At-Risk"})
    fig_time = px.bar(
        time_df, x="month", y="count", color="risk",
        color_discrete_map={"On-Time": "#2ECC71", "At-Risk": "#E84545"},
        barmode="stack", title="Work Order Volume Over Time",
        labels={"month": "Month", "count": "Work Orders"}
    )
    fig_time.update_xaxes(tickangle=45)
    render_chart(fig_time)

    # Searchable table
    st.markdown("### 🔍 Searchable Work Order Table")
    search = st.text_input("Search by Work Order ID or Department")
    display_df = dff.copy()
    display_df["Risk"] = display_df["overdue_risk_label"].map({0: "✅ On-Time", 1: "🔴 At-Risk"})

    if search:
        display_df = display_df[
            display_df["work_order_id"].str.contains(search, case=False, na=False) |
            display_df["department"].str.contains(search, case=False, na=False)
        ]

    st.dataframe(
        display_df[["work_order_id", "created_date", "department", "asset_type",
                    "priority", "age_days", "planned_duration_days",
                    "crew_available", "open_work_orders_at_creation", "Risk"]],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="⬇️ Download Filtered Data as CSV",
        data=dff.to_csv(index=False).encode("utf-8"),
        file_name="filtered_work_orders.csv",
        mime="text/csv"
    )

# ─── FOOTER ───────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    '<div style="text-align:center; color:#666; font-size:0.8rem">'
    'AI-Driven Work-Order Risk Analytics · Capstone Project · '
    'Dinesha H Anantharamu · Mentor: Prof. Moin Hasan · '
    'Models: Logistic Regression (AUC 0.836) & Random Forest (AUC 0.796)'
    '</div>',
    unsafe_allow_html=True
)
