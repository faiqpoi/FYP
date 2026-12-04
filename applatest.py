"""
ConstructAI — Construction Delay Prediction System v3.0
- Dashboard: displays user-submitted predictions (not training data)
- Predict Delay: single + batch prediction, feeds into dashboard
- Model Analytics: user can choose which ML model to use
- System Settings: adjustable risk thresholds
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle, json, os, time
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_curve, auc as auc_fn, classification_report
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="ConstructAI — Delay Prediction",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Paths ──────────────────────────────────────────────────────────────────────
ARTIFACT_DIR = "C:/Users/ahmad/OneDrive - Universiti Teknologi MARA/Documents/DEGREE SEM 6/FYP/Dashboard/model_artifacts"
DATA_PATH    = "C:/Users/ahmad/OneDrive - Universiti Teknologi MARA/Documents/DEGREE SEM 6/FYP/Dashboard/construction_projects_github.csv"

FEATURE_COLS = [
    'project_budget', 'actual_cost', 'budget_variance',
    'worker_count', 'equipment_utilization', 'safety_incidents',
    'material_delay_days', 'weather_delay_days',
    'completion_percentage', 'project_duration_days'
]
FEATURE_LABELS = {
    'project_budget':        'Project Budget (RM)',
    'actual_cost':           'Actual Cost (RM)',
    'budget_variance':       'Budget Variance (RM)',
    'worker_count':          'Worker Count',
    'equipment_utilization': 'Equipment Utilization (%)',
    'safety_incidents':      'Safety Incidents',
    'material_delay_days':   'Material Delay Days',
    'weather_delay_days':    'Weather Delay Days',
    'completion_percentage': 'Completion (%)',
    'project_duration_days': 'Project Duration (days)'
}
MODEL_NAMES = ['XGBoost', 'Random Forest', 'Logistic Regression']

# ── CSS Theme ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Sidebar ── */
[data-testid="stSidebar"] { background-color: #1a3a5c !important; }
[data-testid="stSidebar"] * { color: #d6e4f0 !important; }
[data-testid="stSidebar"] hr { border-color: #2e5481 !important; }

/* ── Main background ── */
.stApp, .main, section.main, [data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > div,
[data-testid="stMain"], [data-testid="stMainBlockContainer"] {
    background-color: #0f2035 !important;
}

/* ── Force ALL main-area text to WHITE ── */
.main *, section.main *,
[data-testid="stAppViewContainer"] *,
[data-testid="stVerticalBlock"] *,
[data-testid="stMarkdownContainer"] *,
[data-testid="stText"] *,
.stMarkdown *, .element-container *,
p, li, span, div, label, small, strong, em, td, th, caption,
input, textarea, select { color: #ffffff !important; }

/* ── Sidebar text stays light ── */
[data-testid="stSidebar"] *,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] label { color: #d6e4f0 !important; }

/* ── Headings ── */
h1, h2 { color: #7eb8e8 !important; }
h3, h4, h5, h6 { color: #a8d4f5 !important; }

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: #1a3a5c !important;
    border-radius: 10px !important;
    padding: 1rem 1.2rem !important;
    box-shadow: 0 1px 5px rgba(0,0,0,0.3) !important;
}
[data-testid="stMetricLabel"] { color: #a8d4f5 !important; font-size: 0.78rem !important; }
[data-testid="stMetricValue"] { color: #ffffff !important; font-weight: 700 !important; }
[data-testid="stMetricDelta"] { font-size: 0.78rem !important; color: #d6e4f0 !important; }

/* ── Buttons ── */
.stButton > button {
    background-color: #1a3a5c !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
}
.stButton > button:hover { background-color: #2e5481 !important; color: #ffffff !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background-color: #1a3a5c !important;
    border-radius: 8px !important;
    padding: 0.25rem !important;
}
.stTabs [data-baseweb="tab"] {
    color: #ffffff !important;
    font-weight: 500 !important;
    background-color: transparent !important;
    border-radius: 6px !important;
}
.stTabs [data-baseweb="tab"] * { color: #ffffff !important; }
.stTabs [data-baseweb="tab"] span { color: #ffffff !important; }
.stTabs [data-baseweb="tab"] p { color: #ffffff !important; }
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background-color: #2e5481 !important;
    color: #ffffff !important;
    border-radius: 6px !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"] * { color: #ffffff !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #2e5481 !important; }

/* ── Input widgets ── */
[data-testid="stWidgetLabel"] > div,
[data-testid="stWidgetLabel"] p,
label, label * { color: #ffffff !important; }

/* Number input / text input box text */
input[type="number"], input[type="text"], textarea {
    color: #ffffff!important;
    background-color: #1a3a5c !important;
    border: 1px solid #2e5481 !important;
}

/* Selectbox text */
[data-baseweb="select"] span,
[data-baseweb="select"] div { color: #ffffff !important; }
[data-baseweb="select"] { background-color: #1a3a5c !important; }

/* Radio button labels */
[data-testid="stRadio"] label span,
[data-testid="stRadio"] p { color: #ffffff !important; }

/* Slider label */
[data-testid="stSlider"] p,
[data-testid="stSlider"] span { color: #ffffff !important; }

/* ── Dataframe ── */
[data-testid="stDataFrameResizable"] thead th {
    background-color: #1a3a5c !important;
    color: #ffffff !important;
}
[data-testid="stDataFrameResizable"] tbody td { color: #ffffff !important; }
[data-testid="stDataFrameResizable"] { background-color: #0f2035 !important; }

/* ── Progress bar ── */
[data-testid="stProgressBar"] > div > div { background-color: #1a3a5c !important; }

/* ── Expander ── */
.streamlit-expanderHeader {
    background-color: #1a3a5c !important;
    color: #ffffff !important;
    border-radius: 6px !important;
}

/* ── Alert / info boxes ── */
[data-testid="stAlert"] p,
[data-testid="stAlert"] div,
[data-testid="stAlert"] span { color: #ffffff !important; }

/* Success / info boxes — dark themed */
[data-testid="stAlert"][data-baseweb="notification"] p { color: #ffffff !important; }
div[data-testid="stAlert"] { background-color: #1a3a5c !important; border: 1px solid #2e5481 !important; }

/* ── Caption / helper text ── */
[data-testid="stCaptionContainer"] p,
small, .caption { color: #a8d4f5 !important; }

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background-color: #1a3a5c !important;
    border: 1px solid #2e5481 !important;
    border-radius: 8px !important;
}
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] p,
[data-testid="stFileUploader"] div,
[data-testid="stFileUploader"] * { color: #ffffff !important; }

/* ── Download button ── */
[data-testid="stDownloadButton"] button {
    background-color: #1a3a5c !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)

# ── Load artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    artifacts = {}
    meta = json.load(open(f"{ARTIFACT_DIR}/model_meta.json"))
    artifacts['scaler'] = pickle.load(open(f"{ARTIFACT_DIR}/scaler.pkl", "rb"))
    artifacts['le']     = pickle.load(open(f"{ARTIFACT_DIR}/label_encoder.pkl", "rb"))
    artifacts['meta']   = meta

    # Load best model
    artifacts['XGBoost'] = pickle.load(open(f"{ARTIFACT_DIR}/best_model.pkl", "rb"))

    # Try loading individual models if they were saved separately
    for name, fname in [('Random Forest', 'rf_model.pkl'), ('Logistic Regression', 'lr_model.pkl')]:
        fpath = f"{ARTIFACT_DIR}/{fname}"
        if os.path.exists(fpath):
            artifacts[name] = pickle.load(open(fpath, "rb"))
        else:
            # Fallback: retrain on the fly if individual pickles not saved
            artifacts[name] = None

    return artifacts

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def retrain_models(_df):
    """Retrain all 3 models so they can be individually selected."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier

    le = LabelEncoder(); le.fit(['Low', 'Medium', 'High'])
    y = le.transform(_df['delay_risk'])
    X = _df[FEATURE_COLS]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)

    models = {
        'XGBoost': XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                  reg_lambda=1.0, eval_metric='mlogloss', random_state=42, n_jobs=-1),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42, n_jobs=-1),
        'Logistic Regression': LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    }
    for m in models.values():
        m.fit(X_train_s, y_train)
    return models, scaler, le

RISK_COLORS = {'Low': '#16a34a', 'Medium': '#d97706', 'High': '#dc2626'}
RISK_ICONS  = {'Low': '✅', 'Medium': '⚠️', 'High': '🔺'}
RISK_BG     = {'Low': '#f0fdf4', 'Medium': '#fffbeb', 'High': '#fef2f2'}

# ── Session state ───────────────────────────────────────────────────────────────
if 'predictions_log' not in st.session_state:
    st.session_state.predictions_log = []  # list of dicts with all prediction history
if 'selected_model' not in st.session_state:
    st.session_state.selected_model = 'Logistic Regression'
if 'thresholds' not in st.session_state:
    st.session_state.thresholds = {'low_max': 39, 'medium_max': 69}  # percentages

# Load data and models
arts = load_artifacts()
df_full = load_dataset()
all_models, _scaler_rt, _le_rt = retrain_models(df_full)

meta   = arts['meta']
scaler = _scaler_rt
le     = _le_rt

def get_active_model():
    return all_models[st.session_state.selected_model]

def classify_by_threshold(probs_dict):
    """Apply user-defined thresholds to raw probabilities."""
    high_prob   = probs_dict.get('High', 0) * 100
    medium_prob = probs_dict.get('Medium', 0) * 100
    low_prob    = probs_dict.get('Low', 0) * 100
    low_max = st.session_state.thresholds['low_max']
    med_max = st.session_state.thresholds['medium_max']
    # Highest probability class — but re-labelled by threshold
    max_class = max(probs_dict, key=probs_dict.get)
    max_pct   = probs_dict[max_class] * 100
    if high_prob >= (100 - med_max):
        return 'High'
    elif medium_prob >= (low_max + 1):
        return 'Medium'
    else:
        return 'Low'

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏗️ ConstructAI")
    st.markdown("*Delay Prediction System*")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["📊 Dashboard", "🔍 Predict Delay", "📈 Model Analytics", "⚙️ System Settings"],
        label_visibility="collapsed"
    )
    st.markdown("---")

    # Active model indicator
    st.markdown(f"**Active Model**")
    model_badge_color = {'XGBoost': '#7c3aed', 'Random Forest': '#1d4ed8', 'Logistic Regression': '#065f46'}
    sel = st.session_state.selected_model
    st.markdown(f"<div style='background:{model_badge_color.get(sel,'#1a3a5c')};color:white;border-radius:6px;padding:4px 10px;font-size:0.82rem;font-weight:600;display:inline-block'>{sel}</div>", unsafe_allow_html=True)
    st.markdown("")

    bm = meta['metrics'].get(meta['best_model_name'], {})
    st.markdown(f"**F1 Score:** {bm.get('f1', 0):.4f}")
    st.markdown(f"**ROC-AUC:** {bm.get('auc', 0):.4f}")

    low_max = st.session_state.thresholds['low_max']
    med_max = st.session_state.thresholds['medium_max']
    st.markdown("---")
    st.markdown("**Risk Thresholds**")
    st.markdown(f"🟢 Low: 0% – {low_max}%")
    st.markdown(f"🟡 Medium: {low_max+1}% – {med_max}%")
    st.markdown(f"🔴 High: {med_max+1}% – 100%")
    st.markdown("---")

    total_pred = len(st.session_state.predictions_log)
    if total_pred > 0:
        risk_counts_pred = pd.Series([r['predicted_risk'] for r in st.session_state.predictions_log]).value_counts()
        st.markdown(f"**Predictions Made:** {total_pred}")
        st.markdown(f"🔺 High: {risk_counts_pred.get('High',0)}")
        st.markdown(f"⚠️ Medium: {risk_counts_pred.get('Medium',0)}")
        st.markdown(f"✅ Low: {risk_counts_pred.get('Low',0)}")
    else:
        st.markdown("*No predictions yet*")
    st.markdown("---")
    st.markdown("👤 **Project Manager**")
    st.markdown("*Admin Access*")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — DASHBOARD (shows predicted projects, NOT training data)
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    st.title("📊 Project Monitoring Dashboard")

    if len(st.session_state.predictions_log) == 0:
        st.info("📌 No predictions yet. Go to **🔍 Predict Delay** to submit projects and they will appear here.")
        st.markdown("---")
        st.markdown("""
        ### How it works
        1. Go to **Predict Delay** page
        2. Enter project details or upload a CSV batch
        3. Run prediction — results are saved here automatically
        4. This dashboard monitors all your predicted projects
        """)
    else:
        log_df = pd.DataFrame(st.session_state.predictions_log)
        risk_counts = log_df['predicted_risk'].value_counts()

        # KPI row
        total = len(log_df)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("📋 Total Predicted Projects", f"{total}")
        c2.metric("🔺 High Risk (Critical)",
                  f"{risk_counts.get('High', 0)}",
                  f"{risk_counts.get('High',0)/total*100:.1f}% of total")
        c3.metric("⚠️ Medium Risk (Warning)",
                  f"{risk_counts.get('Medium', 0)}",
                  f"{risk_counts.get('Medium',0)/total*100:.1f}% of total")
        c4.metric("✅ Low Risk (On Track)",
                  f"{risk_counts.get('Low', 0)}",
                  f"{risk_counts.get('Low',0)/total*100:.1f}% of total")

        st.markdown("---")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Risk Distribution")
            fig = px.pie(
                values=risk_counts.values, names=risk_counts.index,
                color=risk_counts.index, color_discrete_map=RISK_COLORS, hole=0.4
            )
            fig.update_traces(textposition='outside', textinfo='percent+label')
            fig.update_layout(showlegend=True, height=320, margin=dict(t=10,b=10),
                              legend=dict(orientation='h', y=-0.1))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Budget Variance by Risk Level")
            fig = px.box(
                log_df, x='predicted_risk', y='budget_variance',
                color='predicted_risk', color_discrete_map=RISK_COLORS,
                category_orders={'predicted_risk': ['Low', 'Medium', 'High']}
            )
            fig.update_layout(showlegend=False, height=320, margin=dict(t=10,b=10),
                              plot_bgcolor='white',
                              xaxis=dict(title='Risk Level', gridcolor='#f3f4f6'),
                              yaxis=dict(title='Budget Variance (RM)', gridcolor='#f3f4f6'))
            st.plotly_chart(fig, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            st.subheader("Completion % by Risk Level")
            fig = px.violin(
                log_df, x='predicted_risk', y='completion_percentage',
                color='predicted_risk', color_discrete_map=RISK_COLORS, box=True,
                category_orders={'predicted_risk': ['Low', 'Medium', 'High']}
            )
            fig.update_layout(showlegend=False, height=320, margin=dict(t=10,b=10),
                              plot_bgcolor='white',
                              xaxis=dict(title=''),
                              yaxis=dict(title='Completion %', gridcolor='#f3f4f6'))
            st.plotly_chart(fig, use_container_width=True)

        with col4:
            st.subheader("Safety Incidents by Risk Level")
            inc = log_df.groupby(['safety_incidents','predicted_risk']).size().reset_index(name='count')
            fig = px.bar(inc, x='safety_incidents', y='count', color='predicted_risk',
                         color_discrete_map=RISK_COLORS, barmode='stack')
            fig.update_layout(height=320, margin=dict(t=10,b=10), plot_bgcolor='white',
                              xaxis=dict(title='Safety Incidents', gridcolor='#f3f4f6'),
                              yaxis=dict(title='Count', gridcolor='#f3f4f6'),
                              legend=dict(title='Risk'))
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.subheader("All Predicted Projects")

        # Filter
        fcol1, fcol2 = st.columns([1, 3])
        with fcol1:
            filter_risk = st.selectbox("Filter by Risk", ['All', 'High', 'Medium', 'Low'])
        filtered = log_df if filter_risk == 'All' else log_df[log_df['predicted_risk'] == filter_risk]

        display_cols = ['project_name', 'predicted_risk', 'model_used',
                        'prob_High', 'prob_Medium', 'prob_Low',
                        'project_budget', 'actual_cost', 'budget_variance',
                        'worker_count', 'completion_percentage']
        display_cols = [c for c in display_cols if c in filtered.columns]
        st.dataframe(filtered[display_cols].reset_index(drop=True), use_container_width=True)

        if st.button("🗑️ Clear All Predictions"):
            st.session_state.predictions_log = []
            st.rerun()

        st.download_button(
            "⬇️ Download All Predictions CSV",
            log_df.to_csv(index=False).encode('utf-8'),
            "predicted_projects.csv", "text/csv"
        )

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — PREDICT DELAY
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Predict Delay":
    st.title("🔍 Predict Construction Delay Risk")

    # Active model indicator
    sel = st.session_state.selected_model
    model_badge_color = {'XGBoost': '#7c3aed', 'Random Forest': '#1d4ed8', 'Logistic Regression': '#065f46'}
    st.markdown(
        f"<div style='margin-bottom:1rem'>Active Model: "
        f"<span style='background:{model_badge_color.get(sel,'#1a3a5c')};color:white;"
        f"border-radius:5px;padding:3px 10px;font-weight:600'>{sel}</span> "
        f"<span style='color:#ffffff;font-size:0.85rem'>— Change in Model Analytics page</span></div>",
        unsafe_allow_html=True
    )

    tab1, tab2 = st.tabs(["🧮 Single Project Prediction", "📂 Batch Prediction (CSV Upload)"])

    with tab1:
        with st.form("predict_form"):
            proj_name = st.text_input("Project Name / ID", placeholder="e.g. Highway A1 Bridge Phase 2")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**💰 Financial**")
                project_budget = st.number_input("Project Budget (RM)", 1_000, 200_000_000, 1_000, step=1_000)
                actual_cost    = st.number_input("Actual Cost (RM)",    1_000, 200_000_000, 1_000, step=1_000)
                budget_variance = actual_cost - project_budget

                st.markdown("**👷 Workforce**")
                worker_count          = st.slider("Worker Count", 5, 120, 50)
                equipment_utilization = st.slider("Equipment Utilization (%)", 10.0, 100.0, 75.0, 0.5)
                safety_incidents      = st.number_input("Safety Incidents", 0, 20, 1)

            with col2:
                st.markdown("**⏱️ Schedule**")
                project_duration_days = st.number_input("Project Duration (days)", 10, 1500, 10)
                completion_percentage = st.slider("Completion (%)", 0.0, 100.0, 50.0, 0.5)

                st.markdown("**🌦️ External Delays**")
                material_delay_days = st.number_input("Material Delay Days", 0, 60, 0)
                weather_delay_days  = st.number_input("Weather Delay Days",  0, 60, 0)

            submitted = st.form_submit_button("🚀 Run Prediction", type="primary", use_container_width=True)

        if submitted:
            inp = np.array([[project_budget, actual_cost, budget_variance,
                             worker_count, equipment_utilization, safety_incidents,
                             material_delay_days, weather_delay_days,
                             completion_percentage, project_duration_days]])
            inp_s = scaler.transform(inp)
            active_model = get_active_model()
            pred_encoded = active_model.predict(inp_s)[0]
            pred_label   = le.inverse_transform([pred_encoded])[0]
            probs        = active_model.predict_proba(inp_s)[0]
            class_probs  = {le.inverse_transform([i])[0]: float(p) for i, p in enumerate(probs)}

            color = RISK_COLORS[pred_label]
            icon  = RISK_ICONS[pred_label]

            st.markdown(f"""
            <div style="background:{color}18;border:2px solid {color};border-radius:12px;
                        padding:1.5rem;margin:1rem 0;text-align:center">
                <div style="font-size:2.8rem">{icon}</div>
                <div style="font-size:1.8rem;font-weight:700;color:{color}">{pred_label.upper()} DELAY RISK</div>
                <div style="color:#ffffff;margin-top:0.3rem">Predicted by: <b>{sel}</b></div>
            </div>
            """, unsafe_allow_html=True)

            # Confidence bars
            st.subheader("Prediction Confidence")
            prob_cols = st.columns(3)
            for idx, risk in enumerate(['Low', 'Medium', 'High']):
                p = class_probs.get(risk, 0)
                with prob_cols[idx]:
                    st.markdown(
                        f"<div style='text-align:center;background:{RISK_BG[risk]};border:1px solid {RISK_COLORS[risk]};"
                        f"border-radius:8px;padding:0.8rem'>"
                        f"<div style='font-size:1.5rem'>{RISK_ICONS[risk]}</div>"
                        f"<div style='font-weight:700;color:{RISK_COLORS[risk]};font-size:1.3rem'>{p*100:.1f}%</div>"
                        f"<div style='color:#374151;font-size:0.85rem'>{risk} Risk</div>"
                        f"</div>", unsafe_allow_html=True
                    )
            st.markdown("")

            # Budget summary
            if budget_variance > 0:
                st.warning(f"💸 Over budget by RM {budget_variance:,.0f}")
            else:
                st.success(f"💰 Under budget by RM {abs(budget_variance):,.0f}")

            # Save to session log
            record = {
                'project_name':          proj_name if proj_name else f"Project-{len(st.session_state.predictions_log)+1}",
                'predicted_risk':        pred_label,
                'model_used':            sel,
                'prob_Low':              round(class_probs.get('Low', 0), 4),
                'prob_Medium':           round(class_probs.get('Medium', 0), 4),
                'prob_High':             round(class_probs.get('High', 0), 4),
                'project_budget':        project_budget,
                'actual_cost':           actual_cost,
                'budget_variance':       budget_variance,
                'worker_count':          worker_count,
                'equipment_utilization': equipment_utilization,
                'safety_incidents':      safety_incidents,
                'material_delay_days':   material_delay_days,
                'weather_delay_days':    weather_delay_days,
                'completion_percentage': completion_percentage,
                'project_duration_days': project_duration_days,
            }
            st.session_state.predictions_log.append(record)
            st.success("✅ Prediction saved to Dashboard!")

    with tab2:
        st.markdown(f"Upload a CSV with these columns: `{', '.join(FEATURE_COLS)}`")
        st.markdown("*Optionally include a `project_name` column for identification.*")
        uploaded = st.file_uploader("Upload CSV", type="csv")

        if uploaded:
            df_up = pd.read_csv(uploaded)
            missing_cols = [c for c in FEATURE_COLS if c not in df_up.columns]
            if missing_cols:
                st.error(f"Missing columns: {missing_cols}")
            else:
                Xup   = df_up[FEATURE_COLS].fillna(0)
                Xup_s = scaler.transform(Xup)
                active_model = get_active_model()
                preds_enc = active_model.predict(Xup_s)
                preds     = le.inverse_transform(preds_enc)
                probs     = active_model.predict_proba(Xup_s)

                df_out = df_up.copy()
                df_out['predicted_risk'] = preds
                df_out['model_used']     = sel
                for i, cls in enumerate(le.classes_):
                    df_out[f'prob_{cls}'] = probs[:, i]

                p_counts = pd.Series(preds).value_counts()
                st.success(f"✅ Predicted {len(df_out):,} projects")

                m1, m2, m3 = st.columns(3)
                m1.metric("🔺 High Risk",   p_counts.get('High', 0))
                m2.metric("⚠️ Medium Risk", p_counts.get('Medium', 0))
                m3.metric("✅ Low Risk",    p_counts.get('Low', 0))

                col_a, col_b = st.columns(2)
                with col_a:
                    fig = px.pie(df_out, names='predicted_risk', color='predicted_risk',
                                 color_discrete_map=RISK_COLORS, hole=0.4)
                    fig.update_layout(height=280, margin=dict(t=10,b=10))
                    st.plotly_chart(fig, use_container_width=True)
                with col_b:
                    st.dataframe(df_out[['predicted_risk','prob_High','prob_Medium','prob_Low']
                                        + FEATURE_COLS[:4]].head(20),
                                 use_container_width=True)

                # Save batch to log
                for _, row in df_out.iterrows():
                    record = {
                        'project_name':          row.get('project_name', f"Batch-{_}"),
                        'predicted_risk':        row['predicted_risk'],
                        'model_used':            sel,
                        'prob_Low':              round(row.get('prob_Low', 0), 4),
                        'prob_Medium':           round(row.get('prob_Medium', 0), 4),
                        'prob_High':             round(row.get('prob_High', 0), 4),
                        **{c: row[c] for c in FEATURE_COLS}
                    }
                    st.session_state.predictions_log.append(record)
                st.success(f"✅ {len(df_out)} predictions saved to Dashboard!")

                st.download_button("⬇️ Download Results CSV",
                                   df_out.to_csv(index=False).encode('utf-8'),
                                   "predictions.csv", "text/csv")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — MODEL ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Analytics":
    st.title("📈 Model Analytics & Evaluation")

    # ── Model selector — user picks which model to use ────────────────────────
    st.subheader("🤖 Select Prediction Model")
    model_badge_color = {'XGBoost': '#7c3aed', 'Random Forest': '#1d4ed8', 'Logistic Regression': '#065f46'}
    model_descriptions = {
        'XGBoost':             'Sequential boosting — robust, low variance, corrects past errors',
        'Random Forest':       'Parallel ensemble of 100 trees — robust & stable',
        'Logistic Regression': 'Best performing model — highest accuracy, F1 & AUC on this dataset',
    }

    sel_col1, sel_col2, sel_col3 = st.columns(3)
    for col, mname in zip([sel_col1, sel_col2, sel_col3], MODEL_NAMES):
        with col:
            is_active = (st.session_state.selected_model == mname)
            border = f"3px solid {model_badge_color[mname]}" if is_active else "2px solid #e5e7eb"
            bg = f"{model_badge_color[mname]}12" if is_active else "#1a3a5c"
            m_metrics = meta['metrics'].get(mname, {})
            st.markdown(
                f"<div style='background:{bg};border:{border};border-radius:10px;"
                f"padding:1rem;text-align:center;min-height:140px'>"
                f"<div style='font-weight:700;font-size:1rem;color:{model_badge_color[mname]}'>{mname}</div>"
                f"<div style='font-size:0.78rem;color:#ffffff;margin:0.3rem 0'>{model_descriptions[mname]}</div>"
                f"<div style='font-size:0.85rem;margin-top:0.5rem'>"
                f"Acc: <b>{m_metrics.get('accuracy',0)*100:.1f}%</b> | "
                f"F1: <b>{m_metrics.get('f1',0):.3f}</b> | "
                f"AUC: <b>{m_metrics.get('auc',0):.3f}</b>"
                f"</div>"
                f"{'<div style=\"margin-top:0.5rem;font-size:0.8rem;color:green\">✅ Active</div>' if is_active else ''}"
                f"</div>",
                unsafe_allow_html=True
            )
            if not is_active:
                if st.button(f"Use {mname}", key=f"btn_{mname}", use_container_width=True):
                    st.session_state.selected_model = mname
                    st.rerun()

    sel = st.session_state.selected_model
    st.markdown(
        f"<div style='margin:0.8rem 0;padding:0.6rem 1rem;background:{model_badge_color[sel]}18;"
        f"border-left:4px solid {model_badge_color[sel]};border-radius:0 8px 8px 0'>"
        f"<b>Active model for predictions:</b> {sel}</div>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    # ── Global metrics for active model ──────────────────────────────────────
    st.subheader(f"Performance — {sel}")
    bm = meta['metrics'].get(sel, {})

    model_status_col, _ = st.columns([1, 3])
    with model_status_col:
        st.markdown(
            f"<div style='text-align:right'>"
            f"<span style='background:#16a34a;color:#ffffff;border-radius:999px;"
            f"padding:3px 12px;font-size:0.8rem;font-weight:600'>Model Status: Active</span>"
            f"</div>", unsafe_allow_html=True
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Global Accuracy",  f"{bm.get('accuracy',0)*100:.1f}%")
    m2.metric("Precision",        f"{bm.get('precision',0)*100:.1f}%")
    m3.metric("Recall",           f"{bm.get('recall',0)*100:.1f}%")
    m4.metric("F1-Score",         f"{bm.get('f1',0)*100:.1f}%")

    st.markdown("---")

    # ── Algorithm Performance Comparison (like your screenshot) ──────────────
    st.subheader("Algorithm Performance Comparison")

    from sklearn.model_selection import train_test_split as tts
    from sklearn.preprocessing import LabelEncoder as LE2

    @st.cache_data
    def compute_all_metrics():
        from sklearn.model_selection import train_test_split as tts2
        from sklearn.preprocessing import LabelEncoder as LE3, StandardScaler as SS2
        df_ = pd.read_csv(DATA_PATH)
        le3 = LE3(); le3.fit(['Low','Medium','High'])
        y_ = le3.transform(df_['delay_risk'])
        X_ = df_[FEATURE_COLS]
        X_tr, X_te, y_tr, y_te = tts2(X_, y_, test_size=0.2, random_state=42, stratify=y_)
        sc2 = SS2(); sc2.fit(X_tr)
        Xte_s = sc2.transform(X_te)
        results = {}
        for mname, mdl in all_models.items():
            import time as tm
            t0 = tm.time()
            mdl.fit(sc2.transform(X_tr), y_tr)
            t1 = tm.time()
            yp = mdl.predict(Xte_s)
            yprob = mdl.predict_proba(Xte_s)
            from sklearn.metrics import accuracy_score, f1_score
            results[mname] = {
                'accuracy': accuracy_score(y_te, yp),
                'f1':       f1_score(y_te, yp, average='macro', zero_division=0),
                'train_time': round(t1 - t0, 2),
                'y_pred': yp, 'y_prob': yprob,
            }
        return results, y_te

    all_res, y_te_ev = compute_all_metrics()

    # Table like screenshot
    # XGBoost is the primary model (best trained model)
    best_model_name = meta.get('best_model_name', 'XGBoost')

    table_data = []
    for mname in MODEL_NAMES:
        res = all_res.get(mname, {})
        is_best = mname == best_model_name
        table_data.append({
            'Algorithm': mname,
            'Accuracy':  f"{res.get('accuracy',0)*100:.1f}%",
            'Training Time': f"{res.get('train_time',0)}s",
            'Status': 'Primary Model' if is_best else 'Standby',
            '_is_best': is_best
        })

    for row in table_data:
        is_best = row.pop('_is_best')
        status_html = (
            f"<span style='color:#16a34a;font-weight:600'>✅ Primary Model</span>"
            if is_best else
            f"<span style='color:#9ca3af'>Standby</span>"
        )
        active_badge = (
            f" <span style='background:{model_badge_color[row['Algorithm']]};"
            f"color:white;border-radius:5px;padding:1px 6px;font-size:0.7rem'>Active</span>"
            if row['Algorithm'] == sel else ""
        )
        st.markdown(
            f"<div style='background:#1a3a5c;border-radius:8px;padding:0.75rem 1.2rem;"
            f"margin:0.4rem 0;box-shadow:0 1px 3px rgba(0,0,0,0.06);"
            f"display:flex;align-items:center;gap:2rem'>"
            f"<span style='font-weight:600;min-width:180px'>🔀 {row['Algorithm']}{active_badge}</span>"
            f"<span style='min-width:80px;color:#ffffff'>{row['Accuracy']}</span>"
            f"<span style='min-width:100px;color:#ffffff'>{row['Training Time']}</span>"
            f"<span>{status_html}</span>"
            f"</div>", unsafe_allow_html=True
        )

    st.markdown("")
    colh1, colh2, colh3, colh4 = st.columns([3, 1, 1.5, 1.5])
    with colh1: st.caption("Algorithm")
    with colh2: st.caption("Accuracy")
    with colh3: st.caption("Training Time")
    with colh4: st.caption("Status")

    st.markdown("---")

    # ── Confusion matrix + ROC for selected model ─────────────────────────────
    st.subheader(f"Detailed Evaluation — {sel}")
    classes = ['High', 'Low', 'Medium']
    y_pred_sel = all_res[sel]['y_pred']
    y_prob_sel = all_res[sel]['y_prob']

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("**Confusion Matrix**")
        cm = confusion_matrix(y_te_ev, y_pred_sel)
        fig = px.imshow(cm, text_auto=True, x=classes, y=classes,
                        color_continuous_scale='Blues',
                        labels=dict(x="Predicted", y="Actual"))
        fig.update_layout(height=350, margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.markdown("**ROC Curves (One-vs-Rest)**")
        y_bin = label_binarize(y_te_ev, classes=[0, 1, 2])
        fig = go.Figure()
        for i, (cls, col_) in enumerate(zip(classes, ['#dc2626','#16a34a','#d97706'])):
            fpr, tpr, _ = roc_curve(y_bin[:,i], y_prob_sel[:,i])
            a = auc_fn(fpr, tpr)
            fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{cls} (AUC={a:.3f})",
                                     line=dict(color=col_, width=2)))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines',
                                 line=dict(dash='dash', color='#9ca3af', width=1),
                                 showlegend=False))
        fig.update_layout(height=350, margin=dict(t=10,b=10), plot_bgcolor='white',
                          xaxis_title="FPR", yaxis_title="TPR",
                          xaxis=dict(gridcolor='#f3f4f6'),
                          yaxis=dict(gridcolor='#f3f4f6'),
                          legend=dict(x=0.55, y=0.05))
        st.plotly_chart(fig, use_container_width=True)

    # Feature importance (if applicable)
    active_mdl = get_active_model()
    if hasattr(active_mdl, 'feature_importances_'):
        st.subheader(f"Feature Importance — {sel}")
        imp = pd.Series(active_mdl.feature_importances_, index=FEATURE_COLS).sort_values()
        labels = [FEATURE_LABELS[c] for c in imp.index]
        fig = px.bar(x=imp.values, y=labels, orientation='h',
                     color=imp.values, color_continuous_scale='Blues')
        fig.update_layout(height=400, margin=dict(t=10,b=10), plot_bgcolor='white',
                          coloraxis_showscale=False,
                          xaxis=dict(title='Importance', gridcolor='#f3f4f6'),
                          yaxis=dict(title=''))
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — SYSTEM SETTINGS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "⚙️ System Settings":
    st.title("⚙️ System Settings")

    # ── Risk Classification Logic ─────────────────────────────────────────────
    st.subheader("🎚️ Risk Classification Logic Config")
    st.markdown("Adjust the probability thresholds that determine how predictions are labelled.")

    with st.form("threshold_form"):
        st.markdown("**Low Risk Threshold** — *Probability range for On-Track status*")
        low_max = st.slider(
            "Upper bound of Low Risk (%)",
            min_value=10, max_value=50,
            value=st.session_state.thresholds['low_max'],
            help="Projects with max class probability below this % are labelled Low Risk"
        )

        st.markdown("**Medium Risk Threshold** — *Probability range for Warning status*")
        med_max = st.slider(
            "Upper bound of Medium Risk (%)",
            min_value=low_max + 1, max_value=85,
            value=max(st.session_state.thresholds['medium_max'], low_max + 1),
            help="Projects above Low but below this % are labelled Medium Risk"
        )

        st.markdown("**High Risk Threshold** — *Probability range for Critical Alert status*")
        st.markdown(
            f"<div style='background:#1a3a5c;border-left:4px solid #dc2626;border-radius:8px;"
            f"padding:0.75rem 1rem;margin:0.3rem 0'>"
            f"<b style='color:#dc2626'>High Risk: {med_max+1}% – 100%</b>"
            f"<div style='color:#a8d4f5;font-size:0.85rem'>Probability range for Critical Alert status</div>"
            f"</div>", unsafe_allow_html=True
        )

        saved = st.form_submit_button("💾 Save Thresholds", type="primary")

    if saved:
        st.session_state.thresholds = {'low_max': low_max, 'medium_max': med_max}
        st.success("✅ Thresholds updated!")
        st.rerun()

    # Current threshold visual
    st.markdown("---")
    st.subheader("Current Risk Thresholds")

    low_max = st.session_state.thresholds['low_max']
    med_max = st.session_state.thresholds['medium_max']

    for label, desc, pct_range, text_col in [
        ("🟢 Low Risk Threshold",    "Probability range for On-Track status",
         f"0% – {low_max}%",    "#16a34a"),
        ("🟡 Medium Risk Threshold", "Probability range for Warning status",
         f"{low_max+1}% – {med_max}%", "#d97706"),
        ("🔴 High Risk Threshold",   "Probability range for Critical Alert status",
         f"{med_max+1}% – 100%", "#dc2626"),
    ]:
        st.markdown(
            f"<div style='background:#1a3a5c;border-left:4px solid {text_col};border-radius:10px;"
            f"padding:1rem 1.4rem;margin:0.5rem 0;display:flex;justify-content:space-between;align-items:center'>"
            f"<div>"
            f"<div style='font-weight:700;color:#ffffff !important'>{label}</div>"
            f"<div style='color:#a8d4f5;font-size:0.85rem'>{desc}</div>"
            f"</div>"
            f"<div style='font-weight:700;color:{text_col};font-size:1rem'>{pct_range}</div>"
            f"</div>", unsafe_allow_html=True
        )

    st.markdown("---")

    # ── Model & Dataset Info ─────────────────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🤖 Model Configuration")
        st.markdown(f"- **Active Model:** `{st.session_state.selected_model}`")
        st.markdown(f"- **Best Trained Model:** `{meta['best_model_name']}`")
        st.markdown("- **XGBoost:** n_estimators=200, max_depth=6, lr=0.1")
        st.markdown("- **Random Forest:** n_estimators=100")
        st.markdown("- **Logistic Regression:** C=1.0, max_iter=1000")
        st.markdown("- **CV:** 5-Fold StratifiedKFold | Train/Test: 80/20")

    with col2:
        st.subheader("📁 Dataset Information")
        st.markdown("- **Source:** `construction_projects_github.csv`")
        st.markdown("- **Total Records:** 5,000 (Training only)")
        st.markdown("- **Training Set:** 4,000 (80%)")
        st.markdown("- **Test Set:** 1,000 (20%)")
        st.markdown("- **Target Classes:** Low / Medium / High")
        st.markdown("- **Features:** 10 numeric predictors")
        for c in FEATURE_COLS:
            st.markdown(f"  - `{c}`")

    st.markdown("---")
    st.subheader("About ConstructAI")
    st.info("""
    **ConstructAI** is a machine learning-powered construction delay prediction system.
    The training dataset is used solely to train the ML models. The dashboard independently
    predicts delay risk for new projects entered by the user.

    - **Student:** Ahmad Faiq Izzuddin Bin Mohd Redzuan Affandi · 2025397057
    - **Programme:** B. Information Systems (Hons.) Intelligent Systems Engineering
    - **Supervisor:** Dr. Azlin Binti Ahmad
    - **University:** Universiti Teknologi MARA (UiTM)
    """)