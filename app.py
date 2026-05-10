"""
ML PROJECT DASHBOARD — DSO 1 · DSO 2 · DSO 3
Dataset : Project2029.csv  |  UI v2 Premium + SQLite persistence
"""

import os, sqlite3, json, warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix,
)

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGB_OK = True
except ImportError:
    XGB_OK = False

# ══════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="ML Project Dashboard",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════
# SQLITE PERSISTENCE
# ══════════════════════════════════════════════════════════════════
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard_state.db")

def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS kv (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn

def db_save(key: str, value):
    conn = _get_conn()
    conn.execute("INSERT OR REPLACE INTO kv (key, value) VALUES (?, ?)",
                 (key, json.dumps(value)))
    conn.commit()
    conn.close()

def db_load(key: str, default=None):
    try:
        conn = _get_conn()
        row = conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        conn.close()
        return json.loads(row[0]) if row else default
    except Exception:
        return default

# ══════════════════════════════════════════════════════════════════
# GLOBAL CSS — PREMIUM SAAS DARK-ACCENT LIGHT THEME
# ══════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
}

/* ── App background ── */
.stApp {
    background: #F0F4F8;
    color: #0F172A;
}
#MainMenu, footer { visibility: hidden; }
/* Keep header transparent, never hide it — sidebar toggle lives inside */
header[data-testid="stHeader"] {
    background: transparent !important;
    box-shadow: none !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #F1F5F9; }
::-webkit-scrollbar-thumb { background: #CBD5E1; border-radius: 99px; }
::-webkit-scrollbar-thumb:hover { background: #94A3B8; }

/* ══════════════════════════════════════════
   SIDEBAR
══════════════════════════════════════════ */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%) !important;
    border-right: 1px solid rgba(255,255,255,0.06) !important;
    box-shadow: 4px 0 24px rgba(0,0,0,0.25) !important;
}
[data-testid="stSidebar"] > div:first-child {
    padding-top: 0 !important;
}
[data-testid="stSidebar"] * { color: #E2E8F0 !important; }

/* Sidebar radio as nav pills */
[data-testid="stSidebar"] .stRadio > div {
    gap: 4px !important;
    flex-direction: column !important;
}
[data-testid="stSidebar"] .stRadio label {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 12px !important;
    padding: 12px 16px !important;
    margin: 0 !important;
    font-weight: 600 !important;
    font-size: 0.875rem !important;
    cursor: pointer !important;
    transition: all 0.18s ease !important;
    display: flex !important;
    align-items: center !important;
    gap: 10px !important;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(99,179,237,0.12) !important;
    border-color: rgba(99,179,237,0.3) !important;
    transform: translateX(3px) !important;
}
[data-testid="stSidebar"] .stRadio label[data-checked="true"],
[data-testid="stSidebar"] .stRadio input:checked + div {
    background: linear-gradient(135deg, rgba(59,130,246,0.25), rgba(99,102,241,0.2)) !important;
    border-color: rgba(99,179,237,0.5) !important;
}

/* ══════════════════════════════════════════
   HERO BANNER
══════════════════════════════════════════ */
.hero {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 45%, #0F3460 100%);
    border-radius: 20px;
    padding: 2.2rem 2.6rem;
    margin-bottom: 1.6rem;
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(99,179,237,0.15);
    box-shadow: 0 8px 32px rgba(15,52,96,0.25), inset 0 1px 0 rgba(255,255,255,0.08);
}
.hero::before {
    content: '';
    position: absolute; top: -80px; right: -60px;
    width: 280px; height: 280px;
    background: radial-gradient(circle, rgba(99,179,237,0.12) 0%, transparent 65%);
    border-radius: 50%;
    pointer-events: none;
}
.hero::after {
    content: '';
    position: absolute; bottom: -40px; left: 30%;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(99,102,241,0.08) 0%, transparent 65%);
    border-radius: 50%;
    pointer-events: none;
}
.hero-tag {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(99,179,237,0.15);
    border: 1px solid rgba(99,179,237,0.3);
    color: #93C5FD;
    border-radius: 999px; padding: 4px 14px;
    font-size: 0.7rem; font-weight: 700;
    letter-spacing: 1px; text-transform: uppercase;
    margin-bottom: 0.9rem;
}
.hero-title {
    font-size: 1.85rem; font-weight: 800;
    color: #FFFFFF; margin: 0 0 0.4rem;
    letter-spacing: -0.5px; line-height: 1.2;
}
.hero-sub {
    font-size: 0.875rem; color: rgba(255,255,255,0.5);
    margin: 0; font-weight: 400;
}

/* ══════════════════════════════════════════
   KPI STRIP
══════════════════════════════════════════ */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin-bottom: 1.6rem;
}
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.1rem 1.3rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 1px 3px rgba(15,23,42,0.06), 0 1px 2px rgba(15,23,42,0.04);
    transition: box-shadow 0.2s, transform 0.2s;
}
.kpi-card:hover {
    box-shadow: 0 8px 24px rgba(15,23,42,0.1);
    transform: translateY(-2px);
}
.kpi-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #3B82F6, #6366F1);
    border-radius: 16px 16px 0 0;
}
.kpi-icon { font-size: 1.3rem; margin-bottom: 0.4rem; }
.kpi-val {
    font-size: 1.7rem; font-weight: 800;
    color: #0F172A; line-height: 1;
    font-variant-numeric: tabular-nums;
}
.kpi-lbl {
    font-size: 0.68rem; color: #94A3B8;
    text-transform: uppercase; letter-spacing: 0.7px;
    margin-top: 0.25rem; font-weight: 600;
}

/* ══════════════════════════════════════════
   SECTION CARD
══════════════════════════════════════════ */
.section-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 3px rgba(15,23,42,0.05);
}
.section-title {
    font-size: 0.7rem; font-weight: 700; color: #94A3B8;
    text-transform: uppercase; letter-spacing: 1px;
    margin-bottom: 1rem;
    display: flex; align-items: center; gap: 8px;
}
.section-title::after {
    content: '';
    flex: 1; height: 1px;
    background: linear-gradient(90deg, #E2E8F0, transparent);
}

/* ══════════════════════════════════════════
   FORM INPUTS
══════════════════════════════════════════ */
.stNumberInput > div > div > input,
.stTextInput > div > div > input {
    background: #F8FAFC !important;
    border: 1.5px solid #E2E8F0 !important;
    border-radius: 10px !important;
    color: #0F172A !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.9rem !important;
    padding: 10px 14px !important;
    transition: border-color 0.15s, box-shadow 0.15s !important;
}
.stNumberInput > div > div > input:focus,
.stTextInput > div > div > input:focus {
    border-color: #3B82F6 !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.12) !important;
    outline: none !important;
}
.stSelectbox > div > div {
    background: #F8FAFC !important;
    border: 1.5px solid #E2E8F0 !important;
    border-radius: 10px !important;
    color: #0F172A !important;
}
label[data-testid="stWidgetLabel"] p {
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    color: #475569 !important;
    margin-bottom: 4px !important;
}

/* ══════════════════════════════════════════
   BUTTONS
══════════════════════════════════════════ */
div[data-testid="stButton"] > button {
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    padding: 0.65rem 1.8rem !important;
    transition: all 0.2s ease !important;
    letter-spacing: 0.2px !important;
}
div[data-testid="stButton"] > button[kind="primary"] {
    background: linear-gradient(135deg, #1D4ED8, #4F46E5) !important;
    border: none !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 14px rgba(29,78,216,0.35) !important;
}
div[data-testid="stButton"] > button[kind="primary"]:hover {
    box-shadow: 0 6px 20px rgba(29,78,216,0.5) !important;
    transform: translateY(-2px) !important;
}
div[data-testid="stButton"] > button[kind="primary"]:active {
    transform: translateY(0) !important;
}
div[data-testid="stButton"] > button[kind="secondary"] {
    background: #FFFFFF !important;
    border: 1.5px solid #E2E8F0 !important;
    color: #374151 !important;
}
div[data-testid="stButton"] > button[kind="secondary"]:hover {
    border-color: #3B82F6 !important;
    color: #1D4ED8 !important;
    background: #EFF6FF !important;
}

/* ══════════════════════════════════════════
   TABS
══════════════════════════════════════════ */
.stTabs [data-baseweb="tab-list"] {
    background: #F1F5F9 !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 2px !important;
    border: none !important;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 9px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    color: #64748B !important;
    padding: 8px 18px !important;
    transition: all 0.15s !important;
    border: none !important;
    background: transparent !important;
}
.stTabs [aria-selected="true"] {
    background: #FFFFFF !important;
    color: #1D4ED8 !important;
    box-shadow: 0 1px 4px rgba(15,23,42,0.1) !important;
}

/* ══════════════════════════════════════════
   METRICS
══════════════════════════════════════════ */
[data-testid="metric-container"] {
    background: #F8FAFC !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 12px !important;
    padding: 14px 16px !important;
    transition: box-shadow 0.2s !important;
}
[data-testid="metric-container"]:hover {
    box-shadow: 0 4px 12px rgba(15,23,42,0.08) !important;
}
[data-testid="metric-container"] label {
    color: #64748B !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #1D4ED8 !important;
    font-size: 1.6rem !important;
    font-weight: 800 !important;
}

/* ══════════════════════════════════════════
   RESULT CARD
══════════════════════════════════════════ */
.result-card {
    background: #FFFFFF;
    border-radius: 20px;
    padding: 2rem 2.2rem;
    border: 1px solid #E2E8F0;
    text-align: center;
    box-shadow: 0 4px 16px rgba(15,23,42,0.07);
    position: relative;
    overflow: hidden;
}
.result-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0;
    height: 4px;
    background: linear-gradient(90deg, #3B82F6, #6366F1, #8B5CF6);
}

/* ══════════════════════════════════════════
   PROGRESS BAR
══════════════════════════════════════════ */
.progress-container {
    background: #E8ECF4;
    border-radius: 999px;
    height: 28px;
    width: 100%;
    overflow: hidden;
    margin: 10px 0;
    box-shadow: inset 0 1px 3px rgba(0,0,0,0.08);
}
.progress-bar {
    height: 100%;
    border-radius: 999px;
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 13px; color: white;
    transition: width 0.6s cubic-bezier(0.4, 0, 0.2, 1);
    text-shadow: 0 1px 2px rgba(0,0,0,0.2);
}

/* ══════════════════════════════════════════
   STATUS BADGE
══════════════════════════════════════════ */
.status-badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 18px;
    border-radius: 999px;
    font-weight: 700; font-size: 0.85rem;
    letter-spacing: 0.3px;
}

/* ══════════════════════════════════════════
   INFO BOX
══════════════════════════════════════════ */
.info-box {
    background: #F8FAFC;
    border-left: 4px solid #3B82F6;
    border-radius: 0 10px 10px 0;
    padding: 14px 18px;
    margin: 12px 0;
    color: #1E293B;
    font-size: 0.875rem;
    line-height: 1.7;
}

/* ══════════════════════════════════════════
   METRIC TABLE
══════════════════════════════════════════ */
.metric-table {
    width: 100%; border-collapse: collapse;
    font-size: 0.875rem;
}
.metric-table th {
    background: #F8FAFC;
    color: #64748B;
    font-size: 0.7rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.6px;
    padding: 10px 16px; text-align: left;
    border-bottom: 2px solid #E2E8F0;
    position: sticky; top: 0;
}
.metric-table td {
    padding: 10px 16px;
    border-bottom: 1px solid #F1F5F9;
    color: #1E293B; font-weight: 500;
    transition: background 0.15s;
}
.metric-table tr:hover td { background: #F8FAFC; }
.metric-table tr.best-row td {
    background: #F0FDF4;
    font-weight: 700;
}
.metric-table tr.best-row td:first-child {
    border-left: 3px solid #22C55E;
    padding-left: 13px;
}
.star-badge {
    display: inline-flex; align-items: center; gap: 4px;
    background: #DCFCE7; color: #15803D;
    border-radius: 999px; padding: 2px 10px;
    font-size: 0.7rem; font-weight: 700;
}
.metric-pill {
    display: inline-block;
    background: #F1F5F9; color: #334155;
    border-radius: 6px; padding: 2px 8px;
    font-size: 0.82rem; font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
}

/* ══════════════════════════════════════════
   CHANNEL RESULT (DSO2)
══════════════════════════════════════════ */
.result-wrap {
    border-radius: 20px; padding: 2rem 2.2rem;
    margin-top: 1rem; position: relative; overflow: hidden;
}
.result-wrap.horeca {
    background: linear-gradient(135deg, #EFF6FF, #DBEAFE);
    border: 1.5px solid #BFDBFE;
}
.result-wrap.retail {
    background: linear-gradient(135deg, #FFFBEB, #FEF3C7);
    border: 1.5px solid #FDE68A;
}
.result-name { font-size: 2.4rem; font-weight: 900; line-height: 1; margin-bottom: 0.5rem; }
.result-name.horeca { color: #1D4ED8; }
.result-name.retail  { color: #B45309; }
.result-badge-ch {
    display: inline-flex; align-items: center; gap: 6px;
    border-radius: 999px; padding: 5px 14px;
    font-size: 0.85rem; font-weight: 700;
}
.result-badge-ch.horeca { background: #DBEAFE; color: #1D4ED8; }
.result-badge-ch.retail  { background: #FEF3C7; color: #92400E; }
.prob-track {
    background: rgba(0,0,0,0.08);
    border-radius: 999px; height: 8px; overflow: hidden;
    margin-top: 6px;
}
.prob-fill { height: 100%; border-radius: 999px; }
.prob-fill.horeca { background: linear-gradient(90deg, #3B82F6, #6366F1); }
.prob-fill.retail  { background: linear-gradient(90deg, #F59E0B, #EF4444); }

/* ══════════════════════════════════════════
   ALERT BADGES (DSO3)
══════════════════════════════════════════ */
.alert-completed { background: #DCFCE7; color: #15803D; border-radius: 12px; padding: 10px 22px; font-weight: 800; font-size: 1.05rem; display: inline-block; }
.alert-ontrack   { background: #DBEAFE; color: #1D4ED8; border-radius: 12px; padding: 10px 22px; font-weight: 800; font-size: 1.05rem; display: inline-block; }
.alert-behind    { background: #FEF3C7; color: #92400E; border-radius: 12px; padding: 10px 22px; font-weight: 800; font-size: 1.05rem; display: inline-block; }
.alert-critical  { background: #FEE2E2; color: #991B1B; border-radius: 12px; padding: 10px 22px; font-weight: 800; font-size: 1.05rem; display: inline-block; }

/* ══════════════════════════════════════════
   DIVIDER
══════════════════════════════════════════ */
.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #E2E8F0, transparent);
    margin: 1.2rem 0;
}

/* ══════════════════════════════════════════
   FOOTER
══════════════════════════════════════════ */
.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 0.75rem;
    padding: 2rem 0 0.5rem;
    border-top: 1px solid #E2E8F0;
    margin-top: 2rem;
}

/* ══════════════════════════════════════════
   ANIMATIONS
══════════════════════════════════════════ */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
}
.hero, .kpi-card, .result-card, .result-wrap {
    animation: fadeInUp 0.4s ease both;
}
.kpi-card:nth-child(1) { animation-delay: 0.05s; }
.kpi-card:nth-child(2) { animation-delay: 0.10s; }
.kpi-card:nth-child(3) { animation-delay: 0.15s; }
.kpi-card:nth-child(4) { animation-delay: 0.20s; }

/* ══════════════════════════════════════════
   RESPONSIVE
══════════════════════════════════════════ */
@media (max-width: 768px) {
    .kpi-grid { grid-template-columns: repeat(2, 1fr); }
    .hero-title { font-size: 1.4rem; }
}
@media (max-width: 480px) {
    .kpi-grid { grid-template-columns: 1fr; }
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════
CSV_PATH     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Project2029.csv")
HORECA_TYPES = ["Renovation", "Maintenance", "Other"]
RETAIL_TYPES = ["Construction", "Infrastructure", "Innovation"]
PRIMARY      = "#1D4ED8"
ACCENT       = "#6366F1"
GRAY         = "#CBD5E1"
GREEN        = "#22C55E"

# ══════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════
@st.cache_resource
def load_data():
    try:
        df = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        st.error(f"❌ Fichier introuvable : {CSV_PATH}")
        st.stop()
    for col in ["Hours Spent", "Budget", "Actual Cost", "Progress"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Hours Spent", "Budget", "Actual Cost", "Progress"]).reset_index(drop=True)
    if df["Progress"].max() > 1:
        df["Progress"] = df["Progress"] / 100.0
    all_types = HORECA_TYPES + RETAIL_TYPES
    df2 = df[df["Project Type"].isin(all_types)].copy()
    df2["Channel"] = df2["Project Type"].apply(lambda t: 0 if t in HORECA_TYPES else 1)
    return df, df2

# ══════════════════════════════════════════════════════════════════
# DSO 1 — MODELS
# ══════════════════════════════════════════════════════════════════
@st.cache_resource
def train_dso1():
    df, _ = load_data()
    feats  = ["Hours Spent", "Budget", "Actual Cost"]
    X = df[feats].values
    y = df["Progress"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_tr, y_tr)

    svr = Pipeline([("sc", StandardScaler()), ("svr", SVR(kernel="rbf", C=100, gamma=0.1, epsilon=0.01))])
    svr.fit(X_tr, y_tr)

    poly = Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("sc",   StandardScaler()),
        ("lr",   LinearRegression()),
    ])
    poly.fit(X_tr, y_tr)

    models  = {"Random Forest": rf, "SVR": svr, "Polynomial Regression": poly}
    metrics = {}
    preds   = {}
    for nm, m in models.items():
        yp = np.clip(m.predict(X_te), 0, 1)
        preds[nm]   = (y_te, yp)
        metrics[nm] = {
            "MAE":  round(mean_absolute_error(y_te, yp), 4),
            "RMSE": round(np.sqrt(mean_squared_error(y_te, yp)), 4),
            "R2":   round(r2_score(y_te, yp), 4),
        }
    return models, metrics, preds, feats

# ══════════════════════════════════════════════════════════════════
# DSO 2 — MODELS
# ══════════════════════════════════════════════════════════════════
@st.cache_resource
def train_dso2():
    _, df2 = load_data()
    feats  = ["Hours Spent", "Budget", "Actual Cost", "Progress"]
    X = df2[feats].values
    y = df2["Channel"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    xgb = Pipeline([
        ("sc",  StandardScaler()),
        ("clf", XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                               eval_metric="logloss", random_state=42)),
    ])
    xgb.fit(X_tr, y_tr)

    poly = Pipeline([
        ("sc",   StandardScaler()),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("clf",  LogisticRegression(max_iter=1000, random_state=42)),
    ])
    poly.fit(X_tr, y_tr)

    NAME_XGB  = "XGBoost"
    NAME_POLY = "Polynomial Regression"
    models  = {NAME_XGB: xgb, NAME_POLY: poly}
    metrics = {}
    preds   = {}
    for nm, m in models.items():
        yp = m.predict(X_te)
        preds[nm]   = (y_te, yp)
        metrics[nm] = {
            "Accuracy":  round(accuracy_score(y_te, yp), 4),
            "Precision": round(precision_score(y_te, yp, zero_division=0), 4),
            "Recall":    round(recall_score(y_te, yp, zero_division=0), 4),
            "F1":        round(f1_score(y_te, yp, zero_division=0), 4),
        }
    return models, metrics, preds, feats, df2

# ══════════════════════════════════════════════════════════════════
# DSO 3 — MODEL
# ══════════════════════════════════════════════════════════════════
@st.cache_resource
def train_dso3():
    df, _ = load_data()
    feats  = ["Hours Spent", "Budget", "Actual Cost", "Project_Status_enc"]
    le     = LabelEncoder()
    df["Project_Status_enc"] = le.fit_transform(df["Project Status"].astype(str))
    X = df[feats].values
    y = df["Progress"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    model = Pipeline([
        ("sc",  StandardScaler()),
        ("xgb", XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42)),
    ])
    model.fit(X_tr, y_tr)

    yp = np.clip(model.predict(X_te), 0, 1)
    metrics = {
        "MAE":  round(mean_absolute_error(y_te, yp), 4),
        "RMSE": round(np.sqrt(mean_squared_error(y_te, yp)), 4),
        "R2":   round(r2_score(y_te, yp), 4),
    }
    return model, le, metrics, (y_te, yp), feats

# ══════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════
def fig_light(w=8, h=4.5):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")
    ax.tick_params(colors="#334155", labelsize=9)
    for sp in ax.spines.values():
        sp.set_edgecolor("#E2E8F0")
    return fig, ax

def color_progress(v):
    if v < 0.4:   return "#EF4444"
    if v <= 0.7:  return "#F59E0B"
    return "#22C55E"

def status_label(v, status=""):
    if status == "Completed" or v >= 1.0: return "✅ COMPLETED", "#DCFCE7", "#15803D"
    if v >= 0.7:  return "🔵 ON TRACK",  "#DBEAFE",  "#1D4ED8"
    if v >= 0.4:  return "🟡 BEHIND",    "#FEF3C7",  "#92400E"
    return "🔴 CRITICAL", "#FEE2E2", "#991B1B"

def progress_html(v):
    pct = min(max(v * 100, 0), 100)
    c   = color_progress(v)
    # gradient based on color
    if c == "#22C55E":
        grad = "linear-gradient(90deg, #16A34A, #22C55E)"
    elif c == "#F59E0B":
        grad = "linear-gradient(90deg, #D97706, #F59E0B)"
    else:
        grad = "linear-gradient(90deg, #DC2626, #EF4444)"
    return f"""
    <div class="progress-container">
        <div class="progress-bar" style="width:{pct:.1f}%;background:{grad};">{pct:.1f}%</div>
    </div>"""

def draw_cm(ax, y_true, y_pred, title):
    cm     = confusion_matrix(y_true, y_pred)
    labels = ["Horeca", "Retail"]
    n      = len(labels)
    vmax   = cm.max() if cm.max() > 0 else 1
    cmap   = plt.cm.Blues
    for i in range(n):
        for j in range(n):
            val   = cm[i, j]
            color = cmap(val / vmax)
            ax.add_patch(plt.Rectangle((j, n-1-i), 1, 1, color=color))
            tc = "white" if val/vmax > 0.55 else "#1E293B"
            ax.text(j+.5, n-.5-i, str(val), ha="center", va="center",
                    fontsize=14, fontweight="bold", color=tc)
    ax.set_xlim(0, n); ax.set_ylim(0, n)
    ax.set_xticks([x+.5 for x in range(n)])
    ax.set_yticks([y+.5 for y in range(n)])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticklabels(labels[::-1], fontsize=9)
    ax.set_xlabel("Predicted", fontsize=9, color="#64748B")
    ax.set_ylabel("Actual",    fontsize=9, color="#64748B")
    ax.set_title(title, fontsize=10, fontweight="700", pad=8)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0)

# ══════════════════════════════════════════════════════════════════
# SIDEBAR — PREMIUM NAVIGATION
# ══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, rgba(59,130,246,0.15), rgba(99,102,241,0.1));
        border: 1px solid rgba(99,179,237,0.2);
        border-radius: 16px;
        padding: 1.4rem 1.2rem 1.2rem;
        margin: 1rem 0.5rem 1.5rem;
        text-align: center;
    ">
        <div style="font-size: 2.2rem; margin-bottom: 0.4rem;">🚀</div>
        <div style="font-size: 1.05rem; font-weight: 800; color: #F1F5F9; letter-spacing: -0.3px;">ML Dashboard</div>
        <div style="font-size: 0.7rem; color: rgba(255,255,255,0.4); margin-top: 0.2rem; font-weight: 500;">Project2029 · 3 DSOs</div>
        <div style="
            display: inline-block;
            background: rgba(34,197,94,0.2);
            border: 1px solid rgba(34,197,94,0.35);
            color: #86EFAC;
            border-radius: 999px;
            padding: 2px 10px;
            font-size: 0.65rem;
            font-weight: 700;
            margin-top: 0.6rem;
            letter-spacing: 0.5px;
        ">● LIVE</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="font-size: 0.65rem; font-weight: 700; color: rgba(255,255,255,0.3);
                text-transform: uppercase; letter-spacing: 1.2px;
                padding: 0 0.8rem; margin-bottom: 0.5rem;">
        Navigation
    </div>
    """, unsafe_allow_html=True)

    dso = st.radio(
        "Navigation",
        [
            "🔢  DSO 1 — Prédiction Avancement",
            "🏷️  DSO 2 — Segmentation Horeca/Retail",
            "🔔  DSO 3 — API Prédiction Alertes",
        ],
        label_visibility="collapsed",
    )

    st.markdown("""
    <div style="height: 1px; background: rgba(255,255,255,0.07); margin: 1.2rem 0.5rem;"></div>
    <div style="padding: 0 0.8rem;">
        <div style="font-size: 0.65rem; font-weight: 700; color: rgba(255,255,255,0.3);
                    text-transform: uppercase; letter-spacing: 1.2px; margin-bottom: 0.7rem;">
            Stack
        </div>
        <div style="display: flex; flex-wrap: wrap; gap: 5px;">
            <span style="background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.1);
                         color: rgba(255,255,255,0.6); border-radius: 6px; padding: 3px 8px;
                         font-size: 0.68rem; font-weight: 600;">Streamlit</span>
            <span style="background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.1);
                         color: rgba(255,255,255,0.6); border-radius: 6px; padding: 3px 8px;
                         font-size: 0.68rem; font-weight: 600;">sklearn</span>
            <span style="background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.1);
                         color: rgba(255,255,255,0.6); border-radius: 6px; padding: 3px 8px;
                         font-size: 0.68rem; font-weight: 600;">XGBoost</span>
            <span style="background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.1);
                         color: rgba(255,255,255,0.6); border-radius: 6px; padding: 3px 8px;
                         font-size: 0.68rem; font-weight: 600;">SQLite</span>
        </div>
    </div>
    <div style="height: 1px; background: rgba(255,255,255,0.07); margin: 1.2rem 0.5rem 0.8rem;"></div>
    <div style="font-size: 0.68rem; color: rgba(255,255,255,0.25); text-align: center; padding-bottom: 0.5rem;">
        v2.0 · Premium UI
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# DSO 1 — PRÉDICTION AVANCEMENT
# ══════════════════════════════════════════════════════════════════
if "🔢" in dso:

    models1, metrics1, preds1, feats1 = train_dso1()
    df1, _ = load_data()

    # Hero
    st.markdown("""
    <div class="hero">
        <div class="hero-tag">📊 DSO 1 · Régression</div>
        <div class="hero-title">Prédiction de l'Avancement des Projets</div>
        <div class="hero-sub">Random Forest · SVR · Polynomial Regression · Dataset Project2029</div>
    </div>""", unsafe_allow_html=True)

    # KPIs
    best_r2   = max(v["R2"] for v in metrics1.values())
    best_name = max(metrics1, key=lambda k: metrics1[k]["R2"])
    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-icon">📋</div>
            <div class="kpi-val">{len(df1)}</div>
            <div class="kpi-lbl">Projets Total</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-icon">🎯</div>
            <div class="kpi-val" style="color:{PRIMARY}">{df1['Progress'].mean():.1%}</div>
            <div class="kpi-lbl">Avancement Moyen</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-icon">��</div>
            <div class="kpi-val" style="color:#22C55E">{best_r2:.3f}</div>
            <div class="kpi-lbl">Meilleur R²</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-icon">🤖</div>
            <div class="kpi-val" style="font-size:0.95rem;padding-top:0.4rem;line-height:1.3">{best_name}</div>
            <div class="kpi-lbl">Meilleur Modèle</div>
        </div>
    </div>""", unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["🔮  Prédiction", "📊  Comparaison des Modèles", "📈  Visualisation"])

    # ── Tab 1 : Prédiction ──────────────────────────────────────
    with t1:
        st.markdown("<br>", unsafe_allow_html=True)

        # Load persisted values
        d1_defaults = db_load("dso1_inputs", {
            "hours": float(df1["Hours Spent"].mean()),
            "budget": float(df1["Budget"].mean()),
            "cost": float(df1["Actual Cost"].mean()),
            "model": list(models1.keys())[0],
        })

        col_in, col_out = st.columns([1, 1], gap="large")

        with col_in:
            st.markdown("""
            <div class="section-title">⚙️ Paramètres du Projet</div>
            """, unsafe_allow_html=True)

            hours = st.number_input(
                "⏱️ Hours Spent",
                min_value=0.0, max_value=float(df1["Hours Spent"].max()),
                value=d1_defaults["hours"], step=1.0, format="%.1f",
                help="Nombre d'heures travaillées sur le projet"
            )
            budget = st.number_input(
                "💰 Budget ($)",
                min_value=0.0, max_value=float(df1["Budget"].max()),
                value=d1_defaults["budget"], step=100.0, format="%.0f",
                help="Budget total alloué au projet"
            )
            cost = st.number_input(
                "📉 Actual Cost ($)",
                min_value=0.0, max_value=float(df1["Budget"].max()),
                value=d1_defaults["cost"], step=100.0, format="%.0f",
                help="Coût réel engagé à ce jour"
            )

            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
            st.markdown("""<div class="section-title">🤖 Sélection du Modèle</div>""", unsafe_allow_html=True)

            model_idx = list(models1.keys()).index(d1_defaults["model"]) if d1_defaults["model"] in models1 else 0
            m_sel = st.selectbox("Choisir un modèle", list(models1.keys()), index=model_idx)

            # Auto-save inputs
            db_save("dso1_inputs", {"hours": hours, "budget": budget, "cost": cost, "model": m_sel})

        with col_out:
            st.markdown("""<div class="section-title">📊 Résultat en Temps Réel</div>""", unsafe_allow_html=True)

            pred_val = float(np.clip(models1[m_sel].predict(np.array([[hours, budget, cost]]))[0], 0, 1))
            c = color_progress(pred_val)
            stxt, sbg, stc = status_label(pred_val)

            st.markdown(f"""
            <div class="result-card">
                <div style="font-size:3.4rem;font-weight:900;color:{c};margin-bottom:6px;
                            font-variant-numeric:tabular-nums;">{pred_val:.1%}</div>
                <div style="color:#64748B;font-size:0.875rem;margin-bottom:16px;font-weight:500;">
                    Progression estimée du projet
                </div>
                {progress_html(pred_val)}
                <div style="margin-top:16px;">
                    <span class="status-badge" style="background:{sbg};color:{stc};">{stxt}</span>
                </div>
            </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("""<div class="section-title">📐 Métriques du Modèle</div>""", unsafe_allow_html=True)

            m = metrics1[m_sel]
            c1, c2, c3 = st.columns(3)
            c1.metric("MAE",  m["MAE"])
            c2.metric("RMSE", m["RMSE"])
            c3.metric("R²",   m["R2"])

            st.markdown(f"""
            <div class="info-box">
                <b>Modèle :</b> {m_sel}<br>
                <b>Hours Spent :</b> {hours:.1f} h &nbsp;·&nbsp;
                <b>Budget :</b> ${budget:,.0f} &nbsp;·&nbsp;
                <b>Actual Cost :</b> ${cost:,.0f}
            </div>""", unsafe_allow_html=True)

    # ── Tab 2 : Comparaison ──────────────────────────────────────
    with t2:
        st.markdown("<br>", unsafe_allow_html=True)
        df_m = pd.DataFrame([{"Modèle": k, **v} for k, v in metrics1.items()])
        best_idx = int(df_m["R2"].idxmax())

        col_tbl, col_chart = st.columns([5, 4], gap="large")
        with col_tbl:
            st.markdown("""<div class="section-title">📋 Tableau Comparatif</div>""", unsafe_allow_html=True)
            rows_html = ""
            for i, row in df_m.iterrows():
                rc   = "best-row" if i == best_idx else ""
                star = '<span class="star-badge">⭐ Best</span>' if i == best_idx else ""
                rows_html += f"""<tr class="{rc}">
                    <td>{row['Modèle']} {star}</td>
                    <td><span class="metric-pill">{row['MAE']:.4f}</span></td>
                    <td><span class="metric-pill">{row['RMSE']:.4f}</span></td>
                    <td><span class="metric-pill">{row['R2']:.4f}</span></td>
                </tr>"""
            st.markdown(f"""
            <div class="section-card" style="padding:0;overflow:hidden;">
            <table class="metric-table">
                <thead><tr><th>Modèle</th><th>MAE ↓</th><th>RMSE ↓</th><th>R² ↑</th></tr></thead>
                <tbody>{rows_html}</tbody>
            </table></div>""", unsafe_allow_html=True)

        with col_chart:
            st.markdown("""<div class="section-title">📊 Comparaison R²</div>""", unsafe_allow_html=True)
            fig, ax = fig_light(5, 3.5)
            colors = [GREEN if i == best_idx else "#93C5FD" for i in range(len(df_m))]
            bars = ax.bar(df_m["Modèle"], df_m["R2"], color=colors, width=0.45,
                          edgecolor="white", linewidth=1.5)
            ax.set_ylim(0, 1.18)
            ax.set_ylabel("R²", fontsize=10, color="#64748B")
            ax.set_title("Score R² par Modèle", fontweight="800", fontsize=11, color="#0F172A")
            ax.grid(axis="y", color="#E2E8F0", linestyle="--", alpha=0.7)
            ax.set_axisbelow(True)
            for b, v, i in zip(bars, df_m["R2"], range(len(df_m))):
                lbl = f"{'🏆 ' if i==best_idx else ''}{v:.4f}"
                ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.015, lbl,
                        ha="center", fontsize=9, fontweight="700", color="#0F172A")
            ax.set_xticklabels(df_m["Modèle"], rotation=12, ha="right", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig); plt.close(fig)

    # ── Tab 3 : Visualisation ────────────────────────────────────
    with t3:
        st.markdown("<br>", unsafe_allow_html=True)
        col_sc, col_fi = st.columns(2, gap="large")

        with col_sc:
            st.markdown("""<div class="section-title">🎯 Réel vs Prédit</div>""", unsafe_allow_html=True)
            m_vis = st.selectbox("Modèle", list(models1.keys()), key="dso1_vis")
            y_te, y_pr = preds1[m_vis]
            fig, ax = fig_light(6, 5)
            ax.scatter(y_te, y_pr, color=PRIMARY, alpha=0.65, s=55,
                       edgecolors="#1D4ED8", linewidths=0.5, zorder=3)
            mn, mx = min(y_te.min(), y_pr.min())-0.05, max(y_te.max(), y_pr.max())+0.05
            ax.plot([mn,mx],[mn,mx], color="#EF4444", linestyle="--", lw=2, zorder=2, label="Parfait")
            ax.set_xlabel("Réel", fontsize=10); ax.set_ylabel("Prédit", fontsize=10)
            ax.set_title(f"Réel vs Prédit — {m_vis}", fontweight="800", fontsize=11)
            ax.legend(fontsize=9)
            ax.grid(color="#E2E8F0", linestyle="--", alpha=0.5)
            r2v = metrics1[m_vis]["R2"]
            ax.text(0.05, 0.92, f"R²={r2v:.4f}", transform=ax.transAxes, color="#16A34A",
                    fontsize=10, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor="#86EFAC"))
            plt.tight_layout(); st.pyplot(fig); plt.close(fig)

        with col_fi:
            st.markdown("""<div class="section-title">🌲 Feature Importance — Random Forest</div>""", unsafe_allow_html=True)
            rf_m = models1["Random Forest"]
            imp  = rf_m.feature_importances_
            idx  = np.argsort(imp)
            fig, ax = fig_light(6, 5)
            bar_c = [GREEN if i == idx[-1] else "#93C5FD" for i in idx]
            bars  = ax.barh([feats1[i] for i in idx], imp[idx], color=bar_c, height=0.45,
                            edgecolor="white", linewidth=1)
            for b, v in zip(bars, imp[idx]):
                ax.text(v+0.005, b.get_y()+b.get_height()/2, f"{v:.3f}",
                        va="center", fontsize=9, fontweight="600", color="#0F172A")
            ax.set_xlabel("Importance", fontsize=10)
            ax.set_title("Feature Importance", fontweight="800", fontsize=11)
            ax.grid(axis="x", color="#E2E8F0", linestyle="--", alpha=0.5)
            ax.set_axisbelow(True)
            plt.tight_layout(); st.pyplot(fig); plt.close(fig)

# ══════════════════════════════════════════════════════════════════
# DSO 2 — SEGMENTATION HORECA / RETAIL
# ══════════════════════════════════════════════════════════════════
elif "🏷️" in dso:

    if not XGB_OK:
        st.error("❌ XGBoost requis. `pip install xgboost`"); st.stop()

    models2, metrics2, preds2, feats2, df2 = train_dso2()
    NAME_XGB, NAME_POLY = "XGBoost", "Polynomial Regression"

    n_h = int((df2["Channel"]==0).sum())
    n_r = int((df2["Channel"]==1).sum())
    best_acc = max(v["Accuracy"] for v in metrics2.values())

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">🏷️ DSO 2 · Classification</div>
        <div class="hero-title">Segmentation Clients : Horeca & Retail</div>
        <div class="hero-sub">XGBoost · Polynomial Regression · Dataset Project2029</div>
    </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-icon">📋</div>
            <div class="kpi-val">{len(df2)}</div>
            <div class="kpi-lbl">Projets Analysés</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-icon">🟦</div>
            <div class="kpi-val" style="color:#3B82F6">{n_h}</div>
            <div class="kpi-lbl">Segment Horeca</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-icon">🟧</div>
            <div class="kpi-val" style="color:#F59E0B">{n_r}</div>
            <div class="kpi-lbl">Segment Retail</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-icon">🎯</div>
            <div class="kpi-val" style="color:#22C55E">{best_acc:.1%}</div>
            <div class="kpi-lbl">Meilleure Accuracy</div>
        </div>
    </div>""", unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["🔮  Prédiction", "��  Comparaison des Modèles", "📈  Visualisation"])

    # ── Tab 1 ───────────────────────────────────────────────────
    with t1:
        st.markdown("<br>", unsafe_allow_html=True)

        # Load persisted values
        d2_defaults = db_load("dso2_inputs", {
            "hours": 19.0, "budget": 5600.0, "cost": 1700.0, "prog": 0.63,
            "model": NAME_XGB,
        })

        _, center, _ = st.columns([1, 5, 1])
        with center:
            st.markdown("""<div class="section-title">⚙️ Paramètres du Projet</div>""", unsafe_allow_html=True)
            col_a, col_b = st.columns(2, gap="large")
            with col_a:
                hours2  = st.number_input("⏱️ Hours Spent",  min_value=0.0, value=d2_defaults["hours"],
                                          step=1.0, format="%.1f", key="d2h",
                                          help="Heures travaillées sur le projet")
                budget2 = st.number_input("💰 Budget ($)",   min_value=0.0, value=d2_defaults["budget"],
                                          step=100.0, format="%.0f", key="d2b",
                                          help="Budget total alloué")
            with col_b:
                cost2   = st.number_input("📉 Actual Cost ($)", min_value=0.0, value=d2_defaults["cost"],
                                          step=100.0, format="%.0f", key="d2c",
                                          help="Coût réel engagé")
                prog2   = st.number_input("📊 Progress (0–1)", min_value=0.0, max_value=1.0,
                                          value=d2_defaults["prog"], step=0.01, format="%.2f", key="d2p",
                                          help="Avancement actuel du projet (0 à 1)")

            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
            st.markdown("""<div class="section-title">🤖 Sélection du Modèle</div>""", unsafe_allow_html=True)

            m2_idx = list(models2.keys()).index(d2_defaults["model"]) if d2_defaults["model"] in models2 else 0
            m2_sel = st.selectbox("Modèle de classification", list(models2.keys()), index=m2_idx, key="d2m")

            # Auto-save
            db_save("dso2_inputs", {"hours": hours2, "budget": budget2, "cost": cost2,
                                    "prog": prog2, "model": m2_sel})

            st.markdown("<br>", unsafe_allow_html=True)

            if st.button("🔮  Prédire le Segment", use_container_width=True, type="primary", key="d2btn"):
                pipe2  = models2[m2_sel]
                Xnew   = np.array([[hours2, budget2, cost2, prog2]])
                cls2   = int(pipe2.predict(Xnew)[0])
                proba2 = float(pipe2.predict_proba(Xnew)[0][cls2]) * 100
                label2 = "Horeca" if cls2 == 0 else "Retail"
                ck     = "horeca" if cls2 == 0 else "retail"
                icon2  = "🟦" if cls2 == 0 else "🟧"
                conf_color = "#2563EB" if ck == "horeca" else "#D97706"

                st.markdown(f"""
                <div class="result-wrap {ck}">
                    <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:1.5rem;">
                        <div>
                            <div style="font-size:0.68rem;font-weight:700;letter-spacing:1px;
                                        text-transform:uppercase;color:{'#3B82F6' if ck=='horeca' else '#F59E0B'};
                                        margin-bottom:0.4rem;">Segment Prédit</div>
                            <div class="result-name {ck}">{label2}</div>
                            <span class="result-badge-ch {ck}">{icon2} {label2}</span>
                        </div>
                        <div style="min-width:160px;">
                            <div style="font-size:0.68rem;font-weight:700;color:#64748B;
                                        text-transform:uppercase;letter-spacing:0.6px;margin-bottom:0.4rem;">
                                Confiance
                            </div>
                            <div style="font-size:2rem;font-weight:900;color:{conf_color};
                                        font-variant-numeric:tabular-nums;">{proba2:.1f}%</div>
                            <div class="prob-track">
                                <div class="prob-fill {ck}" style="width:{proba2}%"></div>
                            </div>
                        </div>
                    </div>
                </div>""", unsafe_allow_html=True)

    # ── Tab 2 ───────────────────────────────────────────────────
    with t2:
        st.markdown("<br>", unsafe_allow_html=True)
        df_m2   = pd.DataFrame([{"Modèle": k, **v} for k, v in metrics2.items()])
        best_i2 = int(df_m2["Accuracy"].idxmax())

        col_tbl2, col_chart2 = st.columns([5, 4], gap="large")
        with col_tbl2:
            st.markdown("""<div class="section-title">📋 Tableau Comparatif</div>""", unsafe_allow_html=True)
            rows2 = ""
            for i, row in df_m2.iterrows():
                rc   = "best-row" if i == best_i2 else ""
                star = '<span class="star-badge">⭐ Best</span>' if i == best_i2 else ""
                rows2 += f"""<tr class="{rc}">
                    <td>{row['Modèle']} {star}</td>
                    <td><span class="metric-pill">{row['Accuracy']:.4f}</span></td>
                    <td><span class="metric-pill">{row['Precision']:.4f}</span></td>
                    <td><span class="metric-pill">{row['Recall']:.4f}</span></td>
                    <td><span class="metric-pill">{row['F1']:.4f}</span></td>
                </tr>"""
            st.markdown(f"""
            <div class="section-card" style="padding:0;overflow:hidden;">
            <table class="metric-table">
                <thead><tr><th>Modèle</th><th>Accuracy ↑</th><th>Precision ↑</th><th>Recall ↑</th><th>F1 ↑</th></tr></thead>
                <tbody>{rows2}</tbody>
            </table></div>""", unsafe_allow_html=True)

        with col_chart2:
            st.markdown("""<div class="section-title">📊 Comparaison Accuracy</div>""", unsafe_allow_html=True)
            fig, ax = fig_light(5, 3.5)
            c2 = [GREEN if i == best_i2 else "#93C5FD" for i in range(len(df_m2))]
            bars2 = ax.barh(df_m2["Modèle"], df_m2["Accuracy"], color=c2, height=0.38,
                            edgecolor="white", linewidth=1)
            ax.set_xlim(0, 1.2)
            ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
            ax.set_xlabel("Accuracy", fontsize=10)
            ax.set_title("Accuracy par Modèle", fontweight="800", fontsize=11)
            ax.grid(axis="x", color="#E2E8F0", linestyle="--", alpha=0.6)
            ax.set_axisbelow(True)
            for b, v, i in zip(bars2, df_m2["Accuracy"], range(len(df_m2))):
                ax.text(b.get_width()+0.012, b.get_y()+b.get_height()/2,
                        f"{'⭐ ' if i==best_i2 else ''}{v:.2%}",
                        va="center", fontsize=9, fontweight="700")
            plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    # ── Tab 3 ───────────────────────────────────────────────────
    with t3:
        st.markdown("<br>", unsafe_allow_html=True)
        col_cm2, col_fi2 = st.columns(2, gap="large")

        with col_cm2:
            st.markdown("""<div class="section-title">🔲 Matrices de Confusion</div>""", unsafe_allow_html=True)
            for nm, res in preds2.items():
                fig, ax = fig_light(4.5, 3.6)
                draw_cm(ax, res[0], res[1], nm)
                plt.tight_layout(); st.pyplot(fig); plt.close(fig)

        with col_fi2:
            st.markdown("""<div class="section-title">🌲 Feature Importance — XGBoost</div>""", unsafe_allow_html=True)
            try:
                xgb_clf = models2[NAME_XGB].named_steps["clf"]
                imp2    = xgb_clf.feature_importances_
                df_fi2  = pd.DataFrame({"Feature": feats2, "Importance": imp2}).sort_values("Importance")
                fig, ax = fig_light(5, 4)
                bar_c2  = [GREEN if v == df_fi2["Importance"].max() else "#93C5FD"
                           for v in df_fi2["Importance"]]
                ax.barh(df_fi2["Feature"], df_fi2["Importance"], color=bar_c2, height=0.38,
                        edgecolor="white", linewidth=1)
                for i, v in enumerate(df_fi2["Importance"]):
                    ax.text(v+0.002, i, f"{v:.3f}", va="center", fontsize=9, fontweight="600")
                ax.set_xlabel("Importance", fontsize=10)
                ax.set_title("Feature Importance", fontweight="800", fontsize=11)
                ax.grid(axis="x", color="#E2E8F0", linestyle="--", alpha=0.5)
                ax.set_axisbelow(True)
                plt.tight_layout(); st.pyplot(fig); plt.close(fig)
            except Exception as e:
                st.info(f"Unavailable: {e}")

# ══════════════════════════════════════════════════════════════════
# DSO 3 — API PRÉDICTION ALERTES
# ══════════════════════════════════════════════════════════════════
elif "🔔" in dso:

    if not XGB_OK:
        st.error("❌ XGBoost requis. `pip install xgboost`"); st.stop()

    model3, le3, metrics3, preds3, feats3 = train_dso3()
    df3, _ = load_data()

    VALID_STATUSES = ["Behind", "Completed", "On Hold", "On Track"]

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">🔔 DSO 3 · API Prédiction</div>
        <div class="hero-title">Prédiction & Système d'Alertes Projets</div>
        <div class="hero-sub">XGBoost Regressor · Project Status · Alertes automatiques</div>
    </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-icon">📋</div>
            <div class="kpi-val">{len(df3)}</div>
            <div class="kpi-lbl">Projets Total</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-icon">🎯</div>
            <div class="kpi-val" style="color:{PRIMARY}">{metrics3['R2']:.3f}</div>
            <div class="kpi-lbl">R² Score</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-icon">📉</div>
            <div class="kpi-val" style="color:#F59E0B">{metrics3['MAE']:.4f}</div>
            <div class="kpi-lbl">MAE</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-icon">📊</div>
            <div class="kpi-val" style="color:#22C55E">{metrics3['RMSE']:.4f}</div>
            <div class="kpi-lbl">RMSE</div>
        </div>
    </div>""", unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["🔮  Prédiction & Alerte", "��  Performances", "📈  Visualisation"])

    # ── Tab 1 ───────────────────────────────────────────────────
    with t1:
        st.markdown("<br>", unsafe_allow_html=True)

        # Load persisted values
        d3_defaults = db_load("dso3_inputs", {
            "hours": 19.0, "budget": 5600.0, "cost": 1700.0, "status": "On Track",
        })

        _, center3, _ = st.columns([1, 5, 1])
        with center3:
            st.markdown("""<div class="section-title">⚙️ Paramètres du Projet</div>""", unsafe_allow_html=True)
            col3a, col3b = st.columns(2, gap="large")
            with col3a:
                h3 = st.number_input("⏱️ Hours Spent",    min_value=0.0, value=d3_defaults["hours"],
                                     step=1.0, format="%.1f", key="d3h",
                                     help="Heures travaillées sur le projet")
                b3 = st.number_input("💰 Budget ($)",     min_value=0.0, value=d3_defaults["budget"],
                                     step=100.0, format="%.0f", key="d3b",
                                     help="Budget total alloué")
            with col3b:
                c3 = st.number_input("📉 Actual Cost ($)", min_value=0.0, value=d3_defaults["cost"],
                                     step=100.0, format="%.0f", key="d3c",
                                     help="Coût réel engagé")
                s3_idx = VALID_STATUSES.index(d3_defaults["status"]) if d3_defaults["status"] in VALID_STATUSES else 3
                s3 = st.selectbox("📌 Project Status", VALID_STATUSES, index=s3_idx, key="d3s",
                                  help="Statut actuel du projet")

            # Auto-save
            db_save("dso3_inputs", {"hours": h3, "budget": b3, "cost": c3, "status": s3})

            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

            if st.button("🔮  Prédire & Générer Alerte", use_container_width=True, type="primary", key="d3btn"):
                s3_enc = int(le3.transform([s3])[0])
                X3new  = np.array([[h3, b3, c3, s3_enc]])
                raw3   = float(model3.predict(X3new)[0])
                prog3  = float(np.clip(raw3, 0, 1))
                alert3, abg, atc = status_label(prog3, s3)

                col_r1, col_r2 = st.columns(2, gap="large")
                with col_r1:
                    cc = color_progress(prog3)
                    st.markdown(f"""
                    <div class="result-card">
                        <div style="font-size:3rem;font-weight:900;color:{cc};margin-bottom:8px;
                                    font-variant-numeric:tabular-nums;">{prog3:.1%}</div>
                        <div style="color:#64748B;font-size:0.875rem;margin-bottom:14px;font-weight:500;">
                            Progression prédite
                        </div>
                        {progress_html(prog3)}
                        <div style="margin-top:12px;font-size:0.8rem;color:#94A3B8;">
                            Modèle : XGBoost Regressor
                        </div>
                    </div>""", unsafe_allow_html=True)

                with col_r2:
                    st.markdown(f"""
                    <div class="result-card">
                        <div style="font-size:0.7rem;font-weight:700;color:#64748B;
                                    text-transform:uppercase;letter-spacing:0.8px;margin-bottom:0.7rem;">
                            Niveau d'Alerte
                        </div>
                        <div style="font-size:2.5rem;margin-bottom:0.8rem;">{alert3.split()[0]}</div>
                        <span class="status-badge" style="background:{abg};color:{atc};font-size:0.95rem;">
                            {alert3}
                        </span>
                        <div style="margin-top:1.2rem;" class="info-box">
                            <b>Statut :</b> {s3}<br>
                            <b>Progress prédit :</b> {prog3*100:.2f}%<br>
                            <b>Modèle :</b> XGBoost Regressor
                        </div>
                    </div>""", unsafe_allow_html=True)

    # ── Tab 2 ───────────────────────────────────────────────────
    with t2:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""<div class="section-title">📐 Métriques du Modèle</div>""", unsafe_allow_html=True)

        c1, c2, c3c = st.columns(3)
        c1.metric("MAE",  metrics3["MAE"])
        c2.metric("RMSE", metrics3["RMSE"])
        c3c.metric("R²",  metrics3["R2"])

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="info-box">
            <b>Modèle :</b> XGBoost Regressor<br>
            <b>Features :</b> Hours Spent, Budget, Actual Cost, Project Status (encodé)<br>
            <b>Cible :</b> Progress (0→1)<br>
            <b>Split :</b> 80% train / 20% test · random_state=42<br>
            <b>Alert Logic :</b>
            Completed / ≥1.0 → ✅ COMPLETED &nbsp;|&nbsp;
            ≥0.7 → 🔵 ON TRACK &nbsp;|&nbsp;
            ≥0.4 → 🟡 BEHIND &nbsp;|&nbsp;
            &lt;0.4 → 🔴 CRITICAL
        </div>""", unsafe_allow_html=True)

    # ── Tab 3 ───────────────────────────────────────────────────
    with t3:
        st.markdown("<br>", unsafe_allow_html=True)
        col_sc3, col_dist3 = st.columns(2, gap="large")

        with col_sc3:
            st.markdown("""<div class="section-title">🎯 Réel vs Prédit</div>""", unsafe_allow_html=True)
            y_te3, y_pr3 = preds3
            fig, ax = fig_light(6, 5)
            ax.scatter(y_te3, y_pr3, color=PRIMARY, alpha=0.65, s=55,
                       edgecolors="#1D4ED8", linewidths=0.5, zorder=3)
            mn3 = min(y_te3.min(), y_pr3.min())-0.05
            mx3 = max(y_te3.max(), y_pr3.max())+0.05
            ax.plot([mn3,mx3],[mn3,mx3], color="#EF4444", linestyle="--", lw=2, label="Parfait")
            ax.set_xlabel("Réel", fontsize=10); ax.set_ylabel("Prédit", fontsize=10)
            ax.set_title("Réel vs Prédit — XGBoost", fontweight="800", fontsize=11)
            ax.legend(fontsize=9)
            ax.grid(color="#E2E8F0", linestyle="--", alpha=0.5)
            ax.text(0.05, 0.92, f"R²={metrics3['R2']:.4f}", transform=ax.transAxes,
                    color="#16A34A", fontsize=10, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor="#86EFAC"))
            plt.tight_layout(); st.pyplot(fig); plt.close(fig)

        with col_dist3:
            st.markdown("""<div class="section-title">📊 Distribution Progress par Statut</div>""", unsafe_allow_html=True)
            fig, ax = fig_light(6, 5)
            palette = {
                "Behind":    "#EF4444",
                "On Track":  "#22C55E",
                "Completed": "#3B82F6",
                "On Hold":   "#F59E0B",
            }
            for status in VALID_STATUSES:
                sub = df3[df3["Project Status"]==status]["Progress"]
                if len(sub) > 1:
                    sub.plot(kind="kde", ax=ax, label=status,
                             color=palette.get(status, "#CBD5E1"), linewidth=2.5)
            ax.set_xlabel("Progress", fontsize=10)
            ax.set_ylabel("Densité", fontsize=10)
            ax.set_title("Distribution Progress par Statut", fontweight="800", fontsize=11)
            ax.legend(fontsize=9, framealpha=0.9)
            ax.grid(color="#E2E8F0", linestyle="--", alpha=0.5)
            ax.set_axisbelow(True)
            plt.tight_layout(); st.pyplot(fig); plt.close(fig)

# ══════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════
st.markdown("""
<div class="footer">
    ML Project Dashboard &nbsp;·&nbsp; DSO 1 &nbsp;·&nbsp; DSO 2 &nbsp;·&nbsp; DSO 3
    &nbsp;·&nbsp; Project2029.csv &nbsp;·&nbsp; Streamlit &nbsp;·&nbsp; sklearn &nbsp;·&nbsp; XGBoost &nbsp;·&nbsp; SQLite
</div>""", unsafe_allow_html=True)