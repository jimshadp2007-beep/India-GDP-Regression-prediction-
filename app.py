import streamlit as st
import pandas as pd
import numpy as np
import joblib, json, time
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="India GDP Predictor",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS with animations ─────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Animated gradient background header */
.main-header {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    background-size: 400% 400%;
    animation: gradientShift 8s ease infinite;
    border-radius: 16px;
    padding: 2.5rem 2rem 2rem 2rem;
    margin-bottom: 1.5rem;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
@keyframes gradientShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
.main-header h1 {
    color: #ffffff;
    font-size: 2.4rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.5px;
}
.main-header p {
    color: #a8d8ea;
    font-size: 1rem;
    margin-top: 0.5rem;
}

/* Pulse animation on predict button */
.stButton > button {
    background: linear-gradient(135deg, #FF6B35, #F7931E) !important;
    color: white !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    padding: 0.75rem 2rem !important;
    border-radius: 50px !important;
    border: none !important;
    width: 100% !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 20px rgba(255, 107, 53, 0.4) !important;
    animation: pulse-btn 2.5s infinite;
}
@keyframes pulse-btn {
    0%   { box-shadow: 0 4px 20px rgba(255,107,53,0.4); }
    50%  { box-shadow: 0 4px 35px rgba(255,107,53,0.8); }
    100% { box-shadow: 0 4px 20px rgba(255,107,53,0.4); }
}
.stButton > button:hover {
    transform: translateY(-2px) scale(1.02) !important;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 1.2rem 1rem;
    text-align: center;
    animation: fadeSlideUp 0.6s ease forwards;
    opacity: 0;
}
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
}
.metric-card h3 { color: #a8d8ea; font-size: 0.78rem; font-weight: 600; letter-spacing: 1px; text-transform: uppercase; margin: 0 0 0.4rem 0; }
.metric-card .val { color: #ffffff; font-size: 1.8rem; font-weight: 700; margin: 0; }
.metric-card .sub { color: #6c8fa8; font-size: 0.75rem; margin-top: 0.2rem; }

/* Result box */
.result-box {
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    animation: zoomIn 0.5s cubic-bezier(0.34,1.56,0.64,1);
}
@keyframes zoomIn {
    from { opacity: 0; transform: scale(0.7); }
    to   { opacity: 1; transform: scale(1); }
}
.result-box.positive { background: linear-gradient(135deg, #0d3b1a, #1a5c2a); border: 1px solid #2ecc71; }
.result-box.negative { background: linear-gradient(135deg, #3b0d0d, #5c1a1a); border: 1px solid #e74c3c; }
.result-box h2 { font-size: 3.2rem; font-weight: 700; margin: 0; }
.result-box p  { color: #b0c4b1; font-size: 1rem; margin-top: 0.5rem; }

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f2027 0%, #1a2a3a 100%) !important;
}
section[data-testid="stSidebar"] * { color: #dce8f0 !important; }
section[data-testid="stSidebar"] .stSlider > div > div > div { background: #FF6B35 !important; }

/* Tab styling */
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #7a9ab5 !important;
    border-radius: 8px 8px 0 0;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #203a43, #2c5364) !important;
    color: #ffffff !important;
}

/* Spinner / progress bar color */
.stProgress > div > div { background: linear-gradient(90deg, #FF6B35, #F7931E) !important; }

/* Feature importance bars */
.fi-row {
    display: flex; align-items: center; margin-bottom: 10px;
}
.fi-label { width: 200px; color: #a8d8ea; font-size: 0.85rem; text-align: right; padding-right: 10px; }
.fi-bar-bg { flex: 1; background: rgba(255,255,255,0.08); border-radius: 6px; height: 18px; overflow: hidden; }
.fi-bar-fill { height: 100%; border-radius: 6px; background: linear-gradient(90deg, #FF6B35, #F7931E); transition: width 1s ease; }
.fi-val { width: 50px; color: #f0f0f0; font-size: 0.82rem; text-align: right; padding-left: 8px; }
</style>
""", unsafe_allow_html=True)


# ── Load artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model  = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    with open("meta.json") as f:
        meta = json.load(f)
    return model, scaler, meta

model, scaler, meta = load_artifacts()
features     = meta["features"]
feat_mins    = meta["feature_mins"]
feat_maxs    = meta["feature_maxs"]
feat_means   = meta["feature_means"]
metrics      = meta["metrics"]
best_model   = meta["best_model"]
dropped_cols = meta["dropped_cols"]


# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <h1>🇮🇳 India GDP Growth Predictor</h1>
  <p>AI-powered macroeconomic forecasting · Ridge Regression · 10,000 training samples</p>
</div>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Input Parameters")
    st.markdown("*Adjust the economic indicators below:*")
    st.markdown("---")

    user_input = {}
    icons = {
        "Inflation_Rate": "📈",
        "Unemployment_Rate": "👥",
        "Exports_USD_Billion": "📦",
        "Imports_USD_Billion": "🚢",
        "FDI_USD_Billion": "💰",
        "Industrial_Growth_Rate": "🏭",
        "Services_Growth_Rate": "🏦",
        "Agriculture_Growth_Rate": "🌾",
        "Fiscal_Deficit_PctGDP": "📉",
    }
    labels = {
        "Inflation_Rate": "Inflation Rate (%)",
        "Unemployment_Rate": "Unemployment Rate (%)",
        "Exports_USD_Billion": "Exports (USD Billion)",
        "Imports_USD_Billion": "Imports (USD Billion)",
        "FDI_USD_Billion": "FDI (USD Billion)",
        "Industrial_Growth_Rate": "Industrial Growth (%)",
        "Services_Growth_Rate": "Services Growth (%)",
        "Agriculture_Growth_Rate": "Agriculture Growth (%)",
        "Fiscal_Deficit_PctGDP": "Fiscal Deficit (% GDP)",
    }

    for feat in features:
        mn  = float(feat_mins[feat])
        mx  = float(feat_maxs[feat])
        avg = float(feat_means[feat])
        icon = icons.get(feat, "🔹")
        label = labels.get(feat, feat)
        user_input[feat] = st.slider(
            f"{icon} {label}",
            min_value=round(mn, 2),
            max_value=round(mx, 2),
            value=round(avg, 2),
            step=round((mx - mn) / 100, 3),
        )

    st.markdown("---")
    predict_btn = st.button("🚀 Predict GDP Growth", use_container_width=True)


# ── Main Tabs ──────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🎯 Prediction", "📊 Model Analytics", "🔍 Data Insights"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Prediction
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    if predict_btn:
        # Animated progress bar
        prog = st.progress(0, text="Initialising model…")
        for p in range(0, 101, 20):
            time.sleep(0.08)
            prog.progress(p, text=f"{'Scaling features…' if p<40 else 'Running regression…' if p<80 else 'Finalising…'}")
        prog.empty()

        # Predict
        X_new = pd.DataFrame([user_input])
        X_sc  = scaler.transform(X_new)
        pred  = model.predict(X_sc)[0]

        # Result box
        box_cls = "positive" if pred >= 0 else "negative"
        emoji   = "📈" if pred >= 3 else "📊" if pred >= 0 else "📉"
        label_  = "Strong Growth" if pred >= 4 else "Moderate Growth" if pred >= 2 else "Slow Growth" if pred >= 0 else "Contraction"

        st.markdown(f"""
        <div class="result-box {box_cls}">
          <p style="color:#a8d8ea;font-size:0.9rem;letter-spacing:2px;text-transform:uppercase;margin-bottom:0.2rem;">Predicted GDP Growth Rate</p>
          <h2>{emoji} {pred:.2f}%</h2>
          <p>{label_}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=pred,
            delta={"reference": 2.84, "valueformat": ".2f", "prefix": "vs avg "},
            gauge={
                "axis": {"range": [-1, 7], "tickcolor": "#7a9ab5"},
                "bar":  {"color": "#FF6B35"},
                "bgcolor": "#0f2027",
                "steps": [
                    {"range": [-1, 0],  "color": "#5c1a1a"},
                    {"range": [0, 2],   "color": "#1a2a3a"},
                    {"range": [2, 4],   "color": "#0d3b1a"},
                    {"range": [4, 7],   "color": "#0a3d0a"},
                ],
                "threshold": {"line": {"color": "#F7931E", "width": 3}, "thickness": 0.75, "value": 2.84},
            },
            number={"suffix": "%", "font": {"size": 44, "color": "#ffffff"}},
            title={"text": "GDP Growth Rate", "font": {"color": "#a8d8ea", "size": 16}},
        ))
        fig_gauge.update_layout(
            paper_bgcolor="#0f2027", font_color="#ffffff", height=320,
            margin=dict(l=30, r=30, t=40, b=10)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Input snapshot radar chart
        feat_vals_norm = [(user_input[f] - float(feat_mins[f])) /
                          max(float(feat_maxs[f]) - float(feat_mins[f]), 1e-9)
                          for f in features]
        mean_vals_norm = [(float(feat_means[f]) - float(feat_mins[f])) /
                          max(float(feat_maxs[f]) - float(feat_mins[f]), 1e-9)
                          for f in features]

        short_labels = [l.replace(" (%)", "").replace(" (USD Billion)", "").replace(" (% GDP)", "")
                        for l in [labels.get(f, f) for f in features]]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=feat_vals_norm + [feat_vals_norm[0]],
            theta=short_labels + [short_labels[0]],
            fill='toself', name='Your Input',
            line=dict(color='#FF6B35', width=2),
            fillcolor='rgba(255,107,53,0.2)'
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=mean_vals_norm + [mean_vals_norm[0]],
            theta=short_labels + [short_labels[0]],
            fill='toself', name='Historical Avg',
            line=dict(color='#a8d8ea', width=2, dash='dot'),
            fillcolor='rgba(168,216,234,0.1)'
        ))
        fig_radar.update_layout(
            polar=dict(
                bgcolor="#0f2027",
                radialaxis=dict(visible=True, range=[0,1], color="#4a6a7a"),
                angularaxis=dict(color="#a8d8ea")
            ),
            paper_bgcolor="#0f2027", font_color="#ffffff",
            legend=dict(bgcolor="#0f2027", bordercolor="#2c5364"),
            title=dict(text="Your Input vs Historical Average", font=dict(color="#a8d8ea")),
            height=420, margin=dict(l=60, r=60, t=60, b=30)
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    else:
        # Landing animation placeholder
        st.markdown("""
        <div style="text-align:center; padding:4rem 1rem; animation: fadeSlideUp 0.8s ease;">
          <div style="font-size:5rem; animation: float 3s ease-in-out infinite;">📊</div>
          <h3 style="color:#a8d8ea; margin-top:1rem;">Set the parameters in the sidebar</h3>
          <p style="color:#4a6a7a;">Adjust the economic indicators and click <strong style="color:#FF6B35">Predict GDP Growth</strong></p>
        </div>
        <style>
        @keyframes float {
          0%,100% { transform: translateY(0); }
          50% { transform: translateY(-15px); }
        }
        </style>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Model Analytics
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 🏆 Model Performance Comparison")

    # Model metrics cards
    cols = st.columns(3)
    delay_map = {"Ridge": "0.1s", "Random Forest": "0.3s", "Gradient Boosting": "0.5s"}
    for i, (name, m) in enumerate(metrics.items()):
        crown = " 👑" if name == best_model else ""
        with cols[i]:
            st.markdown(f"""
            <div class="metric-card" style="animation-delay:{delay_map[name]};">
              <h3>{name}{crown}</h3>
              <div class="val">{m['R2']:.3f}</div>
              <div class="sub">R² Score</div>
              <br>
              <div style="display:flex;justify-content:space-around;margin-top:0.5rem;">
                <div><div style="color:#a8d8ea;font-size:0.7rem;">MAE</div><div style="font-size:1rem;font-weight:600;">{m['MAE']:.3f}</div></div>
                <div><div style="color:#a8d8ea;font-size:0.7rem;">RMSE</div><div style="font-size:1rem;font-weight:600;">{m['RMSE']:.3f}</div></div>
              </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Metric comparison bar chart
    model_names = list(metrics.keys())
    r2_vals   = [metrics[m]['R2']   for m in model_names]
    mae_vals  = [metrics[m]['MAE']  for m in model_names]
    rmse_vals = [metrics[m]['RMSE'] for m in model_names]
    colors    = ['#FF6B35' if m == best_model else '#2c5364' for m in model_names]

    fig_cmp = make_subplots(rows=1, cols=3,
        subplot_titles=("R² Score (higher=better)", "MAE (lower=better)", "RMSE (lower=better)"))
    for vals, col, yax in [(r2_vals,1,""), (mae_vals,2,""), (rmse_vals,3,"")]:
        fig_cmp.add_trace(go.Bar(
            x=model_names, y=vals, marker_color=colors,
            text=[f"{v:.3f}" for v in vals], textposition='outside'
        ), row=1, col=col)
    fig_cmp.update_layout(
        paper_bgcolor="#0f2027", plot_bgcolor="#0f2027",
        font_color="#a8d8ea", showlegend=False, height=350,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    fig_cmp.update_xaxes(showgrid=False, color="#7a9ab5")
    fig_cmp.update_yaxes(showgrid=True, gridcolor="#1c3040", color="#7a9ab5")
    st.plotly_chart(fig_cmp, use_container_width=True)

    # Feature importance (Ridge coefficients)
    st.markdown("### 🔍 Feature Importance (Absolute Coefficients)")
    coef = np.abs(model.coef_)
    coef_norm = coef / coef.max()
    fi_df = pd.DataFrame({"feature": features, "importance": coef_norm, "raw": coef}) \
              .sort_values("importance", ascending=False)

    html_bars = ""
    for _, row in fi_df.iterrows():
        lbl = labels.get(row['feature'], row['feature'])
        html_bars += f"""
        <div class="fi-row">
          <div class="fi-label">{lbl}</div>
          <div class="fi-bar-bg"><div class="fi-bar-fill" style="width:{row['importance']*100:.1f}%"></div></div>
          <div class="fi-val">{row['importance']:.2f}</div>
        </div>"""
    st.markdown(html_bars, unsafe_allow_html=True)

    # Dropped columns info
    st.markdown("---")
    st.markdown("### 🗑️ Dropped Low-Correlation Columns")
    dcols = st.columns(3)
    for i, col_name in enumerate(dropped_cols):
        with dcols[i % 3]:
            st.markdown(f"""
            <div style="background:#1a0a0a;border:1px solid #5c1a1a;border-radius:8px;
                        padding:0.6rem 1rem;margin-bottom:0.5rem;color:#e07070;font-size:0.85rem;">
              ✗ {col_name}
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Data Insights
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 📊 Correlation with GDP Growth Rate")

    all_corr = {
        "Exports_USD_Billion": 0.4692,
        "FDI_USD_Billion": 0.2939,
        "Industrial_Growth_Rate": 0.2547,
        "Unemployment_Rate": -0.2257,
        "Services_Growth_Rate": 0.1936,
        "Inflation_Rate": -0.1625,
        "Agriculture_Growth_Rate": 0.1068,
        "Fiscal_Deficit_PctGDP": 0.0555,
        "Imports_USD_Billion": 0.0293,
        "Exchange_Rate_INR_USD": 0.0130,
        "Year": -0.0156,
        "Interest_Rate": 0.0077,
        "Government_Expenditure_PctGDP": -0.0073,
        "Energy_Consumption_TWh": -0.0034,
        "Population_Million": -0.0015,
    }
    corr_df = pd.DataFrame({"Feature": list(all_corr.keys()), "Correlation": list(all_corr.values())}) \
                .sort_values("Correlation")
    bar_colors = ['#e74c3c' if v < 0 else '#2ecc71' for v in corr_df['Correlation']]
    # Mark dropped
    is_dropped = [f in dropped_cols for f in corr_df['Feature']]
    bar_patterns = ['/' if d else '' for d in is_dropped]

    fig_corr = go.Figure(go.Bar(
        y=corr_df['Feature'],
        x=corr_df['Correlation'],
        orientation='h',
        marker_color=bar_colors,
        marker_line_color=['#888' if d else 'rgba(0,0,0,0)' for d in is_dropped],
        marker_line_width=[2 if d else 0 for d in is_dropped],
        text=[f"{v:.4f}" + (" ✗dropped" if d else "") for v, d in zip(corr_df['Correlation'], is_dropped)],
        textposition='outside',
    ))
    fig_corr.update_layout(
        paper_bgcolor="#0f2027", plot_bgcolor="#0f2027",
        font_color="#a8d8ea", height=520,
        xaxis=dict(showgrid=True, gridcolor="#1c3040", range=[-0.6, 0.65], color="#7a9ab5", zeroline=True, zerolinecolor="#3a5a6a"),
        yaxis=dict(showgrid=False, color="#a8d8ea"),
        margin=dict(l=10, r=120, t=20, b=20),
        title=dict(text="Correlation with GDP Growth Rate (striped = dropped)", font=dict(color="#a8d8ea"))
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown("### 📈 Feature Distribution Overview")
    feat_sel = st.selectbox("Select feature to explore:", features,
                             format_func=lambda x: labels.get(x, x))

    df_sample = pd.read_csv("India_GDP_Cleaned.csv")
    col_a, col_b = st.columns(2)
    with col_a:
        fig_hist = px.histogram(df_sample, x=feat_sel, nbins=50,
            title=f"Distribution of {labels.get(feat_sel, feat_sel)}",
            color_discrete_sequence=["#FF6B35"])
        fig_hist.update_layout(paper_bgcolor="#0f2027", plot_bgcolor="#0f2027",
            font_color="#a8d8ea", height=300,
            xaxis=dict(gridcolor="#1c3040"), yaxis=dict(gridcolor="#1c3040"),
            margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_b:
        fig_sc = px.scatter(df_sample, x=feat_sel, y="GDP_Growth_Rate",
            title=f"{labels.get(feat_sel, feat_sel)} vs GDP Growth",
            color="GDP_Growth_Rate", color_continuous_scale="RdYlGn",
            opacity=0.4)
        fig_sc.update_layout(paper_bgcolor="#0f2027", plot_bgcolor="#0f2027",
            font_color="#a8d8ea", height=300,
            xaxis=dict(gridcolor="#1c3040"), yaxis=dict(gridcolor="#1c3040"),
            coloraxis_colorbar=dict(tickcolor="#a8d8ea", title="GDP%"),
            margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_sc, use_container_width=True)

    # Dataset summary
    st.markdown("---")
    st.markdown("### 📋 Dataset Summary")
    sc1, sc2, sc3, sc4 = st.columns(4)
    for col_ui, lbl, val, sub in [
        (sc1, "Total Rows",     "10,000",  "training samples"),
        (sc2, "Features Used",  "9",       "after dropping 6"),
        (sc3, "Dropped Cols",   "6",       "|corr| < 0.02"),
        (sc4, "Best R² Score",  f"{metrics[best_model]['R2']:.3f}", f"{best_model}"),
    ]:
        with col_ui:
            st.markdown(f"""
            <div class="metric-card">
              <h3>{lbl}</h3>
              <div class="val">{val}</div>
              <div class="sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)
