import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Gas Turbine ML Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f1117; }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1f2e 0%, #141820 100%);
        border-right: 1px solid #2d3748;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1e2535 0%, #252d40 100%);
        border-radius: 16px;
        padding: 24px 20px;
        border: 1px solid #2d3748;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        transition: transform 0.2s;
    }
    .metric-card:hover { transform: translateY(-2px); }
    .metric-label {
        font-size: 13px;
        color: #8892a4;
        font-weight: 600;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .metric-value {
        font-size: 42px;
        font-weight: 800;
        line-height: 1.1;
        margin-bottom: 4px;
    }
    .metric-unit {
        font-size: 14px;
        color: #8892a4;
        font-weight: 500;
    }
    .metric-status {
        font-size: 12px;
        margin-top: 10px;
        padding: 4px 12px;
        border-radius: 20px;
        display: inline-block;
        font-weight: 600;
    }
    .status-good  { background: rgba(72,199,142,0.15); color: #48c78e; }
    .status-warn  { background: rgba(255,189,0,0.15);  color: #ffbd00; }
    .status-bad   { background: rgba(241,70,104,0.15); color: #f14668; }

    /* Section headers */
    .section-header {
        font-size: 20px;
        font-weight: 700;
        color: #e2e8f0;
        padding: 12px 0 8px 0;
        border-bottom: 2px solid #2563eb;
        margin-bottom: 20px;
    }

    /* Info box */
    .info-box {
        background: rgba(37,99,235,0.1);
        border-left: 4px solid #2563eb;
        border-radius: 0 8px 8px 0;
        padding: 12px 16px;
        margin: 8px 0;
        color: #93c5fd;
        font-size: 13px;
    }

    /* Title */
    .main-title {
        font-size: 32px;
        font-weight: 900;
        background: linear-gradient(135deg, #60a5fa, #a78bfa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        line-height: 1.2;
        margin-bottom: 4px;
    }
    .sub-title {
        color: #6b7280;
        font-size: 14px;
        margin-bottom: 20px;
    }

    /* Slider labels */
    .param-label {
        font-size: 12px;
        font-weight: 600;
        color: #94a3b8;
        letter-spacing: 0.5px;
        margin-bottom: 2px;
    }

    /* Hide streamlit defaults */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
</style>
""", unsafe_allow_html=True)

# ── TRAIN MODELS (cached so it only runs once per session) ────────────────────
@st.cache_resource(show_spinner="🔧 Training models on startup — takes ~30 seconds...")
def load_models():
    csv_path = os.path.join(os.path.dirname(__file__), 'gt_full.csv')
    df = pd.read_csv(csv_path)
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    df = df.drop_duplicates()
    Q1_co, Q3_co = df['CO'].quantile(0.01), df['CO'].quantile(0.99)
    df = df[(df['CO'] >= Q1_co) & (df['CO'] <= Q3_co)]

    # Feature engineering
    df['TIT_TAT_ratio']   = df['TIT'] / (df['TAT'] + 1e-6)
    df['TIT_CDP_product'] = df['TIT'] * df['CDP']
    df['AT_AH_product']   = df['AT']  * df['AH']
    df['GTEP_AFDP_diff']  = df['GTEP'] - df['AFDP']
    df['CDP_squared']     = df['CDP'] ** 2
    df['TIT_squared']     = df['TIT'] ** 2

    selected_features = {
        'TEY': ['AT','GTEP','TIT','CDP','TIT_TAT_ratio','TIT_CDP_product','AT_AH_product','GTEP_AFDP_diff','CDP_squared','TIT_squared'],
        'CO':  ['AH','AFDP','TIT','TAT','TIT_TAT_ratio','TIT_CDP_product','AT_AH_product','GTEP_AFDP_diff','CDP_squared','TIT_squared'],
        'NOX': ['AT','AP','AFDP','GTEP','TAT','CDP','TIT_TAT_ratio','AT_AH_product','GTEP_AFDP_diff','TIT_squared'],
    }

    base_cols = ['AT','AP','AH','AFDP','GTEP','TIT','TAT','CDP']
    ranges_out = {col: {
        'min':  round(df[col].min(), 3),
        'max':  round(df[col].max(), 3),
        'mean': round(df[col].mean(), 3),
        'p5':   round(df[col].quantile(0.05), 3),
        'p95':  round(df[col].quantile(0.95), 3),
    } for col in base_cols}

    models_out, scalers_out, feat_imp_out = {}, {}, {}
    n_est = {'TEY': 150, 'CO': 150, 'NOX': 100}
    msplit = {'TEY': 2, 'CO': 2, 'NOX': 5}

    for target in ['TEY', 'CO', 'NOX']:
        feats = selected_features[target]
        X = df[feats].values
        y = df[target].values
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.30, random_state=42)
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_train)
        rf = RandomForestRegressor(
            n_estimators=n_est[target], max_depth=15,
            min_samples_split=msplit[target], random_state=42, n_jobs=-1)
        rf.fit(X_tr, y_train)
        models_out[target]  = rf
        scalers_out[target] = sc
        feat_imp_out[target] = dict(zip(feats, rf.feature_importances_.tolist()))

    return {
        'models': models_out, 'scalers': scalers_out,
        'features': selected_features, 'ranges': ranges_out,
        'feature_importance': feat_imp_out
    }

data = load_models()
models    = data['models']
scalers   = data['scalers']
features  = data['features']
ranges    = data['ranges']
feat_imp  = data['feature_importance']

# ── PREDICTION FUNCTION ───────────────────────────────────────────────────────
def predict_all(AT, AP, AH, AFDP, GTEP, TIT, TAT, CDP):
    eng = {
        'AT': AT, 'AP': AP, 'AH': AH, 'AFDP': AFDP,
        'GTEP': GTEP, 'TIT': TIT, 'TAT': TAT, 'CDP': CDP,
        'TIT_TAT_ratio':   TIT / (TAT + 1e-6),
        'TIT_CDP_product': TIT * CDP,
        'AT_AH_product':   AT  * AH,
        'GTEP_AFDP_diff':  GTEP - AFDP,
        'CDP_squared':     CDP ** 2,
        'TIT_squared':     TIT ** 2,
    }
    results = {}
    for target in ['TEY', 'CO', 'NOX']:
        feats   = features[target]
        X       = np.array([[eng[f] for f in feats]])
        X_scaled = scalers[target].transform(X)
        results[target] = float(models[target].predict(X_scaled)[0])
    return results

# ── EMISSION THRESHOLDS (EU Industrial Emissions Directive) ───────────────────
THRESHOLDS = {
    'CO':  {'good': 50,  'warn': 100},
    'NOX': {'good': 50,  'warn': 100},
}

def get_status(target, value):
    if target not in THRESHOLDS:
        return 'good', '✓ Normal'
    t = THRESHOLDS[target]
    if value <= t['good']:   return 'good', '✓ Within Limit'
    elif value <= t['warn']: return 'warn', '⚠ Approaching Limit'
    else:                    return 'bad',  '✗ Exceeds Limit'

# ── SIDEBAR — INPUT PARAMETERS ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
        <div style='text-align:center; padding: 10px 0 20px 0;'>
            <div style='font-size:36px'>⚡</div>
            <div style='font-size:16px; font-weight:700; color:#e2e8f0;'>Gas Turbine</div>
            <div style='font-size:12px; color:#6b7280;'>ML Prediction Dashboard</div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🎛️ Input Parameters")
    st.markdown("<div class='info-box'>Adjust sliders to simulate operating conditions. Predictions update instantly.</div>", unsafe_allow_html=True)
    st.markdown("---")

    # Ambient Conditions
    st.markdown("**🌡️ Ambient Conditions**")
    AT = st.slider(
        "Ambient Temperature (AT) — °C",
        min_value=float(ranges['AT']['min']),
        max_value=float(ranges['AT']['max']),
        value=float(ranges['AT']['mean']),
        step=0.1, format="%.1f"
    )
    AP = st.slider(
        "Ambient Pressure (AP) — mbar",
        min_value=float(ranges['AP']['min']),
        max_value=float(ranges['AP']['max']),
        value=float(ranges['AP']['mean']),
        step=0.1, format="%.1f"
    )
    AH = st.slider(
        "Ambient Humidity (AH) — %",
        min_value=float(ranges['AH']['min']),
        max_value=float(ranges['AH']['max']),
        value=float(ranges['AH']['mean']),
        step=0.5, format="%.1f"
    )

    st.markdown("---")
    st.markdown("**⚙️ Turbine Parameters**")
    TIT = st.slider(
        "Turbine Inlet Temperature (TIT) — °C",
        min_value=float(ranges['TIT']['min']),
        max_value=float(ranges['TIT']['max']),
        value=float(ranges['TIT']['mean']),
        step=0.5, format="%.1f"
    )
    TAT = st.slider(
        "Turbine After Temperature (TAT) — °C",
        min_value=float(ranges['TAT']['min']),
        max_value=float(ranges['TAT']['max']),
        value=float(ranges['TAT']['mean']),
        step=0.1, format="%.1f"
    )
    CDP = st.slider(
        "Compressor Discharge Pressure (CDP) — mbar",
        min_value=float(ranges['CDP']['min']),
        max_value=float(ranges['CDP']['max']),
        value=float(ranges['CDP']['mean']),
        step=0.05, format="%.2f"
    )

    st.markdown("---")
    st.markdown("**🔧 Pressure Parameters**")
    AFDP = st.slider(
        "Air Filter Diff. Pressure (AFDP) — mbar",
        min_value=float(ranges['AFDP']['min']),
        max_value=float(ranges['AFDP']['max']),
        value=float(ranges['AFDP']['mean']),
        step=0.05, format="%.2f"
    )
    GTEP = st.slider(
        "Gas Turbine Exhaust Pressure (GTEP) — mbar",
        min_value=float(ranges['GTEP']['min']),
        max_value=float(ranges['GTEP']['max']),
        value=float(ranges['GTEP']['mean']),
        step=0.1, format="%.1f"
    )

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; font-size:11px; color:#4b5563;'>"
        "Model: Random Forest Regressor<br>"
        "Dataset: UCI Gas Turbine (35,997 obs)<br>"
        "Student: Sundaram Pandey | 230107082"
        "</div>",
        unsafe_allow_html=True
    )

# ── MAIN CONTENT ──────────────────────────────────────────────────────────────
st.markdown("""
    <div class='main-title'>⚡ Gas Turbine Performance & Emission Predictor</div>
    <div class='sub-title'>Real-time ML predictions using Random Forest · CL653 — IIT Guwahati · Sundaram Pandey (230107082)</div>
""", unsafe_allow_html=True)

# Run prediction
preds = predict_all(AT, AP, AH, AFDP, GTEP, TIT, TAT, CDP)
TEY_pred = preds['TEY']
CO_pred  = preds['CO']
NOX_pred = preds['NOX']

co_status,  co_label  = get_status('CO',  CO_pred)
nox_status, nox_label = get_status('NOX', NOX_pred)

# ── METRIC CARDS ──────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>🔋 Turbine Energy Yield</div>
            <div class='metric-value' style='color:#60a5fa;'>{TEY_pred:.2f}</div>
            <div class='metric-unit'>MWh</div>
            <div class='metric-status status-good'>✓ Energy Output</div>
        </div>
    """, unsafe_allow_html=True)

with col2:
    co_color = '#48c78e' if co_status=='good' else ('#ffbd00' if co_status=='warn' else '#f14668')
    st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>💨 Carbon Monoxide (CO)</div>
            <div class='metric-value' style='color:{co_color};'>{CO_pred:.3f}</div>
            <div class='metric-unit'>mg/m³</div>
            <div class='metric-status status-{co_status}'>{co_label}</div>
        </div>
    """, unsafe_allow_html=True)

with col3:
    nox_color = '#48c78e' if nox_status=='good' else ('#ffbd00' if nox_status=='warn' else '#f14668')
    st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>🌫️ Nitrogen Oxides (NOX)</div>
            <div class='metric-value' style='color:{nox_color};'>{NOX_pred:.2f}</div>
            <div class='metric-unit'>mg/m³</div>
            <div class='metric-status status-{nox_status}'>{nox_label}</div>
        </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── GAUGE CHARTS ──────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>📊 Output Gauges</div>", unsafe_allow_html=True)

gcol1, gcol2, gcol3 = st.columns(3)

def make_gauge(value, title, min_val, max_val, unit, color, thresholds=None):
    steps = [{'range': [min_val, max_val], 'color': '#1e2535'}]
    if thresholds:
        steps = [
            {'range': [min_val, thresholds[0]], 'color': 'rgba(72,199,142,0.15)'},
            {'range': [thresholds[0], thresholds[1]], 'color': 'rgba(255,189,0,0.15)'},
            {'range': [thresholds[1], max_val], 'color': 'rgba(241,70,104,0.15)'},
        ]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={'suffix': f' {unit}', 'font': {'size': 22, 'color': color}},
        title={'text': title, 'font': {'size': 13, 'color': '#8892a4'}},
        gauge={
            'axis': {'range': [min_val, max_val], 'tickcolor': '#4b5563',
                     'tickfont': {'color': '#6b7280', 'size': 10}},
            'bar': {'color': color, 'thickness': 0.25},
            'bgcolor': '#1e2535',
            'borderwidth': 0,
            'steps': steps,
            'threshold': {
                'line': {'color': color, 'width': 3},
                'thickness': 0.75, 'value': value
            }
        }
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=40, b=10), height=220,
        font={'color': '#e2e8f0'}
    )
    return fig

with gcol1:
    st.plotly_chart(make_gauge(TEY_pred, "Turbine Energy Yield", 100, 180, "MWh", "#60a5fa"), use_container_width=True)
with gcol2:
    st.plotly_chart(make_gauge(CO_pred, "Carbon Monoxide", 0, 15, "mg/m³", "#48c78e" if co_status=='good' else "#ffbd00" if co_status=='warn' else "#f14668", [50/10, 100/10]), use_container_width=True)
with gcol3:
    st.plotly_chart(make_gauge(NOX_pred, "Nitrogen Oxides", 25, 120, "mg/m³", "#48c78e" if nox_status=='good' else "#ffbd00" if nox_status=='warn' else "#f14668", [50, 100]), use_container_width=True)

# ── FEATURE IMPORTANCE BARS ───────────────────────────────────────────────────
st.markdown("<div class='section-header'>🔍 Feature Importance Analysis</div>", unsafe_allow_html=True)

fi_col1, fi_col2, fi_col3 = st.columns(3)

def make_fi_chart(target, color):
    fi = feat_imp[target]
    df_fi = pd.DataFrame({'Feature': list(fi.keys()), 'Importance': list(fi.values())})
    df_fi = df_fi.sort_values('Importance', ascending=True).tail(8)
    fig = go.Figure(go.Bar(
        x=df_fi['Importance'], y=df_fi['Feature'],
        orientation='h',
        marker=dict(
            color=df_fi['Importance'],
            colorscale=[[0,'#1e2535'],[1, color]],
            showscale=False
        ),
        text=[f'{v:.3f}' for v in df_fi['Importance']],
        textposition='outside',
        textfont={'color': '#8892a4', 'size': 10}
    ))
    fig.update_layout(
        title={'text': f'{target} Feature Importance', 'font': {'color': '#e2e8f0', 'size': 13}},
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(20,25,35,0.6)',
        margin=dict(l=10, r=60, t=40, b=10), height=300,
        xaxis={'showgrid': False, 'color': '#4b5563', 'tickfont': {'color': '#6b7280', 'size': 9}},
        yaxis={'color': '#6b7280', 'tickfont': {'size': 10, 'color': '#94a3b8'}},
        font={'color': '#e2e8f0'}
    )
    return fig

with fi_col1:
    st.plotly_chart(make_fi_chart('TEY', '#60a5fa'), use_container_width=True)
with fi_col2:
    st.plotly_chart(make_fi_chart('CO',  '#48c78e'), use_container_width=True)
with fi_col3:
    st.plotly_chart(make_fi_chart('NOX', '#f472b6'), use_container_width=True)

# ── SENSITIVITY ANALYSIS ──────────────────────────────────────────────────────
st.markdown("<div class='section-header'>📈 Sensitivity Analysis</div>", unsafe_allow_html=True)
st.markdown("<div class='info-box'>How each output changes as a single input varies while all others stay at current values.</div>", unsafe_allow_html=True)

sens_param = st.selectbox(
    "Select parameter to vary:",
    ['AT','AP','AH','AFDP','GTEP','TIT','TAT','CDP'],
    index=5,
    format_func=lambda x: {
        'AT':'Ambient Temperature (AT)','AP':'Ambient Pressure (AP)',
        'AH':'Ambient Humidity (AH)','AFDP':'Air Filter Diff. Pressure (AFDP)',
        'GTEP':'Gas Turbine Exhaust Pressure (GTEP)','TIT':'Turbine Inlet Temperature (TIT)',
        'TAT':'Turbine After Temperature (TAT)','CDP':'Compressor Discharge Pressure (CDP)'
    }[x]
)

current = {'AT':AT,'AP':AP,'AH':AH,'AFDP':AFDP,'GTEP':GTEP,'TIT':TIT,'TAT':TAT,'CDP':CDP}
r = ranges[sens_param]
param_range = np.linspace(r['p5'], r['p95'], 60)

sens_TEY, sens_CO, sens_NOX = [], [], []
for val in param_range:
    inp = {**current, sens_param: val}
    p = predict_all(**inp)
    sens_TEY.append(p['TEY'])
    sens_CO.append(p['CO'])
    sens_NOX.append(p['NOX'])

fig_sens = make_subplots(
    rows=1, cols=3,
    subplot_titles=('Turbine Energy Yield (MWh)', 'Carbon Monoxide (mg/m³)', 'Nitrogen Oxides (mg/m³)')
)

current_val = current[sens_param]
for col_idx, (y_vals, color, name) in enumerate([
    (sens_TEY, '#60a5fa', 'TEY'),
    (sens_CO,  '#48c78e', 'CO'),
    (sens_NOX, '#f472b6', 'NOX')
], 1):
    fig_sens.add_trace(go.Scatter(
        x=param_range, y=y_vals, mode='lines',
        line=dict(color=color, width=2.5),
        name=name, showlegend=False
    ), row=1, col=col_idx)
    # Current value marker
    current_y = predict_all(**current)[name]
    fig_sens.add_trace(go.Scatter(
        x=[current_val], y=[current_y],
        mode='markers',
        marker=dict(size=12, color=color, symbol='circle',
                    line=dict(color='white', width=2)),
        name=f'Current {name}', showlegend=False
    ), row=1, col=col_idx)

fig_sens.update_layout(
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(20,25,35,0.6)',
    font={'color': '#e2e8f0'}, height=320,
    margin=dict(l=10, r=10, t=50, b=40),
)
for i in range(1,4):
    fig_sens.update_xaxes(title_text=f'{sens_param} value', gridcolor='#1e2535',
                           tickfont={'color':'#6b7280'}, title_font={'color':'#6b7280'}, row=1, col=i)
    fig_sens.update_yaxes(gridcolor='#1e2535', tickfont={'color':'#6b7280'}, row=1, col=i)

st.plotly_chart(fig_sens, use_container_width=True)

# ── MODEL PERFORMANCE SUMMARY ─────────────────────────────────────────────────
st.markdown("<div class='section-header'>🏆 Model Performance Summary (Test Set)</div>", unsafe_allow_html=True)

perf_data = {
    'Target':['TEY','TEY','TEY','CO','CO','CO','NOX','NOX','NOX'],
    'Model': ['Linear Regression','Random Forest','Gradient Boosting'] * 3,
    'MAE':  [0.7974, 0.4653, 0.5592, 0.6655, 0.4518, 0.5011, 4.7305, 2.6414, 3.3371],
    'RMSE': [1.0193, 0.6467, 0.7391, 0.9712, 0.7175, 0.7716, 6.5943, 4.0267, 4.7409],
    'R²':   [0.9956, 0.9982, 0.9977, 0.6743, 0.8222, 0.7944, 0.6505, 0.8697, 0.8194],
}
df_perf = pd.DataFrame(perf_data)

pcol1, pcol2 = st.columns(2)

with pcol1:
    fig_r2 = px.bar(
        df_perf, x='Model', y='R²', color='Target', barmode='group',
        title='R² Score by Model and Target',
        color_discrete_map={'TEY':'#60a5fa','CO':'#48c78e','NOX':'#f472b6'}
    )
    fig_r2.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(20,25,35,0.6)',
        font={'color':'#e2e8f0'}, height=320,
        legend={'font':{'color':'#e2e8f0'}},
        xaxis={'tickfont':{'color':'#6b7280'}, 'gridcolor':'#1e2535'},
        yaxis={'tickfont':{'color':'#6b7280'}, 'gridcolor':'#1e2535', 'range':[0,1.05]},
        title_font={'color':'#e2e8f0', 'size':13}
    )
    fig_r2.add_hline(y=0.95, line_dash="dash", line_color="#f87171", opacity=0.5,
                     annotation_text="0.95 threshold", annotation_font_color="#f87171")
    st.plotly_chart(fig_r2, use_container_width=True)

with pcol2:
    fig_mae = px.bar(
        df_perf, x='Model', y='MAE', color='Target', barmode='group',
        title='MAE by Model and Target',
        color_discrete_map={'TEY':'#60a5fa','CO':'#48c78e','NOX':'#f472b6'}
    )
    fig_mae.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(20,25,35,0.6)',
        font={'color':'#e2e8f0'}, height=320,
        legend={'font':{'color':'#e2e8f0'}},
        xaxis={'tickfont':{'color':'#6b7280'}, 'gridcolor':'#1e2535'},
        yaxis={'tickfont':{'color':'#6b7280'}, 'gridcolor':'#1e2535'},
        title_font={'color':'#e2e8f0', 'size':13}
    )
    st.plotly_chart(fig_mae, use_container_width=True)

# ── CURRENT INPUT SUMMARY ─────────────────────────────────────────────────────
with st.expander("📋 Current Input Parameter Summary", expanded=False):
    inp_df = pd.DataFrame({
        'Parameter': ['AT (°C)','AP (mbar)','AH (%)','AFDP (mbar)','GTEP (mbar)','TIT (°C)','TAT (°C)','CDP (mbar)'],
        'Current Value': [AT, AP, AH, AFDP, GTEP, TIT, TAT, CDP],
        'Dataset Min':   [ranges[k]['min']  for k in ['AT','AP','AH','AFDP','GTEP','TIT','TAT','CDP']],
        'Dataset Mean':  [ranges[k]['mean'] for k in ['AT','AP','AH','AFDP','GTEP','TIT','TAT','CDP']],
        'Dataset Max':   [ranges[k]['max']  for k in ['AT','AP','AH','AFDP','GTEP','TIT','TAT','CDP']],
    })
    st.dataframe(inp_df.style.format({'Current Value':'{:.2f}','Dataset Min':'{:.2f}',
                                       'Dataset Mean':'{:.2f}','Dataset Max':'{:.2f}'}),
                 use_container_width=True, hide_index=True)
