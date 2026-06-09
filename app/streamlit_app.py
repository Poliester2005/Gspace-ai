"""
================================================================================
ORBITAL GUARDIAN AI — Aplicação Streamlit
================================================================================
Deploy: streamlit run app/streamlit_app.py
Requer: models/ e reports/ populados pelo notebook 02_pipeline_ml.py
================================================================================
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
APP_DIR    = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR   = os.path.join(APP_DIR, "..")
MODEL_DIR  = os.path.join(ROOT_DIR, "models")
REPORT_DIR = os.path.join(ROOT_DIR, "reports")
DATA_DIR   = os.path.join(ROOT_DIR, "data")

# ── Constantes ────────────────────────────────────────────────────────────────
CLASSES     = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
CLASS_COLORS = {
    "LOW"     : "#27ae60",
    "MEDIUM"  : "#f39c12",
    "HIGH"    : "#e67e22",
    "CRITICAL": "#e74c3c",
}
CLASS_EMOJIS = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🟠", "CRITICAL": "🔴"}
MU_EARTH    = 398600.4418
R_EARTH     = 6371.0

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "Orbital Guardian AI",
    page_icon  = "🛸",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ── CSS customizado ────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main-title {
    font-size: 2.2rem; font-weight: 700; letter-spacing: -0.5px;
    background: linear-gradient(135deg, #2980b9, #8e44ad);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .subtitle { color: #7f8c8d; font-size: 1rem; margin-top: -10px; }
  .metric-card {
    background: #f8f9fa; border-radius: 12px; padding: 16px 20px;
    border: 1px solid #e9ecef; text-align: center;
  }
  .risk-pill {
    display: inline-block; padding: 6px 18px; border-radius: 20px;
    font-size: 1.3rem; font-weight: 700; letter-spacing: 0.5px;
  }
  .risk-LOW      { background:#d5f5e3; color:#1e8449; }
  .risk-MEDIUM   { background:#fef9e7; color:#b7950b; }
  .risk-HIGH     { background:#fdebd0; color:#a04000; }
  .risk-CRITICAL { background:#fdedec; color:#c0392b; }
  .section-header {
    font-size: 1.05rem; font-weight: 600; color: #2c3e50;
    border-bottom: 2px solid #e9ecef; padding-bottom: 6px; margin-bottom: 12px;
  }
  div[data-testid="stSidebar"] { background: #0d1117; }
  div[data-testid="stSidebar"] .st-emotion-cache-1eo1tir { color: #cdd9e5; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# CARREGAMENTO DOS ARTEFATOS
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Carregando modelos…")
def load_artifacts():
    arts = {}
    try:
        arts["best_model"]   = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
        arts["gb_model"]     = joblib.load(os.path.join(MODEL_DIR, "gradientboosting.pkl"))
        arts["et_model"]     = joblib.load(os.path.join(MODEL_DIR, "extratrees.pkl"))
        arts["rf_model"]     = joblib.load(os.path.join(MODEL_DIR, "randomforest.pkl"))
        arts["scaler"]       = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
        arts["features"]     = joblib.load(os.path.join(MODEL_DIR, "feature_list.pkl"))
        arts["le_target"]    = joblib.load(os.path.join(MODEL_DIR, "label_encoder_target.pkl"))
        arts["le_dict"]      = joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl"))
        arts["imputer"]      = joblib.load(os.path.join(MODEL_DIR, "imputer.pkl"))
        with open(os.path.join(MODEL_DIR, "pipeline_meta.json")) as f:
            arts["meta"]     = json.load(f)
        arts["ok"] = True
    except Exception as e:
        arts["ok"]    = False
        arts["error"] = str(e)
    return arts


@st.cache_data(show_spinner=False)
def load_dataset():
    path = os.path.join(DATA_DIR, "debris_dataset.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def engineer_features(row: dict, features: list) -> np.ndarray:
    """Aplica engenharia de atributos em um dict de inputs."""
    alt  = row["altitude_km"]
    vel  = row["orbital_velocity_km_s"]
    dist = row["distance_to_active_sat_km"]
    dens = row["object_density_per_100km3"]
    ev   = row["critical_events_5y"]
    size = row["object_size_m"]
    mass = row["object_mass_kg"]
    frags= row["fragment_count_nearby"]
    per  = row["period_min"]

    row["congestion_index"]       = dens * frags / (dist + 1)
    row["kinetic_energy_tj"]      = 0.5 * mass * (vel * 1000) ** 2 / 1e12
    row["velocity_altitude_ratio"]= vel / (alt / 1000 + 1)
    row["proximity_score"]        = (1 / (dist + 0.1)) * dens
    row["historical_risk"]        = ev / (per / 100 + 1)
    row["kessler_index"]          = frags * dens * size

    # Encode categorical
    region_map = {"LEO": 2, "MEO": 3, "GEO": 0, "HEO": 1}
    type_map   = {"DEB": 0, "PAYLOAD_DEFUNCT": 1, "R/B": 2}
    row["orbital_region"] = region_map.get(row.get("orbital_region", "LEO"), 2)
    row["object_type"]    = type_map.get(row.get("object_type", "DEB"), 0)

    return np.array([[row.get(f, 0.0) for f in features]])


def predict_risk(input_dict: dict, arts: dict) -> dict:
    """Retorna predição e probabilidades para todos os modelos."""
    features = arts["features"]
    scaler   = arts["scaler"]
    le_t     = arts["le_target"]

    X = engineer_features(input_dict.copy(), features)
    X_sc = scaler.transform(X)

    results = {}
    for mname, mkey in [("RandomForest","rf_model"),
                         ("GradientBoosting","gb_model"),
                         ("ExtraTrees","et_model")]:
        model  = arts[mkey]
        pred   = model.predict(X_sc)[0]
        proba  = model.predict_proba(X_sc)[0]
        label  = le_t.inverse_transform([pred])[0]
        # garante ordem LOW/MEDIUM/HIGH/CRITICAL
        proba_dict = {}
        for i, cls in enumerate(le_t.classes_):
            proba_dict[cls] = float(proba[i])
        results[mname] = {"label": label, "proba": proba_dict}

    return results, X_sc


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

arts = load_artifacts()
df   = load_dataset()

with st.sidebar:
    st.markdown("### 🛸 Orbital Guardian AI")
    st.markdown("---")

    if arts["ok"]:
        meta = arts["meta"]
        st.success(f"✅ Modelos carregados")
        st.markdown(f"**Melhor modelo:** `{meta['best_model']}`")
        st.markdown(f"**Accuracy:** `{meta['test_metrics'].get('test_acc', 0):.4f}`")
        st.markdown(f"**F1-Macro:** `{meta['test_metrics'].get('test_f1', 0):.4f}`")
        st.markdown(f"**ROC-AUC:** `{meta['test_metrics'].get('test_auc', 0):.4f}`")
    else:
        st.error(f"⚠️ Erro ao carregar: {arts.get('error','')}")
        st.info("Execute primeiro o notebook 02_pipeline_ml.py")

    st.markdown("---")
    st.markdown("**API de Dados**")
    st.markdown("[CelesTrak GP Data](https://celestrak.org/NORAD/elements/gp.php)")
    st.markdown("[CelesTrak SATCAT](https://celestrak.org/satcat/records.php)")
    st.markdown("---")
    st.markdown("""
**ODS Conectadas**
- 🏭 ODS 9 — Inovação
- 🌆 ODS 11 — Cidades Sustentáveis  
- 🌡️ ODS 13 — Ação Climática
""")
    st.markdown("---")
    st.caption("Orbital Guardian AI © 2025")


# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════

st.markdown('<p class="main-title">🛸 Orbital Guardian AI</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Plataforma Inteligente de Monitoramento, Classificação e Previsão de Risco de Lixo Espacial</p>', unsafe_allow_html=True)
st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# ABAS PRINCIPAIS
# ══════════════════════════════════════════════════════════════════════════════

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Predição Individual",
    "📁 Análise em Lote",
    "📊 Dashboard",
    "🔬 Interpretabilidade SHAP",
    "⚖️ Comparativo de Modelos",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDIÇÃO INDIVIDUAL
# ══════════════════════════════════════════════════════════════════════════════

with tab1:
    if not arts["ok"]:
        st.error("Modelos não carregados. Execute o notebook 02 primeiro.")
        st.stop()

    st.markdown('<p class="section-header">Parâmetros do Objeto Orbital</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**📡 Elementos Orbitais**")
        altitude_km   = st.slider("Altitude (km)", 160.0, 40000.0, 550.0, 10.0)
        inclination   = st.slider("Inclinação (°)", 0.0, 180.0, 53.0, 0.5)
        eccentricity  = st.slider("Excentricidade", 0.0, 0.99, 0.001, 0.001, format="%.4f")
        orbital_region= st.selectbox("Região Orbital", ["LEO", "MEO", "GEO", "HEO"])
        object_type   = st.selectbox("Tipo de Objeto", ["DEB", "R/B", "PAYLOAD_DEFUNCT"])

    with col2:
        st.markdown("**📏 Características Físicas**")
        object_size_m = st.slider("Tamanho (m)", 0.01, 10.0, 0.5, 0.01)
        object_mass_kg= st.slider("Massa (kg)", 0.1, 10000.0, 100.0, 0.5)
        rcs_m2        = st.slider("RCS (m²)", 0.001, 50.0, 0.3, 0.001, format="%.3f")

    with col3:
        st.markdown("**⚠️ Fatores de Risco**")
        dist_sat      = st.slider("Dist. para Sat. Ativos (km)", 0.1, 2000.0, 50.0, 0.5)
        density       = st.slider("Densidade Orbital (obj/100km³)", 0.0, 20.0, 1.0, 0.1)
        crit_events   = st.slider("Eventos Críticos (5 anos)", 0, 30, 2)
        frag_count    = st.slider("Fragmentos Próximos", 0, 500, 50)

    # Derivações automáticas
    sma          = R_EARTH + altitude_km
    velocity_km  = np.sqrt(MU_EARTH / sma)
    period_min   = 2 * np.pi * np.sqrt(sma**3 / MU_EARTH) / 60
    bstar        = 1e-4 if altitude_km < 600 else 1e-6
    coll_prob    = float(np.clip(
        0.30*(1/(dist_sat+1)) + 0.25*min(density/10,1) +
        0.20*min(object_size_m/5,1) + 0.15*min(velocity_km/10,1) +
        0.10*min(crit_events/20,1), 0, 1))

    input_dict = {
        "altitude_km"               : altitude_km,
        "orbital_velocity_km_s"     : velocity_km,
        "inclination_deg"           : inclination,
        "eccentricity"              : eccentricity,
        "period_min"                : period_min,
        "bstar_drag"                : bstar,
        "object_size_m"             : object_size_m,
        "object_mass_kg"            : object_mass_kg,
        "rcs_m2"                    : rcs_m2,
        "distance_to_active_sat_km" : dist_sat,
        "object_density_per_100km3" : density,
        "critical_events_5y"        : crit_events,
        "fragment_count_nearby"     : frag_count,
        "collision_probability"     : coll_prob,
        "orbital_region"            : orbital_region,
        "object_type"               : object_type,
    }

    st.markdown("---")

    if st.button("🚀 Classificar Objeto Orbital", type="primary", use_container_width=True):
        with st.spinner("Analisando objeto orbital…"):
            all_preds, X_sc = predict_risk(input_dict, arts)

        # Resultado do melhor modelo
        best_mname = arts["meta"]["best_model"]
        best_pred  = all_preds[best_mname]
        risk_label = best_pred["label"]
        risk_color = CLASS_COLORS[risk_label]
        risk_emoji = CLASS_EMOJIS[risk_label]

        st.markdown("---")
        st.markdown(f'<p class="section-header">🎯 Resultado da Classificação</p>', unsafe_allow_html=True)

        # Card principal
        r1, r2, r3 = st.columns([2, 3, 2])
        with r2:
            st.markdown(f"""
            <div style="text-align:center; padding:30px; border-radius:16px;
                        background:linear-gradient(135deg,{risk_color}22,{risk_color}44);
                        border:2px solid {risk_color}; margin:10px 0;">
              <div style="font-size:3rem">{risk_emoji}</div>
              <div style="font-size:2rem; font-weight:700; color:{risk_color}; margin:8px 0">
                {risk_label}
              </div>
              <div style="color:#7f8c8d; font-size:0.9rem">Nível de Risco Orbital</div>
              <div style="margin-top:12px; font-size:0.95rem; color:#2c3e50">
                Probabilidade de colisão estimada: <strong>{coll_prob:.1%}</strong>
              </div>
            </div>
            """, unsafe_allow_html=True)

        # Métricas derivadas
        st.markdown("**Parâmetros calculados automaticamente:**")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Velocidade orbital", f"{velocity_km:.2f} km/s")
        m2.metric("Período orbital",    f"{period_min:.1f} min")
        m3.metric("P(colisão) est.",    f"{coll_prob:.3f}")
        m4.metric("Energia cinética",
                  f"{0.5*object_mass_kg*(velocity_km*1000)**2/1e12:.4f} TJ")

        # Probabilidades por classe
        st.markdown("**Probabilidades por classe de risco (melhor modelo):**")
        proba_df = pd.DataFrame(
            list(best_pred["proba"].items()), columns=["Classe", "Probabilidade"]
        ).set_index("Classe").reindex(CLASSES)

        fig_proba = go.Figure(go.Bar(
            x=CLASSES,
            y=[proba_df.loc[c, "Probabilidade"] for c in CLASSES],
            marker_color=[CLASS_COLORS[c] for c in CLASSES],
            text=[f"{proba_df.loc[c,'Probabilidade']:.1%}" for c in CLASSES],
            textposition="outside",
        ))
        fig_proba.update_layout(
            height=300, margin=dict(t=20, b=10),
            yaxis=dict(range=[0, 1.1], title="Probabilidade"),
            xaxis_title="Classe de Risco",
            plot_bgcolor="white", paper_bgcolor="white",
        )
        st.plotly_chart(fig_proba, use_container_width=True)

        # Consenso dos modelos
        st.markdown("**Consenso entre os 3 modelos:**")
        mc1, mc2, mc3 = st.columns(3)
        for col_m, (mname, mpred) in zip([mc1, mc2, mc3], all_preds.items()):
            lbl = mpred["label"]
            col_m.markdown(f"""
            <div style="text-align:center; padding:12px; border-radius:10px;
                        background:{CLASS_COLORS[lbl]}22; border:1px solid {CLASS_COLORS[lbl]}">
              <div style="font-size:1.4rem">{CLASS_EMOJIS[lbl]}</div>
              <div style="font-weight:600; color:{CLASS_COLORS[lbl]}">{lbl}</div>
              <div style="font-size:0.8rem; color:#7f8c8d">{mname}</div>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — ANÁLISE EM LOTE
# ══════════════════════════════════════════════════════════════════════════════

with tab2:
    st.markdown('<p class="section-header">📁 Classificação em Lote via CSV</p>', unsafe_allow_html=True)

    st.info("""
**Formato esperado do CSV:** deve conter as colunas abaixo (nomes exatos):
`altitude_km`, `orbital_velocity_km_s`, `inclination_deg`, `eccentricity`,
`period_min`, `bstar_drag`, `object_size_m`, `object_mass_kg`, `rcs_m2`,
`distance_to_active_sat_km`, `object_density_per_100km3`, `critical_events_5y`,
`fragment_count_nearby`, `collision_probability`, `orbital_region`, `object_type`
""")

    col_dl, _ = st.columns([1, 3])
    with col_dl:
        if df is not None:
            sample = df.drop(columns=["risk_level","data_source"], errors="ignore").head(5)
            st.download_button(
                "⬇️ Baixar CSV de exemplo",
                data=sample.to_csv(index=False),
                file_name="exemplo_input.csv",
                mime="text/csv",
            )

    uploaded = st.file_uploader("Faça upload do CSV:", type=["csv"])

    if uploaded:
        with st.spinner("Processando…"):
            try:
                up_df = pd.read_csv(uploaded)
                st.success(f"✅ {len(up_df)} objetos carregados ({up_df.shape[1]} colunas)")
                st.dataframe(up_df.head(5), use_container_width=True)

                features  = arts["features"]
                scaler    = arts["scaler"]
                le_t      = arts["le_target"]
                model     = arts["best_model"]

                preds_list = []
                for _, row in up_df.iterrows():
                    X = engineer_features(row.to_dict(), features)
                    X_sc = scaler.transform(X)
                    pred  = model.predict(X_sc)[0]
                    proba = model.predict_proba(X_sc)[0]
                    label = le_t.inverse_transform([pred])[0]
                    preds_list.append({
                        "risk_level"         : label,
                        "prob_LOW"           : float(proba[le_t.transform(["LOW"])[0]]),
                        "prob_MEDIUM"        : float(proba[le_t.transform(["MEDIUM"])[0]]),
                        "prob_HIGH"          : float(proba[le_t.transform(["HIGH"])[0]]),
                        "prob_CRITICAL"      : float(proba[le_t.transform(["CRITICAL"])[0]]),
                    })

                result_df = pd.concat(
                    [up_df.reset_index(drop=True),
                     pd.DataFrame(preds_list)], axis=1
                )

                # Estatísticas
                st.markdown("---")
                st.markdown("**Distribuição dos resultados:**")
                risk_counts = result_df["risk_level"].value_counts().reindex(CLASSES, fill_value=0)
                fig_lote = go.Figure(go.Bar(
                    x=risk_counts.index,
                    y=risk_counts.values,
                    marker_color=[CLASS_COLORS[c] for c in risk_counts.index],
                    text=risk_counts.values, textposition="outside",
                ))
                fig_lote.update_layout(height=300, margin=dict(t=10,b=10),
                                        plot_bgcolor="white", paper_bgcolor="white")
                st.plotly_chart(fig_lote, use_container_width=True)

                st.dataframe(result_df, use_container_width=True, height=300)

                st.download_button(
                    "⬇️ Baixar resultado classificado",
                    data=result_df.to_csv(index=False),
                    file_name="resultado_classificacao.csv",
                    mime="text/csv",
                )
            except Exception as e:
                st.error(f"Erro ao processar CSV: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

with tab3:
    if df is None:
        st.warning("Dataset não encontrado. Execute o notebook 01 primeiro.")
    else:
        st.markdown('<p class="section-header">📊 Dashboard do Dataset</p>', unsafe_allow_html=True)

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Total de Objetos",  f"{len(df):,}")
        d2.metric("Objetos CRITICAL",  f"{(df['risk_level']=='CRITICAL').sum():,}")
        d3.metric("Objetos HIGH",      f"{(df['risk_level']=='HIGH').sum():,}")
        d4.metric("Altitude Média",    f"{df['altitude_km'].mean():.0f} km")

        st.markdown("---")
        c1, c2 = st.columns(2)

        with c1:
            fig_pie = px.pie(
                df, names="risk_level", color="risk_level",
                color_discrete_map=CLASS_COLORS,
                title="Distribuição de Risco",
                hole=0.4,
            )
            fig_pie.update_layout(height=350, margin=dict(t=40,b=0))
            st.plotly_chart(fig_pie, use_container_width=True)

        with c2:
            fig_box = px.box(
                df, x="risk_level", y="altitude_km",
                color="risk_level", color_discrete_map=CLASS_COLORS,
                title="Altitude por Nível de Risco",
                category_orders={"risk_level": CLASSES},
            )
            fig_box.update_layout(height=350, margin=dict(t=40,b=0),
                                   plot_bgcolor="white", showlegend=False)
            st.plotly_chart(fig_box, use_container_width=True)

        c3, c4 = st.columns(2)

        with c3:
            fig_sc = px.scatter(
                df.sample(min(800, len(df))),
                x="distance_to_active_sat_km",
                y="object_density_per_100km3",
                color="risk_level",
                color_discrete_map=CLASS_COLORS,
                title="Distância × Densidade Orbital",
                size="object_size_m",
                size_max=14,
                opacity=0.6,
                category_orders={"risk_level": CLASSES},
            )
            fig_sc.update_layout(height=350, plot_bgcolor="white")
            st.plotly_chart(fig_sc, use_container_width=True)

        with c4:
            fig_bar2 = px.histogram(
                df, x="orbital_region", color="risk_level",
                color_discrete_map=CLASS_COLORS,
                title="Objetos por Região Orbital",
                barmode="stack",
                category_orders={"risk_level": CLASSES, "orbital_region": ["LEO","MEO","GEO","HEO"]},
            )
            fig_bar2.update_layout(height=350, plot_bgcolor="white")
            st.plotly_chart(fig_bar2, use_container_width=True)

        st.markdown("**Estatísticas descritivas do dataset:**")
        num_cols = ["altitude_km","orbital_velocity_km_s","distance_to_active_sat_km",
                    "object_density_per_100km3","critical_events_5y","collision_probability"]
        st.dataframe(df[num_cols].describe().round(3), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — SHAP
# ══════════════════════════════════════════════════════════════════════════════

with tab4:
    st.markdown('<p class="section-header">🔬 Interpretabilidade com SHAP</p>', unsafe_allow_html=True)

    st.markdown("""
O método **SHAP (SHapley Additive exPlanations)** atribui a cada feature
um valor que representa sua contribuição para a predição de um objeto específico,
baseado na teoria dos jogos cooperativos.
""")

    report_imgs = {
        "Importância Global (Bar)"        : "05_shap_summary_bar.png",
        "Distribuição de Valores (Classe CRITICAL)" : "05_shap_summary_dot.png",
        "Waterfall — Objeto de Maior Risco": "06_shap_waterfall.png",
        "Dependence Plots (Top 2 Features)": "07_shap_dependence.png",
    }

    selected_plot = st.selectbox("Selecione o gráfico SHAP:", list(report_imgs.keys()))
    img_path = os.path.join(REPORT_DIR, report_imgs[selected_plot])

    if os.path.exists(img_path):
        st.image(img_path, use_container_width=True)
    else:
        st.warning(f"Imagem não encontrada: {img_path}\nExecute o notebook 02 para gerar os relatórios.")

    # Tabela de importância SHAP
    shap_csv = os.path.join(REPORT_DIR, "shap_importance.csv")
    if os.path.exists(shap_csv):
        st.markdown("**SHAP Feature Importance (tabela):**")
        shap_imp = pd.read_csv(shap_csv)
        fig_shap_bar = go.Figure(go.Bar(
            x=shap_imp["mean_abs_shap"],
            y=shap_imp["feature"],
            orientation="h",
            marker_color=px.colors.sequential.RdBu[::-1][:len(shap_imp)],
        ))
        fig_shap_bar.update_layout(
            height=420, margin=dict(l=20, r=20, t=20, b=20),
            xaxis_title="Mean |SHAP value|",
            yaxis=dict(autorange="reversed"),
            plot_bgcolor="white", paper_bgcolor="white",
        )
        st.plotly_chart(fig_shap_bar, use_container_width=True)

    st.markdown("""
**Interpretação das principais features:**

| Feature | Impacto | Descrição |
|---------|---------|-----------|
| `collision_probability` | ⬆️ Alto | Quanto maior, maior o risco (feature derivada) |
| `proximity_score` | ⬆️ Alto | Combina distância e densidade — detecta regiões congestionadas |
| `congestion_index` | ⬆️ Médio | Índice de Kessler regional (fragmentos × densidade / distância) |
| `distance_to_active_sat_km` | ⬇️ Inverso | Menor distância = maior risco de colisão |
| `critical_events_5y` | ⬆️ Médio | Histórico de conjunções críticas no período |
| `object_size_m` | ⬆️ Baixo | Objetos maiores geram mais debris em caso de colisão |
""")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — COMPARATIVO DE MODELOS
# ══════════════════════════════════════════════════════════════════════════════

with tab5:
    st.markdown('<p class="section-header">⚖️ Comparativo de Desempenho</p>', unsafe_allow_html=True)

    comp_csv = os.path.join(REPORT_DIR, "model_comparison.csv")
    if os.path.exists(comp_csv):
        comp_df = pd.read_csv(comp_csv, index_col=0)

        # Gráfico radar
        metrics_radar = ["test_acc", "test_f1", "test_auc", "cv_acc_mean"]
        labels_radar  = ["Test Accuracy", "F1-Macro", "ROC-AUC", "CV Accuracy"]
        model_colors  = {"GradientBoosting": "#3498db",
                         "ExtraTrees"      : "#2ecc71",
                         "RandomForest"    : "#e74c3c"}

        fig_radar = go.Figure()
        for mname in comp_df.index:
            vals = [comp_df.loc[mname, m] for m in metrics_radar]
            fig_radar.add_trace(go.Scatterpolar(
                r=vals + [vals[0]],
                theta=labels_radar + [labels_radar[0]],
                fill="toself",
                name=mname,
                line_color=model_colors.get(mname, "#999"),
                opacity=0.6,
            ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(range=[0.8, 1.0])),
            height=420, title="Radar de Desempenho",
            legend=dict(orientation="h", yanchor="bottom", y=-0.2),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        # Tabela detalhada
        st.markdown("**Métricas detalhadas:**")
        display_df = comp_df[["test_acc","test_f1","test_prec","test_rec",
                               "test_auc","cv_acc_mean","cv_f1_mean"]].copy()
        display_df.columns = ["Accuracy","F1-Macro","Precision","Recall",
                               "ROC-AUC","CV Accuracy","CV F1"]
        st.dataframe(display_df.style.highlight_max(color="#d5f5e3")
                                      .format("{:.4f}"),
                     use_container_width=True)

        # Imagens de relatório
        st.markdown("---")
        img_comp = os.path.join(REPORT_DIR, "02_model_comparison.png")
        img_cv   = os.path.join(REPORT_DIR, "04_cv_boxplot.png")
        img_cm   = os.path.join(REPORT_DIR, "03_confusion_matrices.png")

        if os.path.exists(img_comp):
            st.image(img_comp, caption="Comparativo de Métricas", use_container_width=True)
        if os.path.exists(img_cv):
            st.image(img_cv, caption="Cross-Validation (k=5) — F1-Macro", use_container_width=True)
        if os.path.exists(img_cm):
            st.image(img_cm, caption="Matrizes de Confusão — Conjunto de Teste", use_container_width=True)

        # Destaque do vencedor
        best_name = comp_df["test_f1"].idxmax()
        st.success(f"🏆 **Melhor modelo:** {best_name} — F1-Macro: {comp_df.loc[best_name,'test_f1']:.4f} | ROC-AUC: {comp_df.loc[best_name,'test_auc']:.4f}")

    else:
        st.warning("Execute o notebook 02_pipeline_ml.py para gerar as métricas de comparação.")
        comp_imgs = os.path.join(REPORT_DIR, "02_model_comparison.png")
        if os.path.exists(comp_imgs):
            st.image(comp_imgs, use_container_width=True)
