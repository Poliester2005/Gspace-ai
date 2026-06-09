#!/usr/bin/env python3
"""
================================================================================
ORBITAL GUARDIAN AI — Notebook 2: Pipeline de ML
================================================================================
Etapas deste notebook:
  1. Carregamento e EDA do dataset
  2. Pré-processamento (nulos, outliers, encoding, scaling)
  3. Engenharia de atributos (features derivadas, seleção)
  4. Treinamento: GradientBoosting, ExtraTrees, RandomForest
  5. Validação e comparação (accuracy, F1, ROC-AUC, matriz de confusão)
  6. Análise SHAP (summary, waterfall, dependence)
  7. Serialização do melhor modelo para /models/
================================================================================
"""

# ── Imports ──────────────────────────────────────────────────────────────────
import os, warnings, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
import shap

from sklearn.model_selection   import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing     import StandardScaler, LabelEncoder, label_binarize
from sklearn.pipeline          import Pipeline
from sklearn.feature_selection import SelectFromModel, RFECV
from sklearn.ensemble          import (GradientBoostingClassifier,
                                        ExtraTreesClassifier,
                                        RandomForestClassifier)
from sklearn.metrics           import (accuracy_score, f1_score, precision_score,
                                        recall_score, roc_auc_score,
                                        confusion_matrix, classification_report,
                                        ConfusionMatrixDisplay)
from sklearn.impute             import SimpleImputer

warnings.filterwarnings("ignore")
np.random.seed(42)

# ── Caminhos ──────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATA_PATH    = os.path.join(BASE_DIR, "..", "data", "debris_dataset.csv")
MODEL_DIR    = os.path.join(BASE_DIR, "..", "models")
REPORT_DIR   = os.path.join(BASE_DIR, "..", "reports")

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

CLASSES = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

print("=" * 70)
print("  ORBITAL GUARDIAN AI — Pipeline de Machine Learning")
print("=" * 70)


# ══════════════════════════════════════════════════════════════════════════════
# 1. CARREGAMENTO E EDA
# ══════════════════════════════════════════════════════════════════════════════

print("\n╔══ [1/7] Carregamento e Análise Exploratória ═══════════════════════╗")

df = pd.read_csv(DATA_PATH)
print(f"\n  Shape inicial  : {df.shape}")
print(f"  Colunas        : {list(df.columns)}")
print(f"\n  Nulos por coluna:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
print(f"\n  Distribuição da variável alvo:")
print(df["risk_level"].value_counts())

# Estatísticas descritivas
desc = df.describe().round(3)
desc.to_csv(os.path.join(REPORT_DIR, "eda_describe.csv"))

# ── Figura 1: Distribuição das classes ───────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Orbital Guardian AI — Análise Exploratória", fontsize=13, y=1.02)

counts = df["risk_level"].value_counts().reindex(CLASSES)
colors = ["#2ecc71","#f39c12","#e74c3c","#8e44ad"]
axes[0].bar(CLASSES, counts, color=colors, edgecolor="white", linewidth=0.5)
axes[0].set_title("Distribuição das Classes de Risco")
axes[0].set_ylabel("Quantidade")
for i, v in enumerate(counts):
    axes[0].text(i, v + 5, f"{v:,}", ha="center", fontsize=10)

axes[1].hist(df["altitude_km"], bins=60, color="#3498db", edgecolor="white", alpha=0.8)
axes[1].set_title("Distribuição de Altitude (km)")
axes[1].set_xlabel("Altitude (km)")
axes[1].set_ylabel("Frequência")

axes[2].scatter(df["altitude_km"], df["distance_to_active_sat_km"],
                c=[CLASSES.index(r) if r in CLASSES else 0 for r in df["risk_level"]],
                cmap="RdYlGn_r", alpha=0.4, s=8)
axes[2].set_title("Altitude × Distância para Sat. Ativos")
axes[2].set_xlabel("Altitude (km)")
axes[2].set_ylabel("Distância (km)")

plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "01_eda.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ EDA salva: reports/01_eda.png")


# ══════════════════════════════════════════════════════════════════════════════
# 2. PRÉ-PROCESSAMENTO
# ══════════════════════════════════════════════════════════════════════════════

print("\n╔══ [2/7] Pré-processamento ══════════════════════════════════════════╗")

df_proc = df.copy()

# ── 2.1 Drop colunas não-preditivas ──────────────────────────────────────────
drop_cols = ["object_id", "data_source"]
df_proc = df_proc.drop(columns=[c for c in drop_cols if c in df_proc.columns])

# ── 2.2 Encoding de variáveis categóricas ────────────────────────────────────
cat_cols = ["object_type", "orbital_region"]
le_dict  = {}
for col in cat_cols:
    if col in df_proc.columns:
        na_count = df_proc[col].isna().sum()
        if na_count > 0:
            print(f"  ⚠️ {na_count} valores nulos em '{col}' serão tratados como 'MISSING'")
            df_proc[col] = df_proc[col].fillna("MISSING")
        le = LabelEncoder()
        df_proc[col] = le.fit_transform(df_proc[col].astype(str))
        le_dict[col] = le
        print(f"  ✓ LabelEncoder '{col}': {dict(zip(le.classes_, le.transform(le.classes_)))}")

# ── 2.3 Target encoding ───────────────────────────────────────────────────────
missing_target = df_proc["risk_level"].isna()
if missing_target.any():
    print(f"  ⚠️ {missing_target.sum()} registros com 'risk_level' ausente serão removidos antes do encoding")
    df_proc = df_proc.loc[~missing_target].reset_index(drop=True)

invalid_targets = set(df_proc["risk_level"].dropna().unique()) - set(CLASSES)
if invalid_targets:
    raise ValueError(f"risk_level contém valores desconhecidos: {sorted(invalid_targets)}")

le_target = LabelEncoder()
le_target.fit(CLASSES)
df_proc["risk_level"] = le_target.transform(df_proc["risk_level"].astype(str))
print(f"  ✓ Classes: {dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))}")

# ── 2.4 Tratamento de outliers (IQR cap) ─────────────────────────────────────
numeric_cols = df_proc.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [c for c in numeric_cols if c != "risk_level"]

outlier_report = {}
for col in numeric_cols:
    Q1  = df_proc[col].quantile(0.01)
    Q99 = df_proc[col].quantile(0.99)
    n_out = ((df_proc[col] < Q1) | (df_proc[col] > Q99)).sum()
    df_proc[col] = df_proc[col].clip(Q1, Q99)
    outlier_report[col] = int(n_out)

print(f"\n  Outliers tratados (cap 1%-99%):")
for col, n in sorted(outlier_report.items(), key=lambda x: -x[1])[:5]:
    print(f"    {col:<38}: {n:>4} registros")

# ── 2.5 Imputação de nulos ────────────────────────────────────────────────────
imputer = SimpleImputer(strategy="median")
df_proc[numeric_cols] = imputer.fit_transform(df_proc[numeric_cols])
print(f"\n  Nulos após imputação: {df_proc.isnull().sum().sum()}")


# ══════════════════════════════════════════════════════════════════════════════
# 3. ENGENHARIA DE ATRIBUTOS
# ══════════════════════════════════════════════════════════════════════════════

print("\n╔══ [3/7] Engenharia de Atributos ═══════════════════════════════════╗")

# ── Features derivadas ────────────────────────────────────────────────────────

# 3.1 Índice de congestionamento orbital
df_proc["congestion_index"] = (
    df_proc["object_density_per_100km3"] * df_proc["fragment_count_nearby"]
) / (df_proc["distance_to_active_sat_km"] + 1)

# 3.2 Energia cinética potencial de impacto (J) ~ 0.5 * m * v²
df_proc["kinetic_energy_tj"] = (
    0.5 * df_proc["object_mass_kg"] *
    (df_proc["orbital_velocity_km_s"] * 1000) ** 2
) / 1e12   # em terajoules

# 3.3 Ratio velocidade / altitude (quanto mais veloz e mais baixo, mais perigoso)
df_proc["velocity_altitude_ratio"] = (
    df_proc["orbital_velocity_km_s"] /
    (df_proc["altitude_km"] / 1000 + 1)
)

# 3.4 Score de proximidade ponderado
df_proc["proximity_score"] = (
    (1 / (df_proc["distance_to_active_sat_km"] + 0.1)) *
    df_proc["object_density_per_100km3"]
)

# 3.5 Risco histórico normalizado
df_proc["historical_risk"] = (
    df_proc["critical_events_5y"] /
    (df_proc["period_min"] / 100 + 1)
)

# 3.6 Índice de Kessler (fator de cascata)
df_proc["kessler_index"] = (
    df_proc["fragment_count_nearby"] *
    df_proc["object_density_per_100km3"] *
    df_proc["object_size_m"]
)

new_features = [
    "congestion_index", "kinetic_energy_tj", "velocity_altitude_ratio",
    "proximity_score", "historical_risk", "kessler_index"
]
print(f"  ✓ {len(new_features)} features criadas: {new_features}")

# ── 3.7 Correlação com target ─────────────────────────────────────────────────
X_raw = df_proc.drop(columns=["risk_level"])
y     = df_proc["risk_level"]

corr_with_target = X_raw.corrwith(y).abs().sort_values(ascending=False)
print(f"\n  Top 10 features por correlação com risk_level:")
for feat, corr in corr_with_target.head(10).items():
    bar = "█" * int(corr * 30)
    print(f"    {feat:<38}: {corr:.4f} {bar}")

# ── 3.8 Seleção de features (ExtraTrees como proxy rápido) ────────────────────
et_selector = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)
et_selector.fit(X_raw, y)

importances = pd.Series(et_selector.feature_importances_, index=X_raw.columns)
top_features = importances.nlargest(15).index.tolist()

print(f"\n  Top 15 features selecionadas por importância:")
for f in top_features:
    imp = importances[f]
    bar = "█" * int(imp * 100)
    print(f"    {f:<38}: {imp:.4f} {bar}")

# Usa as top features
X = X_raw[top_features]
print(f"\n  ✓ Shape final do dataset: X={X.shape}, y={y.shape}")

# Salva feature list
joblib.dump(top_features, os.path.join(MODEL_DIR, "feature_list.pkl"))
joblib.dump(le_dict,      os.path.join(MODEL_DIR, "label_encoders.pkl"))
joblib.dump(le_target,    os.path.join(MODEL_DIR, "label_encoder_target.pkl"))
joblib.dump(imputer,      os.path.join(MODEL_DIR, "imputer.pkl"))


# ══════════════════════════════════════════════════════════════════════════════
# 4. TREINAMENTO
# ══════════════════════════════════════════════════════════════════════════════

print("\n╔══ [4/7] Treinamento dos Modelos ═══════════════════════════════════╗")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\n  Treino: {X_train.shape[0]} | Teste: {X_test.shape[0]}")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

# ── Definição dos modelos ─────────────────────────────────────────────────────
models = {
    "GradientBoosting": GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.08, max_depth=4,
        subsample=0.85, min_samples_split=10,
        random_state=42
    ),
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=200, max_depth=None, min_samples_split=5,
        class_weight="balanced", n_jobs=-1, random_state=42
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=200, max_depth=15, min_samples_split=5,
        class_weight="balanced", n_jobs=-1, random_state=42
    ),
}

cv        = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results   = {}
trained   = {}

for name, model in models.items():
    print(f"\n  ▸ Treinando {name}...")

    # Cross-validation
    cv_res = cross_validate(
        model, X_train_sc, y_train, cv=cv,
        scoring=["accuracy", "f1_macro", "roc_auc_ovr"],
        return_train_score=True, n_jobs=-1
    )

    # Treino final no conjunto completo de treino
    model.fit(X_train_sc, y_train)
    trained[name] = model

    # Métricas no teste
    y_pred  = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)
    y_bin   = label_binarize(y_test, classes=[0, 1, 2, 3])

    acc    = accuracy_score(y_test, y_pred)
    f1     = f1_score(y_test, y_pred, average="macro", zero_division=0)
    prec   = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec    = recall_score(y_test, y_pred, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr")
    except Exception:
        auc = 0.0

    results[name] = {
        "cv_acc_mean"  : cv_res["test_accuracy"].mean(),
        "cv_acc_std"   : cv_res["test_accuracy"].std(),
        "cv_f1_mean"   : cv_res["test_f1_macro"].mean(),
        "cv_f1_std"    : cv_res["test_f1_macro"].std(),
        "test_acc"     : acc,
        "test_f1"      : f1,
        "test_prec"    : prec,
        "test_rec"     : rec,
        "test_auc"     : auc,
    }

    print(f"    CV Accuracy : {cv_res['test_accuracy'].mean():.4f} ± {cv_res['test_accuracy'].std():.4f}")
    print(f"    CV F1-macro : {cv_res['test_f1_macro'].mean():.4f} ± {cv_res['test_f1_macro'].std():.4f}")
    print(f"    Test Acc    : {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")
    print(f"    Relatório completo:\n{classification_report(y_test, y_pred, target_names=CLASSES, zero_division=0)}")

    # Salva o modelo
    joblib.dump(model, os.path.join(MODEL_DIR, f"{name.lower()}.pkl"))


# ══════════════════════════════════════════════════════════════════════════════
# 5. COMPARAÇÃO E SELEÇÃO DO MELHOR MODELO
# ══════════════════════════════════════════════════════════════════════════════

print("\n╔══ [5/7] Comparação de Modelos ═════════════════════════════════════╗")

results_df = pd.DataFrame(results).T
results_df.to_csv(os.path.join(REPORT_DIR, "model_comparison.csv"))
print(f"\n{results_df[['test_acc','test_f1','test_auc','cv_acc_mean']].round(4).to_string()}")

best_name  = results_df["test_f1"].idxmax()
best_model = trained[best_name]
print(f"\n  ★ MELHOR MODELO: {best_name} (F1-macro = {results[best_name]['test_f1']:.4f})")
joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))

# ── Figura 2: Comparativo de métricas ────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Comparativo de Desempenho dos Modelos", fontsize=13)

metrics_plot = ["test_acc", "test_f1", "test_auc"]
labels_plot  = ["Accuracy", "F1-Macro", "ROC-AUC"]
model_names  = list(results.keys())
colors_m     = ["#3498db", "#2ecc71", "#e74c3c"]

for ax, metric, label in zip(axes, metrics_plot, labels_plot):
    vals = [results[m][metric] for m in model_names]
    bars = ax.bar(model_names, vals, color=colors_m, edgecolor="white")
    ax.set_title(label)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(label)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.01,
                f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")
    ax.tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "02_model_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Gráfico salvo: reports/02_model_comparison.png")

# ── Figura 3: Matrizes de confusão ────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Matrizes de Confusão — Conjunto de Teste", fontsize=13)

for ax, (name, model) in zip(axes, trained.items()):
    y_pred = model.predict(X_test_sc)
    cm     = confusion_matrix(y_test, y_pred)
    disp   = ConfusionMatrixDisplay(cm, display_labels=CLASSES)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name)

plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "03_confusion_matrices.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Matrizes salvas: reports/03_confusion_matrices.png")

# ── Figura 4: CV Boxplot ──────────────────────────────────────────────────────
cv_data = {}
for name, model in models.items():
    cv_res = cross_validate(model, X_train_sc, y_train, cv=cv,
                            scoring=["f1_macro"], n_jobs=-1)
    cv_data[name] = cv_res["test_f1_macro"]

fig, ax = plt.subplots(figsize=(8, 5))
ax.boxplot([cv_data[n] for n in model_names], labels=model_names, patch_artist=True,
           boxprops=dict(facecolor="#3498db", alpha=0.6),
           medianprops=dict(color="red", linewidth=2))
ax.set_title("Cross-Validation F1-Macro (k=5)")
ax.set_ylabel("F1-Macro")
ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "04_cv_boxplot.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ CV boxplot salvo: reports/04_cv_boxplot.png")


# ══════════════════════════════════════════════════════════════════════════════
# 6. ANÁLISE SHAP
# ══════════════════════════════════════════════════════════════════════════════

print("\n╔══ [6/7] Interpretabilidade com SHAP ═══════════════════════════════╗")

# SHAP TreeExplainer (suporte nativo a todos os modelos de árvore)
explainer   = shap.TreeExplainer(best_model)
X_test_df   = pd.DataFrame(X_test_sc, columns=top_features)
shap_values = explainer.shap_values(X_test_df)

# shap 0.52 com RF multiclasse retorna ndarray (n_samples, n_features, n_classes)
# ou lista [classe_0, …]; normalizamos tudo para ndarray 3D
if isinstance(shap_values, list):
    # lista de (n_samples, n_features) → empilha → (n_samples, n_features, n_classes)
    shap_3d = np.stack(shap_values, axis=2)
else:
    shap_3d = shap_values  # já é (n_samples, n_features, n_classes)

# classe CRITICAL = índice que o LabelEncoder atribuiu a "CRITICAL"
crit_idx  = int(np.where(le_target.classes_ == "CRITICAL")[0][0])
sv_critical = shap_3d[:, :, crit_idx]              # (n_samples, n_features)
sv_all_abs  = np.abs(shap_3d).mean(axis=2)         # média sobre classes → (n_samples, n_features)

print("  ✓ SHAP values calculados  — shape 3D:", shap_3d.shape)

# ── Figura 5: Summary Bar Plot (manual com matplotlib) ────────────────────────
mean_abs_shap = sv_all_abs.mean(axis=0)            # (n_features,)
feat_imp_shap = pd.Series(mean_abs_shap, index=top_features).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 7))
colors_shap = plt.cm.RdYlGn_r(np.linspace(0.2, 0.9, len(feat_imp_shap)))
feat_imp_shap.plot(kind="barh", ax=ax, color=colors_shap, edgecolor="white")
ax.set_title(f"SHAP — Importância Média Global das Features\n({best_name})", fontsize=12)
ax.set_xlabel("Mean |SHAP value|")
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "05_shap_summary_bar.png"), dpi=150, bbox_inches="tight")
plt.close()

# ── Figura 5b: Summary dot plot para a classe CRITICAL ────────────────────────
fig, ax = plt.subplots(figsize=(10, 7))
# Ordena por importância média
order = np.argsort(np.abs(sv_critical).mean(axis=0))[::-1][:12]
for i, feat_idx in enumerate(reversed(order)):
    sv_col = sv_critical[:, feat_idx]
    feat_vals = X_test_df.iloc[:, feat_idx].values
    # normaliza cor pela magnitude da feature
    norm_vals = (feat_vals - feat_vals.min()) / (feat_vals.max() - feat_vals.min() + 1e-9)
    ax.scatter(sv_col, [i] * len(sv_col), c=norm_vals,
               cmap="RdYlGn_r", alpha=0.4, s=12)

feat_labels = [top_features[j] for j in reversed(order)]
ax.set_yticks(range(len(feat_labels)))
ax.set_yticklabels(feat_labels, fontsize=9)
ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
ax.set_title(f"SHAP — Distribuição de Valores (Classe CRITICAL)\n({best_name})", fontsize=12)
ax.set_xlabel("SHAP value")
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "05_shap_summary_dot.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Summary plots salvos: reports/05_shap_summary_*.png")

# ── Figura 6: Waterfall plot manual ───────────────────────────────────────────
idx_critical = int(np.argmax(np.abs(sv_critical).sum(axis=1)))
sv_sample    = sv_critical[idx_critical]
base_val     = explainer.expected_value
if isinstance(base_val, (list, np.ndarray)):
    base_val = float(base_val[min(3, len(base_val)-1)])

# Top 10 features por magnitude SHAP neste objeto
top_idx  = np.argsort(np.abs(sv_sample))[::-1][:10]
top_sv   = sv_sample[top_idx]
top_feat = [top_features[i] for i in top_idx]

fig, ax = plt.subplots(figsize=(10, 6))
colors_wf = ["#e74c3c" if v > 0 else "#2ecc71" for v in top_sv]
ax.barh(range(len(top_sv)), top_sv[::-1], color=colors_wf[::-1], edgecolor="white")
ax.set_yticks(range(len(top_sv)))
ax.set_yticklabels(top_feat[::-1], fontsize=9)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title(f"SHAP Waterfall — Objeto de Maior Risco (idx={idx_critical})\n(Vermelho = aumenta risco, Verde = reduz)", fontsize=11)
ax.set_xlabel("SHAP value")
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "06_shap_waterfall.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Waterfall plot salvo: reports/06_shap_waterfall.png")

# ── Figura 7: Dependence plots (top 2 features) ────────────────────────────────
top2 = importances[top_features].nlargest(2).index.tolist()
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("SHAP Dependence Plots — Top 2 Features", fontsize=12)

for ax, feat in zip(axes, top2):
    if feat in X_test_df.columns:
        feat_idx = top_features.index(feat)
        x_vals   = X_test_df[feat].values
        y_vals   = sv_critical[:, feat_idx]
        sc = ax.scatter(x_vals, y_vals, c=x_vals, cmap="RdYlGn_r", alpha=0.4, s=8)
        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        ax.set_xlabel(feat)
        ax.set_ylabel("SHAP value")
        ax.set_title(feat)
        plt.colorbar(sc, ax=ax, label="Feature value")

plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "07_shap_dependence.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Dependence plots salvos: reports/07_shap_dependence.png")

# SHAP feature importance summary (para o README)
shap_importance = pd.DataFrame({
    "feature": top_features,
    "mean_abs_shap": sv_all_abs.mean(axis=0)
}).sort_values("mean_abs_shap", ascending=False)
shap_importance.to_csv(os.path.join(REPORT_DIR, "shap_importance.csv"), index=False)


# ══════════════════════════════════════════════════════════════════════════════
# 7. SERIALIZAÇÃO E RELATÓRIO FINAL
# ══════════════════════════════════════════════════════════════════════════════

print("\n╔══ [7/7] Serialização e Relatório Final ═════════════════════════════╗")

# Salva metadados do pipeline
pipeline_meta = {
    "best_model"          : best_name,
    "feature_list"        : top_features,
    "classes"             : CLASSES,
    "test_metrics"        : {k: round(v, 4) for k, v in results[best_name].items()},
    "all_model_metrics"   : {
        name: {k: round(v, 4) for k, v in met.items()}
        for name, met in results.items()
    },
    "top_shap_features"   : shap_importance.head(5)["feature"].tolist(),
    "n_train"             : int(X_train.shape[0]),
    "n_test"              : int(X_test.shape[0]),
}
with open(os.path.join(MODEL_DIR, "pipeline_meta.json"), "w") as f:
    json.dump(pipeline_meta, f, indent=2, ensure_ascii=False)

print(f"""
  ┌─────────────────────────────────────────────────────────┐
  │  RESULTADO FINAL DO PIPELINE                            │
  ├─────────────────────────────────────────────────────────┤
  │  Melhor Modelo  : {best_name:<38} │
  │  Test Accuracy  : {results[best_name]['test_acc']:.4f}                                 │
  │  Test F1-Macro  : {results[best_name]['test_f1']:.4f}                                 │
  │  Test ROC-AUC   : {results[best_name]['test_auc']:.4f}                                 │
  ├─────────────────────────────────────────────────────────┤
  │  Arquivos gerados:                                      │
  │    models/best_model.pkl                                │
  │    models/scaler.pkl                                    │
  │    models/feature_list.pkl                              │
  │    models/pipeline_meta.json                            │
  │    reports/01_eda.png                                   │
  │    reports/02_model_comparison.png                      │
  │    reports/03_confusion_matrices.png                    │
  │    reports/04_cv_boxplot.png                            │
  │    reports/05_shap_summary_bar.png                      │
  │    reports/05_shap_summary_dot.png                      │
  │    reports/06_shap_waterfall.png                        │
  │    reports/07_shap_dependence.png                       │
  └─────────────────────────────────────────────────────────┘
""")

print("  Etapa 2 concluída. Execute o Notebook 3 ou a aplicação Streamlit.")
print("=" * 70)
