# 🛸 Orbital Guardian AI

> **Plataforma Inteligente de Monitoramento, Classificação e Previsão de Risco de Lixo Espacial**

[![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit)](https://streamlit.io)
[![CelesTrak](https://img.shields.io/badge/Dados-CelesTrak%20API-0077B5)](https://celestrak.org)
[![ODS 9](https://img.shields.io/badge/ODS-9%20Inovação-orange)](https://sdgs.un.org/goals/goal9)
[![ODS 11](https://img.shields.io/badge/ODS-11%20Cidades-gold)](https://sdgs.un.org/goals/goal11)
[![ODS 13](https://img.shields.io/badge/ODS-13%20Clima-green)](https://sdgs.un.org/goals/goal13)

---

## 📖 Contexto do Problema

O crescimento acelerado da quantidade de satélites em órbita — impulsionado por megaconstelações como Starlink, OneWeb e Kuiper — aumenta significativamente os riscos de colisão no espaço. Segundo dados do **CelesTrak/USSPACECOM**, existem atualmente mais de **31.000 objetos rastreáveis** em órbita, além de estimativas de **mais de 500.000 fragmentos** não rastreáveis.

Esse cenário eleva os riscos operacionais para satélites ativos, prejudica sistemas de comunicação e navegação, e pode desencadear o efeito cascata conhecido como **Síndrome de Kessler**: colisões que geram novos fragmentos, que por sua vez causam mais colisões, tornando algumas órbitas inutilizáveis por décadas.

### Eventos históricos de referência
| Ano  | Evento                                       | Fragmentos gerados |
| ---- | -------------------------------------------- | ------------------ |
| 2007 | Destruição intencional do Fengyun-1C (China) | ~3.500             |
| 2009 | Colisão Cosmos-2251 × Iridium-33             | ~2.000             |
| 2021 | Teste ASAT russo (Cosmos-1408)               | ~1.500             |

### ODS Conectadas
- 🏭 **ODS 9** — Indústria, Inovação e Infraestrutura
- 🌆 **ODS 11** — Cidades e Comunidades Sustentáveis
- 🌡️ **ODS 13** — Ação contra a Mudança Global do Clima

---

## 🎯 Objetivo

Desenvolver um **pipeline completo de Machine Learning** para classificação de risco de detritos espaciais em 4 categorias: `LOW`, `MEDIUM`, `HIGH` e `CRITICAL`, utilizando dados reais da API CelesTrak e engenharia de atributos baseada em física orbital.

---

## �📡 Fonte dos Dados

### API CelesTrak (gratuita, sem autenticação)

**CelesTrak** é uma organização sem fins lucrativos que disponibiliza dados orbitais oficiais do US Space Surveillance Network (USSPACECOM/18 SPCS).

#### Endpoints utilizados

| Endpoint                                                                          | Descrição                           |
| --------------------------------------------------------------------------------- | ----------------------------------- |
| `https://celestrak.org/NORAD/elements/gp.php?GROUP=cosmos-2251-debris&FORMAT=CSV` | Fragmentos da colisão Cosmos-2251   |
| `https://celestrak.org/NORAD/elements/gp.php?GROUP=iridium-33-debris&FORMAT=CSV`  | Fragmentos do Iridium-33            |
| `https://celestrak.org/NORAD/elements/gp.php?GROUP=fengyun-debris&FORMAT=CSV`     | Fragmentos do Fengyun-1C            |
| `https://celestrak.org/satcat/records.php?OBJECT_TYPE=DEB&FORMAT=CSV`             | Catálogo SATCAT (todos os detritos) |

#### Campos retornados pela API (GP Data)
```
NORAD_CAT_ID, OBJECT_NAME, OBJECT_TYPE, EPOCH,
MEAN_MOTION (rev/day), ECCENTRICITY, INCLINATION,
BSTAR, SEMIMAJOR_AXIS (km), PERIOD (min),
APOAPSIS (km), PERIAPSIS (km)
```

> **Nota:** A API pode retornar HTTP 403 em ambientes com restrição de rede (ex: containers CI/CD). Nesses casos, o notebook ativa automaticamente um **fallback de dados sintéticos calibrados** com as mesmas distribuições dos dados reais catalogados (ESA Space Debris Annual Report 2023).

---

## 📋 Estrutura do Dataset

O dataset final possui **3.000 objetos** e **19 atributos**:

| Feature                     | Tipo       | Descrição                                |
| --------------------------- | ---------- | ---------------------------------------- |
| `altitude_km`               | float      | Altitude média orbital (km)              |
| `orbital_velocity_km_s`     | float      | Velocidade orbital derivada: √(μ/(R+h))  |
| `inclination_deg`           | float      | Inclinação orbital (°)                   |
| `eccentricity`              | float      | Excentricidade da órbita (0=circular)    |
| `period_min`                | float      | Período orbital em minutos               |
| `bstar_drag`                | float      | Coeficiente de arrasto atmosférico B*    |
| `object_size_m`             | float      | Tamanho estimado em metros               |
| `object_mass_kg`            | float      | Massa estimada em kg                     |
| `rcs_m2`                    | float      | Radar Cross Section (m²)                 |
| `distance_to_active_sat_km` | float      | Distância mínima a satélites ativos      |
| `object_density_per_100km3` | float      | Densidade de objetos na vizinhança       |
| `critical_events_5y`        | int        | Conjunções críticas registradas (5 anos) |
| `fragment_count_nearby`     | int        | Fragmentos na mesma faixa de altitude    |
| `collision_probability`     | float      | P(colisão) estimada — feature derivada   |
| `orbital_region`            | cat        | LEO / MEO / GEO / HEO                    |
| `object_type`               | cat        | DEB / R/B / PAYLOAD_DEFUNCT              |
| `data_source`               | str        | CELESTRAK_API ou SYNTHETIC_CALIBRATED    |
| **`risk_level`**            | **target** | **LOW / MEDIUM / HIGH / CRITICAL**       |

### Distribuição por região orbital (dados reais do CelesTrak/ESA)
- **LEO** (< 2.000 km): ~70% dos detritos catalogados
- **GEO** (~35.786 km): ~15% (cemitério de satélites)
- **MEO** (2.000–35.786 km): ~10%
- **HEO** (órbitas elípticas): ~5%

---

## 🔧 Metodologia

### Pipeline completo

```
CelesTrak API
     │
     ▼
┌─────────────────────────┐
│  01_coleta_dados.py     │  Coleta GP + SATCAT → fallback sintético
└─────────────┬───────────┘
              ▼
┌─────────────────────────┐
│  Pré-processamento      │  Nulos, outliers (IQR cap 1-99%), encoding
└─────────────┬───────────┘
              ▼
┌─────────────────────────┐
│  Engenharia de Atributos│  6 features derivadas (congestion_index,
│                         │  kinetic_energy_tj, proximity_score, etc.)
└─────────────┬───────────┘
              ▼
┌─────────────────────────┐
│  Seleção de Features    │  ExtraTrees feature importance → top 15
└─────────────┬───────────┘
              ▼
┌─────────────────────────┐
│  Treinamento (3 modelos)│  GB + ET + RF com CV k=5
└─────────────┬───────────┘
              ▼
┌─────────────────────────┐
│  Validação & Comparação │  Accuracy, F1, AUC, Confusion Matrix
└─────────────┬───────────┘
              ▼
┌─────────────────────────┐
│  SHAP                   │  Summary, Waterfall, Dependence plots
└─────────────┬───────────┘
              ▼
┌─────────────────────────┐
│  Deploy (Streamlit)     │  Predição individual + lote + dashboard
└─────────────────────────┘
```

### Features derivadas (Engenharia de Atributos)

| Feature                   | Fórmula                        | Justificativa                        |
| ------------------------- | ------------------------------ | ------------------------------------ |
| `congestion_index`        | `density × frags / (dist + 1)` | Captura zonas de Kessler             |
| `kinetic_energy_tj`       | `0.5 × m × v² / 1e12`          | Energia de impacto potencial         |
| `velocity_altitude_ratio` | `v / (h/1000 + 1)`             | Risco por velocidade relativa em LEO |
| `proximity_score`         | `(1/(dist+0.1)) × density`     | Risco de conjunção imediata          |
| `historical_risk`         | `events / (period/100 + 1)`    | Frequência normalizada de eventos    |
| `kessler_index`           | `frags × density × size`       | Potencial de cascata de colisões     |

### Critério de risco (variável alvo)

O `risk_level` é derivado de um **risk score** composto:

```python
risk_score = (
    0.40 × (1 / (distance + 0.5))        +  # fator dominante: proximidade
    0.25 × clip(density / 10, 0, 1)      +  # congestionamento orbital
    0.20 × clip(critical_events / 15, 0, 1) +  # histórico
    0.10 × clip(size / 5, 0, 1)          +  # tamanho do objeto
    0.05 × clip(fragments / 100, 0, 1)      # cascata potencial
)
```

| Risk Score | Classe   |
| ---------- | -------- |
| 0.00–0.25  | LOW      |
| 0.25–0.50  | MEDIUM   |
| 0.50–0.75  | HIGH     |
| 0.75–1.00  | CRITICAL |

---

## 🤖 Modelos Testados

### 1. Gradient Boosting Classifier
```python
GradientBoostingClassifier(
    n_estimators=200, learning_rate=0.08,
    max_depth=4, subsample=0.85,
    min_samples_split=10, random_state=42
)
```
- **Pontos fortes:** Alta precisão, robusto a outliers, bom com features numéricas mistas
- **Limitações:** Treinamento mais lento, sensível a hiperparâmetros

### 2. Extra Trees Classifier
```python
ExtraTreesClassifier(
    n_estimators=200, min_samples_split=5,
    class_weight="balanced", n_jobs=-1, random_state=42
)
```
- **Pontos fortes:** Muito rápido, baixo overfitting, feature importance nativa
- **Limitações:** Aleatoriedade alta nas divisões, pode ser menos preciso

### 3. Random Forest Classifier ⭐ Melhor modelo
```python
RandomForestClassifier(
    n_estimators=200, max_depth=15,
    min_samples_split=5,
    class_weight="balanced", n_jobs=-1, random_state=42
)
```
- **Pontos fortes:** Estável, paralelizável, excelente trade-off precisão/velocidade
- **Limitações:** Maior uso de memória

---

## 📈 Resultados Obtidos

### Métricas no conjunto de teste (20% hold-out)

| Modelo             | Accuracy   | F1-Macro   | Precision  | Recall     | ROC-AUC    |
| ------------------ | ---------- | ---------- | ---------- | ---------- | ---------- |
| GradientBoosting   | 0.9666     | 0.8502     | 0.9390     | 0.8049     | 0.9966     |
| ExtraTrees         | 0.9632     | 0.7883     | 0.7900     | 0.7847     | 0.9940     |
| **RandomForest** ⭐ | **0.9682** | **0.8612** | **0.9500** | **0.8133** | **0.9955** |

### Cross-Validation (StratifiedKFold, k=5)

| Modelo             | CV Accuracy         | CV F1-Macro         |
| ------------------ | ------------------- | ------------------- |
| GradientBoosting   | 0.9602 ± 0.0037     | 0.7705 ± 0.0544     |
| ExtraTrees         | 0.9514 ± 0.0054     | 0.7829 ± 0.0355     |
| **RandomForest** ⭐ | **0.9552 ± 0.0073** | **0.7822 ± 0.0828** |

> **Random Forest** foi selecionado como melhor modelo pelo critério **F1-Macro**, por melhor equilibrar precisão e recall nas 4 classes — incluindo as minoritárias (HIGH e CRITICAL).

---

## 🔬 Interpretação com SHAP

O **SHAP (SHapley Additive exPlanations)** revela quais features mais influenciam as predições:

### Top 5 features por importância SHAP global

| Rank | Feature                     | Impacto      | Interpretação                                                                    |
| ---- | --------------------------- | ------------ | -------------------------------------------------------------------------------- |
| 1    | `collision_probability`     | ⬆️ Muito Alto | Feature sintética mais preditiva — captura efeito combinado de múltiplos fatores |
| 2    | `proximity_score`           | ⬆️ Alto       | Regiões congestionadas com pouca distância a satélites ativos = risco imediato   |
| 3    | `congestion_index`          | ⬆️ Alto       | Detecta zonas com características de Síndrome de Kessler                         |
| 4    | `object_density_per_100km3` | ⬆️ Médio      | Alta densidade amplifica probabilidade de múltiplas colisões                     |
| 5    | `historical_risk`           | ⬆️ Médio      | Histórico de conjunções prediz comportamento futuro                              |

### Insights do SHAP

- **Classe CRITICAL:** objetos em LEO (200-600 km) com `distance_to_active_sat_km < 10 km` e `density > 5` dominam a classe de maior risco
- **Classe LOW:** majoritariamente objetos em GEO estabilizada ou MEO com baixa densidade
- **Waterfall plot:** Para o objeto de maior risco, `proximity_score` e `congestion_index` são os maiores contribuidores positivos para a classificação CRITICAL

---

## 🚀 Instruções de Execução

### Pré-requisitos
```bash
Python 3.11+
```

### 1. Clone o repositório
```bash
git clone https://github.com/SEU_USUARIO/orbital-guardian-ai.git
cd orbital-guardian-ai
```

### 2. Instale as dependências
```bash
pip install -r requirements.txt
```

### 3. Execute o Notebook 1 — Coleta de Dados
```bash
python notebooks/01_coleta_dados.py
```
> Tentará coletar dados reais da API CelesTrak. Em caso de indisponibilidade (HTTP 403), gerará automaticamente um dataset sintético calibrado com distribuições reais.

### 4. Execute o Notebook 2 — Pipeline de ML
```bash
python notebooks/02_pipeline_ml.py
```
> Executa todo o pipeline: pré-processamento → engenharia de atributos → treinamento → validação → SHAP → serialização dos modelos.

### 5. Execute a aplicação Streamlit
```bash
streamlit run app/streamlit_app.py
```
> Acesse `http://localhost:8501` no navegador.

---

## 📁 Estrutura do Projeto

```
orbital-guardian-ai/
├── notebooks/
│   ├── 01_coleta_dados.py      # Coleta API CelesTrak + fallback sintético
│   └── 02_pipeline_ml.py       # Pipeline completo: EDA → ML → SHAP
├── app/
│   └── streamlit_app.py        # Aplicação de deploy
├── data/
│   └── debris_dataset.csv      # Dataset gerado (3.000 objetos, 19 colunas)
├── models/
│   ├── best_model.pkl          # RandomForest serializado
│   ├── gradientboosting.pkl    # GradientBoosting serializado
│   ├── extratrees.pkl          # ExtraTrees serializado
│   ├── randomforest.pkl        # RandomForest serializado
│   ├── scaler.pkl              # StandardScaler
│   ├── feature_list.pkl        # Lista das 15 features selecionadas
│   ├── label_encoders.pkl      # Encoders de variáveis categóricas
│   ├── label_encoder_target.pkl# Encoder da variável alvo
│   ├── imputer.pkl             # Imputador de valores ausentes
│   └── pipeline_meta.json      # Metadados e métricas do pipeline
├── reports/
│   ├── 01_eda.png              # Análise exploratória
│   ├── 02_model_comparison.png # Comparativo de modelos
│   ├── 03_confusion_matrices.png
│   ├── 04_cv_boxplot.png       # Cross-validation boxplot
│   ├── 05_shap_summary_bar.png # SHAP importância global
│   ├── 05_shap_summary_dot.png # SHAP distribuição (classe CRITICAL)
│   ├── 06_shap_waterfall.png   # SHAP waterfall (objeto crítico)
│   ├── 07_shap_dependence.png  # SHAP dependence plots
│   ├── model_comparison.csv    # Métricas em CSV
│   ├── shap_importance.csv     # Importâncias SHAP em CSV
│   └── eda_describe.csv        # Estatísticas descritivas
├── requirements.txt
└── README.md
```

---

## 🌐 Links

| Recurso                      | Link                                                          |
| ---------------------------- | ------------------------------------------------------------- |
| 🚀 Aplicação em funcionamento | `https://orbital-guardian-ai.streamlit.app` *(após deploy)*   |
| 📦 Repositório GitHub         | `https://github.com/SEU_USUARIO/orbital-guardian-ai`          |
| 📡 CelesTrak GP Data API      | https://celestrak.org/NORAD/elements/gp.php                   |
| 📚 Documentação CelesTrak     | https://celestrak.org/NORAD/documentation/gp-data-formats.php |
| 🛰️ SATCAT Documentation       | https://celestrak.org/satcat/satcat-format.php                |

---

## ⚙️ Deploy no Streamlit Cloud

1. Faça push do repositório para o GitHub
2. Acesse [share.streamlit.io](https://share.streamlit.io)
3. Selecione o repositório e o arquivo `app/streamlit_app.py`
4. Adicione os arquivos `models/` e `reports/` ao repositório (ou gere via CI)
5. Clique em **Deploy**

> **Importante:** Os arquivos `.pkl` dos modelos e as imagens `reports/` precisam estar no repositório para o deploy funcionar. Se forem muito grandes, use Git LFS ou gere-os no startup da aplicação com um script `startup.py`.

---

## 🧩 Funcionalidades da Aplicação

| Aba                       | Funcionalidade                                                                                                       |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| 🎯 Predição Individual     | Sliders para 16 parâmetros → classificação em tempo real com probabilidades por classe e consenso entre os 3 modelos |
| 📁 Análise em Lote         | Upload de CSV → classificação em lote → download do resultado                                                        |
| 📊 Dashboard               | Visualizações interativas do dataset (Plotly): distribuição de risco, altitude, densidade, região orbital            |
| 🔬 Interpretabilidade SHAP | 4 gráficos SHAP interativos + tabela de importância + explicação textual das features                                |
| ⚖️ Comparativo de Modelos  | Radar chart + tabela de métricas + matrizes de confusão dos 3 modelos                                                |

---

## 👥 Equipe

- **Debora da Silva Amaral** — RM 550412
- **Eduardo Pielich** — RM 99767
- **Gabriel Machado** — RM 99880
- **Livia Namba Seraphim** — RM 97819
- **Vitor Hugo Rodrigues** — RM 97758

---
