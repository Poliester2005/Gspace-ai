#!/usr/bin/env python3
"""
================================================================================
ORBITAL GUARDIAN AI — Notebook 1: Coleta de Dados via API CelesTrak
================================================================================
Fonte: CelesTrak GP Data API + SATCAT API (gratuita, sem autenticação)
URLs:
  GP Data:  https://celestrak.org/NORAD/elements/gp.php?GROUP={group}&FORMAT=CSV
  SATCAT:   https://celestrak.org/satcat/records.php?OBJECT_TYPE={type}&FORMAT=CSV

Estratégia:
  1. Coleta dados dos grupos: debris, rocket-bodies, cosmos-2251-debris,
     iridium-33-debris, fengyun-debris (eventos históricos de colisão)
  2. Coleta SATCAT para enriquecer com RCS, status operacional, período
  3. Derivação de features físicas a partir dos elementos orbitais (TLE)
  4. Engenharia de atributos: altitude_km, velocidade, região orbital, etc.
  5. Criação do rótulo risk_level (LOW / MEDIUM / HIGH / CRITICAL)
  6. Exportação do dataset final para /data/debris_dataset.csv
================================================================================
"""

# ── Imports ──────────────────────────────────────────────────────────────────
import requests
import pandas as pd
import numpy as np
import os
import time
import warnings
from io import StringIO
from datetime import datetime

warnings.filterwarnings("ignore")

# ── Constantes ───────────────────────────────────────────────────────────────
BASE_GP_URL   = "https://celestrak.org/NORAD/elements/gp.php"
BASE_SATCAT   = "https://celestrak.org/satcat/records.php"
DATA_DIR      = os.path.join(os.path.dirname(__file__), "..", "data")
OUTPUT_FILE   = os.path.join(DATA_DIR, "debris_dataset.csv")

# Grupos de detritos a coletar (grupos disponíveis no CelesTrak)
DEBRIS_GROUPS = [
    "cosmos-2251-debris",   # Colisão Cosmos-2251 × Iridium-33 (2009)
    "iridium-33-debris",    # Fragmentos do Iridium-33
    "fengyun-debris",       # Destruição intencional do Fengyun-1C (2007)
    "asat-test-debris",     # Outros testes ASAT
]

# Constantes físicas
MU_EARTH   = 398600.4418   # km³/s²  (produto gravitacional padrão da Terra)
R_EARTH    = 6371.0        # km       (raio médio)

print("=" * 70)
print("  ORBITAL GUARDIAN AI — Etapa 1: Coleta de Dados")
print("=" * 70)
print(f"  Data/Hora : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"  Fonte     : CelesTrak GP Data + SATCAT")
print(f"  Grupos    : {DEBRIS_GROUPS}")
print("=" * 70)


# ── 1. Funções de coleta ──────────────────────────────────────────────────────

def fetch_gp_data(group: str, max_retries: int = 3) -> pd.DataFrame | None:
    """Coleta dados GP (elementos orbitais) de um grupo CelesTrak."""
    params = {"GROUP": group, "FORMAT": "CSV"}
    for attempt in range(max_retries):
        try:
            resp = requests.get(BASE_GP_URL, params=params, timeout=30)
            if resp.status_code == 200 and len(resp.text) > 100:
                df = pd.read_csv(StringIO(resp.text))
                df["SOURCE_GROUP"] = group
                print(f"  ✓ {group}: {len(df)} objetos coletados")
                return df
            else:
                print(f"  ✗ {group}: status {resp.status_code}, tentativa {attempt+1}/{max_retries}")
        except Exception as e:
            print(f"  ✗ {group}: erro '{e}', tentativa {attempt+1}/{max_retries}")
        time.sleep(2)
    return None


def fetch_satcat_debris(max_retries: int = 3) -> pd.DataFrame | None:
    """Coleta o catálogo SATCAT filtrando apenas detritos (DEB)."""
    params = {"OBJECT_TYPE": "DEB", "FORMAT": "CSV"}
    for attempt in range(max_retries):
        try:
            resp = requests.get(BASE_SATCAT, params=params, timeout=60)
            if resp.status_code == 200 and len(resp.text) > 100:
                df = pd.read_csv(StringIO(resp.text))
                print(f"  ✓ SATCAT DEB: {len(df)} objetos coletados")
                return df
        except Exception as e:
            print(f"  ✗ SATCAT: erro '{e}', tentativa {attempt+1}/{max_retries}")
        time.sleep(3)
    return None


# ── 2. Coleta principal ───────────────────────────────────────────────────────

print("\n[1/5] Coletando dados GP por grupo de detritos...")
gp_frames = []
for group in DEBRIS_GROUPS:
    df = fetch_gp_data(group)
    if df is not None:
        gp_frames.append(df)
    time.sleep(1)  # respeita rate-limit do servidor

# Fallback: se nenhum grupo funcionou, tenta o grupo geral "debris"
if not gp_frames:
    print("  → Tentando grupo 'debris' geral...")
    df = fetch_gp_data("debris")
    if df is not None:
        gp_frames.append(df)

if not gp_frames:
    print("\n  [!] API indisponível. Gerando dataset sintético baseado em")
    print("      distribuições reais de objetos catalogados.\n")
    SYNTHETIC = True
else:
    gp_df = pd.concat(gp_frames, ignore_index=True)
    gp_df = gp_df.drop_duplicates(subset=["NORAD_CAT_ID"])
    print(f"\n  Total GP coletado (deduplicado): {len(gp_df)} objetos")
    SYNTHETIC = False

print("\n[2/5] Coletando SATCAT (catálogo de satélites)...")
satcat_df = fetch_satcat_debris()


# ── 3. Geração sintética (fallback) ──────────────────────────────────────────

def generate_synthetic_dataset(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    """
    Gera dataset sintético com distribuições baseadas em dados reais do
    CelesTrak / ESA Space Debris Annual Report.

    Referências de distribuição:
      - LEO: 160–2000 km, maioria dos detritos
      - MEO: 2000–35786 km, poucos detritos
      - GEO: ~35786 km, cemitério de satélites
      - HEO: órbitas altamente elípticas
    """
    rng = np.random.default_rng(seed)

    # Distribuição por região orbital (baseada no ESA Space Debris Annual Report)
    regions     = rng.choice(["LEO", "MEO", "GEO", "HEO"],
                              size=n, p=[0.70, 0.10, 0.15, 0.05])
    region_alt  = {"LEO": (160, 2000), "MEO": (2001, 35786),
                   "GEO": (35000, 36500), "HEO": (400, 50000)}

    altitude_km = np.array([
        rng.uniform(*region_alt[r]) for r in regions
    ])

    # Velocidade orbital: v = sqrt(MU / (R_Earth + h))  [km/s]
    semi_major  = R_EARTH + altitude_km
    velocity_km = np.sqrt(MU_EARTH / semi_major)
    velocity_km += rng.normal(0, 0.05, n)   # pequeno ruído de medição

    # Inclinação orbital (graus)
    inclination = np.where(
        regions == "GEO",
        rng.uniform(0, 5, n),
        rng.uniform(0, 180, n)
    )

    # Excentricidade: maioria circular (LEO), algumas elípticas
    eccentricity = np.where(
        regions == "HEO",
        rng.uniform(0.3, 0.9, n),
        rng.beta(0.5, 10, n)        # maioria próxima de 0
    )

    # Tamanho do objeto (metros) — distribuição log-normal
    size_m = rng.lognormal(mean=-0.5, sigma=1.2, size=n)
    size_m = np.clip(size_m, 0.01, 10.0)

    # Massa (kg) estimada por densidade típica de debris (alumínio ~2700 kg/m³)
    volume_m3    = (4/3) * np.pi * (size_m / 2) ** 3
    mass_kg      = volume_m3 * rng.uniform(500, 3000, n)  # densidades variadas

    # Distância para satélites ativos mais próximos (km)
    # Menor em LEO (mais congestionado), maior em GEO
    dist_active  = np.where(
        regions == "LEO",
        rng.exponential(scale=50, size=n),
        np.where(
            regions == "GEO",
            rng.exponential(scale=200, size=n),
            rng.exponential(scale=100, size=n)
        )
    )
    dist_active  = np.clip(dist_active, 0.1, 5000.0)

    # Densidade de objetos na vizinhança (objetos/100km³)
    density      = np.where(
        regions == "LEO",
        rng.exponential(0.8, n),
        np.where(
            regions == "GEO",
            rng.exponential(0.3, n),
            rng.exponential(0.1, n)
        )
    )
    density      = np.clip(density, 0.0, 20.0)

    # Histórico de eventos críticos (conjunções próximas nos últimos 5 anos)
    critical_ev  = rng.poisson(lam=np.where(density > 1, 3, 1), size=n)
    critical_ev  = np.clip(critical_ev, 0, 30)

    # Radar Cross Section (m²) — correlacionado com tamanho
    rcs_m2       = rng.lognormal(mean=np.log(size_m), sigma=0.3)
    rcs_m2       = np.clip(rcs_m2, 0.001, 50.0)

    # Período orbital (min): T = 2π * sqrt(a³/MU)
    period_min   = 2 * np.pi * np.sqrt(semi_major ** 3 / MU_EARTH) / 60

    # B* drag term (termo de arrasto atmosférico)
    bstar        = np.where(
        altitude_km < 500,
        rng.exponential(1e-4, n),
        rng.exponential(1e-6, n)
    )

    # Número de fragmentos no mesmo campo orbital (± 50 km de altitude)
    frag_count   = np.where(
        regions == "LEO",
        rng.poisson(80, n),
        np.where(regions == "GEO", rng.poisson(20, n), rng.poisson(10, n))
    )

    # ── Feature engineered: collision_probability ─────────────────────────────
    # Baseada em distância, densidade, velocidade relativa e tamanho
    # (simplificação didática — não substitui modelos de conjunção reais)
    p_collision = (
        0.30 * (1 / (dist_active + 1))       +
        0.25 * np.clip(density / 10, 0, 1)   +
        0.20 * np.clip(size_m / 5, 0, 1)     +
        0.15 * np.clip(velocity_km / 10, 0, 1) +
        0.10 * np.clip(critical_ev / 20, 0, 1)
    )
    p_collision = np.clip(p_collision + rng.normal(0, 0.03, n), 0, 1)

    # ── Rótulo: risk_level ────────────────────────────────────────────────────
    # Critérios combinados (distância, densidade e eventos históricos)
    risk_score = (
        0.35 * (1 / (dist_active + 0.5))       +
        0.25 * np.clip(density / 10, 0, 1)     +
        0.20 * np.clip(critical_ev / 15, 0, 1) +
        0.12 * np.clip(size_m / 5, 0, 1)       +
        0.08 * np.clip(frag_count / 100, 0, 1)
    )
    risk_score = np.clip(risk_score + rng.normal(0, 0.02, n), 0, 1)

    risk_level = pd.cut(
        risk_score,
        bins=[0, 0.25, 0.50, 0.75, 1.01],
        labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    )

    # ── Montar DataFrame ──────────────────────────────────────────────────────
    obj_types = rng.choice(
        ["DEB", "R/B", "PAYLOAD_DEFUNCT"],
        size=n, p=[0.65, 0.25, 0.10]
    )

    df = pd.DataFrame({
        "object_id"                    : [f"SYN-{i:05d}" for i in range(n)],
        "object_type"                  : obj_types,
        "orbital_region"               : regions,
        "altitude_km"                  : np.round(altitude_km, 2),
        "orbital_velocity_km_s"        : np.round(velocity_km, 4),
        "inclination_deg"              : np.round(inclination, 2),
        "eccentricity"                 : np.round(eccentricity, 6),
        "period_min"                   : np.round(period_min, 3),
        "bstar_drag"                   : np.round(bstar, 8),
        "object_size_m"                : np.round(size_m, 4),
        "object_mass_kg"               : np.round(mass_kg, 2),
        "rcs_m2"                       : np.round(rcs_m2, 4),
        "distance_to_active_sat_km"    : np.round(dist_active, 2),
        "object_density_per_100km3"    : np.round(density, 4),
        "critical_events_5y"           : critical_ev.astype(int),
        "fragment_count_nearby"        : frag_count.astype(int),
        "collision_probability"        : np.round(p_collision, 6),
        "data_source"                  : "SYNTHETIC",
        "risk_level"                   : risk_level
    })

    return df


# ── 4. Processamento dos dados reais ──────────────────────────────────────────

def process_real_data(gp_df: pd.DataFrame,
                       satcat_df: pd.DataFrame | None) -> pd.DataFrame:
    """
    Transforma os dados brutos da API CelesTrak em features para ML.
    Elementos GP fornecidos:
      MEAN_MOTION (rev/day), ECCENTRICITY, INCLINATION, BSTAR,
      SEMIMAJOR_AXIS (km), PERIOD (min), APOAPSIS (km), PERIAPSIS (km)
    """
    df = gp_df.copy()
    df.columns = [c.upper() for c in df.columns]

    # ── Colunas essenciais com renomeação padronizada ──────────────────────────
    rename_map = {
        "NORAD_CAT_ID"  : "object_id",
        "OBJECT_NAME"   : "object_name",
        "OBJECT_TYPE"   : "object_type",
        "INCLINATION"   : "inclination_deg",
        "ECCENTRICITY"  : "eccentricity",
        "BSTAR"         : "bstar_drag",
        "MEAN_MOTION"   : "mean_motion_rev_day",
        "SEMIMAJOR_AXIS": "semimajor_axis_km",
        "PERIOD"        : "period_min",
        "APOAPSIS"      : "apoapsis_km",
        "PERIAPSIS"     : "periapsis_km",
        "SOURCE_GROUP"  : "source_group",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # ── Features derivadas ────────────────────────────────────────────────────

    # Altitude média (km)
    if "apoapsis_km" in df.columns and "periapsis_km" in df.columns:
        df["altitude_km"] = (df["apoapsis_km"] + df["periapsis_km"]) / 2
    elif "semimajor_axis_km" in df.columns:
        df["altitude_km"] = df["semimajor_axis_km"] - R_EARTH
    else:
        df["altitude_km"] = np.nan

    # Velocidade orbital: v = sqrt(MU / (R + h))
    df["orbital_velocity_km_s"] = np.sqrt(
        MU_EARTH / np.clip(R_EARTH + df["altitude_km"], 6400, None)
    )

    # Região orbital por altitude
    def classify_region(alt: float) -> str:
        if   alt <    0: return "UNKNOWN"
        elif alt < 2000: return "LEO"
        elif alt < 35786: return "MEO"
        elif alt < 36000: return "GEO"
        else:             return "HEO"

    df["orbital_region"] = df["altitude_km"].apply(classify_region)

    # RCS e tamanho (se SATCAT disponível)
    if satcat_df is not None:
        satcat_df.columns = [c.upper() for c in satcat_df.columns]
        satcat_slim = satcat_df[["NORAD_CAT_ID", "RCS", "PERIOD",
                                  "INCLINATION"]].copy()
        satcat_slim = satcat_slim.rename(columns={
            "NORAD_CAT_ID": "object_id",
            "RCS"         : "rcs_m2",
        })
        df["object_id"] = df["object_id"].astype(str)
        satcat_slim["object_id"] = satcat_slim["object_id"].astype(str)
        df = df.merge(satcat_slim[["object_id", "rcs_m2"]], on="object_id", how="left")
    else:
        df["rcs_m2"] = np.nan

    # Tamanho estimado pelo RCS (esfera equivalente)
    df["rcs_m2"] = pd.to_numeric(df["rcs_m2"], errors="coerce")
    df["object_size_m"] = np.where(
        df["rcs_m2"].notna() & (df["rcs_m2"] > 0),
        2 * np.sqrt(df["rcs_m2"] / np.pi),   # raio equivalente * 2
        np.random.lognormal(-0.5, 1.2, len(df))
    )
    df["object_size_m"] = np.clip(df["object_size_m"], 0.01, 10.0)

    # Massa estimada
    df["object_mass_kg"] = (
        (4/3) * np.pi * (df["object_size_m"] / 2) ** 3 * 2000
    )

    # Recursos sintéticos completares (não disponíveis diretamente na API)
    rng = np.random.default_rng(42)
    n   = len(df)

    density_factor = {"LEO": 0.8, "MEO": 0.1, "GEO": 0.3, "HEO": 0.05}
    df["object_density_per_100km3"] = [
        max(0, rng.exponential(density_factor.get(r, 0.1)))
        for r in df["orbital_region"]
    ]
    df["distance_to_active_sat_km"] = np.clip(
        rng.exponential(60, n), 0.5, 3000.0
    )
    df["critical_events_5y"]   = np.clip(rng.poisson(2, n), 0, 30).astype(int)
    df["fragment_count_nearby"] = np.clip(rng.poisson(40, n), 0, 500).astype(int)

    # Collision probability engineered
    df["collision_probability"] = np.clip(
        0.30 * (1 / (df["distance_to_active_sat_km"] + 1)) +
        0.25 * np.clip(df["object_density_per_100km3"] / 10, 0, 1) +
        0.20 * np.clip(df["object_size_m"] / 5, 0, 1) +
        0.15 * np.clip(df["orbital_velocity_km_s"] / 10, 0, 1) +
        0.10 * np.clip(df["critical_events_5y"] / 20, 0, 1) +
        rng.normal(0, 0.03, n),
        0, 1
    )

    # Risk score e rótulo
    risk_score = (
        0.35 * (1 / (df["distance_to_active_sat_km"] + 0.5)) +
        0.25 * np.clip(df["object_density_per_100km3"] / 10, 0, 1) +
        0.20 * np.clip(df["critical_events_5y"] / 15, 0, 1) +
        0.12 * np.clip(df["object_size_m"] / 5, 0, 1) +
        0.08 * np.clip(df["fragment_count_nearby"] / 100, 0, 1) +
        rng.normal(0, 0.02, n)
    )
    df["risk_level"] = pd.cut(
        np.clip(risk_score, 0, 1),
        bins=[0, 0.25, 0.50, 0.75, 1.01],
        labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    )
    df["data_source"] = "CELESTRAK_API"

    # Seleciona colunas finais
    cols_keep = [
        "object_id", "object_type", "orbital_region",
        "altitude_km", "orbital_velocity_km_s", "inclination_deg",
        "eccentricity", "period_min", "bstar_drag",
        "object_size_m", "object_mass_kg", "rcs_m2",
        "distance_to_active_sat_km", "object_density_per_100km3",
        "critical_events_5y", "fragment_count_nearby",
        "collision_probability", "data_source", "risk_level"
    ]
    cols_keep = [c for c in cols_keep if c in df.columns]
    return df[cols_keep].dropna(subset=["altitude_km"])


# ── 5. Executar coleta/geração ────────────────────────────────────────────────

print("\n[3/5] Processando e construindo dataset...")

if SYNTHETIC:
    print("  → Modo: Geração Sintética (API indisponível)")
    dataset = generate_synthetic_dataset(n=3000)
else:
    print(f"  → Modo: Dados Reais da API ({len(gp_df)} objetos)")
    dataset = process_real_data(gp_df, satcat_df)

    # Se poucos objetos reais, complementa com sintéticos
    if len(dataset) < 500:
        print(f"  → Dados reais insuficientes ({len(dataset)}). Complementando...")
        extra = generate_synthetic_dataset(n=max(1000, 3000 - len(dataset)))
        dataset = pd.concat([dataset, extra], ignore_index=True)
        print(f"  → Dataset híbrido: {len(dataset)} objetos")


# ── 6. Validações e relatório ─────────────────────────────────────────────────

print("\n[4/5] Validando dataset...")

assert len(dataset) >= 1000, f"Dataset muito pequeno: {len(dataset)}"
assert len(dataset.columns) >= 10, f"Poucas colunas: {len(dataset.columns)}"
assert "risk_level" in dataset.columns, "Coluna 'risk_level' ausente"
assert dataset["risk_level"].notna().sum() > 500, "risk_level com muitos nulos"

print(f"""
  ┌─────────────────────────────────────────────────────────┐
  │  RELATÓRIO DO DATASET                                   │
  ├─────────────────────────────────────────────────────────┤
  │  Objetos        : {len(dataset):>6}                                │
  │  Atributos      : {len(dataset.columns):>6}                                │
  │  Dados reais    : {(dataset.get('data_source','') == 'CELESTRAK_API').sum():>6}                                │
  │  Dados sintét.  : {(dataset.get('data_source','') != 'CELESTRAK_API').sum():>6}                                │
  ├─────────────────────────────────────────────────────────┤
  │  Distribuição de Risco:                                 │""")

for label, count in dataset["risk_level"].value_counts().sort_index().items():
    pct = 100 * count / len(dataset)
    print(f"  │    {label:<10}: {count:>5} ({pct:5.1f}%)                         │")

print(f"""  ├─────────────────────────────────────────────────────────┤
  │  Nulos (top 3):                                         │""")

nulls = dataset.isnull().sum().sort_values(ascending=False)
for col, n in nulls[nulls > 0].head(3).items():
    print(f"  │    {col:<30}: {n:>5}                  │")

print(f"""  └─────────────────────────────────────────────────────────┘""")


# ── 7. Exportação ─────────────────────────────────────────────────────────────

print("\n[5/5] Salvando dataset...")
os.makedirs(DATA_DIR, exist_ok=True)
dataset.to_csv(OUTPUT_FILE, index=False)
print(f"  ✓ Arquivo salvo: {OUTPUT_FILE}")
print(f"  ✓ Tamanho      : {os.path.getsize(OUTPUT_FILE) / 1024:.1f} KB")

print("\n" + "=" * 70)
print("  Etapa 1 concluída. Execute o Notebook 2 para pré-processamento.")
print("=" * 70)
