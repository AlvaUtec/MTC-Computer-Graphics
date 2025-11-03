# ===============================================
# FASE 6 — UNIÓN ESPACIAL Y ANÁLISIS ESTADÍSTICO (FIXED)
# ===============================================

import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import unicodedata
import re
import pandas as pd
import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, ttest_ind
import statsmodels.api as sm

# ---------------- CONFIG ----------------
ACC_CSV = "data/accidentes_sutran_2020_2021.csv"   # tu CSV
TRAMOS_GEOJSON = "outputs/tramos_clasificados.geojson"
TRAMOS_GEOREF_CSV = "outputs/tramos_georreferenciados_LIMA_MTC.csv"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- HELPERS ----------------
def normalize_col(s):
    """Quitar acentos y normalizar nombre de columna."""
    if not isinstance(s, str):
        return s
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.upper()
    s = re.sub(r"[^A-Z0-9]+", "_", s)
    s = re.sub(r"__+", "_", s).strip("_")
    return s

def find_column_by_candidates(columns, candidates):
    cols_norm = {normalize_col(c): c for c in columns}
    for cand in candidates:
        cand_n = normalize_col(cand)
        if cand_n in cols_norm:
            return cols_norm[cand_n]
    return None

# ---------------- 1) CARGAR ACCIDENTES ----------------
print("1) Cargando datos...")

try:
    acc = pd.read_csv(ACC_CSV, sep=";")
except Exception:
    acc = pd.read_csv(ACC_CSV, sep=";", encoding="latin1", low_memory=False)

# Normalizar encabezados (guardamos mapping original->normalized)
orig_cols = list(acc.columns)
norm_map = {c: normalize_col(c) for c in orig_cols}

# Buscar columnas por candidatos (más robusto)
col_codigo = find_column_by_candidates(orig_cols, ["CODIGO_VIA", "CODIGO_V�A", "CODIGO_VÍA", "CODIGO_V", "CODRUTA", "CODVIA"])
col_km     = find_column_by_candidates(orig_cols, ["KILOMETRO", "KM", "KILOM"])
col_falle  = find_column_by_candidates(orig_cols, ["FALLEC", "FALLECIDOS", "FALLECIDO"])
col_heridos= find_column_by_candidates(orig_cols, ["HERIDOS", "HERID"])
col_hora   = find_column_by_candidates(orig_cols, ["HORA", "HORARIO"])
col_fecha  = find_column_by_candidates(orig_cols, ["FECHA", "FECHA_CORTE"])

if not all([col_codigo, col_km, col_falle]):
    raise ValueError(f"No se encontraron columnas necesarias. Revisar encabezados: {orig_cols}")

# Renombrar columnas a nombres estandar internos
acc = acc.rename(columns={
    col_codigo: "CODIGO_VIA",
    col_km: "KILOMETRO",
    col_falle: "FALLECIDOS",
    col_heridos: "HERIDOS" if col_heridos else "HERIDOS",
    col_hora: "HORA" if col_hora else "HORA",
    col_fecha: "FECHA" if col_fecha else "FECHA"
})

# Convertir numericamente con coerción
acc["KILOMETRO"] = pd.to_numeric(acc["KILOMETRO"], errors="coerce")
acc["FALLECIDOS"] = pd.to_numeric(acc["FALLECIDOS"], errors="coerce")
acc["HERIDOS"] = pd.to_numeric(acc["HERIDOS"], errors="coerce")

# Filtrar registros con km válido
acc = acc[acc["KILOMETRO"].notnull()].copy()

# Llenar NaNs en conteos con 0 e ints seguros
acc["FALLECIDOS"] = acc["FALLECIDOS"].fillna(0).astype(int)
acc["HERIDOS"] = acc["HERIDOS"].fillna(0).astype(int)
acc["FALLECIDO_BIN"] = acc["FALLECIDOS"].apply(lambda x: 1 if x > 0 else 0)

# ---------------- 2) CARGAR TRAMOS ----------------
print("2) Cargando tramos clasificados...")
tramos = gpd.read_file(TRAMOS_GEOJSON)
required_cols = ["tipo_tramo", "curvature_score", "geometry"]
for c in required_cols:
    if c not in tramos.columns:
        raise ValueError(f"El GeoJSON de tramos debe contener '{c}'")

tramos = tramos.to_crs(epsg=4326)

# ---------------- 3) GEOREFERENCIAR ACCIDENTES ----------------
print("3) Georreferenciando accidentes (lat/lon o mapping por COD+KM)...")

if ("lat" in acc.columns and "lon" in acc.columns) or ("LAT" in acc.columns and "LON" in acc.columns):
    # soportar mayúsculas
    if "lat" not in acc.columns and "LAT" in acc.columns:
        acc = acc.rename(columns={"LAT":"lat", "LON":"lon"})
    acc_gdf = gpd.GeoDataFrame(acc, geometry=gpd.points_from_xy(acc["lon"], acc["lat"]), crs="EPSG:4326")
else:
    # usar tramos georreferenciados para mapear por CODIGO_VIA + KILOMETRO
    if not os.path.exists(TRAMOS_GEOREF_CSV):
        raise FileNotFoundError(f"No hay lat/lon en accidentes y falta {TRAMOS_GEOREF_CSV}")
    geo_ref = pd.read_csv(TRAMOS_GEOREF_CSV)
    # Normalizar nombres de geo_ref
    geo_ref_cols = {normalize_col(c): c for c in geo_ref.columns}
    # Buscar candidatos para código y km y lat/lon
    cod_col = geo_ref_cols.get(normalize_col("CODIGO_VIA")) or geo_ref_cols.get(normalize_col("CODIGO_VÍA")) or geo_ref_cols.get(normalize_col("CODRUTA"))
    km_col  = geo_ref_cols.get(normalize_col("KILOMETRO")) or geo_ref_cols.get(normalize_col("KM"))
    lat_col = geo_ref_cols.get(normalize_col("LAT")) or geo_ref_cols.get(normalize_col("Y")) or geo_ref_cols.get(normalize_col("LATITUD"))
    lon_col = geo_ref_cols.get(normalize_col("LON")) or geo_ref_cols.get(normalize_col("X")) or geo_ref_cols.get(normalize_col("LONGITUD"))
    if not all([cod_col, km_col, lat_col, lon_col]):
        raise ValueError("El archivo de tramos georreferenciados no contiene columnas COD/KM/LAT/LON esperadas.")
    # renombrar para merge
    geo_ref = geo_ref.rename(columns={cod_col:"CODIGO_VIA", km_col:"KILOMETRO", lat_col:"lat", lon_col:"lon"})
    geo_ref["KILOMETRO"] = pd.to_numeric(geo_ref["KILOMETRO"], errors="coerce")
    acc = acc.merge(geo_ref[["CODIGO_VIA","KILOMETRO","lat","lon"]], on=["CODIGO_VIA","KILOMETRO"], how="left")
    n_mapped = acc["lat"].notnull().sum()
    print(f"   mapeados {n_mapped} accidentes con coordenadas desde tramos.")
    acc = acc[acc["lat"].notnull()].copy()
    acc_gdf = gpd.GeoDataFrame(acc, geometry=gpd.points_from_xy(acc["lon"], acc["lat"]), crs="EPSG:4326")

# ---------------- 4) JOIN ESPACIAL NEAREST ----------------
print("4) Ejecutando sjoin_nearest (accidente -> tramo más cercano)...")
# sjoin_nearest returns index_right pointing into tramos
joined = gpd.sjoin_nearest(acc_gdf, tramos[["tipo_tramo","curvature_score","geometry"]], how="left", distance_col="dist_deg")
# dist_deg is in degrees because CRS is 4326; compute metric distances properly below

# Reproyectar a UTM (métrico) para medición precisa
acc_utm = acc_gdf.to_crs(epsg=32718)
tramos_utm = tramos.to_crs(epsg=32718)

# Calcular distancia en metros al tramo matched usando index_right
dist_m = []
# join keeps original index from acc_gdf in joined.index (may be non sequential)
for idx, row in joined.iterrows():
    idx_right = row.get("index_right", None)
    if pd.isna(idx_right):
        dist_m.append(np.nan)
    else:
        # acc point is at index = idx (the joined row's index corresponds to acc_gdf original index)
        try:
            p_acc = acc_utm.loc[idx].geometry
        except KeyError:
            # fallback: use geometry from joined row
            p_acc = row.geometry.to_crs(epsg=32718)
        try:
            p_tramo = tramos_utm.loc[int(idx_right)].geometry
            dist_m.append(p_acc.distance(p_tramo))
        except Exception:
            dist_m.append(np.nan)

joined["dist_meters"] = dist_m

# ---------------- 5) MÉTRICAS AGREGADAS POR TIPO ----------------
print("5) Calculando métricas agregadas por tipo_tramo...")
joined["tipo_tramo"] = joined["tipo_tramo"].fillna("UNKNOWN")

rows = []
for tipo in joined["tipo_tramo"].unique():
    s = joined[joined["tipo_tramo"] == tipo]
    accidentes_totales = len(s)
    fallecidos_totales = int(s["FALLECIDO_BIN"].sum())
    heridos_totales = int(s["HERIDOS"].sum()) if "HERIDOS" in s.columns else 0
    distancia_media_m = float(s["dist_meters"].mean()) if not s["dist_meters"].isna().all() else np.nan
    rows.append({
        "tipo_tramo": tipo,
        "accidentes_totales": accidentes_totales,
        "fallecidos_totales": fallecidos_totales,
        "heridos_totales": heridos_totales,
        "distancia_media_m": distancia_media_m
    })

metrics = pd.DataFrame(rows)
# número de tramos por tipo (para normalizar)
n_tramos_by_type = tramos.groupby("tipo_tramo").size().rename("n_tramos").reset_index()
metrics = metrics.merge(n_tramos_by_type, on="tipo_tramo", how="left")
metrics["accidentes_por_tramo"] = metrics["accidentes_totales"] / metrics["n_tramos"].replace(0, np.nan)
metrics["fatality_rate"] = metrics["fallecidos_totales"] / metrics["accidentes_totales"].replace(0, np.nan)
metrics.to_csv(os.path.join(OUT_DIR, "fase6_metrics_by_tramo.csv"), index=False)

# ---------------- 6) PRUEBAS ESTADÍSTICAS ----------------
print("6) Pruebas estadísticas...")
ct = pd.crosstab(joined["tipo_tramo"], joined["FALLECIDO_BIN"])
chi2, p_chi, dof, _ = chi2_contingency(ct + 0.0)

joined_valid = joined.dropna(subset=["curvature_score"])
falle = joined_valid[joined_valid["FALLECIDO_BIN"] == 1]["curvature_score"]
no_falle = joined_valid[joined_valid["FALLECIDO_BIN"] == 0]["curvature_score"]
if len(falle) >= 2 and len(no_falle) >= 2:
    t_stat, p_t = ttest_ind(falle, no_falle, equal_var=False, nan_policy="omit")
else:
    t_stat, p_t = np.nan, np.nan

# Regresión logística simple: curvature_score + is_curvo
df_log = joined_valid.copy()
df_log["is_curvo"] = (df_log["tipo_tramo"] == "CURVO").astype(int)
# hour: extraer si existe HORA
if "HORA" in df_log.columns:
    def parse_hour(h):
        try:
            s = str(h).strip()
            if ":" in s:
                return int(s.split(":")[0])
            return int(s)
        except:
            return np.nan
    df_log["hour"] = df_log["HORA"].apply(parse_hour)
else:
    df_log["hour"] = np.nan

y = df_log["FALLECIDO_BIN"].astype(int)
X = df_log[["curvature_score", "is_curvo"]].fillna(0)
X = sm.add_constant(X)
try:
    logit_model = sm.Logit(y, X).fit(disp=0)
    logit_summary = logit_model.summary().as_text()
except Exception as e:
    logit_summary = f"Logit error: {e}"

with open(os.path.join(OUT_DIR, "fase6_stats.txt"), "w", encoding="utf-8") as f:
    f.write("Chi2 contingency (tipo_tramo vs fallecido):\n")
    f.write(f"chi2 = {chi2:.4f}, p = {p_chi:.6f}, dof = {dof}\n\n")
    f.write("t-test (curvature_score: fallecido vs no-fallecido):\n")
    f.write(f"t_stat = {t_stat}, p = {p_t}\n\n")
    f.write("Logistic regression summary:\n")
    f.write(logit_summary)
    f.write("\n\nContingency table:\n")
    f.write(ct.to_string())

# ---------------- 7) GRAFICAS ----------------
print("7) Generando gráficas...")
plt.figure(figsize=(12,10))

plt.subplot(2,2,1)
sns.countplot(data=joined, x="tipo_tramo", order=["RECTO","SEMICURVO","CURVO"])
plt.title("Accidentes por tipo de tramo")

plt.subplot(2,2,2)
sns.boxplot(x="FALLECIDO_BIN", y="curvature_score", data=joined_valid)
plt.title("Curvature score: fallecido vs no-fallecido")

plt.subplot(2,2,3)
sns.histplot(joined_valid["curvature_score"].dropna(), bins=25, kde=True)
plt.title("Distribución de curvature_score")

plt.subplot(2,2,4)
sns.barplot(data=metrics, x="tipo_tramo", y="fatality_rate", order=["RECTO","SEMICURVO","CURVO"])
plt.title("Tasa de fatalidad por tipo")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fase6_plots.png"), dpi=150)
plt.close()

print("\n✅ Fase 6 completada correctamente.")
print("   - outputs/fase6_metrics_by_tramo.csv")
print("   - outputs/fase6_stats.txt")
print("   - outputs/fase6_plots.png")
