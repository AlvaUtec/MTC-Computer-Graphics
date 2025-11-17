# ===============================================
# FASE 6 — UNIÓN ESPACIAL Y ANÁLISIS ESTADÍSTICO (ROBUST)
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
from shapely import wkt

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

def read_csv_flexible(path):
    """Intentar leer CSV probando codings y separadores sensiblemente."""
    # intenta autodetectar separador con engine python (acepta sep=None)
    for enc in ("utf-8", "latin1", "cp1252"):
        try:
            df = pd.read_csv(path, sep=None, engine="python", encoding=enc)
            return df
        except Exception:
            pass
    # intento final más simple
    return pd.read_csv(path, encoding="latin1", low_memory=False)

def extract_latlon_from_geometry_column(df, geom_col_name):
    """Si la columna geom es WKT 'POINT (lon lat)' o similar, extraer lat, lon."""
    lat_col = "lat"
    lon_col = "lon"
    try:
        # algunos CSV pueden traer geometría como dicts/strings 'POINT (...)'
        sample = df[geom_col_name].dropna().iloc[0]
        if isinstance(sample, str):
            # parse WKT -> shapely
            geom_series = df[geom_col_name].apply(lambda x: wkt.loads(x) if isinstance(x, str) else None)
            df[lon_col] = geom_series.apply(lambda g: g.x if g is not None else None)
            df[lat_col] = geom_series.apply(lambda g: g.y if g is not None else None)
            return df
        else:
            # si ya es geometría (rare cuando venimos de pd.read_csv), intentar convertir a GeoDataFrame
            try:
                gdf = gpd.GeoDataFrame(df, geometry=geom_col_name)
                df[lon_col] = gdf.geometry.x
                df[lat_col] = gdf.geometry.y
                return df
            except Exception:
                return df
    except Exception:
        return df

# ---------------- 1) CARGAR ACCIDENTES ----------------
print("1) Cargando datos de accidentes...")

# leer con separador ';' por si corresponde (SUTRAN usa ';' muchas veces)
try:
    acc = pd.read_csv(ACC_CSV, sep=";", encoding="utf-8", low_memory=False)
except Exception:
    acc = pd.read_csv(ACC_CSV, sep=";", encoding="latin1", low_memory=False)

orig_cols = list(acc.columns)
print("Encabezados normalizados:", [normalize_col(c) for c in orig_cols])

# identificar columnas críticas (robusto)
col_codigo = find_column_by_candidates(orig_cols, ["CODIGO_VIA", "CODIGO_V�A", "CODIGO_VÍA", "CODIGO_V", "CODRUTA", "CODVIA"])
col_km     = find_column_by_candidates(orig_cols, ["KILOMETRO", "KM", "KILOM"])
col_falle  = find_column_by_candidates(orig_cols, ["FALLEC", "FALLECIDOS", "FALLECIDO"])
col_heridos= find_column_by_candidates(orig_cols, ["HERIDOS", "HERID"])
col_hora   = find_column_by_candidates(orig_cols, ["HORA", "HORARIO"])
col_fecha  = find_column_by_candidates(orig_cols, ["FECHA", "FECHA_CORTE"])

if not all([col_codigo, col_km, col_falle]):
    raise ValueError(f"No se encontraron columnas CODIGO_VIA/KILOMETRO/FALLECIDOS en {ACC_CSV}. Encabezados: {orig_cols}")

# renombrar a nombres estándar
acc = acc.rename(columns={
    col_codigo: "CODIGO_VIA",
    col_km: "KILOMETRO",
    col_falle: "FALLECIDOS",
    col_heridos: "HERIDOS" if col_heridos else "HERIDOS",
    col_hora: "HORA" if col_hora else "HORA",
    col_fecha: "FECHA" if col_fecha else "FECHA"
})

# coerción numérica y limpieza
acc["KILOMETRO"] = pd.to_numeric(acc["KILOMETRO"], errors="coerce")
acc["FALLECIDOS"] = pd.to_numeric(acc["FALLECIDOS"], errors="coerce")
acc["HERIDOS"] = pd.to_numeric(acc["HERIDOS"], errors="coerce")
acc = acc[acc["KILOMETRO"].notnull()].copy()
acc["FALLECIDOS"] = acc["FALLECIDOS"].fillna(0).astype(int)
acc["HERIDOS"] = acc["HERIDOS"].fillna(0).astype(int)
acc["FALLECIDO_BIN"] = acc["FALLECIDOS"].apply(lambda x: 1 if x > 0 else 0)

print(f"Accidentes con km válido: {len(acc)}")

# ---------------- 2) CARGAR TRAMOS CLASIFICADOS (geojson) ----------------
print("2) Cargando tramos clasificados (GeoJSON)...")
tramos = gpd.read_file(TRAMOS_GEOJSON)
required_cols = ["tipo_tramo", "curvature_score", "geometry"]
for c in required_cols:
    if c not in tramos.columns:
        raise ValueError(f"El GeoJSON de tramos debe contener '{c}'. Columnas encontradas: {list(tramos.columns)}")

tramos = tramos.to_crs(epsg=4326)

# ---------------- 3) GEOREFERENCIAR ACCIDENTES ----------------
print("3) Georreferenciando accidentes (lat/lon o mapping por COD+KM)...")

if ("lat" in acc.columns and "lon" in acc.columns) or ("LAT" in acc.columns and "LON" in acc.columns):
    # si ya vienen lat/lon en accidentes
    if "lat" not in acc.columns and "LAT" in acc.columns:
        acc = acc.rename(columns={"LAT":"lat", "LON":"lon"})
    acc_gdf = gpd.GeoDataFrame(acc, geometry=gpd.points_from_xy(acc["lon"], acc["lat"]), crs="EPSG:4326")
    print(" - Usando lat/lon presentes en el CSV de accidentes.")
else:
    # fallback: usar archivo de tramos georreferenciados para mapear CODIGO_VIA + KILOMETRO -> lat/lon
    if not os.path.exists(TRAMOS_GEOREF_CSV):
        raise FileNotFoundError(f"No hay lat/lon en accidentes y falta {TRAMOS_GEOREF_CSV}")
    print(f" - Leyendo tramos georreferenciados desde {TRAMOS_GEOREF_CSV} (intento flexible)...")
    geo_ref = read_csv_flexible(TRAMOS_GEOREF_CSV)

    # Normalizar nombres dict
    geo_ref_cols = {normalize_col(c): c for c in geo_ref.columns}

    # Posibles candidatos para cada campo
    cod_candidates = ["CODIGO_VIA","CODIGO_VIA","CODIGO_V�A","CODIGO_VÍA","CODRUTA","CODVIA","REF","CODIGO"]
    km_candidates  = ["KILOMETRO","KM","KILOM","K_M","K"]
    lat_candidates = ["LAT","LATITUD","Y","Y_COORD","LATITUDE"]
    lon_candidates = ["LON","LONG","LONGITUD","X","X_COORD","LONGITUDE"]

    cod_col = None
    km_col = None
    lat_col = None
    lon_col = None
    geom_col = None

    for cand in cod_candidates:
        if normalize_col(cand) in geo_ref_cols:
            cod_col = geo_ref_cols[normalize_col(cand)]; break
    for cand in km_candidates:
        if normalize_col(cand) in geo_ref_cols:
            km_col = geo_ref_cols[normalize_col(cand)]; break
    for cand in lat_candidates:
        if normalize_col(cand) in geo_ref_cols:
            lat_col = geo_ref_cols[normalize_col(cand)]; break
    for cand in lon_candidates:
        if normalize_col(cand) in geo_ref_cols:
            lon_col = geo_ref_cols[normalize_col(cand)]; break
    # detectar columna geometry si existe (WKT o similar)
    for c in geo_ref.columns:
        if normalize_col(c) == "GEOMETRY" or normalize_col(c).startswith("POINT") or "GEOM" in normalize_col(c):
            geom_col = c
            break

    # Si hay columna geometry y no hay lat/lon, intentar extraer
    if geom_col is not None and (lat_col is None or lon_col is None):
        print(f"   - Se encontró columna '{geom_col}' en tramos, intentando extraer lat/lon desde geometría...")
        geo_ref = extract_latlon_from_geometry_column(geo_ref, geom_col)
        # actualizar mapa de columnas
        geo_ref_cols = {normalize_col(c): c for c in geo_ref.columns}
        if normalize_col("LAT") in geo_ref_cols:
            lat_col = geo_ref_cols[normalize_col("LAT")]
        if normalize_col("LON") in geo_ref_cols:
            lon_col = geo_ref_cols[normalize_col("LON")]

    # Si no encontramos lat/lon todavía, buscar X/Y alternativas
    if lat_col is None or lon_col is None:
        maybe_x = geo_ref_cols.get(normalize_col("X")) or geo_ref_cols.get(normalize_col("LONGITUD")) or geo_ref_cols.get(normalize_col("LONG"))
        maybe_y = geo_ref_cols.get(normalize_col("Y")) or geo_ref_cols.get(normalize_col("LATITUD")) or geo_ref_cols.get(normalize_col("LAT"))
        if maybe_x and maybe_y:
            lon_col = maybe_x
            lat_col = maybe_y

    # Diagnóstico final
    print("   - Columnas detectadas en tramos georef:")
    print(f"       codigo: {cod_col}, km: {km_col}, lat: {lat_col}, lon: {lon_col}, geom: {geom_col}")

    if not all([cod_col, km_col, lat_col, lon_col]):
        raise ValueError("El archivo de tramos georreferenciados no contiene columnas COD/KM/LAT/LON esperadas. "
                         f"Columnas disponibles: {list(geo_ref.columns)}")

    # renombrar columnas para merge
    geo_ref = geo_ref.rename(columns={cod_col:"CODIGO_VIA", km_col:"KILOMETRO", lat_col:"lat", lon_col:"lon"})
    geo_ref["KILOMETRO"] = pd.to_numeric(geo_ref["KILOMETRO"], errors="coerce")
    # opcional: normalizar CODIGO_VIA string (remover espacios)
    geo_ref["CODIGO_VIA"] = geo_ref["CODIGO_VIA"].astype(str).str.strip()

    # merge
    acc = acc.merge(geo_ref[["CODIGO_VIA","KILOMETRO","lat","lon"]], on=["CODIGO_VIA","KILOMETRO"], how="left")
    n_mapped = acc["lat"].notnull().sum()
    print(f"   mapeados {n_mapped} accidentes con coordenadas desde tramos.")
    acc = acc[acc["lat"].notnull()].copy()
    acc_gdf = gpd.GeoDataFrame(acc, geometry=gpd.points_from_xy(acc["lon"], acc["lat"]), crs="EPSG:4326")

# ---------------- 4) JOIN ESPACIAL NEAREST ----------------
print("4) Ejecutando sjoin_nearest (accidente -> tramo más cercano)...")
joined = gpd.sjoin_nearest(acc_gdf, tramos[["tipo_tramo","curvature_score","geometry"]], how="left", distance_col="dist_deg")

# Reproyectar a UTM (métrico) para medición precisa
acc_utm = acc_gdf.to_crs(epsg=32718)
tramos_utm = tramos.to_crs(epsg=32718)

# Calcular distancia en metros al tramo matched usando index_right
dist_m = []
for idx, row in joined.iterrows():
    idx_right = row.get("index_right", None)
    if pd.isna(idx_right):
        dist_m.append(np.nan)
    else:
        try:
            p_acc = acc_utm.loc[idx].geometry
        except KeyError:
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

df_log = joined_valid.copy()
df_log["is_curvo"] = (df_log["tipo_tramo"] == "CURVO").astype(int)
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

# ---------------- 7.a) ANÁLISIS POR MODALIDAD ----------------
print("7.a) Generando gráficas por MODALIDAD...")

# detectar columna de modalidad en tramos o en joined (robusto)
mod_col_tramos = find_column_by_candidates(list(tramos.columns), ["MODALIDAD","MODALITY","TIPO_ACCIDENTE","MOD"])
mod_col_joined = find_column_by_candidates(list(joined.columns), ["MODALIDAD","MODALITY","TIPO_ACCIDENTE","MOD"])

# Inicializar columna 'modalidad' en joined
joined["modalidad"] = None

# 1) si tramos contiene MODALIDAD -> mapear via index_right (sjoin_nearest dejó index_right)
if mod_col_tramos is not None and "index_right" in joined.columns:
    try:
        # crear mapeo seguro (usar .get con int(index_right))
        def map_modality(idx):
            try:
                if pd.isna(idx):
                    return None
                i = int(idx)
                return tramos.at[i, mod_col_tramos]
            except Exception:
                return None
        joined["modalidad"] = joined["index_right"].apply(map_modality)
    except Exception:
        joined["modalidad"] = None

# 2) fallback: si joined ya trae MODALIDAD en alguna columna, usarla
if joined["modalidad"].isnull().all() and mod_col_joined is not None:
    joined["modalidad"] = joined[mod_col_joined].astype(str).replace("nan", None)

# 3) fallback extra: si 'MODALIDAD' en acc (antes del join) puede haber sido copiada -> usarla directamente
if joined["modalidad"].isnull().all() and "MODALIDAD" in joined.columns:
    joined["modalidad"] = joined["MODALIDAD"].astype(str).replace("nan", None)

# Normalizar strings
joined["modalidad"] = joined["modalidad"].fillna("UNKNOWN").astype(str).str.upper().str.strip()

# Filtrar solo registros con modalidad conocida (para gráficas)
df_mod = joined.copy()
if df_mod.shape[0] == 0:
    print("   > No hay registros en 'joined' para analizar por modalidad.")
else:
    # Pivot: conteo por modalidad x tipo_tramo
    pivot_mod = pd.crosstab(df_mod["modalidad"], df_mod["tipo_tramo"])
    pivot_mod["total"] = pivot_mod.sum(axis=1)
    pivot_mod = pivot_mod.sort_values("total", ascending=False)

    # Guardar tabla resumen
    pivot_mod.to_csv(os.path.join(OUT_DIR, "fase6_modalidad_counts_by_tipo.csv"))

    # 1) Stacked bar: tipo_tramo por modalidad (top 20 modalidades)
    top_mods = pivot_mod.head(20).drop(columns=["total"], errors="ignore")
    fig, ax = plt.subplots(figsize=(12,7))
    top_mods.plot(kind="bar", stacked=True, ax=ax)
    ax.set_xlabel("Modalidad")
    ax.set_ylabel("Conteo de accidentes (matched)")
    ax.set_title("Distribución de tipo_tramo por modalidad (top 20 modalidades)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    stacked_path = os.path.join(OUT_DIR, "fase6_modalidad_stacked.png")
    plt.savefig(stacked_path, dpi=150)
    plt.close()
    print(f"   - Stacked bar guardada en: {stacked_path}")

    # 2) Pie charts: para las N modalidades más frecuentes (N<=6)
    N = 6
    topN = pivot_mod.head(N).drop(columns=["total"], errors="ignore")
    n = len(topN)
    if n > 0:
        cols = 2
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(8*cols, 5*rows))
        axes = axes.flatten()
        for i, (mod_name, row_counts) in enumerate(topN.iterrows()):
            counts = row_counts.drop(labels=[c for c in ["total"] if c in row_counts.index], errors="ignore")
            axes[i].pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90)
            axes[i].set_title(f"{mod_name} (n={int(pivot_mod.loc[mod_name,'total'])})")
        # desactivar ejes sobrantes
        for j in range(i+1, len(axes)):
            axes[j].axis("off")
        plt.suptitle("Distribución tipo_tramo por modalidad (top {})".format(n))
        plt.tight_layout(rect=[0,0,1,0.96])
        pies_path = os.path.join(OUT_DIR, "fase6_modalidad_pies.png")
        plt.savefig(pies_path, dpi=150)
        plt.close()
        print(f"   - Pie charts guardados en: {pies_path}")

    # 3) Fatality rate por modalidad (ordenar por número de accidentes)
    grp = df_mod.groupby("modalidad").agg(
        accidentes_totales = ("FALLECIDO_BIN","size"),
        fallecidos_totales = ("FALLECIDO_BIN","sum")
    ).reset_index()
    grp["fatality_rate"] = grp["fallecidos_totales"] / grp["accidentes_totales"].replace(0, np.nan)
    grp = grp.sort_values("accidentes_totales", ascending=False)
    grp.to_csv(os.path.join(OUT_DIR, "fase6_modalidad_metrics.csv"), index=False)

    # Plot top 20 by accidentes
    topN = grp.head(20)
    fig, ax = plt.subplots(figsize=(12,6))
    sns.barplot(data=topN, x="modalidad", y="fatality_rate", palette="muted", ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_ylabel("Tasa de mortalidad (fallecidos / accidentes)")
    ax.set_title("Fatality rate por modalidad (top 20 por número de accidentes)")
    plt.tight_layout()
    death_path = os.path.join(OUT_DIR, "fase6_modalidad_fatality.png")
    plt.savefig(death_path, dpi=150)
    plt.close()
    print(f"   - Fatality plot guardado en: {death_path}")

print("7.a) Análisis por modalidad completado.")
# --------------------------

print("\n✅ Fase 6 completada correctamente.")
print("   - outputs/fase6_metrics_by_tramo.csv")
print("   - outputs/fase6_stats.txt")
print("   - outputs/fase6_plots.png")
# ===============================================