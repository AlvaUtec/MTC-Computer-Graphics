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
ACC_CSV = "outputs/accidentes_con_peaje.csv"   #CSV reestringido de Lima
TRAMOS_GEOJSON = "outputs/tramos_clasificados.geojson"
TRAMOS_GEOREF_CSV = "outputs/tramos_georreferenciados_LIMA_MTC.csv"  # fallback para lat/lon si no vienen en ACC_CSV
OUT_DIR = "resultados"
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
    acc = pd.read_csv(ACC_CSV, sep=",", encoding="utf-8", low_memory=False)
except Exception:
    acc = pd.read_csv(ACC_CSV, sep=",", encoding="latin1", low_memory=False)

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

# ---------------- 1.5) CARGAR FLUJO VEHICULAR POR PEAJE ----------------
print("1.5) Cargando flujo vehicular por peaje...")
FLUJO_CSV = "outputs/flujo_vehicular_2020_2021_consolidado.csv"
if os.path.exists(FLUJO_CSV):
    df_flujo = pd.read_csv(FLUJO_CSV)
    # Normalizar nombre de peaje para merge
    df_flujo['peaje'] = df_flujo['peaje'].str.strip().str.upper()
    print(f"   Flujo vehicular cargado: {len(df_flujo)} peajes")
else:
    print(f"   ADVERTENCIA: No se encontró {FLUJO_CSV}. Las métricas normalizadas no estarán disponibles.")
    df_flujo = None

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
joined = joined.sort_values('dist_meters').groupby(level=0).first() #Conservar la distancia mas corta, evitar oversampling

# ---------------- 4.5) MERGE CON FLUJO VEHICULAR ----------------
print("4.5) Haciendo merge con flujo vehicular por peaje...")
if df_flujo is not None and 'PEAJE' in joined.columns:
    # Normalizar columna PEAJE en joined
    joined['PEAJE'] = joined['PEAJE'].astype(str).str.strip().str.upper()
    # Merge con flujo vehicular
    joined = joined.merge(
        df_flujo.rename(columns={'peaje': 'PEAJE'}),
        on='PEAJE',
        how='left'
    )
    joined['cantidad_total'] = joined['cantidad_total'].fillna(0)
    n_con_flujo = (joined['cantidad_total'] > 0).sum()
    print(f"   {n_con_flujo} accidentes con flujo vehicular asignado")
else:
    joined['cantidad_total'] = 0
    print("   No se pudo hacer merge con flujo vehicular (falta columna PEAJE o archivo de flujo)")

joined.to_csv(os.path.join(OUT_DIR, "flujo.csv"), index=True)

# ---------------- 5) MÉTRICAS AGREGADAS POR TIPO ----------------
print("5) Calculando métricas agregadas por tipo_tramo...")
joined["tipo_tramo"] = joined["tipo_tramo"].fillna("UNKNOWN")

rows = []
for tipo in joined["tipo_tramo"].unique():
    s = joined[joined["tipo_tramo"] == tipo]

    # Métricas absolutas
    accidentes_totales = len(s)
    fallecidos_totales = int(s["FALLECIDO_BIN"].sum())
    heridos_totales = int(s["HERIDOS"].sum()) if "HERIDOS" in s.columns else 0
    distancia_media_m = float(s["dist_meters"].mean()) if not s["dist_meters"].isna().all() else np.nan

    # Flujo vehicular total de accidentes en este tipo de tramo
    flujo_total = s['cantidad_total'].sum() if 'cantidad_total' in s.columns else 0

    # Métricas NORMALIZADAS (por millón de vehículos)
    if flujo_total > 0:
        tasa_accidentes_norm = (accidentes_totales / flujo_total) * 1_000_000
        tasa_fallecidos_norm = (fallecidos_totales / flujo_total) * 1_000_000
        tasa_heridos_norm = (heridos_totales / flujo_total) * 1_000_000
    else:
        tasa_accidentes_norm = np.nan
        tasa_fallecidos_norm = np.nan
        tasa_heridos_norm = np.nan

    rows.append({
        "tipo_tramo": tipo,
        "accidentes_totales": accidentes_totales,
        "fallecidos_totales": fallecidos_totales,
        "heridos_totales": heridos_totales,
        "flujo_vehicular_total": flujo_total,
        # NUEVAS MÉTRICAS NORMALIZADAS
        "tasa_accidentes_por_millon": tasa_accidentes_norm,
        "tasa_fallecidos_por_millon": tasa_fallecidos_norm,
        "tasa_heridos_por_millon": tasa_heridos_norm,
        "distancia_media_m": distancia_media_m
    })

metrics = pd.DataFrame(rows)
n_tramos_by_type = tramos.groupby("tipo_tramo").size().rename("n_tramos").reset_index()
metrics = metrics.merge(n_tramos_by_type, on="tipo_tramo", how="left")
metrics["accidentes_por_tramo"] = metrics["accidentes_totales"] / metrics["n_tramos"].replace(0, np.nan)
metrics["fatality_rate"] = metrics["fallecidos_totales"] / metrics["accidentes_totales"].replace(0, np.nan)
metrics.to_csv(os.path.join(OUT_DIR, "fase6_metrics_by_tramo.csv"), index=False)

# ---------------- 6) PRUEBAS ESTADÍSTICAS (NORMALIZADAS POR FLUJO VEHICULAR) ----------------
print("6) Pruebas estadísticas con datos normalizados...")

# Filtrar solo accidentes con flujo vehicular válido (> 0)
joined_with_flow = joined[joined['cantidad_total'] > 0].copy()
print(f"   Accidentes con flujo vehicular válido: {len(joined_with_flow)} de {len(joined)}")

if len(joined_with_flow) < 10:
    print("   ADVERTENCIA: Pocos accidentes con flujo vehicular. Las pruebas estadísticas pueden no ser confiables.")
    print("   Se realizarán pruebas con datos absolutos como fallback.")
    joined_for_stats = joined.copy()
    use_normalized = False
else:
    joined_for_stats = joined_with_flow.copy()
    use_normalized = True

# Crear variable normalizada: tasa de riesgo individual (peso por exposición)
# Cada accidente se "pondera" inversamente por el flujo vehicular de su peaje
if use_normalized:
    # Tasa individual: 1 / flujo_total (representa "probabilidad" por vehículo)
    joined_for_stats['peso_exposicion'] = 1.0 / joined_for_stats['cantidad_total']
else:
    joined_for_stats['peso_exposicion'] = 1.0

# ===== 6.1) CHI-CUADRADO con tasas agregadas normalizadas =====
# En lugar de contingencia de conteos, comparamos tasas normalizadas por tipo
print("   6.1) Test de proporciones con tasas normalizadas...")

# Calcular tasas normalizadas por tipo_tramo
stats_by_tipo = []
for tipo in joined_for_stats["tipo_tramo"].unique():
    s = joined_for_stats[joined_for_stats["tipo_tramo"] == tipo]
    n_acc = len(s)
    n_fall = s["FALLECIDO_BIN"].sum()
    flujo = s['cantidad_total'].sum()

    if flujo > 0:
        tasa_fall_norm = (n_fall / flujo) * 1_000_000
    else:
        tasa_fall_norm = 0

    stats_by_tipo.append({
        'tipo_tramo': tipo,
        'n_accidentes': n_acc,
        'n_fallecidos': int(n_fall),
        'flujo_total': flujo,
        'tasa_fallecidos_por_millon': tasa_fall_norm
    })

df_stats_tipo = pd.DataFrame(stats_by_tipo)

# Para Chi-cuadrado, usamos tabla de contingencia estándar (conteos)
# pero agregamos análisis de tasas normalizadas como contexto
ct = pd.crosstab(joined_for_stats["tipo_tramo"], joined_for_stats["FALLECIDO_BIN"])
chi2, p_chi, dof, _ = chi2_contingency(ct + 0.0)

# Nota: Chi-cuadrado tradicional no considera flujo. Para análisis robusto,
# usaremos regresión logística con flujo como offset (abajo)

# ===== 6.2) T-TEST comparando curvature_score (ajustado por flujo) =====
print("   6.2) t-test con curvature_score (ponderado por exposición)...")

joined_valid = joined_for_stats.dropna(subset=["curvature_score"]).copy()

# Crear grupos ponderados: cada observación se repite según su peso de exposición
# Alternativa: usar test ponderado o comparar medias directas con peso
falle = joined_valid[joined_valid["FALLECIDO_BIN"] == 1]["curvature_score"]
no_falle = joined_valid[joined_valid["FALLECIDO_BIN"] == 0]["curvature_score"]

# Para un t-test simple (no ponderado por flujo, ya que curvature_score es métrica geométrica)
# Nota: curvature_score es propiedad del tramo, no del accidente individual,
# por lo que el flujo vehicular no debería afectar directamente esta comparación
if len(falle) >= 2 and len(no_falle) >= 2:
    t_stat, p_t = ttest_ind(falle, no_falle, equal_var=False, nan_policy="omit")
else:
    t_stat, p_t = np.nan, np.nan

# ===== 6.3) REGRESIÓN LOGÍSTICA con flujo vehicular como OFFSET =====
print("   6.3) Regresión logística con flujo vehicular como offset...")

df_log = joined_valid.copy()
df_log["is_curvo"] = (df_log["tipo_tramo"] == "CURVO").astype(int)
df_log["is_semicurvo"] = (df_log["tipo_tramo"] == "SEMICURVO").astype(int)

# Crear logaritmo del flujo vehicular como offset (exposición)
# El offset permite modelar TASAS en lugar de conteos
if use_normalized:
    df_log['log_flujo'] = np.log(df_log['cantidad_total'].replace(0, 1))  # evitar log(0)
else:
    df_log['log_flujo'] = 0  # sin offset si no hay flujo

y = df_log["FALLECIDO_BIN"].astype(int)

# Modelo 1: Sin offset (datos absolutos, para comparación)
X_simple = df_log[["curvature_score", "is_curvo"]].fillna(0)
X_simple = sm.add_constant(X_simple)
try:
    logit_simple = sm.Logit(y, X_simple).fit(disp=0)
    logit_simple_summary = logit_simple.summary().as_text()
except Exception as e:
    logit_simple_summary = f"Logit simple error: {e}"

# Modelo 2: Con offset de flujo vehicular (datos normalizados)
# El offset ajusta por la exposición (volumen de tráfico)
X_offset = df_log[["curvature_score", "is_curvo"]].fillna(0)
X_offset = sm.add_constant(X_offset)
try:
    if use_normalized:
        logit_offset = sm.Logit(y, X_offset, offset=df_log['log_flujo']).fit(disp=0)
        logit_offset_summary = logit_offset.summary().as_text()
    else:
        logit_offset_summary = "No disponible (falta flujo vehicular)"
except Exception as e:
    logit_offset_summary = f"Logit offset error: {e}"

# Modelo 3: Flujo como variable explicativa (alternativa)
X_with_flow = df_log[["curvature_score", "is_curvo", "log_flujo"]].fillna(0)
X_with_flow = sm.add_constant(X_with_flow)
try:
    logit_with_flow = sm.Logit(y, X_with_flow).fit(disp=0)
    logit_with_flow_summary = logit_with_flow.summary().as_text()
except Exception as e:
    logit_with_flow_summary = f"Logit with flow error: {e}"

# ===== 6.4) GUARDAR RESULTADOS =====
with open(os.path.join(OUT_DIR, "fase6_stats.txt"), "w", encoding="utf-8") as f:
    f.write("=" * 80 + "\n")
    f.write("ANÁLISIS ESTADÍSTICO CON DATOS NORMALIZADOS POR FLUJO VEHICULAR\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"Nota: Se utilizaron {len(joined_for_stats)} accidentes ")
    if use_normalized:
        f.write("con flujo vehicular válido (normalización activa).\n\n")
    else:
        f.write("(normalización NO disponible, análisis con datos absolutos).\n\n")

    f.write("-" * 80 + "\n")
    f.write("1) TASAS NORMALIZADAS POR TIPO DE TRAMO (por millón de vehículos)\n")
    f.write("-" * 80 + "\n")
    f.write(df_stats_tipo.to_string(index=False))
    f.write("\n\n")

    f.write("-" * 80 + "\n")
    f.write("2) CHI-CUADRADO (tipo_tramo vs fallecido) - CONTEOS ABSOLUTOS\n")
    f.write("-" * 80 + "\n")
    f.write(f"chi2 = {chi2:.4f}, p = {p_chi:.6f}, dof = {dof}\n")
    f.write("Nota: Este test usa conteos absolutos. Para análisis ajustado por flujo,\n")
    f.write("      consultar la regresión logística con offset (más abajo).\n")
    f.write("\nContingency table (conteos):\n")
    f.write(ct.to_string())
    f.write("\n\n")

    f.write("-" * 80 + "\n")
    f.write("3) T-TEST (curvature_score: fallecido vs no-fallecido)\n")
    f.write("-" * 80 + "\n")
    f.write(f"t_stat = {t_stat}, p = {p_t}\n")
    f.write("Nota: curvature_score es una métrica geométrica del tramo, no del accidente.\n")
    f.write("      Este test no se normaliza por flujo vehicular.\n\n")

    f.write("=" * 80 + "\n")
    f.write("4) REGRESIÓN LOGÍSTICA - TRES MODELOS\n")
    f.write("=" * 80 + "\n\n")

    f.write("-" * 80 + "\n")
    f.write("MODELO 1: Sin ajuste por flujo vehicular (DATOS ABSOLUTOS)\n")
    f.write("-" * 80 + "\n")
    f.write(logit_simple_summary)
    f.write("\n\n")

    f.write("-" * 80 + "\n")
    f.write("MODELO 2: Con OFFSET de log(flujo vehicular) (TASAS NORMALIZADAS)\n")
    f.write("-" * 80 + "\n")
    f.write("Este modelo ajusta por la exposición (volumen de tráfico).\n")
    f.write("Los coeficientes representan el efecto sobre la TASA de fallecimientos,\n")
    f.write("no sobre el conteo absoluto.\n")
    f.write("-" * 80 + "\n")
    f.write(logit_offset_summary)
    f.write("\n\n")

    f.write("-" * 80 + "\n")
    f.write("MODELO 3: Con log(flujo) como variable explicativa\n")
    f.write("-" * 80 + "\n")
    f.write("Este modelo trata el flujo como un predictor más.\n")
    f.write("-" * 80 + "\n")
    f.write(logit_with_flow_summary)
    f.write("\n\n")

    f.write("=" * 80 + "\n")
    f.write("INTERPRETACIÓN\n")
    f.write("=" * 80 + "\n")
    f.write("- MODELO 1 (sin ajuste): Evalúa asociación con conteos absolutos de accidentes.\n")
    f.write("  No controla por exposición (volumen de tráfico).\n\n")
    f.write("- MODELO 2 (con offset): **RECOMENDADO para análisis normalizado**.\n")
    f.write("  Ajusta por exposición vehicular usando offset. Los coeficientes miden el\n")
    f.write("  efecto sobre la TASA de mortalidad por vehículo-kilómetro.\n\n")
    f.write("- MODELO 3 (flujo como variable): Permite ver si mayor flujo vehicular\n")
    f.write("  está asociado con mayor/menor mortalidad, controlando por geometría.\n")
    f.write("=" * 80 + "\n")

# ---------------- 7) GRAFICAS ----------------
print("7) Generando gráficas...")

# Primera figura: métricas básicas
plt.figure(figsize=(12,10))

plt.subplot(2,2,1)
sns.countplot(data=joined, x="tipo_tramo", order=["RECTO","SEMICURVO","CURVO"])
plt.title("Accidentes por tipo de tramo (absoluto)")

plt.subplot(2,2,2)
sns.boxplot(x="FALLECIDO_BIN", y="curvature_score", data=joined_valid)
plt.title("Curvature score: fallecido vs no-fallecido")

plt.subplot(2,2,3)
sns.histplot(joined_valid["curvature_score"].dropna(), bins=25, kde=True)
plt.title("Distribución de curvature_score")

plt.subplot(2,2,4)
sns.barplot(data=metrics, x="tipo_tramo", y="fatality_rate", order=["RECTO","SEMICURVO","CURVO"])
plt.title("Tasa de fatalidad por tipo (fallecidos/accidentes)")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fase6_plots.png"), dpi=150)
plt.close()

# Segunda figura: MÉTRICAS NORMALIZADAS POR FLUJO VEHICULAR
print("7.1) Generando gráficas de métricas normalizadas...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Filtrar métricas con flujo válido
metrics_with_flow = metrics[metrics['flujo_vehicular_total'] > 0]

if len(metrics_with_flow) > 0:
    # 1. Tasa de accidentes por millón de vehículos
    ax1 = axes[0, 0]
    sns.barplot(data=metrics_with_flow, x="tipo_tramo", y="tasa_accidentes_por_millon",
                order=["RECTO","SEMICURVO","CURVO"], ax=ax1, palette="Blues_d")
    ax1.set_title("Tasa de accidentes por millón de vehículos")
    ax1.set_ylabel("Accidentes / millón vehículos")
    ax1.set_xlabel("Tipo de tramo")

    # 2. Tasa de fallecidos por millón de vehículos
    ax2 = axes[0, 1]
    sns.barplot(data=metrics_with_flow, x="tipo_tramo", y="tasa_fallecidos_por_millon",
                order=["RECTO","SEMICURVO","CURVO"], ax=ax2, palette="Reds_d")
    ax2.set_title("Tasa de fallecidos por millón de vehículos")
    ax2.set_ylabel("Fallecidos / millón vehículos")
    ax2.set_xlabel("Tipo de tramo")

    # 3. Tasa de heridos por millón de vehículos
    ax3 = axes[1, 0]
    sns.barplot(data=metrics_with_flow, x="tipo_tramo", y="tasa_heridos_por_millon",
                order=["RECTO","SEMICURVO","CURVO"], ax=ax3, palette="Oranges_d")
    ax3.set_title("Tasa de heridos por millón de vehículos")
    ax3.set_ylabel("Heridos / millón vehículos")
    ax3.set_xlabel("Tipo de tramo")

    # 4. Comparación: métricas absolutas vs normalizadas
    ax4 = axes[1, 1]
    metrics_plot = metrics_with_flow.copy()
    # Normalizar para comparación (0-100)
    if metrics_plot['accidentes_totales'].max() > 0:
        metrics_plot['acc_norm_scaled'] = (metrics_plot['accidentes_totales'] / metrics_plot['accidentes_totales'].max()) * 100
    else:
        metrics_plot['acc_norm_scaled'] = 0
    if metrics_plot['tasa_accidentes_por_millon'].max() > 0:
        metrics_plot['tasa_norm_scaled'] = (metrics_plot['tasa_accidentes_por_millon'] / metrics_plot['tasa_accidentes_por_millon'].max()) * 100
    else:
        metrics_plot['tasa_norm_scaled'] = 0

    x_pos = np.arange(len(metrics_plot))
    width = 0.35
    ax4.bar(x_pos - width/2, metrics_plot['acc_norm_scaled'], width, label='Absoluto (normalizado)', alpha=0.8)
    ax4.bar(x_pos + width/2, metrics_plot['tasa_norm_scaled'], width, label='Por millón vehículos (normalizado)', alpha=0.8)
    ax4.set_xlabel("Tipo de tramo")
    ax4.set_ylabel("Valor normalizado (0-100)")
    ax4.set_title("Comparación: Absoluto vs Normalizado por flujo")
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(metrics_plot['tipo_tramo'])
    ax4.legend()
else:
    for ax in axes.flat:
        ax.text(0.5, 0.5, 'Sin datos de flujo vehicular',
                ha='center', va='center', fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fase6_plots_normalizados.png"), dpi=150)
plt.close()
print(f"   - Gráficas normalizadas guardadas en: fase6_plots_normalizados.png")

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

    # 3) Fatality rate y métricas normalizadas por modalidad
    grp = df_mod.groupby("modalidad").agg(
        accidentes_totales = ("FALLECIDO_BIN","size"),
        fallecidos_totales = ("FALLECIDO_BIN","sum"),
        heridos_totales = ("HERIDOS", "sum"),
        flujo_total = ("cantidad_total", "sum")
    ).reset_index()

    # Tasa de fatalidad (relativa)
    grp["fatality_rate"] = grp["fallecidos_totales"] / grp["accidentes_totales"].replace(0, np.nan)

    # Métricas normalizadas por flujo vehicular (por millón de vehículos)
    grp["tasa_accidentes_norm"] = np.where(
        grp["flujo_total"] > 0,
        (grp["accidentes_totales"] / grp["flujo_total"]) * 1_000_000,
        np.nan
    )
    grp["tasa_fallecidos_norm"] = np.where(
        grp["flujo_total"] > 0,
        (grp["fallecidos_totales"] / grp["flujo_total"]) * 1_000_000,
        np.nan
    )
    grp["tasa_heridos_norm"] = np.where(
        grp["flujo_total"] > 0,
        (grp["heridos_totales"] / grp["flujo_total"]) * 1_000_000,
        np.nan
    )

    grp = grp.sort_values("accidentes_totales", ascending=False)
    grp.to_csv(os.path.join(OUT_DIR, "fase6_modalidad_metrics.csv"), index=False)

    # 3a) Plot fatality rate (absoluto)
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

    # 3b) Plot métricas normalizadas por modalidad
    grp_with_flow = grp[grp['flujo_total'] > 0].head(20)
    if len(grp_with_flow) > 0:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # Tasa de accidentes normalizados
        sns.barplot(data=grp_with_flow, x="modalidad", y="tasa_accidentes_norm",
                   palette="Blues_d", ax=axes[0])
        axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45, ha="right")
        axes[0].set_ylabel("Accidentes / millón vehículos")
        axes[0].set_title("Tasa de accidentes por millón de vehículos")

        # Tasa de fallecidos normalizados
        sns.barplot(data=grp_with_flow, x="modalidad", y="tasa_fallecidos_norm",
                   palette="Reds_d", ax=axes[1])
        axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45, ha="right")
        axes[1].set_ylabel("Fallecidos / millón vehículos")
        axes[1].set_title("Tasa de fallecidos por millón de vehículos")

        # Tasa de heridos normalizados
        sns.barplot(data=grp_with_flow, x="modalidad", y="tasa_heridos_norm",
                   palette="Oranges_d", ax=axes[2])
        axes[2].set_xticklabels(axes[2].get_xticklabels(), rotation=45, ha="right")
        axes[2].set_ylabel("Heridos / millón vehículos")
        axes[2].set_title("Tasa de heridos por millón de vehículos")

        plt.tight_layout()
        norm_path = os.path.join(OUT_DIR, "fase6_modalidad_normalizadas.png")
        plt.savefig(norm_path, dpi=150)
        plt.close()
        print(f"   - Métricas normalizadas por modalidad guardadas en: {norm_path}")

print("7.a) Análisis por modalidad completado.")
# --------------------------

print("\n✅ Fase 6 completada correctamente.")
print("\nArchivos generados:")
print("   - outputs/fase6_metrics_by_tramo.csv (incluye métricas normalizadas)")
print("   - outputs/fase6_stats.txt")
print("   - outputs/fase6_plots.png (métricas básicas)")
print("   - outputs/fase6_plots_normalizados.png (NUEVO: tasas por millón de vehículos)")
print("   - outputs/fase6_modalidad_metrics.csv (incluye métricas normalizadas)")
print("   - outputs/fase6_modalidad_normalizadas.png (NUEVO: modalidad normalizada)")
# ===============================================