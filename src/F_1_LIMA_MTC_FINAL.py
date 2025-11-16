# ===============================================
# FASE 1 — Georreferenciación (MEJORADA: merge + diagnóstico)
# ===============================================
import os, unicodedata
import pandas as pd
import geopandas as gpd
import numpy as np
from shapely.geometry import LineString
from shapely.ops import linemerge, unary_union
from tqdm import tqdm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CSV_IN = os.path.join(ROOT, "data", "accidentes_sutran_2020_2021.csv")
VIAS_PATH = os.path.join(ROOT, "data", "red_vial_nacional.geojson")
OUT_GEOJSON = os.path.join(ROOT, "outputs", "tramos_georreferenciados_LIMA_MTC.geojson")
OUT_CSV = os.path.join(ROOT, "outputs", "tramos_georreferenciados_LIMA_MTC.csv")
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

def normalize_header(s):
    s = str(s).strip()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.upper().replace(" ", "_")

# ---------- 1) cargar accidentes ----------
try:
    df = pd.read_csv(CSV_IN, sep=";", encoding="utf-8")
except UnicodeDecodeError:
    df = pd.read_csv(CSV_IN, sep=";", encoding="latin1")

df.columns = [normalize_header(c) for c in df.columns]
print("Encabezados normalizados:", df.columns.tolist())

# localizar columna CODIGO_VIA tolerando encoding raro
cod_cols = [c for c in df.columns if "CODIGO" in c and "V" in c]
if len(cod_cols) == 0:
    raise RuntimeError(f"No se encontró columna CODIGO_VIA en {CSV_IN}. Encabezados: {list(df.columns)}")
CODIGO_VIA_COL = cod_cols[0]

# filtrar Lima y km numérico
if "DEPARTAMENTO" in df.columns:
    df = df[df["DEPARTAMENTO"].astype(str).str.upper() == "LIMA"].copy()
df["KILOMETRO"] = pd.to_numeric(df["KILOMETRO"], errors="coerce")
df = df[df["KILOMETRO"].notnull()].copy()
df["KILOMETRO"] = df["KILOMETRO"].astype(float)

print(f"Accidentes en Lima: {len(df)} (válidos con km: {len(df)})")

# ---------- 2) cargar red vial ----------
vias = gpd.read_file(VIAS_PATH)
vias.columns = [normalize_header(c) for c in vias.columns]

# si la geometría vino en otra columna (GEOMETRY), arreglarla
if "geometry" not in vias.columns:
    if "GEOMETRY" in vias.columns:
        vias = vias.rename(columns={"GEOMETRY": "geometry"})
    else:
        raise RuntimeError("No se encontró columna geometry/GEOMETRY en red_vial.")

vias = vias.set_geometry("geometry")
# detectar columna de referencia (ref/codruta/...). Escoger la primera coincidencia razonable.
ref_candidates = ["CODRUTA","REF","CODIGO","CODIGO_RUTA","ID","NOMBRE"]
REF_COL = None
for r in ref_candidates:
    if r in vias.columns:
        REF_COL = r
        break
if REF_COL is None:
    # fallback: cualquier columna string no-geometry
    for c in vias.columns:
        if c != "geometry" and vias[c].dtype == object:
            REF_COL = c
            break
if REF_COL is None:
    raise RuntimeError("No se encontró columna de referencia en red_vial.")

vias = vias[[REF_COL, "geometry"]].copy().rename(columns={REF_COL: "ref"})
vias = vias.to_crs(epsg=4326)  # dejar 4326 para exportación
vias_utm = vias.to_crs(epsg=32718)  # para medidas en metros

print(f"Vías cargadas desde MTC: {len(vias)} segmentos únicos")

# ---------- 3) Pre-procesar: crear geometría ensamblada por ref (merge + linemerge) ----------
from collections import defaultdict
merged_geoms = {}
lengths_m = {}
group = vias_utm.groupby(vias_utm["ref"].astype(str).str.upper())

for key, g in group:
    geoms = list(g.geometry.values)
    if len(geoms) == 1:
        merged = geoms[0]
    else:
        union = unary_union(geoms)
        merged = linemerge(union)
        # si sigue siendo MultiLineString, elegir el LineString más largo
        try:
            from shapely.geometry import MultiLineString
            if merged.geom_type == "MultiLineString":
                parts = list(merged.geoms)
                parts_sorted = sorted(parts, key=lambda p: p.length, reverse=True)
                merged = parts_sorted[0]
        except Exception:
            pass
    merged_geoms[key] = merged
    lengths_m[key] = merged.length

# helper: interpolate using merged geom, NO clamping; si km > length -> return None (log)
def interpolate_point_on_ref(ref_code, km):
    key = str(ref_code).upper()
    if key not in merged_geoms:
        return None
    geom = merged_geoms[key]
    if geom is None or not isinstance(geom, LineString):
        return None
    distance_m = float(km) * 1000.0
    if distance_m < 0:
        return None
    total_len = geom.length
    if distance_m > total_len:
        # NO queremos clamar al extremo porque produce duplicados.
        # Devolvemos None para que quede sin georreferenciar y podamos diagnosticarlo.
        return None
    pt = geom.interpolate(distance_m)
    # devolver en EPSG:4326
    pt_4326 = gpd.GeoSeries([pt], crs="EPSG:32718").to_crs(epsg=4326).iloc[0]
    return pt_4326

# ---------- 4) Georreferenciar todas las filas, con diagnóstico ----------
coords, lats, lons = [], [], []
not_found_refs = defaultdict(int)
clipped_cases = 0
missing_geoms = 0

print("Georreferenciando con geometrías mergeadas (sin clamping)...")
for _, row in tqdm(df.iterrows(), total=len(df)):
    ref_code = row[CODIGO_VIA_COL]
    km = row["KILOMETRO"]
    pt = interpolate_point_on_ref(ref_code, km)
    if pt is None:
        # contar razones: ref inexistente o km>longitud
        if str(ref_code).upper() not in merged_geoms:
            not_found_refs[str(ref_code).upper()] += 1
            missing_geoms += 1
        else:
            # km > longitud (potencial causa de duplicados previos)
            clipped_cases += 1
        coords.append(None); lats.append(np.nan); lons.append(np.nan)
    else:
        coords.append(pt); lats.append(pt.y); lons.append(pt.x)

df["geometry"] = coords
df["lat"] = lats
df["lon"] = lons

gdf = gpd.GeoDataFrame(df[df["geometry"].notnull()], geometry="geometry", crs="EPSG:4326")
gdf.to_file(OUT_GEOJSON, driver="GeoJSON")
gdf.to_csv(OUT_CSV, index=False)

# ---------- 5) Resumen ----------
print("\n===================================")
print("✅ Georreferenciación completada (MEJORADA).")
print(f"Total registros procesados: {len(df)}")
print(f"Georreferenciados: {len(gdf)}")
print(f"Sin geometría (ref no encontrado): {missing_geoms}")
print(f"Casos km>longitud_vía (no clamped): {clipped_cases}")
print(f"Ficheros generados: {OUT_GEOJSON}, {OUT_CSV}")
print("===================================\n")

# Guardar diagnóstico simple
diag = pd.DataFrame([
    {"ref": k, "length_m": v} for k, v in lengths_m.items()
])
diag = diag.sort_values("length_m", ascending=False).head(50)
diag.to_csv(os.path.join(os.path.dirname(OUT_CSV), "diagnostico_ref_longitudes_top50.csv"), index=False)
print("Diagnóstico guardado: diagnostico_ref_longitudes_top50.csv")
