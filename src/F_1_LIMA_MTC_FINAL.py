# ===============================================
# FASE 1 — Georreferenciación (LIMA con red vial MTC .geojson)
# ===============================================

import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString
from tqdm import tqdm

# ---------- 1️⃣ CARGAR DATA DE ACCIDENTES ----------
csv_path = "Accidentes de tránsito en carreteras-2020-2021-Sutran.csv"

try:
    df = pd.read_csv(csv_path, sep=";")
except UnicodeDecodeError:
    df = pd.read_csv(csv_path, sep=";", encoding="latin1")

# Normalizar nombres
df.columns = [c.strip().upper() for c in df.columns]

# Filtrar solo Lima
df = df[df["DEPARTAMENTO"].str.upper() == "LIMA"].reset_index(drop=True)
print(f"📍 Registros de accidentes en LIMA: {len(df)}")

# Limpiar valores no numéricos de KILOMETRO
df = df[pd.to_numeric(df["KILOMETRO"], errors="coerce").notnull()]
df["KILOMETRO"] = df["KILOMETRO"].astype(float)
print(f"📉 Registros válidos con km numérico: {len(df)}")

# ---------- 2️⃣ CARGAR RED VIAL NACIONAL (MTC) ----------
vias_path = "red_vial_nacional.geojson"
vias = gpd.read_file(vias_path)

# Renombrar columnas de interés
vias.rename(columns={"codruta": "ref", "trayectoria": "name"}, inplace=True)
vias = vias[["ref", "name", "geometry"]]
vias = vias.to_crs(epsg=4326)
print(f"🛣️ Vías cargadas desde MTC: {len(vias)} segmentos únicos")

# ---------- 3️⃣ FUNCIÓN DE GEOREFERENCIACIÓN ----------
def get_point_from_mtc(ref_code, km_value):
    """
    Busca el tramo de vía según 'ref_code' (ej: PE-1S) y
    devuelve un punto interpolado a la altura del kilómetro indicado.
    """
    try:
        subset = vias[vias["ref"].astype(str).str.contains(ref_code, na=False)]
        if subset.empty:
            return None

        geom = subset.iloc[0].geometry
        if geom.geom_type == "MultiLineString":
            geom = list(geom.geoms)[0]
        if not isinstance(geom, LineString):
            return None

        # reproyectar a CRS métrico (zona UTM 18S aprox. Lima)
        gdf_temp = gpd.GeoDataFrame(geometry=[geom], crs="EPSG:4326").to_crs(epsg=32718)
        geom_m = gdf_temp.geometry.iloc[0]

        # Interpolar km → metros
        pt_m = geom_m.interpolate(km_value * 1000)
        pt = gpd.GeoSeries([pt_m], crs=gdf_temp.crs).to_crs(epsg=4326).iloc[0]
        return pt
    except Exception:
        return None

# ---------- 4️⃣ GEOREFERENCIAR TODOS LOS REGISTROS ----------
coords, lats, lons = [], [], []
for _, row in tqdm(df.iterrows(), total=len(df), desc="📍 Georreferenciando LIMA"):
    pt = get_point_from_mtc(str(row["CODIGO_VÍA"]), float(row["KILOMETRO"]))
    coords.append(pt)
    if pt:
        lats.append(pt.y)
        lons.append(pt.x)
    else:
        lats.append(None)
        lons.append(None)

df["geometry"] = coords
df["lat"] = lats
df["lon"] = lons
df_geo = df[df["geometry"].notnull()]

# ---------- 5️⃣ EXPORTAR RESULTADOS ----------
gdf = gpd.GeoDataFrame(df_geo, geometry="geometry", crs="EPSG:4326")
gdf.to_file("tramos_georreferenciados_LIMA_MTC.geojson", driver="GeoJSON")
df_geo.to_csv("tramos_georreferenciados_LIMA_MTC.csv", index=False, encoding="utf-8")

print(f"\n✅ Exportados {len(df_geo)} tramos georreferenciados de LIMA.")
print("🗺️ Archivos creados:")
print("   • tramos_georreferenciados_LIMA_MTC.geojson  (para QGIS)")
print("   • tramos_georreferenciados_LIMA_MTC.csv      (para Fase 2)")
