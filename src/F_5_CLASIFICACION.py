# ===============================================
# FASE 5 — Clasificación de tramo (Curvo vs Recto) [versión combinada]
# ===============================================

import pandas as pd
import numpy as np
import geopandas as gpd
import os

# ---------- 1️⃣ ENTRADAS ----------
GEOMETRIA_CSV = "geometry/curvatura_resultados.csv"
TRAMOS_CSV = "outputs/tramos_georreferenciados_LIMA_MTC.csv"
OUTPUT_PATH = "outputs/tramos_clasificados.geojson"

# ---------- 2️⃣ CARGAR DATOS ----------
print("📊 Cargando métricas de curvatura...")
geom = pd.read_csv(GEOMETRIA_CSV)
print("📍 Cargando tramos georreferenciados...")
tramos = pd.read_csv(TRAMOS_CSV)

if "lat" not in tramos.columns or "lon" not in tramos.columns:
    raise ValueError("El archivo de tramos debe contener columnas 'lat' y 'lon'.")

# ---------- 3️⃣ UNIFICAR MÉTODOS ----------
# Calcular una métrica compuesta por imagen promediando ambos métodos
pivot = geom.pivot_table(
    index="imagen",
    columns="metodo",
    values=["curvatura_media", "curvatura_max", "ang_dev_media", "ang_dev_max"],
    aggfunc="mean"
)

pivot.columns = ['_'.join(col).strip() for col in pivot.columns.values]
pivot = pivot.reset_index()

# Calcular score combinado: pondera segmentación y clásico
pivot["curvature_score"] = (
    0.6 * (pivot["curvatura_media_segmentacion"].fillna(0) + pivot["curvatura_max_segmentacion"].fillna(0)) / 2 +
    0.4 * (pivot["ang_dev_media_clasico"].fillna(0) + pivot["ang_dev_max_clasico"].fillna(0)) / 2
)

# Normalizar score
pivot["curvature_score"] = pivot["curvature_score"].clip(lower=0)
if pivot["curvature_score"].max() > 0:
    pivot["curvature_score"] /= pivot["curvature_score"].max()

# ---------- 4️⃣ CLASIFICAR ----------
def clasificar(score):
    if score < 0.2:
        return "RECTO"
    elif score < 0.5:
        return "SEMICURVO"
    else:
        return "CURVO"

pivot["tipo_tramo"] = pivot["curvature_score"].apply(clasificar)

# ---------- 5️⃣ UNIR CON INFORMACIÓN GEOGRÁFICA ----------
tramos = tramos.reset_index(drop=True)
pivot = pivot.reset_index(drop=True)

# Alinear tamaños
n = min(len(tramos), len(pivot))
tramos = tramos.iloc[:n]
pivot = pivot.iloc[:n]

tramos["curvature_score"] = pivot["curvature_score"].values
tramos["tipo_tramo"] = pivot["tipo_tramo"].values

# ---------- 6️⃣ EXPORTAR GEOJSON ----------
gdf = gpd.GeoDataFrame(
    tramos,
    geometry=gpd.points_from_xy(tramos["lon"], tramos["lat"]),
    crs="EPSG:4326"
)   

os.makedirs("outputs", exist_ok=True)
gdf.to_file(OUTPUT_PATH, driver="GeoJSON")

print("\n✅ Clasificación combinada completada.")
print(f"   Archivo exportado: {OUTPUT_PATH}")
print("\n📈 Distribución de clases:")
print(tramos["tipo_tramo"].value_counts(normalize=True).rename_axis('tipo_tramo').reset_index(name='proportion'))
