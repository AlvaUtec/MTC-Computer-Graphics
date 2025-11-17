#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
F_8_HEATMAPS.py
Generación de heatmaps interactivos con Folium:
 - Heatmap de accidentes
 - Heatmap ponderado por mortalidad
Usa únicamente: outputs/tramos_clasificados.geojson
"""

import os
import geopandas as gpd
import folium
from folium.plugins import HeatMap

# ------------------------------------------
# PATHS
# ------------------------------------------
GEOJSON = "outputs/tramos_clasificados.geojson"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

HM_ACC = os.path.join(OUT_DIR, "heatmap_accidentes_lima.html")
HM_MORT = os.path.join(OUT_DIR, "heatmap_mortalidad_lima.html")

# ------------------------------------------
# 1. Cargar datos
# ------------------------------------------
print("📂 Cargando tramos_clasificados.geojson...")
gdf = gpd.read_file(GEOJSON)

# asegurar columnas
for col in ["lat", "lon", "FALLECIDOS"]:
    if col not in gdf.columns:
        gdf[col] = 0

# limpiar NA
gdf = gdf[gdf["lat"].notnull() & gdf["lon"].notnull()].copy()

# ------------------------------------------
# 2. Filtrar solo Lima Metropolitana
# (lat ~ -12, lon ~ -77, usar bounding box robusto)
# ------------------------------------------
print("📍 Filtrando Lima Metropolitana...")

min_lon, max_lon = -77.25, -76.75
min_lat, max_lat = -12.35, -11.75

gdf_lima = gdf[
    (gdf["lon"] >= min_lon) & (gdf["lon"] <= max_lon) &
    (gdf["lat"] >= min_lat) & (gdf["lat"] <= max_lat)
].copy()

print(f"  Accidentes en Lima Metropolitana: {len(gdf_lima)}")

# ------------------------------------------
# 3. Crear mapa base satelital
# ------------------------------------------
def mapa_base():
    m = folium.Map(
        location=[-12.0464, -77.0428],  # Plaza Mayor como referencia
        zoom_start=11,
        control_scale=True,
        tiles=None
    )

    # Google Satellite (URL pública disponible)
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        attr="Google Satellite",
        name="Google Satellite",
        overlay=False,
        control=True
    ).add_to(m)

    return m

# ------------------------------------------
# 4. Heatmap de accidentes
# ------------------------------------------
print("🔥 Generando Heatmap de accidentes...")

m1 = mapa_base()

# puntos
acc_data = gdf_lima[["lat", "lon"]].values.tolist()

HeatMap(
    acc_data,
    radius=18,
    blur=22,
    max_zoom=13,
).add_to(m1)

# Leyenda
legend_html = """
<div style="
    position: fixed; bottom: 50px; left: 50px; 
    width: 180px; height: 120px; 
    background-color: rgba(255,255,255,0.8);
    z-index:9999; border-radius:8px; padding:10px;
    font-size:14px;">
<b>Heatmap Accidentes</b><br>
Color más fuerte = mayor concentración<br>
Puntos = accidentes registrados
</div>
"""
m1.get_root().html.add_child(folium.Element(legend_html))

# Guardar
m1.save(HM_ACC)
print(f"   ✔ Guardado en {HM_ACC}")

# ------------------------------------------
# 5. Heatmap de Mortalidad (ponderado)
# ------------------------------------------
print("💀 Generando Heatmap de mortalidad...")

m2 = mapa_base()

# puntos con peso
mort_data = [
    [row.lat, row.lon, max(row.FALLECIDOS, 1)]   # si 0 fallecidos → peso 1
    for _, row in gdf_lima.iterrows()
]

HeatMap(
    mort_data,
    radius=20,
    blur=25,
    max_zoom=13,
).add_to(m2)

# Misma leyenda pero modificada
legend_html_mort = """
<div style="
    position: fixed; bottom: 50px; left: 50px; 
    width: 180px; height: 140px; 
    background-color: rgba(255,255,255,0.8);
    z-index:9999; border-radius:8px; padding:10px;
    font-size:14px;">
<b>Heatmap Mortalidad</b><br>
Color más fuerte = mayor mortalidad<br>
Peso = número de fallecidos<br>
(≥2 fallecidos → más calor)
</div>
"""
m2.get_root().html.add_child(folium.Element(legend_html_mort))

# Guardar
m2.save(HM_MORT)
print(f"   ✔ Guardado en {HM_MORT}")

print("\n🎉 Heatmaps generados correctamente.")
