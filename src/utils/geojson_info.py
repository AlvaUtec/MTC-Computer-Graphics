import geopandas as gpd

vias_path = "../../data/red_vial_nacional.geojson"
vias = gpd.read_file(vias_path)

print("🧩 Columnas del GeoJSON:")
print(vias.columns.tolist())
print("\n📄 Primeras filas:")
print(vias.head())

print("\n🧭 Sistema de referencia (CRS):", vias.crs)
print("\n📐 Tipo de geometría:", vias.geom_type.unique())
