# ===============================================
# ASIGNACIÓN DE ACCIDENTES A PEAJES
# Estrategia: Voronoi 1D por ruta (división por rangos de km)
# ===============================================
import os
import json
import pandas as pd
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PEAJES_GEOJSON = os.path.join(ROOT, "data", "unidades_peaje_2024-2025_ii.geojson")
ACCIDENTES_CSV = os.path.join(ROOT, "outputs", "tramos_georreferenciados_LIMA_MTC.csv")
OUT_CSV = os.path.join(ROOT, "outputs", "accidentes_con_peaje.csv")
OUT_REPORT = os.path.join(ROOT, "outputs", "reporte_asignacion_peajes.txt")

os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

print("="*60)
print("ASIGNACIÓN DE ACCIDENTES A PEAJES")
print("="*60)

# =============================================
# 1. CARGAR PEAJES Y FILTRAR POR FLUJO VEHICULAR
# =============================================
print("\n[1/5] Cargando datos de peajes...")

# Primero, cargar peajes con flujo vehicular
FLUJO_CSV = os.path.join(ROOT, "data", "flujo_vehicular_2021.csv")
df_flujo = pd.read_csv(FLUJO_CSV)
peajes_con_flujo = set(df_flujo['Peaje'].str.strip().tolist())
print(f"   Peajes con flujo vehicular: {len(peajes_con_flujo)}")
print(f"   Lista: {sorted(peajes_con_flujo)}")

# Cargar GeoJSON de peajes
with open(PEAJES_GEOJSON, 'r', encoding='utf-8') as f:
    peajes_data = json.load(f)

peajes = []
for feature in peajes_data['features']:
    props = feature['properties']
    nombre = props.get('NOMBRE')

    # FILTRO: Solo incluir peajes que están en el CSV de flujo vehicular
    if nombre in peajes_con_flujo:
        peajes.append({
            'NOMBRE': nombre,
            'CODRUTA': props.get('CODRUTA'),
            'INICIO_KM': float(props.get('INICIO', 0)),
            'DEPARTAMEN': props.get('DEPARTAMEN'),
            'UBICACION': props.get('UBICACION')
        })

df_peajes = pd.DataFrame(peajes)

# Filtrar solo peajes de Lima (que además tengan flujo vehicular)
df_peajes_lima = df_peajes[df_peajes['DEPARTAMEN'] == 'LIMA'].copy()
df_peajes_lima = df_peajes_lima.drop_duplicates(subset=['NOMBRE', 'CODRUTA', 'INICIO_KM'])

print(f"   Total peajes en Lima con flujo: {len(df_peajes_lima)}")
print(f"   Rutas únicas: {df_peajes_lima['CODRUTA'].nunique()}")
print(f"   Peajes seleccionados: {sorted(df_peajes_lima['NOMBRE'].unique())}")

# =============================================
# 2. CARGAR ACCIDENTES
# =============================================
print("\n[2/5] Cargando accidentes georreferenciados...")
df_accidentes = pd.read_csv(ACCIDENTES_CSV, encoding='utf-8')

# Normalizar nombre de columna CODIGO_VIA (puede venir con encoding raro)
cod_cols = [c for c in df_accidentes.columns if 'CODIGO' in c.upper() and 'V' in c.upper()]
if len(cod_cols) > 0:
    CODIGO_VIA_COL = cod_cols[0]
    df_accidentes = df_accidentes.rename(columns={CODIGO_VIA_COL: 'CODIGO_VIA'})
else:
    CODIGO_VIA_COL = 'CODIGO_VIA'

# Asegurar que KILOMETRO es numérico
df_accidentes['KILOMETRO'] = pd.to_numeric(df_accidentes['KILOMETRO'], errors='coerce')
df_accidentes = df_accidentes[df_accidentes['KILOMETRO'].notnull()].copy()

# Asegurar que FALLECIDOS y HERIDOS son numéricos
df_accidentes['FALLECIDOS'] = pd.to_numeric(df_accidentes['FALLECIDOS'], errors='coerce').fillna(0).astype(int)
df_accidentes['HERIDOS'] = pd.to_numeric(df_accidentes['HERIDOS'], errors='coerce').fillna(0).astype(int)

print(f"   Total accidentes: {len(df_accidentes)}")
print(f"   Rutas únicas en accidentes: {df_accidentes['CODIGO_VIA'].nunique()}")

# =============================================
# 3. CALCULAR RANGOS DE KILOMETROS POR PEAJE (Voronoi 1D)
# =============================================
print("\n[3/5] Calculando rangos de kilómetros por peaje (Voronoi 1D)...")

# Agrupar peajes por ruta
rangos_peajes = []

for ruta in df_peajes_lima['CODRUTA'].unique():
    peajes_ruta = df_peajes_lima[df_peajes_lima['CODRUTA'] == ruta].copy() #Filtrar peajes de esa ruta
    peajes_ruta = peajes_ruta.sort_values('INICIO_KM').reset_index(drop=True) #Sort para ir en orden

    n_peajes = len(peajes_ruta)

    for i, row in peajes_ruta.iterrows():
        # Calcular límite inferior
        if i == 0:
            km_min = 0  # Desde el inicio de la ruta
        else:
            # Punto medio con el peaje anterior
            km_prev = peajes_ruta.loc[i-1, 'INICIO_KM']
            km_min = (km_prev + row['INICIO_KM']) / 2

        # Calcular límite superior
        if i == n_peajes - 1:
            km_max = np.inf  # Hasta el infinito (fin de la ruta)
        else:
            # Punto medio con el peaje siguiente
            km_next = peajes_ruta.loc[i+1, 'INICIO_KM']
            km_max = (row['INICIO_KM'] + km_next) / 2

        rangos_peajes.append({
            'NOMBRE': row['NOMBRE'],
            'CODRUTA': ruta,
            'INICIO_KM': row['INICIO_KM'],
            'KM_MIN': km_min,
            'KM_MAX': km_max
        })

df_rangos = pd.DataFrame(rangos_peajes)

print(f"   Rangos calculados para {len(df_rangos)} peajes")
print("\n   Ejemplos de rangos:")
for _, row in df_rangos.head(25).iterrows():
    km_max_str = "inf" if np.isinf(row['KM_MAX']) else f"{row['KM_MAX']:.2f}"
    print(f"   - {row['NOMBRE']} ({row['CODRUTA']}): km {row['KM_MIN']:.2f} - {km_max_str}")

# =============================================
# 4. ASIGNAR CADA ACCIDENTE A SU PEAJE
# =============================================
print("\n[4/5] Asignando accidentes a peajes...")

def asignar_peaje(row):
    """
    Asigna un peaje a un accidente basado en ruta y kilometraje.
    """
    ruta = row['CODIGO_VIA']
    km = row['KILOMETRO']

    # Buscar peajes de esa ruta
    peajes_ruta = df_rangos[df_rangos['CODRUTA'] == ruta]

    if len(peajes_ruta) == 0:
        return None  # No hay peaje para esta ruta

    # Buscar el peaje cuyo rango contiene este kilómetro
    for _, peaje in peajes_ruta.iterrows():
        if peaje['KM_MIN'] <= km < peaje['KM_MAX']:
            return peaje['NOMBRE']

    return None  # Fuera de rango (no debería pasar si los rangos están bien)

df_accidentes['PEAJE'] = df_accidentes.apply(asignar_peaje, axis=1)

# =============================================
# 5. EXPORTAR Y GENERAR REPORTE
# =============================================
print("\n[5/5] Exportando resultados...")

# Guardar CSV con peajes asignados
df_accidentes.to_csv(OUT_CSV, index=False, encoding='utf-8')
print(f"   ✓ Archivo generado: {OUT_CSV}")

# Generar reporte
total_accidentes = len(df_accidentes)
con_peaje = df_accidentes['PEAJE'].notnull().sum()
sin_peaje = df_accidentes['PEAJE'].isnull().sum()

reporte = []
reporte.append("="*60)
reporte.append("REPORTE DE ASIGNACIÓN DE PEAJES")
reporte.append("="*60)
reporte.append(f"\nTotal de accidentes procesados: {total_accidentes}")
reporte.append(f"Accidentes con peaje asignado: {con_peaje} ({100*con_peaje/total_accidentes:.1f}%)")
reporte.append(f"Accidentes sin peaje asignado: {sin_peaje} ({100*sin_peaje/total_accidentes:.1f}%)")

reporte.append("\n" + "="*60)
reporte.append("DISTRIBUCIÓN DE ACCIDENTES POR PEAJE")
reporte.append("="*60)

dist_peajes = df_accidentes[df_accidentes['PEAJE'].notnull()].groupby('PEAJE').agg({
    'PEAJE': 'count',
    'FALLECIDOS': 'sum',
    'HERIDOS': 'sum'
}).rename(columns={'PEAJE': 'N_ACCIDENTES'})

dist_peajes = dist_peajes.sort_values('N_ACCIDENTES', ascending=False)

for peaje, row in dist_peajes.iterrows():
    reporte.append(f"\n{peaje}:")
    reporte.append(f"  - Accidentes: {int(row['N_ACCIDENTES'])}")
    reporte.append(f"  - Fallecidos: {int(row['FALLECIDOS'])}")
    reporte.append(f"  - Heridos: {int(row['HERIDOS'])}")

# Rutas sin peaje
reporte.append("\n" + "="*60)
reporte.append("RUTAS SIN PEAJE ASIGNADO")
reporte.append("="*60)
sin_peaje_rutas = df_accidentes[df_accidentes['PEAJE'].isnull()]['CODIGO_VIA'].value_counts()
if len(sin_peaje_rutas) > 0:
    for ruta, count in sin_peaje_rutas.items():
        reporte.append(f"  - {ruta}: {count} accidentes")
else:
    reporte.append("  (Ninguna)")

# Guardar reporte
reporte_text = "\n".join(reporte)
with open(OUT_REPORT, 'w', encoding='utf-8') as f:
    f.write(reporte_text)

print(f"   ✓ Reporte generado: {OUT_REPORT}")

# Mostrar reporte en consola
print("\n" + reporte_text)

print("\n" + "="*60)
print("✅ PROCESO COMPLETADO")
print("="*60)
