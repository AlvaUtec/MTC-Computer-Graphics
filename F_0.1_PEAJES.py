# ===============================================
# Fusin de datos de flujo vehicular por peajes
# Combina datos de 2020 y 2021 en formato largo
# ===============================================
import os
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
CSV_2020 = os.path.join(ROOT, "data", "flujo_vehicular_2020.csv")
CSV_2021 = os.path.join(ROOT, "data", "flujo_vehicular_2021.csv")
OUT_CSV = os.path.join(ROOT, "outputs", "flujo_vehicular_2020_2021_consolidado.csv")

# Mapeo de meses abreviados a n�meros
MESES = {
    'Ene': 1, 'Feb': 2, 'Mar': 3, 'Abr': 4, 'May': 5, 'Jun': 6,
    'Jul': 7, 'Ago': 8, 'Set': 9, 'Oct': 10, 'Nov': 11, 'Dic': 12
}

def limpiar_valor(val):
    """Convierte valores a num�ricos, manejando '-' y espacios"""
    if isinstance(val, str):
        val = val.strip().replace(',', '').replace(' ', '')
        if val == '-' or val == '':
            return np.nan
    try:
        return float(val)
    except:
        return np.nan

def procesar_csv(csv_path, year):
    """Lee CSV y convierte de formato ancho a largo"""

    print(csv_path)

    df = pd.read_csv(csv_path, skipinitialspace=True)

    # Limpiar nombre de peaje
    df['Peaje'] = df['Peaje'].str.strip()

    # Convertir de formato ancho (meses como columnas) a formato largo
    registros = []
    for _, row in df.iterrows():
        peaje = row['Peaje']
        for mes_abrev, mes_num in MESES.items():
            if mes_abrev in df.columns:
                flujo = limpiar_valor(row[mes_abrev])
                registros.append({
                    'peaje': peaje,
                    'year': year,
                    'mes': mes_num,
                    'mes_nombre': mes_abrev,
                    'flujo_vehicular': flujo
                })

    return pd.DataFrame(registros)

# Procesar ambos a�os
print("Procesando flujo vehicular 2020...")
df_2020 = procesar_csv(CSV_2020, 2020)

print("Procesando flujo vehicular 2021...")
df_2021 = procesar_csv(CSV_2021, 2021)

# Combinar ambos dataframes
df_combinado = pd.concat([df_2020, df_2021], ignore_index=True)

# SUMAR flujo vehicular TOTAL por peaje (agregando todos los meses de ambos años)
df_consolidado = df_combinado.groupby(['peaje'], as_index=False).agg({
    'flujo_vehicular': 'sum'
})

# Ordenar por peaje
df_consolidado = df_consolidado.sort_values(['peaje']).reset_index(drop=True)

# Renombrar columna: peaje, cantidad_total
df_consolidado = df_consolidado.rename(columns={'flujo_vehicular': 'cantidad_total'})

# Guardar CSV consolidado
df_consolidado.to_csv(OUT_CSV, index=False)

# Resumen estad�stico
print("\n" + "="*50)
print("Consolidaci�n completada")
print("="*50)
print(f"Total de peajes: {len(df_consolidado)}")
print(f"Registros procesados 2020: {len(df_2020)}")
print(f"Registros procesados 2021: {len(df_2021)}")
print(f"\nPeajes: {', '.join(sorted(df_consolidado['peaje'].unique()))}")
print(f"\nArchivo generado: {OUT_CSV}")

# Mostrar resumen por peaje
print("\n" + "="*50)
print("Flujo vehicular TOTAL por peaje (2020+2021, todos los meses)")
print("="*50)
df_consolidado_sorted = df_consolidado.sort_values('cantidad_total', ascending=False)
print(df_consolidado_sorted.to_string(index=False))

# Estad�sticas generales
print("\n" + "="*50)
print("Estad�sticas generales")
print("="*50)
print(f"Total vehiculos (todos los peajes): {df_consolidado['cantidad_total'].sum():,.0f}")
print(f"Promedio por peaje: {df_consolidado['cantidad_total'].mean():,.0f}")
print(f"Mediana: {df_consolidado['cantidad_total'].median():,.0f}")
print(f"Min: {df_consolidado['cantidad_total'].min():,.0f} ({df_consolidado.loc[df_consolidado['cantidad_total'].idxmin(), 'peaje']})")
print(f"Max: {df_consolidado['cantidad_total'].max():,.0f} ({df_consolidado.loc[df_consolidado['cantidad_total'].idxmax(), 'peaje']})")
