#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
F_6_6_MANUAL_LABEL_FIXED.py
Etiquetado manual rápido — garantiza imágenes con LAT/LON distintas y evita repeticiones.
"""

import os
import time
from pathlib import Path
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

try:
    import matplotlib.pyplot as plt
    from PIL import Image
except Exception:
    plt = None
    Image = None

ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = ROOT / "images"
META_CSV = ROOT / "outputs" / "imagenes_meta.csv"
OUT_DIR = ROOT / "outputs"
OUT_CSV = OUT_DIR / "fase6_manual_label_sample.csv"
OUT_GEOJSON = OUT_DIR / "fase6_manual_label_sample.geojson"
GEOREF_CSV = OUT_DIR / "tramos_georreferenciados_LIMA_MTC.csv"  # para merge lat/lon

OUT_DIR.mkdir(parents=True, exist_ok=True)

KEYMAP = {"r": "RECTO", "s": "SEMICURVO", "c": "CURVO"}

# ---------------- helpers ----------------

def load_meta(path):
    """Carga metadata intentando detectar la columna de filename/lat/lon."""
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8")
    cols = [c.lower() for c in df.columns]

    # filename
    for cand in ["filename","file","name","archivo"]:
        if cand in cols:
            df = df.rename(columns={df.columns[cols.index(cand)]: "filename"})
            break
    if "filename" not in df.columns:
        df = df.rename(columns={df.columns[0]: "filename"})

    # lat/lon
    for cand in ["lat","latitude","y"]:
        if cand in cols:
            df = df.rename(columns={df.columns[cols.index(cand)]: "lat"})
            break
    for cand in ["lon","longitude","x"]:
        if cand in cols:
            df = df.rename(columns={df.columns[cols.index(cand)]: "lon"})
            break

    df["filename"] = df["filename"].astype(str)
    # normalizar columnas lat/lon si existen (float)
    if "lat" in df.columns:
        df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    if "lon" in df.columns:
        df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    return df

def parse_filename(fn):
    base = os.path.splitext(fn)[0]
    parts = base.split("_")
    cod = parts[0]
    km = None
    if len(parts) > 1:
        try:
            km = float(parts[1].replace(",","."))
        except:
            km = None
    return cod, km

def merge_georef(df):
    """Merge con tramos_georreferenciados para rellenar lat/lon si faltan."""
    geo_path = Path(GEOREF_CSV)
    if not geo_path.exists():
        return df

    geo = pd.read_csv(geo_path)
    def norm(s):
        import unicodedata, re
        s = unicodedata.normalize("NFKD", str(s))
        s = "".join(ch for ch in s if not unicodedata.combining(ch))
        s = re.sub(r"[^A-Z0-9]+", "_", s.upper())
        return s

    map_cols = {norm(c): c for c in geo.columns}

    def pick(opts):
        for o in opts:
            if norm(o) in map_cols:
                return map_cols[norm(o)]
        for nc, orig in map_cols.items():
            for o in opts:
                if norm(o) in nc:
                    return orig
        return None

    cod = pick(["CODIGO_VIA","CODIGO_VÍA","CODRUTA","CODVIA","CODIGO_V�A"])
    km  = pick(["KM","KILOMETRO"])
    lat = pick(["LAT","LATITUD","Y"])
    lon = pick(["LON","LONGITUD","X"])

    if not all([cod, km, lat, lon]):
        return df

    geo = geo.rename(columns={cod:"CODIGO_VIA", km:"KILOMETRO", lat:"lat", lon:"lon"})
    geo["KILOMETRO"] = pd.to_numeric(geo["KILOMETRO"], errors="coerce")
    # Asegurarse que df tenga CODIGO_VIA y KILOMETRO (crear desde filename si faltan)
    if "CODIGO_VIA" not in df.columns or "KILOMETRO" not in df.columns:
        df["CODIGO_VIA"], df["KILOMETRO"] = zip(*df["filename"].apply(parse_filename))
    df["KILOMETRO"] = pd.to_numeric(df["KILOMETRO"], errors="coerce")
    merged = df.merge(geo[["CODIGO_VIA","KILOMETRO","lat","lon"]], on=["CODIGO_VIA","KILOMETRO"], how="left", suffixes=("","_geo"))
    # preferir lat/lon originales si ya existen, sino tomar los de geo
    if "lat" in merged.columns and "lat_geo" in merged.columns:
        merged["lat"] = merged["lat"].combine_first(merged["lat_geo"])
        merged["lon"] = merged["lon"].combine_first(merged["lon_geo"])
        merged = merged.drop(columns=[c for c in ["lat_geo","lon_geo"] if c in merged.columns])
    return merged

def show_image(img_path, title=None):
    img = Image.open(img_path)
    plt.figure(figsize=(7,5))
    plt.imshow(img)
    plt.axis("off")
    if title:
        plt.title(title)
    plt.show(block=False)
    # give UI a moment to render
    time.sleep(0.05)

def close_image():
    try:
        plt.close("all")
    except:
        pass

def prompt_label(title):
    prompt = f"{title}\n[r]=RECTO  [s]=SEMICURVO  [c]=CURVO  [q]=SALIR → "
    while True:
        key = input(prompt).strip().lower()
        if key in KEYMAP:
            return KEYMAP[key]
        if key == "q":
            return "QUIT"

# ---------------- main ----------------

def main(n_to_label=50):
    meta = load_meta(META_CSV)

    # cargar labels previos
    if Path(OUT_CSV).exists():
        labels = pd.read_csv(OUT_CSV)
    else:
        labels = pd.DataFrame(columns=["filename","lat","lon","label","fecha"])

    # merge meta + labels (para saber qué falta)
    df = meta.merge(labels[["filename","label","lat","lon"]], on="filename", how="left", suffixes=("","_lbl"))

    # si lat/lon faltan, intentar rellenar con georef
    df = merge_georef(df)

    # Normalizar lat/lon numéricas
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")

    # eliminar filas sin imagen en disco
    df["exists"] = df["filename"].apply(lambda x: (IMAGES_DIR / x).exists())
    df = df[df["exists"]].copy()

    # excluir ya etiquetadas por filename
    unlabeled = df[df["label"].isnull()].copy()

    # preferir solo filas con lat/lon válidos (porque queremos ubicaciones distintas)
    unlabeled_with_geo = unlabeled.dropna(subset=["lat","lon"]).copy()

    # deduplicar por lat/lon (mantener una fila por ubicación)
    unlabeled_with_geo['lat_lon'] = list(zip(unlabeled_with_geo["lat"].round(6), unlabeled_with_geo["lon"].round(6)))
    # eliminar ubicaciones que ya fueron etiquetadas (por lat/lon) en 'labels' file
    if not labels.empty:
        labels["lat"] = pd.to_numeric(labels["lat"], errors="coerce")
        labels["lon"] = pd.to_numeric(labels["lon"], errors="coerce")
        labeled_coords = set(zip(labels["lat"].round(6), labels["lon"].round(6)))
    else:
        labeled_coords = set()

    # filtrar ubicaciones nuevas
    unlabeled_with_geo = unlabeled_with_geo[~unlabeled_with_geo["lat_lon"].isin(labeled_coords)].copy()

    # ahora dedupliquemos por lat_lon y filename (una ubicación -> una imagen)
    unlabeled_with_geo = unlabeled_with_geo.drop_duplicates(subset=["lat_lon"], keep="first").reset_index(drop=True)

    available = len(unlabeled_with_geo)
    to_take = min(n_to_label, available)
    if to_take == 0:
        print("✔ No hay ubicaciones nuevas con lat/lon válidas para etiquetar.")
        return

    sample = unlabeled_with_geo.sample(n=to_take, random_state=42).reset_index(drop=True)
    print(f"Seleccionadas {len(sample)} ubicaciones distintas para etiquetado (se guardará cada etiqueta inmediatamente).")

    # iterar y etiquetar
    for i, row in sample.iterrows():
        fname = row["filename"]
        lat = row["lat"]
        lon = row["lon"]
        img_path = IMAGES_DIR / fname
        title = f"[{i+1}/{len(sample)}] {fname}  (lat={lat}, lon={lon})"

        show_image(img_path, title=title)
        label = prompt_label(title)
        close_image()

        if label == "QUIT":
            print(">>> Etiquetado interrumpido por usuario.")
            break

        new_entry = {"filename": fname, "lat": lat, "lon": lon, "label": label, "fecha": pd.Timestamp.now().isoformat()}
        # append and save immediately
        labels = pd.concat([labels, pd.DataFrame([new_entry])], ignore_index=True)
        labels.to_csv(OUT_CSV, index=False)
        # actualizar geojson con puntos etiquetados (solo con lat/lon)
        tmp = labels.dropna(subset=["lat","lon"]).copy()
        if not tmp.empty:
            gdf = gpd.GeoDataFrame(tmp, geometry=[Point(xy) for xy in zip(tmp["lon"], tmp["lat"])], crs="EPSG:4326")
            gdf = gdf.rename(columns={"label":"tipo_manual"})
            gdf.to_file(OUT_GEOJSON, driver="GeoJSON")

        print(f"✔ Guardado {fname} → {label}")

    print("\n🎉 Proceso finalizado.")
    print("  CSV:", OUT_CSV)
    print("  GEOJSON:", OUT_GEOJSON)

if __name__ == "__main__":
    main(n_to_label=50)
