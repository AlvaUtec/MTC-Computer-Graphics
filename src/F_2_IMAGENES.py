# ===============================================
# FASE 2 — Descarga paralela de imágenes (Street View / Satélite)
# ===============================================

import os
import yaml
import pandas as pd
import requests
from tqdm import tqdm
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# ---------- 1️⃣ CARGAR CONFIGURACIÓN ----------
with open("config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

DATA_PATH = config["data_path"]
IMAGES_DIR = config["images_dir"]
META_PATH = config["metadata_path"]
API_KEY = config["google_api_key"]

os.makedirs(IMAGES_DIR, exist_ok=True)

params = config["download"]
IMG_SIZE = params.get("image_size", "640x640")
FOV = params.get("streetview_fov", 90)
HEADING = params.get("heading", 0)
PITCH = params.get("pitch", 0)
WORKERS = params.get("parallel_workers", 8)

# ---------- 2️⃣ CARGAR COORDENADAS ----------
df = pd.read_csv(DATA_PATH)
df = df[df["lat"].notnull() & df["lon"].notnull()].reset_index(drop=True)
print(f"📍 Coordenadas válidas: {len(df)}")
metadata = []

# ---------- 3️⃣ FUNCIONES AUXILIARES ----------
def download_image(row):
    cod_via = str(row["CODIGO_VÍA"]).replace("/", "-")
    km = int(row["KILOMETRO"])
    lat, lon = row["lat"], row["lon"]

    filename = os.path.join(IMAGES_DIR, f"{cod_via}_{km}.jpg")
    if os.path.exists(filename):
        return None  # ya descargado

    # Intento 1: Street View
    url_sv = (
        f"https://maps.googleapis.com/maps/api/streetview?"
        f"size={IMG_SIZE}&location={lat},{lon}"
        f"&heading={HEADING}&pitch={PITCH}&fov={FOV}&key={API_KEY}"
    )
    r = requests.get(url_sv)
    if r.status_code == 200 and len(r.content) > 10000:
        with open(filename, "wb") as f:
            f.write(r.content)
        source = "streetview"
    else:
        # Intento 2: Satélite
        url_sat = (
            f"https://maps.googleapis.com/maps/api/staticmap?"
            f"center={lat},{lon}&zoom=18&size={IMG_SIZE}&maptype=satellite&key={API_KEY}"
        )
        r = requests.get(url_sat)
        if r.status_code == 200 and len(r.content) > 10000:
            with open(filename, "wb") as f:
                f.write(r.content)
            source = "satellite"
        else:
            source = "none"

    return {
        "codigo_via": cod_via,
        "kilometro": km,
        "lat": lat,
        "lon": lon,
        "source": source,
        "fecha_descarga": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": os.path.basename(filename),
    }

# ---------- 4️⃣ DESCARGA EN PARALELO ----------
print(f"⚙️ Iniciando descarga con {WORKERS} hilos...")

with ThreadPoolExecutor(max_workers=WORKERS) as executor:
    futures = [executor.submit(download_image, row) for _, row in df.iterrows()]
    for future in tqdm(as_completed(futures), total=len(futures), desc="🛰️ Descargando imágenes"):
        result = future.result()
        if result:
            metadata.append(result)

# ---------- 5️⃣ GUARDAR METADATA ----------
meta_df = pd.DataFrame(metadata)
meta_df.to_csv(META_PATH, index=False, encoding="utf-8")

print(f"\n✅ Descarga completada: {len(meta_df)} imágenes guardadas.")
print(f"🗂️ Metadata: {META_PATH}")
print(f"📸 Carpeta de imágenes: {IMAGES_DIR}")
# ===============================================