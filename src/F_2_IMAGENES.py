# ===============================================
# FASE 2 — DESCARGA ULTRA ROBUSTA DE IMÁGENES (Timeout 20s)
# Sin dummies — 100% imágenes reales o "failed"
# ===============================================

import os, yaml, math, json, signal
import pandas as pd
import requests
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from PIL import Image
from io import BytesIO
import numpy as np
import osmnx as ox
from shapely.geometry import Point


# ======================================================
#   TIMEOUT GLOBAL DE 20s PARA CUALQUIER OPERACIÓN LENTA
# ======================================================
class TimeoutException(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutException("Timeout!")

signal.signal(signal.SIGALRM, timeout_handler)


# -----------------------------
# Configuración de paths
# -----------------------------
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CFG_PATH = os.path.join(ROOT, "config.yaml")

with open(CFG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

DATA_PATH = os.path.join(ROOT, config.get("data_path", "outputs/tramos_georreferenciados_LIMA_MTC.csv"))
IMAGES_DIR = os.path.join(ROOT, config.get("images_dir", "images"))
META_PATH = os.path.join(ROOT, config.get("metadata_path", "outputs/imagenes_meta.csv"))

GOOGLE_KEY = config.get("google_api_key", None)
MAPBOX_KEY = config.get("mapbox_key", None)

params = config.get("download", {})
IMG_SIZE = params.get("image_size", "640x640")
WORKERS = int(params.get("parallel_workers", 12))

os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(os.path.dirname(META_PATH), exist_ok=True)


# ======================================================
#           Funciones de validación
# ======================================================
def validar_imagen(content, min_kb=15):
    if content is None or len(content) < min_kb * 1024:
        return False
    try:
        img = Image.open(BytesIO(content))
        img.verify()
    except Exception:
        return False
    return True


def save_image(content, path):
    with open(path, "wb") as f:
        f.write(content)


# ======================================================
#   Offsets y headings para intentar capturar la vía
# ======================================================
OFFSETS = [
    (0, 0),
    (5, 0), (-5, 0), (0, 5), (0, -5),
    (12, 12), (-12, -12), (12, -12), (-12, 12),
    (25, 0), (-25, 0), (0, 25), (0, -25),
    (50, 50), (-50, -50), (50, -50), (-50, 50)
]

HEADINGS = [0, 45, 90, 135, 180, 225, 270, 315]


# ======================================================
#        Descarga con StreetView (Google)
# ======================================================
def try_streetview(lat, lon, heading=0):
    if not GOOGLE_KEY:
        return None, None
    try:
        url = (
            f"https://maps.googleapis.com/maps/api/streetview?"
            f"size={IMG_SIZE}&location={lat},{lon}&heading={heading}&pitch=0&fov=90&key={GOOGLE_KEY}"
        )
        r = requests.get(url, timeout=10)
        if r.status_code == 200 and validar_imagen(r.content):
            return r.content, "streetview"
    except Exception:
        return None, None
    return None, None


# ======================================================
#    Google Satellite (fallback)
# ======================================================
def try_satellite(lat, lon):
    if not GOOGLE_KEY:
        return None, None

    for zoom in [20, 19, 18, 17, 16]:
        try:
            url = (
                f"https://maps.googleapis.com/maps/api/staticmap?"
                f"center={lat},{lon}&zoom={zoom}&size={IMG_SIZE}&maptype=satellite&key={GOOGLE_KEY}"
            )
            r = requests.get(url, timeout=10)
            if r.status_code == 200 and validar_imagen(r.content, min_kb=10):
                return r.content, "satellite_google"
        except:
            continue
    return None, None


# ======================================================
#       Mapbox Satellite (último recurso)
# ======================================================
def try_mapbox(lat, lon):
    if not MAPBOX_KEY:
        return None, None

    for zoom in [20, 19, 18, 17]:
        try:
            url = (
                f"https://api.mapbox.com/styles/v1/mapbox/satellite-v9/static/"
                f"{lon},{lat},{zoom}/640x640?access_token={MAPBOX_KEY}"
            )
            r = requests.get(url, timeout=10)
            if r.status_code == 200 and validar_imagen(r.content, min_kb=10):
                return r.content, "satellite_mapbox"
        except:
            continue
    return None, None


# ======================================================
#       OSMnx Snap — con timeout de 20s
# ======================================================
def snap_osmnx(lat, lon):
    signal.alarm(20)  # timeout estricto de 20s
    try:
        G = ox.graph_from_point((lat, lon), dist=300, network_type="drive")
        nearest = ox.nearest_nodes(G, lon, lat)
        x, y = G.nodes[nearest]["x"], G.nodes[nearest]["y"]
        signal.alarm(0)
        return y, x
    except TimeoutException:
        signal.alarm(0)
        return None, None
    except:
        signal.alarm(0)
        return None, None


# ======================================================
#             DATASET A PROCESAR
# ======================================================
df = pd.read_csv(DATA_PATH)
df = df[df["lat"].notnull() & df["lon"].notnull()].copy()

# deduplicación por carretera+km
dedupe_cols = [c for c in df.columns if "CODIGO_V�A" in c.upper()][0], [c for c in df.columns if "KILOMETRO" in c.upper()][0]
df_pairs = df.drop_duplicates(subset=list(dedupe_cols)).reset_index(drop=True)

print(f"🌍 Total puntos únicos a procesar: {len(df_pairs)}")


# ======================================================
#        PROCESAMIENTO PRINCIPAL POR FILA
# ======================================================
def process_row(row):
    lat = row["lat"]
    lon = row["lon"]
    cod = row[dedupe_cols[0]]
    km = row[dedupe_cols[1]]

    filename = f"{cod}_{km}.jpg".replace("/", "-")
    outpath = os.path.join(IMAGES_DIR, filename)

    if os.path.exists(outpath):
        return {"filename": filename, "source": "exists"}

    # 1 — StreetView directo + offsets + headings
    for dx, dy in OFFSETS:
        lat2 = lat + (dy / 111111)
        lon2 = lon + (dx / (111111 * math.cos(math.radians(lat))))

        for hd in HEADINGS:
            img, src = try_streetview(lat2, lon2, hd)
            if img:
                save_image(img, outpath)
                return {"filename": filename, "source": src}

    # 2 — Satélite Google
    img, src = try_satellite(lat, lon)
    if img:
        save_image(img, outpath)
        return {"filename": filename, "source": src}

    # 3 — OSMnx snap a la carretera
    lat_r, lon_r = snap_osmnx(lat, lon)
    if lat_r:
        # StreetView sobre carretera
        for hd in HEADINGS:
            img, src = try_streetview(lat_r, lon_r, hd)
            if img:
                save_image(img, outpath)
                return {"filename": filename, "source": src}

        # Satélite sobre carretera
        img, src = try_satellite(lat_r, lon_r)
        if img:
            save_image(img, outpath)
            return {"filename": filename, "source": src}

    # 4 — Mapbox satélite (última opción)
    img, src = try_mapbox(lat, lon)
    if img:
        save_image(img, outpath)
        return {"filename": filename, "source": src}

    return {"filename": filename, "source": "failed"}


# ======================================================
#   DESCARGA PARALELA
# ======================================================
results = []
with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    futures = {ex.submit(process_row, row): idx for idx, row in df_pairs.iterrows()}
    for fut in tqdm(as_completed(futures), total=len(futures), desc="Descargando imágenes"):
        try:
            results.append(fut.result())
        except Exception:
            results.append({"filename": None, "source": "error"})


pd.DataFrame(results).to_csv(META_PATH, index=False)
print("✅ Descarga completada.")
print(f"📄 Metadata guardada en: {META_PATH}")
# ===============================================