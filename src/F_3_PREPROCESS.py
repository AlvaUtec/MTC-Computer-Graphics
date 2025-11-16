# ===============================================
# FASE 3 — Preprocesamiento de imágenes (OpenCV) - Versión robusta
# - StreetView: ROI + blur + contrast (como antes) -> salida BGR 640x640
# - Satellite/Mapbox: resize 640x640 + equalize luminosity -> salida BGR 640x640
# - Lee metadata con/ sin header y con separador , o ;
# ===============================================

import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------- 1️⃣ RUTAS ----------
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IMAGES_DIR = os.path.join(ROOT, "images")
OUTPUT_DIR = os.path.join(ROOT, "preprocessed")
META_PATH = os.path.join(ROOT, "outputs", "imagenes_meta.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- 2️⃣ CARGAR METADATA (conrobustez) ----------
def load_metadata(path):
    # intentar detectar separador y header de forma robusta
    if not os.path.exists(path):
        raise FileNotFoundError(f"No existe metadata en: {path}")
    # primer intento: header=0, sep detectado por pandas (coma)
    try:
        df = pd.read_csv(path, dtype=str)
    except Exception:
        # reintentar con ; separador
        try:
            df = pd.read_csv(path, dtype=str, sep=';')
        except Exception:
            # fallback a headerless csv con coma
            df = pd.read_csv(path, header=None, dtype=str, sep=',')
    # Normalizar nombres
    cols = [c.strip().lower() for c in df.columns]
    df.columns = cols

    # Normalizar a columnas filename / source
    if 'filename' not in df.columns:
        # caso headerless: asumir primera columna = filename, segunda = source (si existe)
        if df.shape[1] >= 2:
            df = df.rename(columns={df.columns[0]: 'filename', df.columns[1]: 'source'})
        else:
            # si solo hay una columna, tomarla como filename e intentar inferir source = streetview
            df = df.rename(columns={df.columns[0]: 'filename'})
            df['source'] = ''
    if 'source' not in df.columns:
        # si no hay columna source, intentar inferir por nombre de columna originalmente
        if df.shape[1] >= 2:
            df = df.rename(columns={df.columns[1]: 'source'})
        else:
            df['source'] = ''

    # limpiar valores
    df['filename'] = df['filename'].astype(str).str.strip()
    df['source'] = df['source'].astype(str).fillna('').str.strip().str.lower()

    return df

df = load_metadata(META_PATH)
print(f"📸 Metadata cargada: {len(df)} filas")

# ---------- 3️⃣ FUNCIONES AUXILIARES ----------

TARGET_SIZE = (640, 640)

def preprocess_streetview(img_bgr):
    """Pipeline para streetview: resize, gray, blur, ROI heurístico, brighten/contrast, normalize.
       Devuelve BGR uint8 de TARGET_SIZE."""
    try:
        img = cv2.resize(img_bgr, TARGET_SIZE)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5,5), 0)

        h, w = gray.shape
        # ROI heurística: parte inferior (40%..80%)
        y1, y2 = int(h * 0.4), int(h * 0.8)
        roi = gray[y1:y2, :]

        # mejorar contraste/ brillo
        alpha, beta = 1.2, 15
        roi = cv2.convertScaleAbs(roi, alpha=alpha, beta=beta)
        roi = cv2.normalize(roi, None, 0, 255, cv2.NORM_MINMAX)

        # volver a tamaño TARGET_SIZE (para uniformidad) y convertir a BGR
        roi_resized = cv2.resize(roi, TARGET_SIZE)
        roi_bgr = cv2.cvtColor(roi_resized, cv2.COLOR_GRAY2BGR)
        return roi_bgr
    except Exception:
        return None

def preprocess_satellite(img_bgr):
    """Pipeline ligero para satélite: resize, equalize luminance del canal Y (YCrCb), devolver BGR."""
    try:
        img = cv2.resize(img_bgr, TARGET_SIZE)
        if len(img.shape) == 2 or img.shape[2] == 1:
            # imagen en gris -> convertir a BGR
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        # equalize luminosity via YCrCb
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y_eq = cv2.equalizeHist(y)
        ycrcb_eq = cv2.merge([y_eq, cr, cb])
        img_eq = cv2.cvtColor(ycrcb_eq, cv2.COLOR_YCrCb2BGR)
        # normalizar leve
        img_eq = cv2.normalize(img_eq, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return img_eq
    except Exception:
        return None

def safe_imread(path):
    """Lee la imagen devolviendo BGR uint8 o None."""
    try:
        img = cv2.imread(path, cv2.IMREAD_COLOR)  # fuerza lectura a 3 canales
        return img
    except Exception:
        return None

# ---------- 4️⃣ PROCESAMIENTO ----------

processed = 0
skipped_missing = 0
skipped_already = 0
failed = 0
cnt_street = 0
cnt_sat = 0
cnt_other = 0

for _, row in tqdm(df.iterrows(), total=len(df), desc="⚙️ Preprocesando imágenes"):
    fname = row.get('filename', '')
    src = str(row.get('source', '')).lower() if row is not None else ''
    if fname == '' or pd.isna(fname):
        failed += 1
        continue

    in_path = os.path.join(IMAGES_DIR, fname)
    out_path = os.path.join(OUTPUT_DIR, fname)

    if not os.path.exists(in_path):
        skipped_missing += 1
        continue
    if os.path.exists(out_path):
        skipped_already += 1
        continue

    img = safe_imread(in_path)
    if img is None:
        failed += 1
        continue

    # decidir por tipo
    if 'street' in src or 'streetview' in src:
        out_img = preprocess_streetview(img)
        cnt_street += 1
    elif ('satellite' in src) or ('mapbox' in src) or ('sat' in src):
        out_img = preprocess_satellite(img)
        cnt_sat += 1
    else:
        # si no sabemos, intentar detectar: si imagen parece aérea (pequeña estructura) -> sat, else street
        h, w = img.shape[:2]
        # heuristic: si hay mucha textura pequeña (aérea), considerarla sat; si predominan horizontes, street
        lap = cv2.Laplacian(cv2.cvtColor(cv2.resize(img, (160,160)), cv2.COLOR_BGR2GRAY), cv2.CV_64F)
        texture = np.mean(np.abs(lap))
        if texture > 10:  # heurístico
            out_img = preprocess_satellite(img)
            cnt_sat += 1
        else:
            out_img = preprocess_streetview(img)
            cnt_street += 1
        cnt_other += 1

    if out_img is None:
        failed += 1
        continue

    # Asegurar uint8 y guardar
    try:
        out_img = out_img.astype(np.uint8)
        cv2.imwrite(out_path, out_img)
        processed += 1
    except Exception:
        failed += 1

# ---------- 5️⃣ RESÚMEN ----------
print("\n✅ Preprocesamiento completado.")
print(f"   Procesadas: {processed}")
print(f"   StreetView procesadas: {cnt_street}")
print(f"   Satellite procesadas: {cnt_sat} (incluye heurísticas: {cnt_other})")
print(f"   Ya existentes (skip): {skipped_already}")
print(f"   Faltantes (no encontrados): {skipped_missing}")
print(f"   Errores: {failed}")
print(f"   Imágenes en '{OUTPUT_DIR}/'")

# ===============================================
