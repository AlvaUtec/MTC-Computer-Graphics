# ===============================================
# FASE 3 — Preprocesamiento de imágenes (OpenCV)
# ===============================================

import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------- 1️⃣ RUTAS ----------
IMAGES_DIR = "images"
OUTPUT_DIR = "preprocessed"
META_PATH = "outputs/imagenes_meta.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- 2️⃣ CARGAR METADATA ----------
df = pd.read_csv(META_PATH)
print(f"📸 Imágenes a procesar: {len(df)}")

# ---------- 3️⃣ FUNCIONES AUXILIARES ----------

def preprocess_image(img_path):
    """
    Preprocesa una imagen para detección de curvas:
    - Redimensiona
    - Convierte a escala de grises
    - Suaviza (GaussianBlur)
    - Extrae ROI (parte inferior, carretera)
    - Aumenta brillo y contraste ligeramente
    """
    try:
        img = cv2.imread(img_path)
        if img is None:
            return None

        # Normalizar tamaño (ej. 640x640)
        img = cv2.resize(img, (640, 640))

        # Convertir a escala de grises
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Suavizado para reducir ruido
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # ROI heurístico (parte inferior de la imagen)
        h, w = gray.shape
        y1, y2 = int(h * 0.4), int(h * 0.8)
        roi = gray[y1:y2, :]

        # Aumentar contraste y brillo
        alpha, beta = 1.2, 15  # contraste y brillo
        roi = cv2.convertScaleAbs(roi, alpha=alpha, beta=beta)

        # Normalizar valores
        roi = cv2.normalize(roi, None, 0, 255, cv2.NORM_MINMAX)

        return roi

    except Exception:
        return None

# ---------- 4️⃣ PROCESAMIENTO ----------
for _, row in tqdm(df.iterrows(), total=len(df), desc="⚙️ Preprocesando imágenes"):
    input_path = os.path.join(IMAGES_DIR, row["filename"])
    output_path = os.path.join(OUTPUT_DIR, row["filename"])

    if not os.path.exists(input_path):
        continue
    if os.path.exists(output_path):
        continue

    roi = preprocess_image(input_path)
    if roi is not None:
        cv2.imwrite(output_path, roi)

print(f"\n✅ Preprocesamiento completado. Imágenes guardadas en '{OUTPUT_DIR}/'")
# ===============================================