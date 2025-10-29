# ===============================================
# FASE 4 — Detección de geometría de la vía (FIXED)
# Genera 2 filas por imagen (clasico, segmentacion) con esquema uniforme.
# ===============================================

import os
import cv2
import numpy as np
import pandas as pd
import json
from tqdm import tqdm
from skimage.morphology import skeletonize
import torch
import torchvision.transforms as T
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights

# ---------- CONFIG ----------
INPUT_DIR = "preprocessed"
OUTPUT_DIR = "geometry"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Modelo (DeepLabv3 pretrained)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
try:
    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    model = deeplabv3_resnet50(weights=weights).to(device).eval()
except Exception:
    model = None
transform = weights.transforms()

# ---------- UTIL: medidas de curvatura/ángulos ----------
def angulos_segmentos(lines):
    """Devuelve lista de ángulos (radianes) de segmentos Hough, y puntos centrales ordenados por x."""
    if lines is None or len(lines) == 0:
        return [], []
    segs = []
    for x1,y1,x2,y2 in lines:
        mx, my = (x1+x2)/2.0, (y1+y2)/2.0
        ang = np.arctan2((y2-y1), (x2-x1))
        segs.append((mx, my, ang))
    # ordenar por coordenada x (estabilidad)
    segs_sorted = sorted(segs, key=lambda s: (s[0], s[1]))
    angles = [s[2] for s in segs_sorted]
    points = [(s[0], s[1]) for s in segs_sorted]
    return angles, points

def ang_dev_metrics(angles):
    """Calcula desviación angular media y máxima (valores absolutos, en radianes)."""
    if len(angles) < 2:
        return 0.0, 0.0
    diffs = np.abs(np.diff(angles))
    # Normalizar diferencias a intervalo [0, pi]
    diffs = np.mod(diffs + np.pi, 2*np.pi) - np.pi
    diffs = np.abs(diffs)
    return float(np.mean(diffs)), float(np.max(diffs))

def curvature_from_skeleton(pts):
    """Curvatura aproximada a partir de coordenadas de skeleton (y,x)."""
    if len(pts) < 3:
        return 0.0, 0.0
    pts = np.array(pts, dtype=float)
    # Convertir (row,col) -> (x,y)
    x = pts[:,1]; y = pts[:,0]
    dx = np.gradient(x); dy = np.gradient(y)
    ddx = np.gradient(dx); ddy = np.gradient(dy)
    denom = np.power(dx**2 + dy**2, 1.5)
    with np.errstate(divide='ignore', invalid='ignore'):
        k = np.abs(dx * ddy - dy * ddx) / denom
    k = np.nan_to_num(k)
    return float(np.mean(k)), float(np.max(k))

# ---------- Opción A: Método clásico (Canny + Hough) ----------
def detectar_geometria_clasica(img_gray):
    edges = cv2.Canny(img_gray, 80, 180)
    lines_p = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=30, maxLineGap=20)
    if lines_p is None:
        num_seg = 0
        ang_mean = 0.0
        ang_max = 0.0
    else:
        # lines_p shape: (N,1,4)
        lines = lines_p.reshape(-1,4)
        angles, pts = angulos_segmentos(lines)
        ang_mean, ang_max = ang_dev_metrics(angles)
        num_seg = len(lines)
    return {
        "num_segmentos": int(num_seg),
        "ang_dev_media": float(ang_mean),
        "ang_dev_max": float(ang_max),
        "curvatura_media": 0.0,   # placeholder (segmentacion usará skeleton-based)
        "curvatura_max": 0.0
    }

# ---------- Opción B: Segmentación (DeepLabv3) con fallback ----------
def detectar_geometria_segmentacion(img_bgr):
    h, w = img_bgr.shape[:2]
    road_mask = None
    # Intento con DeepLab (si está disponible)
    if model is not None:
        try:
            inp = transform(img_bgr).unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(inp)["out"][0]
            mask = out.argmax(0).cpu().numpy().astype(np.uint8)
            # Asumiendo que la clase 'road' corresponde a un valor concreto: probamos tomar clases
            # con alta frecuencia y heurísticamente buscar regiones alargadas (fallback si no sirve).
            # Construimos mask donde cualquiera clase no-zero se considere 'foreground' inicialmente.
            road_mask = (mask > 0).astype(np.uint8) * 255
            road_mask = cv2.resize(road_mask, (w, h))
            # Filtrar pequeñas regiones
            if np.sum(road_mask) < 50:
                road_mask = None
        except Exception:
            road_mask = None

    # Fallback si no hay máscara razonable: umbral adaptativo en gris + morfología
    if road_mask is None:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, 15, 7)
        # Morfología para limpiar
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9,9))
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)
        # Keep largest connected component(s)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(th)
        if num_labels <= 1:
            road_mask = np.zeros_like(th)
        else:
            # seleccionar componentes grandes
            areas = stats[1:, cv2.CC_STAT_AREA]
            keep = np.where(areas > np.percentile(areas, 50))[0] + 1
            mask = np.isin(labels, keep).astype(np.uint8) * 255
            road_mask = mask

    # Skeletonize mask -> compute curvature metrics from skeleton points
    try:
        nm_pixels = int(np.sum(road_mask > 0))
        if nm_pixels == 0:
            mean_k, max_k = 0.0, 0.0
        else:
            # skeletonize expects boolean 2D
            sk = skeletonize((road_mask>0))
            pts = np.column_stack(np.where(sk > 0))
            mean_k, max_k = curvature_from_skeleton(pts)
    except Exception:
        nm_pixels = 0
        mean_k, max_k = 0.0, 0.0

    return {
        "num_segmentos": 0,  # no aplica para segmentación
        "ang_dev_media": 0.0,
        "ang_dev_max": 0.0,
        "curvatura_media": float(mean_k),
        "curvatura_max": float(max_k),
        "num_pixeles_carretera": int(nm_pixels)
    }

# ---------- PROCESAMIENTO PRINCIPAL ----------
resultados = []
imagenes = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith((".jpg", ".png"))]
print(f"📷 Procesando {len(imagenes)} imágenes...")

for img_name in tqdm(imagenes):
    img_path = os.path.join(INPUT_DIR, img_name)
    img = cv2.imread(img_path)
    if img is None:
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Opción A (clasico) — siempre devuelve un dict con llaves fijas
    resA = detectar_geometria_clasica(gray)
    rowA = {
        "imagen": img_name,
        "metodo": "clasico",
        "num_segmentos": resA["num_segmentos"],
        "ang_dev_media": resA["ang_dev_media"],
        "ang_dev_max": resA["ang_dev_max"],
        "curvatura_media": resA["curvatura_media"],
        "curvatura_max": resA["curvatura_max"],
        "num_pixeles_carretera": 0
    }
    resultados.append(rowA)

    # Opción B (segmentacion)
    resB = detectar_geometria_segmentacion(img)
    rowB = {
        "imagen": img_name,
        "metodo": "segmentacion",
        "num_segmentos": resB.get("num_segmentos", 0),
        "ang_dev_media": resB.get("ang_dev_media", 0.0),
        "ang_dev_max": resB.get("ang_dev_max", 0.0),
        "curvatura_media": resB.get("curvatura_media", 0.0),
        "curvatura_max": resB.get("curvatura_max", 0.0),
        "num_pixeles_carretera": resB.get("num_pixeles_carretera", 0)
    }
    resultados.append(rowB)

# ---------- GUARDAR RESULTADOS ----------
df_resultados = pd.DataFrame(resultados, columns=[
    "imagen","metodo","num_segmentos","ang_dev_media","ang_dev_max",
    "curvatura_media","curvatura_max","num_pixeles_carretera"
])
csv_out = os.path.join(OUTPUT_DIR, "curvatura_resultados.csv")
df_resultados.to_csv(csv_out, index=False, encoding="utf-8")

json_out = os.path.join(OUTPUT_DIR, "curvatura_resultados.json")
with open(json_out, "w", encoding="utf-8") as f:
    json.dump(resultados, f, ensure_ascii=False, indent=2)

print(f"\n✅ Resultados guardados en:")
print(f"   - {csv_out}")
print(f"   - {json_out}")
# ===============================================