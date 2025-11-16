# ===============================================
# FASE 4 — Detección de geometría de la vía (FIXED)
# Actualizado: agrega lógica específica para imágenes satélite
# Genera 2 filas por imagen (compatibilidad con F_5)
# ===============================================

import os
import cv2
import numpy as np
import pandas as pd
import json
from tqdm import tqdm
from skimage.morphology import skeletonize
import torch
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights

# ---------- CONFIG ----------
INPUT_DIR = "preprocessed"
OUTPUT_DIR = "geometry"
META_PATH = "outputs/imagenes_meta.csv"  # para identificar source
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Modelo (DeepLabv3 pretrained)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
transform = None
try:
    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    model = deeplabv3_resnet50(weights=weights).to(device).eval()
    transform = weights.transforms()
except Exception:
    model = None

# ---------- UTIL: medidas de curvatura/ángulos ----------
def angulos_segmentos(lines):
    if lines is None or len(lines) == 0:
        return [], []
    segs = []
    for x1,y1,x2,y2 in lines:
        mx, my = (x1+x2)/2.0, (y1+y2)/2.0
        ang = np.arctan2((y2-y1), (x2-x1))
        segs.append((mx, my, ang))
    segs_sorted = sorted(segs, key=lambda s: (s[0], s[1]))
    angles = [s[2] for s in segs_sorted]
    points = [(s[0], s[1]) for s in segs_sorted]
    return angles, points

def ang_dev_metrics(angles):
    if len(angles) < 2:
        return 0.0, 0.0
    diffs = np.abs(np.diff(angles))
    diffs = np.mod(diffs + np.pi, 2*np.pi) - np.pi
    diffs = np.abs(diffs)
    return float(np.mean(diffs)), float(np.max(diffs))

def curvature_from_skeleton(pts):
    if len(pts) < 3:
        return 0.0, 0.0
    pts = np.array(pts, dtype=float)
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
        return {
            "num_segmentos": 0,
            "ang_dev_media": 0.0,
            "ang_dev_max": 0.0,
            "curvatura_media": 0.0,
            "curvatura_max": 0.0
        }
    lines = lines_p.reshape(-1,4)
    angles, pts = angulos_segmentos(lines)
    ang_mean, ang_max = ang_dev_metrics(angles)
    return {
        "num_segmentos": int(len(lines)),
        "ang_dev_media": float(ang_mean),
        "ang_dev_max": float(ang_max),
        "curvatura_media": 0.0,
        "curvatura_max": 0.0
    }

# ---------- Opción B: Segmentación (DeepLabv3) con fallback ----------
def detectar_geometria_segmentacion(img_bgr):
    h, w = img_bgr.shape[:2]
    road_mask = None
    if model is not None and transform is not None:
        try:
            inp = transform(img_bgr).unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(inp)["out"][0]
            mask = out.argmax(0).cpu().numpy().astype(np.uint8)
            road_mask = (mask > 0).astype(np.uint8) * 255
            road_mask = cv2.resize(road_mask, (w, h))
            if np.sum(road_mask) < 50:
                road_mask = None
        except Exception:
            road_mask = None

    if road_mask is None:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, 15, 7)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9,9))
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(th)
        if num_labels <= 1:
            road_mask = np.zeros_like(th)
        else:
            areas = stats[1:, cv2.CC_STAT_AREA]
            keep = np.where(areas > np.percentile(areas, 50))[0] + 1
            mask = np.isin(labels, keep).astype(np.uint8) * 255
            road_mask = mask

    try:
        nm_pixels = int(np.sum(road_mask > 0))
        if nm_pixels == 0:
            mean_k, max_k = 0.0, 0.0
        else:
            sk = skeletonize((road_mask>0))
            pts = np.column_stack(np.where(sk > 0))
            mean_k, max_k = curvature_from_skeleton(pts)
    except Exception:
        nm_pixels = 0
        mean_k, max_k = 0.0, 0.0

    return {
        "num_segmentos": 0,
        "ang_dev_media": 0.0,
        "ang_dev_max": 0.0,
        "curvatura_media": float(mean_k),
        "curvatura_max": float(max_k),
        "num_pixeles_carretera": int(nm_pixels)
    }

# ---------- Nueva función: SATELLITE heurística ----------
def detectar_geometria_satellite(img_bgr):
    """Heurística para imágenes satélite:
       - grayscale + bilateral filter
       - Canny -> morfología -> seleccionar componentes alargadas
       - skeletonize -> curvature_from_skeleton
    """
    h, w = img_bgr.shape[:2]
    # 1) convertir a gris y suavizar preservando bordes
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    # 2) mejorar contraste local
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    gray_eq = clahe.apply(gray)
    # 3) edge detect
    edges = cv2.Canny(gray_eq, 50, 150)
    # 4) cerrar huecos + dilatar para agrupar la vía
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7,7))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    closed = cv2.dilate(closed, kernel, iterations=1)
    # 5) connected components -> elegir componentes grandes y alargadas
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed)
    if num_labels <= 1:
        mask = np.zeros_like(closed)
    else:
        areas = stats[1:, cv2.CC_STAT_AREA]
        widths = stats[1:, cv2.CC_STAT_WIDTH]
        heights = stats[1:, cv2.CC_STAT_HEIGHT]
        # score para alargamiento: max(width/height, height/width)
        elong = np.maximum(widths / (heights + 1e-6), heights / (widths + 1e-6))
        # combinar area y elongation para elegir candidatos
        score = areas * elong
        # seleccionar hasta top 2 componentes
        keep_idx = np.argsort(score)[-2:] if len(score)>0 else []
        keep_labels = (keep_idx + 1).tolist()
        mask = np.isin(labels, keep_labels).astype(np.uint8) * 255

    # fallback: si mask vacía -> utilizar threshold adaptativo como último recurso
    if np.sum(mask) < 50:
        th = cv2.adaptiveThreshold(gray_eq, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 15, 7)
        kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel2)
        mask = th

    # skeletonize & curvature
    try:
        nm_pixels = int(np.sum(mask > 0))
        if nm_pixels == 0:
            mean_k, max_k = 0.0, 0.0
        else:
            sk = skeletonize((mask>0))
            pts = np.column_stack(np.where(sk > 0))
            mean_k, max_k = curvature_from_skeleton(pts)
    except Exception:
        nm_pixels = 0
        mean_k, max_k = 0.0, 0.0

    return {
        "num_segmentos": 0,
        "ang_dev_media": 0.0,
        "ang_dev_max": 0.0,
        "curvatura_media": float(mean_k),
        "curvatura_max": float(max_k),
        "num_pixeles_carretera": int(nm_pixels)
    }

# ---------- CARGAR METADATA para identificar tipo de imagen ----------
meta_map = {}
if os.path.exists(META_PATH):
    try:
        mdf = pd.read_csv(META_PATH)
        # detectar columna filename y source
        fname_col = None
        source_col = None
        for c in mdf.columns:
            lc = c.lower()
            if "file" in lc or "filename" in lc or "imagen" in lc:
                if fname_col is None:
                    fname_col = c
            if "source" in lc or "tipo" in lc or "origin" in lc:
                if source_col is None:
                    source_col = c
        if fname_col is None:
            fname_col = mdf.columns[0]
        if source_col is None and len(mdf.columns) > 1:
            source_col = mdf.columns[1]
        mdf["__fname__"] = mdf[fname_col].astype(str).apply(lambda x: os.path.basename(x))
        if source_col:
            mdf["__source__"] = mdf[source_col].astype(str).fillna("").str.lower()
        else:
            mdf["__source__"] = ""
        meta_map = dict(zip(mdf["__fname__"], mdf["__source__"]))
    except Exception:
        meta_map = {}
else:
    meta_map = {}

# ---------- PROCESAMIENTO PRINCIPAL ----------
resultados = []
imagenes = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith((".jpg", ".png"))]
print(f"📷 Procesando {len(imagenes)} imágenes...")

for img_name in tqdm(imagenes):
    img_path = os.path.join(INPUT_DIR, img_name)
    img = cv2.imread(img_path)
    if img is None:
        continue

    # identificar tipo según metadata (fallback heurístico)
    src = meta_map.get(img_name, meta_map.get(os.path.basename(img_name), "")).lower() if meta_map else ""
    if not src:
        # heurística simple: si imagen contiene mucha textura vertical/horizontal -> streetview
        h, w = img.shape[:2]
        small = cv2.resize(img, (64, 64))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        s_mean = hsv[:,:,1].mean()
        # si saturación baja => probable satélite
        src = "satellite" if s_mean < 60 else "streetview"

    # ---- STREETVIEW: mantener ambos métodos (clasico + segmentacion)
    if "street" in src or "gsv" in src:
        # clásico: usar versión gris (si la imagen está en escala ya, seguirá funcionando)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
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

        # segmentación (UNet/DeepLab o fallback)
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

    else:
        # ---- SATELLITE: usar heurística específica y generar 2 filas (compatibilidad)
        res_sat = detectar_geometria_satellite(img)
        # fila 'clasico' (llena con valores razonables/placeholder)
        rowA = {
            "imagen": img_name,
            "metodo": "clasico",
            "num_segmentos": 0,
            "ang_dev_media": 0.0,
            "ang_dev_max": 0.0,
            "curvatura_media": res_sat.get("curvatura_media", 0.0),
            "curvatura_max": res_sat.get("curvatura_max", 0.0),
            "num_pixeles_carretera": res_sat.get("num_pixeles_carretera", 0)
        }
        resultados.append(rowA)
        # fila 'segmentacion' con valores satélite (para que pivot/average en F_5 tenga sentido)
        rowB = {
            "imagen": img_name,
            "metodo": "segmentacion",
            "num_segmentos": 0,
            "ang_dev_media": 0.0,
            "ang_dev_max": 0.0,
            "curvatura_media": res_sat.get("curvatura_media", 0.0),
            "curvatura_max": res_sat.get("curvatura_max", 0.0),
            "num_pixeles_carretera": res_sat.get("num_pixeles_carretera", 0)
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
