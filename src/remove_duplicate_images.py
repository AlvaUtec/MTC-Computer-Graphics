# ===============================================
# UTILIDAD — Eliminación de imágenes duplicadas
# ===============================================

import os
import pandas as pd
from PIL import Image
import imagehash
from tqdm import tqdm

# ---------- 1️⃣ RUTAS ----------
IMAGES_DIR = "images"
META_PATH = "outputs/imagenes_meta.csv"

# ---------- 2️⃣ CARGAR METADATA ----------
meta_df = pd.read_csv(META_PATH)
print(f"🗂️ Imágenes registradas: {len(meta_df)}")

# ---------- 3️⃣ CALCULAR HASH DE CADA IMAGEN ----------
hash_dict = {}
duplicates = []

for idx, row in tqdm(meta_df.iterrows(), total=len(meta_df), desc="🔍 Analizando imágenes"):
    file_path = os.path.join(IMAGES_DIR, row["filename"])
    if not os.path.exists(file_path):
        continue

    try:
        img = Image.open(file_path)
        h = imagehash.phash(img)
        img.close()
    except Exception:
        continue

    # Buscar imágenes con hash parecido
    found_duplicate = False
    for existing_hash in hash_dict.keys():
        if abs(h - existing_hash) < 5:  # distancia de Hamming < 5 → muy similar
            duplicates.append(file_path)
            found_duplicate = True
            break

    if not found_duplicate:
        hash_dict[h] = file_path

# ---------- 4️⃣ ELIMINAR DUPLICADOS ----------
print(f"🧹 Eliminando {len(duplicates)} imágenes duplicadas...")
for f in duplicates:
    try:
        os.remove(f)
    except FileNotFoundError:
        pass

# ---------- 5️⃣ ACTUALIZAR METADATA ----------
meta_df = meta_df[~meta_df["filename"].isin([os.path.basename(f) for f in duplicates])]
meta_df.to_csv(META_PATH, index=False, encoding="utf-8")

print(f"✅ Limpieza completada. Total final: {len(meta_df)} imágenes únicas.")
