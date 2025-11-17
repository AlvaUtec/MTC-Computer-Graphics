# src/F_7_VALIDACION.py
import os
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

OUT_DIR = "outputs"
LABELS_GEOJSON = os.path.join(OUT_DIR, "fase6_manual_label_sample.geojson")
AUTO_GEOJSON   = os.path.join(OUT_DIR, "tramos_clasificados.geojson")

REPORT_TXT = os.path.join(OUT_DIR, "fase7_metrics_report.txt")
CM_PNG     = os.path.join(OUT_DIR, "fase7_confusion_matrix.png")
ROC_PNG    = os.path.join(OUT_DIR, "fase7_roc_curve.png")

print("📂 Cargando datos...")

manual = gpd.read_file(LABELS_GEOJSON)
auto   = gpd.read_file(AUTO_GEOJSON)

# --------------------------
# 1. Normalizar columnas
# --------------------------
manual["filename"] = manual["filename"].astype(str)
manual["tipo_manual"] = manual["tipo_manual"].astype(str).str.upper().str.strip()

# Extraer CODIGO_VIA y KILOMETRO del auto
def find_col(df, candidates):
    cols = [c.lower() for c in df.columns]
    for c in candidates:
        if c.lower() in cols:
            return df.columns[cols.index(c.lower())]
    return None

col_cod = find_col(auto, ["CODIGO_VIA","CODIGO_VÍA","CODRUTA","CODIGO_V�A"])
col_km  = find_col(auto, ["KILOMETRO","KM"])

auto["CODIGO_VIA"] = auto[col_cod]
auto["KILOMETRO"]  = pd.to_numeric(auto[col_km], errors="coerce")

# --------------------------
# 2. Reconstruir filename AUTO
# --------------------------
def build_filename(row):
    cod = str(row["CODIGO_VIA"])
    km  = row["KILOMETRO"]
    if pd.isna(km):
        return None
    return f"{cod}_{km:.1f}.jpg"

auto["filename"] = auto.apply(build_filename, axis=1)

# --------------------------
# 3. Merge manual–auto SOLO POR FILENAME
# --------------------------
merged = manual.merge(
    auto[["filename","tipo_tramo","curvature_score"]],
    on="filename",
    how="left"
)

merged["tipo_pred"] = merged["tipo_tramo"].astype(str).str.upper().str.strip()

# Filtrar clases válidas
valid_classes = ["RECTO","SEMICURVO","CURVO"]
merged_valid = merged[
    merged["tipo_manual"].isin(valid_classes) &
    merged["tipo_pred"].isin(valid_classes)
].copy()

print(f"🔗 Muestras válidas para validación: {len(merged_valid)} (debería ser ~50)")

# --------------------------
# 4. Matriz de confusión
# --------------------------
y_true = merged_valid["tipo_manual"]
y_pred = merged_valid["tipo_pred"]

cm = confusion_matrix(y_true, y_pred, labels=valid_classes)
cm_df = pd.DataFrame(cm, index=valid_classes, columns=valid_classes)

print("\n📊 Matriz de confusión:")
print(cm_df)

# Graficar matriz
fig, ax = plt.subplots(figsize=(6,5))
im = ax.imshow(cm, cmap="Blues", interpolation="nearest")

ax.set_xticks(range(len(valid_classes)))
ax.set_yticks(range(len(valid_classes)))
ax.set_xticklabels(valid_classes)
ax.set_yticklabels(valid_classes)
ax.set_xlabel("Predicho")
ax.set_ylabel("Real")
plt.title("Matriz de Confusión — Validación Manual (50 imágenes)")

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")

fig.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig(CM_PNG, dpi=150)
plt.close()

# --------------------------
# 5. Classification report
# --------------------------
report = classification_report(
    y_true, y_pred, labels=valid_classes, zero_division=0
)

# --------------------------
# 6. ROC curve (curvature_score)
# --------------------------
roc_auc = None

if "curvature_score" in merged_valid.columns:
    merged_valid["y_bin"] = (merged_valid["tipo_manual"] == "CURVO").astype(int)

    if merged_valid["y_bin"].nunique() == 2:
        fpr, tpr, _ = roc_curve(merged_valid["y_bin"], merged_valid["curvature_score"])
        roc_auc = auc(fpr, tpr)

        plt.figure()
        plt.plot(fpr, tpr, lw=2, label=f"AUC={roc_auc:.3f}")
        plt.plot([0,1],[0,1],"k--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC — curvature_score")
        plt.legend()
        plt.tight_layout()
        plt.savefig(ROC_PNG, dpi=150)
        plt.close()

# --------------------------
# 7. Guardar Reporte
# --------------------------
with open(REPORT_TXT, "w", encoding="utf-8") as f:
    f.write("Fase 7 — Validación Manual (50 imágenes)\n\n")
    f.write("Matriz de Confusión:\n")
    f.write(cm_df.to_string())
    f.write("\n\nClassification Report:\n")
    f.write(report)
    f.write("\n\n")

    if roc_auc is not None:
        f.write(f"AUC ROC: {roc_auc:.3f}\n")

print("\n✅ Validación finalizada correctamente.")
print("Reporte:", REPORT_TXT)
print("Confusion Matrix:", CM_PNG)
print("ROC:", ROC_PNG)
