"""
Fase 7 — Validación y evaluación de desempeño
Evalúa la calidad de clasificación y robustez del análisis de curvatura.

Requiere:
- outputs/fase6_manual_label_sample.geojson   → etiquetas humanas
- outputs/tramos_clasificados.geojson         → clasificación automática
- outputs/fase6_metrics_by_tramo.csv          → métricas analíticas (opcional)

Salida:
- outputs/fase7_metrics_report.txt
- outputs/fase7_confusion_matrix.png
- outputs/fase7_roc_curve.png
"""

import os
import json
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

# ------------------ Paths ------------------
OUT_DIR = "outputs"
LABELS_GEOJSON = os.path.join(OUT_DIR, "fase6_manual_label_sample.geojson")
AUTO_GEOJSON   = os.path.join(OUT_DIR, "tramos_clasificados.geojson")
METRICS_CSV    = os.path.join(OUT_DIR, "fase6_metrics_by_tramo.csv")
REPORT_TXT     = os.path.join(OUT_DIR, "fase7_metrics_report.txt")

print("📂 Cargando datos...")
manual = gpd.read_file(LABELS_GEOJSON)
auto   = gpd.read_file(AUTO_GEOJSON)

# ------------------ Emparejamiento manual–automático ------------------
# join espacial con tolerancia 100 m
auto_utm = auto.to_crs(epsg=32718)
manual_utm = manual.to_crs(epsg=32718)
joined = gpd.sjoin_nearest(manual_utm, auto_utm[["tipo_tramo","curvature_score","geometry"]],
                           how="left", max_distance=100)

joined = joined.rename(columns={"tipo_tramo_left":"tipo_manual",
                                "tipo_tramo_right":"tipo_pred"})
joined = joined.to_crs(epsg=4326)

print(f"🔗 Emparejados: {len(joined)} tramos")

# ------------------ Métricas de clasificación ------------------
joined["tipo_manual"] = joined["tipo_manual"].str.upper().fillna("UNKNOWN")
joined["tipo_pred"] = joined["tipo_pred"].str.upper().fillna("UNKNOWN")

# filtrar solo clases válidas
valid_classes = ["RECTO","SEMICURVO","CURVO"]
joined = joined[joined["tipo_manual"].isin(valid_classes) & joined["tipo_pred"].isin(valid_classes)]

y_true = joined["tipo_manual"]
y_pred = joined["tipo_pred"]

print("\n📊 Matriz de confusión:")
cm = confusion_matrix(y_true, y_pred, labels=valid_classes)
print(pd.DataFrame(cm, index=valid_classes, columns=valid_classes))

# graficar matriz
fig, ax = plt.subplots(figsize=(5,4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(valid_classes)))
ax.set_yticks(range(len(valid_classes)))
ax.set_xticklabels(valid_classes)
ax.set_yticklabels(valid_classes)
plt.title("Matriz de Confusión — Clasificación Curvo/Recto")
plt.xlabel("Predicho")
plt.ylabel("Real")
plt.colorbar(im)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR,"fase7_confusion_matrix.png"))
plt.close()

# métricas de clasificación
report = classification_report(y_true, y_pred, target_names=valid_classes, output_dict=True)
report_df = pd.DataFrame(report).transpose()

# ------------------ Curvature score como predictor continuo ------------------
if "curvature_score" in joined.columns:
    joined["y_bin"] = (joined["tipo_manual"] == "CURVO").astype(int)
    fpr, tpr, _ = roc_curve(joined["y_bin"], joined["curvature_score"])
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, lw=2)
    plt.plot([0,1],[0,1],"k--")
    plt.title(f"ROC para curvature_score (AUC={roc_auc:.3f})")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR,"fase7_roc_curve.png"))
    plt.close()
else:
    roc_auc = None

# ------------------ Sensibilidad a umbrales ------------------
def sensitivity_test(auto_gdf, thresholds=[0.05,0.1,0.2,0.3,0.4,0.5]):
    results=[]
    for t in thresholds:
        auto_gdf["tipo_bin"] = np.where(auto_gdf["curvature_score"]>t,"CURVO","RECTO")
        curvo_rate = (auto_gdf["tipo_bin"]=="CURVO").mean()
        results.append({"threshold":t,"pct_curvos":curvo_rate})
    return pd.DataFrame(results)

sens_df = sensitivity_test(auto)

# ------------------ Guardar reporte ------------------
with open(REPORT_TXT,"w",encoding="utf-8") as f:
    f.write("### Fase 7 — Validación y evaluación de desempeño\n\n")
    f.write("**Matriz de Confusión (valores absolutos):**\n")
    f.write(pd.DataFrame(cm, index=valid_classes, columns=valid_classes).to_string())
    f.write("\n\n**Metrics (Precision/Recall/F1):**\n")
    f.write(report_df.to_string())
    f.write("\n\n")
    if roc_auc is not None:
        f.write(f"AUC (curvature_score vs tipo_manual)= {roc_auc:.3f}\n")
    f.write("\n\n**Sensibilidad a umbrales:**\n")
    f.write(sens_df.to_string(index=False))
    f.write("\n\nGenerado automáticamente por F_7_VALIDACION.py\n")

print("\n✅ Validación completada.")
print("Resultados guardados en:")
print(" - outputs/fase7_metrics_report.txt")
print(" - outputs/fase7_confusion_matrix.png")
print(" - outputs/fase7_roc_curve.png")
