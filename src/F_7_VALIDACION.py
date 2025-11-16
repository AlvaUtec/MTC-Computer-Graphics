# src/F_7_VALIDACION.py
"""
Fase 7 — Validación y evaluación de desempeño (versión robusta)

Salida esperada:
 - outputs/fase7_metrics_report.txt
 - outputs/fase7_confusion_matrix.png
 - outputs/fase7_roc_curve.png

Notas:
 - El script es tolerante a archivos faltantes, columnas con nombres distintos,
   y tamaños de muestra pequeños. En esos casos genera un reporte explicando
   la situación en vez de fallar.
"""
import os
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
CM_PNG         = os.path.join(OUT_DIR, "fase7_confusion_matrix.png")
ROC_PNG        = os.path.join(OUT_DIR, "fase7_roc_curve.png")

os.makedirs(OUT_DIR, exist_ok=True)

def safe_read_geojson(path):
    if not os.path.exists(path):
        return None
    try:
        return gpd.read_file(path)
    except Exception as e:
        print(f"Warning: no se pudo leer {path}: {e}")
        return None

print("📂 Cargando datos...")

manual = safe_read_geojson(LABELS_GEOJSON)
auto   = safe_read_geojson(AUTO_GEOJSON)

report_lines = []
report_lines.append("Fase 7 — Validación y evaluación de desempeño\n")
report_lines.append(f"Archivos usados:\n - manual: {LABELS_GEOJSON}\n - auto:   {AUTO_GEOJSON}\n\n")

if manual is None:
    report_lines.append("ERROR: No se encontró o no se pudo leer el archivo de etiquetas manuales "
                        f"({LABELS_GEOJSON}). No es posible calcular matriz de confusión.\n")
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print("Archivo de etiquetas manuales faltante. Reporte escrito y terminando.")
    raise SystemExit("Faltan etiquetas manuales (outputs/fase6_manual_label_sample.geojson)")

if auto is None:
    report_lines.append("ERROR: No se encontró o no se pudo leer el archivo de clasificación automática "
                        f"({AUTO_GEOJSON}). No es posible calcular matriz de confusión.\n")
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    raise SystemExit("Faltan resultados automáticos (outputs/tramos_clasificados.geojson)")

# Normalizar nombres de columnas esperadas en manual (posibles variantes)
def find_label_column(gdf, candidates=("tipo_tramo","label","tipo_manual","class","clase")):
    cols = [c.lower() for c in gdf.columns]
    for cand in candidates:
        if cand.lower() in cols:
            return gdf.columns[cols.index(cand.lower())]
    return None

manual_label_col = find_label_column(manual, ("tipo_tramo","tipo_manual","label","class","clase"))
auto_label_col   = find_label_column(auto, ("tipo_tramo","tipo_pred","label","class","clase"))

if manual_label_col is None or auto_label_col is None:
    report_lines.append("ERROR: No se encontraron columnas de etiqueta válidas en los archivos.\n")
    report_lines.append(f"  manual cols: {list(manual.columns)}\n  auto cols:   {list(auto.columns)}\n")
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    raise SystemExit("No se hallaron columnas de etiqueta en los geojsons.")

# Hacer uppercase y colapsar espacios
manual["tipo_manual"] = manual[manual_label_col].astype(str).str.upper().str.strip()
auto["tipo_pred"]     = auto[auto_label_col].astype(str).str.upper().str.strip()

# Si curvature_score no está en auto, añadir NaN para evitar KeyError
if "curvature_score" not in auto.columns:
    auto["curvature_score"] = np.nan

# Emparejamiento espacial: usar sjoin_nearest con tolerancia 100 m (UTM)
try:
    auto_utm = auto.to_crs(epsg=32718)
    manual_utm = manual.to_crs(epsg=32718)
    joined = gpd.sjoin_nearest(manual_utm, auto_utm[["tipo_pred","curvature_score","geometry"]],
                               how="left", max_distance=100)
    # Rename consistent columns if geopandas returned suffixes
except Exception as e:
    report_lines.append(f"Warning: sjoin_nearest falló: {e}. Intentando sjoin con buffer.\n")
    # fallback: spatial join via buffer (100 m) - less precise pero robusto
    manual_buf = manual.copy().to_crs(epsg=32718)
    manual_buf["geometry"] = manual_buf.geometry.buffer(100)  # 100 m buffer
    auto_utm = auto.to_crs(epsg=32718)
    joined = gpd.sjoin(manual_buf, auto_utm[["tipo_pred","curvature_score","geometry"]], how="left", predicate="intersects")

# volver a 4326 (opcional)
try:
    joined = joined.to_crs(epsg=4326)
except Exception:
    pass

n_matches = len(joined)
report_lines.append(f"Emparejamientos (manual ⟷ auto) devueltos: {n_matches}\n")

# Normalizar columnas resultantes
if "tipo_manual" not in joined.columns and "tipo_tramo_left" in joined.columns:
    joined["tipo_manual"] = joined["tipo_tramo_left"]
if "tipo_pred" not in joined.columns and "tipo_tramo_right" in joined.columns:
    joined["tipo_pred"] = joined["tipo_tramo_right"]

# Clean up strings
joined["tipo_manual"] = joined["tipo_manual"].astype(str).str.upper().str.strip().fillna("UNKNOWN")
joined["tipo_pred"] = joined["tipo_pred"].astype(str).str.upper().str.strip().fillna("UNKNOWN")

# Filtrar sólo clases válidas
valid_classes = ["RECTO","SEMICURVO","CURVO"]
joined_valid = joined[joined["tipo_manual"].isin(valid_classes) & joined["tipo_pred"].isin(valid_classes)].copy()
report_lines.append(f"Emparejamientos válidos (clases en {valid_classes}): {len(joined_valid)}\n\n")

if len(joined_valid) == 0:
    report_lines.append("No hay emparejamientos válidos entre etiquetas manuales y predichas.\n")
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print("No hay datos válidos para evaluación. Revisa los geojsons y las columnas de etiqueta.")
    raise SystemExit("Sin emparejamientos válidos.")

# Matriz de confusión
y_true = joined_valid["tipo_manual"]
y_pred = joined_valid["tipo_pred"]

cm = confusion_matrix(y_true, y_pred, labels=valid_classes)
report_lines.append("Matriz de confusión (filas=real, columnas=predicho):\n")
report_lines.append(pd.DataFrame(cm, index=valid_classes, columns=valid_classes).to_string())
report_lines.append("\n")

# Guardar y plotear matriz de confusión (si hay al menos una observación)
try:
    fig, ax = plt.subplots(figsize=(6,5))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    ax.set_xticks(range(len(valid_classes)))
    ax.set_yticks(range(len(valid_classes)))
    ax.set_xticklabels(valid_classes)
    ax.set_yticklabels(valid_classes)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    plt.title("Matriz de Confusión — Clasificación Curvo/Recto")
    # Anotar
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(CM_PNG, dpi=150)
    plt.close()
    report_lines.append(f"Matriz de confusión guardada en: {CM_PNG}\n")
except Exception as e:
    report_lines.append(f"Warning: no se pudo dibujar matriz de confusión: {e}\n")

# classification report (si hay al menos una muestra por clase)
try:
    class_rep = classification_report(y_true, y_pred, labels=valid_classes, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(class_rep).transpose()
    report_lines.append("Classification report (precision/recall/f1):\n")
    report_lines.append(report_df.to_string())
    report_lines.append("\n")
except Exception as e:
    report_lines.append(f"Warning: classification_report falló: {e}\n")

# ROC usando curvature_score como predictor continuo (requiere al menos una clase positiva y negativa)
roc_auc = None
if "curvature_score" in joined_valid.columns and joined_valid["curvature_score"].notnull().any():
    try:
        joined_valid["y_bin"] = (joined_valid["tipo_manual"] == "CURVO").astype(int)
        # necesita al menos una 0 y una 1
        if joined_valid["y_bin"].nunique() == 2:
            fpr, tpr, _ = roc_curve(joined_valid["y_bin"], joined_valid["curvature_score"])
            roc_auc = auc(fpr, tpr)
            plt.figure()
            plt.plot(fpr, tpr, lw=2, label=f"AUC={roc_auc:.3f}")
            plt.plot([0,1],[0,1],"k--")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title("ROC — curvature_score como predictor de CURVO")
            plt.legend(loc="lower right")
            plt.tight_layout()
            plt.savefig(ROC_PNG, dpi=150)
            plt.close()
            report_lines.append(f"ROC guardada en: {ROC_PNG}\n")
        else:
            report_lines.append("Imposible calcular ROC: la variable binaria (CURVO vs no-CURVO) no tiene ambas clases.\n")
    except Exception as e:
        report_lines.append(f"Warning: cálculo de ROC falló: {e}\n")
else:
    report_lines.append("No hay columna 'curvature_score' o todos sus valores son NaN — se omite ROC.\n")

# Sensibilidad a umbrales (sobre AUTO, no sobre matched subset)
def sensitivity_test(auto_gdf, thresholds=[0.05,0.1,0.2,0.3,0.4,0.5]):
    results=[]
    if "curvature_score" not in auto_gdf.columns:
        return pd.DataFrame(results)
    for t in thresholds:
        auto_gdf = auto_gdf.copy()
        auto_gdf["tipo_bin"] = np.where(auto_gdf["curvature_score"]>t,"CURVO","RECTO")
        curvo_rate = (auto_gdf["tipo_bin"]=="CURVO").mean()
        results.append({"threshold":t,"pct_curvos":curvo_rate})
    return pd.DataFrame(results)

sens_df = sensitivity_test(auto)
if not sens_df.empty:
    report_lines.append("Sensibilidad a umbrales (proporción de CURVO en AUTO según umbral):\n")
    report_lines.append(sens_df.to_string(index=False))
    report_lines.append("\n")
else:
    report_lines.append("No se calculó sensibilidad a umbrales (falta 'curvature_score' en AUTO).\n")

# Guardar reporte final
with open(REPORT_TXT, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print("\n✅ Validación completada.")
print(f" - Reporte: {REPORT_TXT}")
if os.path.exists(CM_PNG): print(f" - Matriz de confusión: {CM_PNG}")
if os.path.exists(ROC_PNG): print(f" - ROC curve: {ROC_PNG}")
