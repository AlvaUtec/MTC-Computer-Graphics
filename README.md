# Proyecto de Investigación: Peligrosidad de Carreteras – Rectas vs Curvas  
**Curso:** Computación Gráfica  
**Autores:** Alvaro Garcia  
**Fecha:** Noviembre 2025

---

## 1. Introducción  
Este proyecto tiene como objetivo analizar si las carreteras planas/rectas presentan una mayor siniestralidad que las carreteras con múltiples curvas. Para ello se emplean técnicas de georreferenciación, procesamiento de datos y visualización por etapas.

---

## 2. Datos  
- Archivo de accidentes: `data/accidentes_sutran_2020_2021.csv`  
  Contiene columnas: FECHA_CORTE; FECHA; HORA; DEPARTAMENTO; CODIGO_VÍA; KILÓMETRO; MODALIDAD; FALLECIDOS; HERIDOS.  
- Red vial oficial: descargada desde el portal del :contentReference[oaicite:0]{index=0} (MTC) mediante el servicio WFS: tipo `pe_mtc_018_red_vial_nacional_dic24` (versión 2024) del enlace [Geoportal MTC](https://geoportal.mtc.gob.pe/#geoservicios). Esta capa se guarda como `data/red_vial_nacional.geojson`.

---

## 3. Fases del proyecto  
### Fase 0 – Preparación del entorno y datos  
- Instalación de librerías requeridas (se indica en `requirements.txt`).  
- Validación y limpieza del dataset de accidentes.  
- Estructuración inicial del repositorio y definición de la arquitectura del proyecto.

### Fase 1 — Georreferenciación (MEJORADA: merge + diagnóstico)

**Objetivo.** Convertir cada registro de accidente identificado por par `(CODIGO_VIA, KILOMETRO)` en un punto geográfico (lat, lon) usando la geometría de la red vial del MTC y generar archivos listos para las fases siguientes.

**Entrada**
- `data/accidentes_sutran_2020_2021.csv` (SUTRAN — potencialmente separado por `;`, codificaciones `utf-8`/`latin1`)
- `data/red_vial_nacional.geojson` (red vial MTC)

**Salida**
- `outputs/tramos_georreferenciados_LIMA_MTC.geojson` — GeoJSON con los tramos/accidentes georreferenciados.
- `outputs/tramos_georreferenciados_LIMA_MTC.csv` — CSV con lat/lon y atributos.
- `outputs/diagnostico_ref_longitudes_top50.csv` — diagnóstico: longitudes (m) de referencias (top50).

**Pasos principales (implementación)**
1. **Lectura y normalización**
   - Lee `accidentes_sutran_2020_2021.csv` (prueba `utf-8`, si falla `latin1`).
   - Normaliza encabezados (quita acentos, espacios → `UPPER_CASE_UNDERSCORE`).
   - Detecta la columna `CODIGO_VIA` tolerando nombres con encoding raro.
   - Filtra registros del departamento `LIMA` y convierte `KILOMETRO` a `float`, descartando filas sin km numérico.

2. **Carga de la red vial y preparación**
   - Lee `red_vial_nacional.geojson` y normaliza nombres de columnas.
   - Asegura columna de geometría como `geometry`.
   - Detecta columna de referencia (`ref`, `codruta`, `ref_candidates`) y renombra a `ref`.
   - Convierte geometrías a **EPSG:4326** (para exportación) y crea una versión **EPSG:32718 (UTM 18S)** para operaciones métricas.

3. **Ensamblado / merge por referencia**
   - Agrupa segmentos por `ref` y para cada grupo:
     - calcula `unary_union` + `linemerge` para obtener una única `LineString` representativa por `ref` (si sale `MultiLineString` se elige la parte más larga).
     - guarda geometría ensamblada en memoria (`merged_geoms`) y su longitud en metros (`lengths_m`).
   - Esto evita interpolar sobre múltiples piezas sueltas y reduce ruido por segmentación.

4. **Interpolación robusta (función `interpolate_point_on_ref`)**
   - Entrada: `ref_code`, `km`.
   - Reproyecta la geometría ensamblada a CRS métrico (ya almacenada en UTM).
   - Calcula `distance_m = km * 1000`.
   - **Decisión clave:** *NO se hace clamping* cuando `distance_m > total_length`. En ese caso la función devuelve `None` (no se fuerza al extremo). Esto evita asignar múltiples puntos distintos al mismo extremo y producir duplicados artificiales.
   - Si está dentro de la longitud, interpola el punto (`geom.interpolate(distance_m)`), lo reproyecta a EPSG:4326 y devuelve `Point(lon, lat)`.

5. **Georreferenciación de todo el dataset y diagnóstico**
   - Para cada fila de accidentes intenta interpolar; si no puede:
     - clasifica la razón (referencia no encontrada vs `km` mayor que la longitud de vía).
   - Produce estadísticas finales: número georreferenciados, `missing_geoms` (ref no encontrada), `clipped_cases` (km > longitud de vía).
   - Genera `diagnostico_ref_longitudes_top50.csv` (longitudes de referencias ordenadas por tamaño) para inspección.

**Decisiones de diseño / por qué**
- Uso de UTM (EPSG:32718) para medidas métricas y para interpolación, evitando errores por usar grados.
- `linemerge` + `unary_union` reduce problemas de geometrías fragmentadas.
- No clamear km>length para conservar trazabilidad: los registros que no cumplen quedan sin georreferenciar y se pueden revisar manualmente o con heurísticas posteriores (evita duplicados en lat/lon).
- Se guarda diagnóstico (top50 longitudes) para detectar referencias sospechosas o datos de kilometraje erróneo.

**Notas / Siguientes pasos recomendados**
- Revisar `diagnostico_ref_longitudes_top50.csv` y los `not_found_refs` para priorizar corrección de `ref` faltantes.
- Para los casos con `km > longitud`, considerar heurísticas:  
  - ajuste por offsets conocidos,  
  - usar API (Google Roads / OSMnx) para snap,  
  - o verificar datos de origen.


### Fase 2 – Descarga y gestión de imágenes  

- Implementación de un script de descarga paralela de imágenes mediante la API de Google Street View y, como alternativa, la API de mapas estáticos (modo satélite).  
- Lectura de coordenadas (lat, lon) generadas en la Fase 1 para solicitar imágenes en cada tramo.  
- Nombres de archivo estandarizados: `{CODIGO_VIA}_{KILOMETRO}.jpg`.  
- Registro de metadatos asociados (fuente, fecha de descarga, coordenadas, etc.) en `outputs/imagenes_meta.csv`.  
- Control de duplicados mediante el cálculo de *perceptual hash (pHash)* para eliminar imágenes redundantes (`src/remove_duplicate_images.py`).  
- Salida esperada:  
  - Carpeta `images/` → Imágenes descargadas.  
  - Archivo `outputs/imagenes_meta.csv` → Metadatos limpios y únicos.

### Fase 3 – Preprocesamiento de imágenes (OpenCV)  
- Carga y normalización de las imágenes descargadas en la Fase 2.  
- Ajuste de tamaño a resolución uniforme (640×640 px).  
- Conversión a escala de grises y suavizado mediante `GaussianBlur` para reducir ruido.  
- Extracción de la región de interés (ROI) — parte inferior de la imagen (40–80%) — donde se encuentra la calzada.  
- Aplicación de aumentos ligeros (contraste/brillo) para mejorar la visibilidad de bordes.  
- Exportación de imágenes procesadas en la carpeta `preprocessed/`.  
- Salida esperada:  
  - Carpeta `preprocessed/` → imágenes limpias y normalizadas listas para la detección.  

### Fase 4 – Detección de la geometría de la vía  

- Implementación de dos enfoques complementarios para estimar la curvatura de la carretera a partir de las imágenes preprocesadas.  
- **Opción A – Método clásico:**  
  - Detección de bordes con `Canny`.  
  - Extracción de segmentos mediante `HoughLinesP`.  
  - Cálculo de métricas angulares: número de segmentos, desviación angular media y máxima.  
- **Opción B – Segmentación (DeepLabv3 ResNet50):**  
  - Generación de máscara de calzada usando una red preentrenada (`torchvision.models.segmentation.deeplabv3_resnet50`).  
  - Si no hay cobertura, fallback a segmentación heurística por umbral adaptativo + morfología.  
  - Cálculo de curvatura media y máxima a partir del esqueleto (`skimage.morphology.skeletonize`).  
- Ambas salidas se unifican en un único esquema con 2 filas por imagen (una por método) y las columnas:  
  `imagen, metodo, num_segmentos, ang_dev_media, ang_dev_max, curvatura_media, curvatura_max, num_pixeles_carretera`.  
- **Salidas:**  
  - `geometry/curvatura_resultados.csv` → métricas tabulares.  
  - `geometry/curvatura_resultados.json` → mismo contenido en formato JSON.  
- Esta fase sienta las bases para correlacionar las métricas de curvatura con la siniestralidad vial en la Fase 5.

### Fase 5 – Clasificación de tramo (Curvo vs Recto)  

- Integración de las métricas obtenidas por ambos métodos (clásico y segmentación) para construir un indicador unificado de curvatura (`curvature_score`).  
- Ponderación:  
  - 60% basado en métricas de segmentación (`curvatura_media`, `curvatura_max`).  
  - 40% basado en métricas angulares del método clásico (`ang_dev_media`, `ang_dev_max`).  
- Normalización de `curvature_score` a rango [0, 1].  
- Clasificación en tres categorías:  
  - **RECTO:** `curvature_score < 0.2`  
  - **SEMICURVO:** `0.2 ≤ curvature_score < 0.5`  
  - **CURVO:** `curvature_score ≥ 0.5`  
- Integración con los datos georreferenciados de los tramos (`tramos_georreferenciados_LIMA_MTC.csv`).  
- **Salidas:**  
  - `outputs/tramos_clasificados.geojson` → contiene coordenadas, `curvature_score` y `tipo_tramo`.  
  - Este archivo puede visualizarse directamente en QGIS para comparar con la red vial o los accidentes.

### Fase 6 – Unión espacial con datos de accidentes y análisis estadístico

- Objetivo: Evaluar la hipótesis relacionando la geometría del tramo (`tipo_tramo`, `curvature_score`) con frecuencia y severidad de los accidentes.
- Principales pasos:
  - Unir espacialmente cada accidente con el tramo más cercano (`sjoin_nearest`) usando las coordenadas (si las filas de accidentes no tienen lat/lon, se realiza un mapeo previo por `CODIGO_VIA + KILOMETRO` contra `tramos_georreferenciados_LIMA_MTC.csv`).
  - Calcular métricas agregadas por categoría (`tipo_tramo`): `accidentes_totales`, `fallecidos_totales`, `heridos_totales`, `accidentes_por_tramo`, `fatality_rate`.
  - Realizar pruebas estadísticas:
    - Test de independencia χ² entre `tipo_tramo` y fallecimiento.
    - t-test para comparar `curvature_score` entre accidentes con y sin fallecimiento.
    - Regresión logística (dependiente: `fallecido_bin`, independientes: `curvature_score`, `is_curvo`, con variables de control opcionales como `hora`, `modalidad`).
  - Generar visualizaciones: conteos por clase, boxplots `curvature_score` vs fallecido, histogramas y tasas de fatalidad por categoría.
- Salidas:
  - `outputs/fase6_metrics_by_tramo.csv` → métricas agregadas por tipo de tramo.
  - `outputs/fase6_stats.txt` → resultados de pruebas estadísticas y resumen de regresión.
  - `outputs/fase6_plots.png` → figuras resumen.
- Observaciones y buenas prácticas:
  - Verificar la calidad del mapeo accidente→tramo (distancias en metros, número de tramos por clase).
  - Controlar colinealidad entre `curvature_score` y la variable binaria `is_curvo` al interpretar regresiones.
  - Las asociaciones detectadas no implican causalidad: es necesario controlar por confusores (hora, tipo de accidente, condiciones, etc.) y revisar sesgos en los datos.

---

## 4. Uso del repositorio  
Para reproducir hasta la Fase 1:

```bash
git clone <url-del-repositorio>
cd Proyecto
python3 -m venv venv
source venv/bin/activate      # o venv\Scripts\activate en Windows
pip install -r requirements.txt
python3 src/F_1_LIMA_MTC_FINAL.py
