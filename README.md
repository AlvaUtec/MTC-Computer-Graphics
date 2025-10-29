# Proyecto de Investigación: Peligrosidad de Carreteras – Rectas vs Curvas  
**Curso:** Computación Gráfica  
**Autores:** [Tu nombre], Álvaro  
**Fecha:** [A completar]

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

### Fase 1 – Georreferenciación (solo Lima)  
- Filtrado de los accidentes al departamento de Lima.  
- Carga de la red vial nacional del MTC (`red_vial_nacional.geojson`), renombrando columnas clave (`codruta` → `ref`, `trayectoria` → `name`) y convirtiéndola al CRS EPSG:4326.  
- Limpieza de la columna KILÓMETRO eliminando valores no numéricos (por ejemplo “N.I.”).  
- Para cada registro de accidente con kilometraje válido, interpolación del punto geográfico sobre la vía correspondiente mediante `ref = CODIGO_VÍA`, usando la geometría de la vía y transformando a CRS métrico (UTM 18S) para la interpolación.  
- Generación de los archivos de salida:  
  - `outputs/tramos_georreferenciados_LIMA_MTC.geojson` → capa geográfica de los tramos con coordenadas.  
  - `outputs/tramos_georreferenciados_LIMA_MTC.csv` → tabla con latitud, longitud y atributos de los accidentes.

### Fase 2 – Descarga y gestión de imágenes  

- Implementación de un script de descarga paralela de imágenes mediante la API de Google Street View y, como alternativa, la API de mapas estáticos (modo satélite).  
- Lectura de coordenadas (lat, lon) generadas en la Fase 1 para solicitar imágenes en cada tramo.  
- Nombres de archivo estandarizados: `{CODIGO_VIA}_{KILOMETRO}.jpg`.  
- Registro de metadatos asociados (fuente, fecha de descarga, coordenadas, etc.) en `outputs/imagenes_meta.csv`.  
- Control de duplicados mediante el cálculo de *perceptual hash (pHash)* para eliminar imágenes redundantes (`src/remove_duplicate_images.py`).  
- Salida esperada:  
  - Carpeta `images/` → Imágenes descargadas.  
  - Archivo `outputs/imagenes_meta.csv` → Metadatos limpios y únicos.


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
