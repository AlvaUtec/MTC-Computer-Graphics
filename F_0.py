import requests

url = "https://swmapas.mtc.gob.pe:8443/geoserver/geoportal/wfs"
params = {
    "service": "WFS",
    "version": "1.0.0",
    "request": "GetFeature",
    "typeName": "pe_mtc_018_red_vial_nacional_dic24",
    "outputFormat": "application/json"
}

r = requests.get(url, params=params, verify=False)
print(r.status_code, len(r.text))

open("red_vial_nacional.geojson", "wb").write(r.content)
