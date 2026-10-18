# Adquisición meteorológica y satelital

## Periodos y fuentes actuales

| Fuente | Producto | Periodo configurado |
| --- | --- | --- |
| Copernicus Data Space | Sentinel-2 L2A, productos S2MSI2A | 2015-07-01 a 2026-09-30 inclusive |
| CDS | ERA5-Land mensual | 2000-01-01 a 2025-12-31 |
| Open-Meteo | Reanálisis ERA5 diario por punto | 2000-01-01 a 2025-12-31 |

El usuario cambió únicamente la adquisición satelital de esta etapa. Landsat, Google Earth Engine y Planetary Computer quedan fuera del flujo actual. Las fechas generales de investigación y meteorología siguen en 2000–2025; no se ha aprobado todavía un protocolo de entrenamiento con la extensión satelital de 2026.

En `configs/dataset/titicaca.yaml`, `satellite.start_date` y `satellite.end_date` gobiernan las consultas satelitales, independientemente de las fechas generales. El calendario solicitado tiene 135 meses; no implica 135 observaciones útiles. Copernicus publica un archivo L2A reprocesado desde 2015; la cobertura local debe verificarse en el catálogo. No se infiere disponibilidad a partir del calendario del navegador.

## Ejecución

```bash
uv sync --locked --all-extras

# Solo Copernicus Sentinel-2 L2A.
uv run --locked --all-extras python src/data-satelital/00_pipeline.py

# Las tres fuentes, con sus respectivos periodos.
uv run --locked --all-extras python -m gnn_platform
```

El área definitiva sigue pendiente: configurar `aoi_geojson` antes de consultar proveedores. Open-Meteo requiere además `meteorology_points_geojson`, una FeatureCollection de puntos con `properties.id` único dentro del AOI. No se adopta automáticamente la zona amplia del MVP.

El orquestador `src/gnn_platform/pipelines/acquire_data_pipeline.py` llama explícitamente los tres `00_pipeline.py` y se detiene ante errores. Comentar mensaje y llamada para omitir una fuente. No tiene limpieza automática, selección por terminal ni planificación. `gnn-acquire` y `scripts/acquire_data.py` son entradas alternativas.

## Pasos satelitales

- `00_pipeline.py`: consulta el catálogo y después descarga los productos.
- `01_autenticacion.py`: carga `.env`, obtiene un token CDSE cuando se necesita una descarga y lo renueva antes de caducar.
- `02_descarga.py`: consulta OData por mes, AOI, Sentinel-2 y nivel L2A; recorre todas las páginas y conserva metadatos y conteos por mes. Descarga productos originales SAFE en ZIP mediante `$value`.
- `03_validacion.py`: comprueba identidad SAFE, metadatos L2A, presencia de JP2 e integridad CRC del ZIP. Conserva también el validador GeoTIFF para productos derivados futuros.
- `04_preprocesamiento.py`: utilidades de máscaras y reflectancia. Aún no procesa automáticamente los ZIP ni produce compuestos mensuales.

El acceso al catálogo es público. La descarga carga `COP_USER` y `COP_PASS` desde el `.env` de la raíz; las variables ya exportadas tienen prioridad. No imprime credenciales ni guarda tokens en los sidecars. Si la cuenta requiere doble factor, puede proporcionarse `COP_TOTP` vigente; no es una solución desatendida para cuentas que exijan nuevos códigos en cada autenticación.

El límite `max_download_scenes: 1` controla productos completos, no bandas. Si el inventario supera el límite, la descarga se detiene antes de autenticar. Revisar el catálogo y reducir fechas o aumentar deliberadamente el límite. Para obtener solo el catálogo, comentar el mensaje y la llamada `run_assets` en `00_pipeline.py`. Para reutilizar catálogos, comentar `run_catalogs`; si faltan o no coinciden con la solicitud, no se consulta silenciosamente otro catálogo.

Los ZIP contienen teselas completas y todas sus bandas nativas; no son recortes al AOI. Se mantienen versiones reprocesadas con identificadores de producto propios; no se selecciona una baseline silenciosamente. Los conteos incluyen productos y no certifican observaciones únicas ni cobertura acuática válida. La selección de baseline y duplicados de adquisición queda para la preparación.

No se filtra por nubosidad global por defecto (`max_scene_cloud_percent: 100`); esa cifra no mide calidad sobre el agua. Las máscaras SCL, los cambios radiométricos, el remuestreo de QA con vecino próximo, el recorte, la malla y los compuestos siguen pendientes. NDCI no es concentración calibrada de clorofila-a.

## Meteorología

ERA5-Land conserva las unidades nativas de `t2m`, `tp`, `ssrd`, `u10` y `v10`. Las acumulaciones mensuales requieren interpretar las convenciones CDS antes de convertir unidades. La sesión usa `CDSAPI_KEY` y opcionalmente `CDSAPI_URL` exportadas en la terminal; el pipeline CDS no carga `.env` automáticamente. Requiere cuenta y aceptación de la licencia.

Open-Meteo fija `models=era5`, UTC, `cell_selection=nearest`, `elevation=nan` y unidades explícitas. Conserva JSON diarios y genera CSV mensuales en `data/interim/open-meteo/`. Meses incompletos o con valores nulos mantienen resultados faltantes y conteos por variable. No inventa radiación ni componentes del viento. Los puntos pueden compartir celda; no representan estaciones observadas independientes ni sustituyen CDS silenciosamente.

## Conservación e integridad

```text
data/raw/satellite/copernicus/sentinel-2-l2a/<AAAA>/<MM>/<inicio>_<fin>/items.json
data/raw/satellite/copernicus/sentinel-2-l2a/<AAAA>/<MM>/<producto>.SAFE.zip
data/raw/era5-land/<inicio>_<fin>.nc
data/raw/open-meteo/<punto>/<inicio>_<fin>.json
data/interim/open-meteo/<punto>/<inicio>_<fin>_monthly.csv
```

Se conservan originales, solicitudes, fecha de adquisición, tamaño y SHA-256 local en sidecars. El ZIP servido por `$value` no se equipara automáticamente al tamaño o checksum del objeto del catálogo; se comprueban el transporte HTTP, la estructura y CRC del ZIP, y su SHA-256 local para reanudación. Esto no demuestra calidad científica de los píxeles ni decodifica todos los JP2.

Las escrituras temporales se publican sin sobrescribir. Una reanudación exige que coincidan solicitud, tamaño y SHA-256; si falta la pareja archivo/sidecar, se informa un conflicto. Las descargas anteriores de Planetary Computer permanecen intactas en otras rutas. No ejecutar dos procesos sobre un mismo destino. No hay reanudación byte a byte ni reemplazo silencioso de inventarios.

## Verificación

```bash
uv run --locked --all-extras python -m unittest discover -s tests/unit -v
uv run --locked --all-extras python -m unittest discover -s tests/integration -v
```

Las pruebas usan mocks y archivos temporales. Cubren fechas independientes por fuente, filtros L2A, paginación, límites, tokens temporales, ZIP, orden de ejecución, transporte, reanudación y calidad meteorológica. No se ha probado una descarga Copernicus autenticada ni inventariado el área definitiva. Las comprobaciones reales anteriores de Planetary Computer y Open-Meteo pertenecen a la implementación anterior y no verifican este nuevo acceso CDSE.

## Referencias

- [Copernicus OData: catálogo, paginación y descarga](https://documentation.dataspace.copernicus.eu/APIs/OData.html).
- [Copernicus: tokens](https://documentation.dataspace.copernicus.eu/APIs/Token.html).
- [Archivo reprocesado Sentinel-2 L2A](https://documentation.dataspace.copernicus.eu/Data/Others/Sentinel2_L2A_baseline.html).
- [CDS: ERA5-Land mensual](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land-monthly-means?tab=overview).
- [Open-Meteo: API histórica](https://open-meteo.com/en/docs/historical-weather-api).

## Piloto de composición mensual

Las consultas y nuevas descargas se agrupan por mes. Los compuestos se generan en una etapa local distinta de la descarga: [EXPERIMENTOS.md](EXPERIMENTOS.md) describe el protocolo E1–E4 y el piloto implementado. Aún faltan el AOI y la preparación real de las escenas; los resultados de pruebas con GeoTIFF temporales no son un piloto empírico del lago.
