# GNN Platform: predicción de clorofila-a en el lago Titicaca

Investigación para desarrollar un modelo espacio-temporal basado en GNN y compararlo con XGBoost y LSTM mediante RMSE, MAE y R².

Periodo general de investigación y meteorología: **2000–2025, inclusive**. Para esta etapa, la adquisición satelital usa exclusivamente **Copernicus Sentinel-2 L2A, del 1 de julio de 2015 al 30 de septiembre de 2026**. Landsat y Google Earth Engine quedan pendientes. El área exacta está pendiente: la imagen proporcionada muestra diez bahías/puntos del sector peruano, mientras que la propuesta menciona la bahía de Puno. Falta un polígono georreferenciado aprobado.

## Estado actual

El repositorio incluye adquisición por fuente, compuestos mensuales Sentinel-2 L2A (mediana sobre hasta 3 escenas despejadas por mes con el polígono de la Bahía Interior de Puno), construcción de grafos espacio-temporales (`264` nodos de `200×200 m`, `22` variables por nodo y `4` atributos físicos por arista), entrenamiento comparativo de 5 modelos de Deep Learning (`LSTM`, `GRU`, `TCN`, `ST-GCN` y `Phys-ST-GATv2`), capa de inferencia en CPU y aplicación interactiva en `app/main.py` sobre el conjunto de prueba (`2024-07` a `2025-12`). El objetivo actual predice índices satelitales (`MCI`/`NDCI` como *proxies*); la calibración física en `mg/L` con campañas in situ de `data/raw/ana-aaa/` sigue pendiente.

## Ejecución

Configurar los periodos por fuente, polígono y puntos meteorológicos en [configs/dataset/titicaca.yaml](configs/dataset/titicaca.yaml). Los destinos y parámetros de red están en `configs/config.yaml`.

El orquestador [acquire_data_pipeline.py](src/gnn_platform/pipelines/acquire_data_pipeline.py) ejecuta tres programas independientes con el mismo intérprete Python y se detiene si falla alguno:

1. `src/data-satelital/00_pipeline.py`.
2. `src/data-ERA5-Land/00_pipeline.py`.
3. `src/data-open-meteo/00_pipeline.py`.

Para omitir una fuente, comentar su mensaje y su llamada en el orquestador. Para omitir un paso interno, editar el `00_pipeline.py` de esa fuente. No hay selección por terminal, planificación ni limpieza automática.

```bash
uv sync --locked --all-extras

# Ejecutar las tres fuentes.
uv run --locked --all-extras python -m gnn_platform

# Ejecutar una fuente de forma independiente.
uv run --locked --all-extras python src/data-satelital/00_pipeline.py
uv run --locked --all-extras python src/data-ERA5-Land/00_pipeline.py
uv run --locked --all-extras python src/data-open-meteo/00_pipeline.py
```

También están disponibles `gnn-acquire` y `scripts/acquire_data.py`. Las rutas se calculan desde el proyecto. El área definitiva sigue pendiente; sin el polígono configurado las fuentes se detienen antes de consultar proveedores.

## Estructura existente de código

```text
src/
├── data-satelital/
│   ├── 00_pipeline.py
│   ├── 01_autenticacion.py       # Token CDSE desde .env
│   ├── 02_descarga.py            # Catálogo Copernicus y productos SAFE ZIP
│   ├── 03_validacion.py          # Validación de SAFE ZIP y GeoTIFF
│   └── 04_preprocesamiento.py    # Utilidades de calidad para bandas alineadas
├── data-ERA5-Land/
│   ├── 00_pipeline.py
│   ├── 01_autenticacion.py       # Sesión CDS
│   ├── 02_descarga.py            # Solicitudes mensuales por año
│   └── 03_validacion.py          # Meses, unidades y NetCDF
├── data-open-meteo/
│   ├── 00_pipeline.py
│   ├── 01_descarga.py            # Datos diarios por punto y año
│   ├── 02_validacion.py          # Fechas, unidades y valores
│   └── 03_procesamiento.py       # Resúmenes mensuales con cobertura
└── gnn_platform/
    ├── __init__.py
    ├── __main__.py
    ├── shared/
    │   ├── configuration.py
    │   ├── http_client.py
    │   ├── storage.py
    │   └── validation.py      # Reglas comunes de geometría y fechas
    ├── preprocessing/
    │   ├── monthly_composites.py
    │   ├── monthly_pilot.py
    │   └── safe_extractor.py
    ├── graphs/
    │   ├── node_builder.py
    │   ├── edge_builder.py
    │   ├── graph_builder.py
    │   └── splits.py
    ├── models/
    │   ├── temporal.py        # LSTM, GRU, TCN
    │   ├── gcn.py             # ST-GCN
    │   ├── gat.py             # Phys-ST-GATv2 y Compact GNN-T
    │   └── factory.py
    ├── training/
    │   └── trainer.py         # Huber Loss, AdamW, Cosine LR y soporte GPU
    ├── evaluation/
    │   └── metrics.py         # RMSE, MAE, R² y Persistencia
    ├── inference/
    │   ├── model_loader.py    # Carga de checkpoints .pt y split de TEST
    │   └── predictor.py       # Inferencia por mes y métricas
    └── pipelines/
        ├── acquire_data_pipeline.py
        ├── monthly_clips_pipeline.py
        ├── monthly_pilot_pipeline.py
        └── train_pipeline.py
app/
└── main.py                    # App Streamlit de validación ciega en TEST (18 meses)
```

### Entrenamiento y aplicación interactiva

```bash
# Generar compuestos mensuales limpios (hasta 3 escenas despejadas por mes).
uv run --locked --all-extras python -m gnn_platform.pipelines.monthly_clips_pipeline

# Construir grafos (NDCI y MCI) y comparar los 5 modelos de Deep Learning.
uv run --locked --all-extras python scripts/train.py

# Abrir la app interactiva sobre el conjunto de TEST (2024-07 a 2025-12).
uv run --locked --all-extras streamlit run app/main.py
```

La raíz conserva `configs/`, `data/`, `docs/`, `tests/`, `scripts/`, `pyproject.toml`, `uv.lock` y `.env.example`. Los originales permanecen en `data/raw/`; los resúmenes generados por Open-Meteo se guardan en `data/interim/`. No se guardan datasets dentro de `src/`.

Los directorios locales `.agents/`, `.codex/` y `.aws/` se conservan sin cambios. No se crean carpetas o módulos futuros vacíos.

## Arquitectura y verificación

El [árbol objetivo y el antes/después](docs/ARQUITECTURA.md) registran la organización acordada. Cada fuente contiene sus pasos reales; los módulos compartidos evitan duplicar configuración, HTTP y almacenamiento. Los procesos separados permiten usar los nombres de carpetas solicitados y aíslan importaciones locales. Los módulos numerados se cargan con `import_module`, porque una sentencia `import` convencional no admite nombres que comiencen por un número.

Consultar [docs/ADQUISICION.md](docs/ADQUISICION.md) para credenciales, unidades y límites científicos. El pipeline satelital carga las credenciales del `.env` local, consulta el catálogo público OData y descarga productos originales SAFE en ZIP. Las fechas satelitales están en `satellite.start_date` y `satellite.end_date`; las fechas generales continúan controlando meteorología. La preparación de escenas SAFE (escala, calidad, recorte y malla) sigue pendiente. Hay un piloto local de composición sobre GeoTIFF ya preparados; no se conecta automáticamente a la descarga.

Para verificar localmente sin consultar proveedores:

```bash
uv run --locked --all-extras python -m unittest discover -s tests/unit -v
uv run --locked --all-extras python -m unittest discover -s tests/integration -v
```

## Piloto mensual y experimentos

El [protocolo E1–E4](docs/EXPERIMENTOS.md) distingue originales, bandas mensuales e índices. Las nuevas descargas Copernicus se agrupan por año y mes de adquisición. Se comparan mejor adquisición, mediana por banda y medoide exacto sin elegir un ganador todavía.

[monthly_pilot_pipeline.py](src/gnn_platform/pipelines/monthly_pilot_pipeline.py) ejecuta la comparación local con pasos explícitos. Requiere un manifiesto real de escenas de un mes, con reflectancias corregidas/enmascaradas y GeoTIFF alineados. No descarga ni prepara automáticamente los SAFE.

```bash
uv run --locked --all-extras python -m gnn_platform.pipelines.monthly_pilot_pipeline
```

El manifiesto predeterminado es `data/interim/satellite/pilot/manifest.json`; sus requisitos están en el protocolo. La ruta se edita en el ejecutor. El piloto real espera el AOI y las escenas preparadas. Solo se ha verificado el código con datos controlados; no se han ejecutado E1–E4 ni generado resultados científicos.

## Fuentes y continuidad

- [AGENTS.md](AGENTS.md): contexto para agentes, decisiones, revisión del MVP y pendientes.
- [data/README.md](data/README.md): contenido, limitaciones y reglas para tratar datos.
- [Inventario de originales](data/manifests/inventario-originales.json): rutas anteriores y actuales, tamaños y SHA-256 verificados al reorganizar.
- [Propuesta de investigación](<docs/proyecto-investigacion/Modelo PROYECTO.pdf>).
- [Imagen del ámbito geográfico](docs/area-estudio/image.png).
- [Herramienta local para dibujar el AOI en GEE](docs/area-estudio/delimitar_bahia_puno_gee.js): hitos costeros de la RD 862-2019, no perímetro completo de la bahía. Uso y límites en [la nota del área](docs/area-estudio/README.md); el polígono sigue pendiente de revisión.

Los datos de `data/raw/` y la imagen de `docs/area-estudio/` permanecen locales e ignorados por Git. Una clonación no los incluye. Por indicación del usuario, `docs/proyecto-investigacion/` es versionable, incluido `Modelo PROYECTO.pdf`. El inventario permite identificar los originales, pero todavía no permite descargarlos automáticamente: faltan metadatos de adquisición, URL y licencias en varios casos. Versionar documentación, manifiestos, código y configuraciones sin secretos. No hay licencia de código declarada; verificar condiciones de redistribución antes de publicar fuentes.

## Próximo trabajo

1. Confirmar el área y obtener su polígono.
2. Inventariar etiquetas de clorofila-a con fechas, coordenadas, unidades, métodos y límites de cuantificación.
3. Ejecutar el inventario Copernicus con el AOI confirmado y evaluar cobertura útil para julio de 2015–septiembre de 2026.
4. Definir frecuencia, ventanas, horizontes, particiones cronológicas y reglas de calidad.
5. Implementar progresivamente con datos y decisiones verificadas.

Hay un ejecutor de adquisición; el entrenamiento sigue pendiente. El MVP anterior se conserva como referencia externa y no fue modificado.
