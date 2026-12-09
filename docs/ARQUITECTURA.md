# Arquitectura acordada de GNN Platform

Este documento es la referencia de estructura para futuras implementaciones. `gnn-platform/` representa la raíz del repositorio actual; no se debe crear un directorio adicional con ese nombre. El árbol expresa el destino futuro, no archivos existentes ni autorización para implementar todo de una vez.

## Árbol objetivo

```text
gnn-platform/
├── configs/
│   ├── config.yaml
│   ├── dataset/
│   │   └── titicaca.yaml
│   ├── graph/
│   │   ├── knn.yaml
│   │   └── radius.yaml
│   ├── model/
│   │   ├── gcn.yaml
│   │   ├── gat.yaml
│   │   ├── graphsage.yaml
│   │   └── gin.yaml
│   ├── training/
│   │   └── default.yaml
│   └── experiment/
│       └── baseline.yaml
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── graphs/
├── src/
│   ├── data-satelital/
│   │   ├── 00_pipeline.py
│   │   ├── 01_autenticacion.py
│   │   ├── 02_descarga.py
│   │   ├── 03_validacion.py
│   │   └── 04_preprocesamiento.py
│   ├── data-ERA5-Land/
│   │   ├── 00_pipeline.py
│   │   ├── 01_autenticacion.py
│   │   ├── 02_descarga.py
│   │   └── 03_validacion.py
│   ├── data-open-meteo/
│   │   ├── 00_pipeline.py
│   │   ├── 01_descarga.py
│   │   ├── 02_validacion.py
│   │   └── 03_procesamiento.py
│   └── gnn_platform/
│       ├── __init__.py
│       ├── __main__.py
│       ├── shared/
│       │   ├── configuration.py
│       │   ├── http_client.py
│       │   ├── storage.py
│       │   └── validation.py
│       ├── preprocessing/
│       │   ├── monthly_composites.py
│       │   └── monthly_pilot.py
│       ├── graphs/
│       │   ├── node_builder.py
│       │   ├── edge_builder.py
│       │   ├── graph_builder.py
│       │   ├── graph_validator.py
│       │   └── splits.py
│       ├── models/
│       │   ├── base.py
│       │   ├── gcn.py
│       │   ├── gat.py
│       │   ├── graphsage.py
│       │   ├── gin.py
│       │   └── factory.py
│       ├── training/
│       │   ├── trainer.py
│       │   ├── losses.py
│       │   ├── optimizers.py
│       │   ├── callbacks.py
│       │   └── checkpoint.py
│       ├── evaluation/
│       │   ├── evaluator.py
│       │   ├── metrics.py
│       │   ├── explainability.py
│       │   └── visualization.py
│       ├── pipelines/
│       │   ├── acquire_data_pipeline.py
│       │   ├── monthly_pilot_pipeline.py
│       │   ├── train_pipeline.py
│       │   └── inference_pipeline.py
│       ├── tracking/
│       │   └── mlflow_tracker.py
│       ├── inference/
│       │   ├── predictor.py
│       │   └── model_loader.py
│       └── utils/
│           ├── logging.py
│           ├── seed.py
│           └── device.py
├── scripts/
│   ├── acquire_data.py
│   ├── build_graph.py
│   ├── train.py
│   ├── evaluate.py
│   ├── tune.py
│   └── predict.py
├── api/
│   ├── main.py
│   ├── schemas.py
│   └── dependencies.py
├── experiments/
│   └── README.md
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_graph_analysis.ipynb
│   └── 03_model_comparison.ipynb
├── artifacts/
│   ├── checkpoints/
│   ├── predictions/
│   └── reports/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── test_pipeline.py
├── deployment/
│   ├── Dockerfile
│   ├── compose.yaml
│   └── monitoring/
├── .github/
│   └── workflows/
│       ├── ci.yaml
│       └── deploy.yaml
├── .env.example
├── .gitignore
├── pyproject.toml
├── uv.lock
├── Makefile
└── README.md
```

Complementos existentes que se conservan: `AGENTS.md`, `docs/`, `data/README.md`, `data/manifests/` y las subcarpetas de fuentes originales dentro de `data/raw/`. Consultar `../README.md` para el estado materializado.

## Reglas de implementación

1. Antes de editar, leer `../AGENTS.md`, este documento y el estado real del repositorio. Identificar qué parte de la tarea corresponde a cada ruta del árbol.
2. Implementar solo la tarea solicitada. Crear cada archivo con contenido funcional y cada carpeta con contenido real; no generar el árbol entero, archivos de relleno ni `.gitkeep`.
3. Colocar lógica reutilizable en `src/gnn_platform/`. Los scripts son entradas que delegan en el paquete; los notebooks exploran y llaman al paquete; la API valida solicitudes y delega la inferencia.
4. Los módulos de datos preparan y validan observaciones; los de grafos construyen nodos, aristas y particiones. Los modelos definen arquitecturas; entrenamiento ajusta parámetros; evaluación calcula resultados; pipelines orquestan. Evitar duplicar estas responsabilidades.
5. Las configuraciones contienen parámetros reales y explícitos. No fijar rutas personales, credenciales o decisiones científicas pendientes dentro del código. Declarar dependencias al incorporarlas y generar `uv.lock` con la herramienta correspondiente.
6. Conservar originales en `data/raw/`. Guardar productos derivados en `interim/`, `processed/` y `graphs/`, y salidas de experimentos en `artifacts/`, con procedencia y configuración identificables.
7. GCN, GAT, GraphSAGE y GIN son variantes previstas, no obligación de implementarlas simultáneamente. Definir el componente temporal según el protocolo científico. XGBoost y LSTM siguen siendo comparadores requeridos; su implementación necesitará una extensión documentada del árbol, sin introducirlos como GNN.
8. Si una necesidad no encaja en el árbol, documentar la razón y la extensión mínima en este archivo. Mantener nombres y responsabilidades acordados; consultar al usuario ante un cambio sustancial de estructura o alcance. No pedir confirmación para ubicar trabajo rutinario en las rutas ya acordadas.
9. Al terminar una tarea, verificar los cambios con comprobaciones apropiadas y actualizar el estado real en `README.md`, el contexto y pendientes en `AGENTS.md`, y este documento solo si cambia la arquitectura. Registrar qué se hizo, cómo se verificó y cuál es el siguiente paso pendiente.

10. Usar comentarios `#` breves y claros para explicar decisiones; evitar bloques explicativos entre comillas. Validar entradas externas y resultados que puedan comprometer la investigación, sin repetir comprobaciones de valores internos en cada capa.

## Cambio aprobado: pipelines independientes por fuente

El usuario solicitó que cada fuente tenga una carpeta bajo `src/`, con sus propios pasos y ejecutor. Antes de modificarlo se explicó el siguiente antes y después:

| Antes | Después | Motivo |
| --- | --- | --- |
| Proveedores agrupados en `gnn_platform/data/meteorology.py` y `satellite.py`, expuestos por `ingestion.py` | `src/data-satelital/`, `src/data-ERA5-Land/` y `src/data-open-meteo/`, cada una con sus pasos reales | Poder comprender, editar y ejecutar cada fuente independientemente |
| Orquestador `prepare_pipeline.py` con llamadas directas a funciones de descarga | `acquire_data_pipeline.py` ejecuta los tres `00_pipeline.py` con `subprocess` | Darle un nombre específico de adquisición y aislar cada fuente en su proceso |
| Validaciones y utilidades específicas de proveedores en el paquete compartido | Cada fuente conserva su validación, autenticación y procesamiento cuando corresponden | Mantener juntos los pasos de una misma fuente |
| Conexión, configuración y persistencia comunes | Permanecen en `gnn_platform/shared/` | Evitar duplicación de servicios compartidos |

El orquestador realiza tres llamadas explícitas en orden: satélite, ERA5-Land y Open-Meteo. Usa el mismo intérprete con `sys.executable`, fija el directorio del proyecto y usa `check=True` para detenerse ante errores. Para omitir una fuente, comentar su mensaje y llamada. Cada pipeline local permite comentar sus propios pasos.

No añadir limpieza automática, listas de despacho, selección por terminal ni modo de planificación. No ejecutar los archivos de descarga como programas secundarios si no tienen punto de entrada: el orquestador llama al `00_pipeline.py` de cada fuente.

Los nombres de carpeta con guiones se mantienen según lo solicitado. Los scripts se ejecutan por ruta y sus imports locales se aíslan en procesos separados. `pyproject.toml` incluye esas carpetas en el paquete. El flujo habitual se ejecuta desde el checkout instalado con `uv sync` y usa los YAML del repositorio.

## Responsabilidades actuales

| Archivo o carpeta | Responsabilidad |
| --- | --- |
| `src/data-satelital/01_autenticacion.py` | Token CDSE y carga del .env local; catálogo público |
| `src/data-satelital/02_descarga.py` | Consultas OData por mes y descarga de productos SAFE ZIP |
| `src/data-satelital/04_preprocesamiento.py` | Máscaras QA/SCL, escalas e índices para arrays alineados; aún sin aplicación automática a escenas |
| `src/data-satelital/03_validacion.py` | Comprobar identidad y CRC de SAFE ZIP; conservar validación GeoTIFF |
| `src/data-satelital/00_pipeline.py` | Ejecutar catálogo y descarga |
| `src/data-ERA5-Land/01_autenticacion.py` | Sesión CDS y credenciales de entorno |
| `src/data-ERA5-Land/02_descarga.py` | Producto mensual y solicitudes anuales |
| `src/data-ERA5-Land/03_validacion.py` | Meses, unidades, dimensiones, extensión y NetCDF |
| `src/data-ERA5-Land/00_pipeline.py` | Autenticar y descargar |
| `src/data-open-meteo/01_descarga.py` | JSON diarios por punto y año |
| `src/data-open-meteo/03_procesamiento.py` | CSV mensuales y cobertura por variable |
| `src/data-open-meteo/02_validacion.py` | Fechas, unidades y valores diarios |
| `src/data-open-meteo/00_pipeline.py` | Descargar y generar resúmenes; sin autenticación innecesaria |
| `src/gnn_platform/shared/configuration.py` | Configuración y geometrías compartidas |
| `src/gnn_platform/shared/http_client.py` | HTTP, timeouts y reintentos |
| `src/gnn_platform/shared/storage.py` | Persistencia, procedencia, integridad y reanudación |
| `src/gnn_platform/shared/validation.py` | Fechas, geometrías e identificadores comunes |
| `src/gnn_platform/pipelines/acquire_data_pipeline.py` | Ejecutar los tres pipelines independientes |

`__main__.py`, `gnn-acquire` y `scripts/acquire_data.py` delegan al nuevo orquestador. `__init__.py` no inicia descargas al importar. El nombre anterior y la interfaz de adquisición agrupada se retiraron.

No todos los archivos son pasos secuenciales que se ejecutan directamente: los módulos de autenticación y validación proporcionan funciones que utiliza cada pipeline/descargador. El preprocesamiento satelital completo sigue pendiente; el archivo actual contiene utilidades reales y no un paso ficticio terminado.

## Orden de avance

Fuentes y protocolo → adquisición por fuente → preparación y validación conjunta → nodos, aristas y particiones → comparadores y GNN temporal → evaluación e inferencia. Los futuros pipelines de grafos, entrenamiento e inferencia tendrán su responsabilidad propia. No añadirlos vacíos ni convertir el orquestador de adquisición en un ejecutor de todo el proyecto.

## Cambio aprobado: servicios comunes en shared

Antes, configuración, HTTP, almacenamiento y validación común estaban en `src/gnn_platform/data/`. Después de separar las fuentes, el usuario autorizó renombrar esa carpeta a `src/gnn_platform/shared/`: el nombre describe mejor que presta servicios a las tres fuentes y evita confundirla con datasets o con los procesos de adquisición.

Se trasladan los mismos cuatro módulos y se actualizan sus importaciones a `gnn_platform.shared`. No se mantiene un alias con el nombre anterior ni se duplica código. El orquestador y los pipelines locales conservan su comportamiento.

## Cambio aprobado: archivos numerados por fuente

Antes, los archivos se llamaban `pipeline.py`, `autenticacion.py`, `descarga.py`, `validacion.py` y, cuando correspondía, `preprocesamiento.py` o `procesamiento.py`. El usuario solicitó prefijos numéricos para reconocer su orden visualmente. Después, cada fuente empieza con `00_pipeline.py`; los demás nombres y números se muestran en el árbol anterior. Open-Meteo comienza sus pasos con `01_descarga.py` porque no requiere autenticación.

El número identifica la entrada y las responsabilidades del flujo: no convierte cada módulo en un programa ejecutable independiente. La validación se llama durante la descarga; las utilidades satelitales de `04_preprocesamiento.py` siguen pendientes de integrarse al procesamiento de escenas. Los módulos numerados se cargan con `import_module`, ya que la sintaxis habitual de importación no admite nombres que comiencen por un dígito. Se actualizaron las entradas, las pruebas y la documentación sin añadir alias con los nombres anteriores.

## Cambio aprobado: Copernicus y periodo satelital propio

Antes: Landsat 2000–2025 y Sentinel complementario se obtenían por Planetary Computer, con bandas COG individuales. Después: solo Sentinel-2 L2A por Copernicus Data Space, desde 2015-07-01 hasta 2026-09-30 inclusive, con catálogo OData y productos SAFE ZIP completos. El usuario priorizó este acceso y dejó Landsat/GEE para más adelante. Se explicaron el motivo y el antes/después antes de implementar.

Se mantienen las mismas rutas numeradas y el orquestador breve. `01_autenticacion.py` carga .env y gestiona el token; `02_descarga.py` consulta OData y descarga ZIP; `03_validacion.py` comprueba su identidad y CRC. `04_preprocesamiento.py` sigue siendo utilidades sin preparación automática de escenas. Se incorpora python-dotenv y se retira planetary-computer. Las fechas satelitales se separan en el YAML para conservar la meteorología 2000–2025. No se ha cambiado el protocolo temporal del modelo ni se ha añadido GEE.

## Cambio aprobado: organización mensual y piloto separado

Antes: catálogos anuales y ZIP en `products/`; el paquete no tenía preparación mensual. Después: nuevas consultas por mes y originales en `data/raw/satellite/copernicus/sentinel-2-l2a/<AAAA>/<MM>/`, con catálogos en una subcarpeta por intervalo. No mover ni borrar las descargas anteriores. El cambio permite conservar todas las adquisiciones antes de evaluar la composición mensual.

Se añade `src/gnn_platform/preprocessing/monthly_composites.py` para los tres métodos y `monthly_pilot.py` para leer/escribir GeoTIFF alineados y trazabilidad. El ejecutor `pipelines/monthly_pilot_pipeline.py` llama explícitamente a lectura, mejor adquisición, mediana y medoide. El motivo es separar adquisición de preparación y reutilizar una base común para E1–E4. Se explicó el antes/después antes de implementarlo.

El piloto es local y requiere reflectancias ya preparadas en una malla común. No se añade al orquestador de descargas ni se hace pasar por un lector SAFE terminado. La preparación geoespacial real y los índices siguen pendientes. El protocolo está en [EXPERIMENTOS.md](EXPERIMENTOS.md); no crear configuraciones de entrenamientos todavía ficticios.

## Extensión aprobada: aplicación interactiva en `app/` e inferencia

Para validar visualmente las predicciones sobre los 18 meses del conjunto de prueba (`2024-07` a `2025-12`) y comparar los 5 modelos de Deep Learning (`LSTM`, `GRU`, `TCN`, `ST-GCN`, `Phys-ST-GATv2`), se materializó `src/gnn_platform/inference/` (`model_loader.py`, `predictor.py`) y se añadió `app/main.py` (Streamlit + Plotly, extra opcional `app` en `pyproject.toml`). La app delega toda la carga y predicción en `gnn_platform.inference` sin duplicar lógica científica.
