# Contexto e instrucciones para agentes

## Lectura inicial

Leer este archivo, [docs/ARQUITECTURA.md](docs/ARQUITECTURA.md), `README.md`, `data/README.md` y el estado de Git antes de trabajar. Contexto actualizado el **18 de octubre de 2026**. Actualizarlo con decisiones y resultados confirmados; distinguir pendientes de decisiones tomadas.

## Decisiones y alcance

- Investigación: GNN espacio-temporal para predecir concentración de clorofila-a en el lago Titicaca, Puno.
- Periodo general previo y meteorología: **2000–2025 inclusive**. Nueva decisión: adquisición satelital de esta etapa exclusivamente Copernicus Sentinel-2 L2A, **2015-07-01 a 2026-09-30 inclusive**, configurada en `satellite.start_date/end_date`. Landsat, GEE y Planetary Computer quedan fuera del flujo actual. No extender meteorología ni el protocolo de entrenamiento implícitamente.
- Comparadores: XGBoost y LSTM. Métricas: RMSE, MAE y R² con datos, particiones y horizontes comunes.
- Área pendiente: `docs/area-estudio/image.png` muestra diez bahías/puntos del sector peruano. Falta confirmar todas las bahías o solamente Puno y obtener polígono georreferenciado. No asumir que la línea discontinua del mapa delimita el estudio.
- Arquitectura acordada: `gnn-platform`, con este repositorio como raíz y futuro paquete `src/gnn_platform/`. No crear otra raíz anidada.
- Crear archivos y carpetas solo con contenido real. No añadir `.gitkeep`, módulos o notebooks vacíos, configuraciones ficticias ni dependencias sin uso.
- El usuario autorizó después implementar y corregir la adquisición meteorológica y satelital para 2000–2025. También pidió simplificar el código, usar comentarios claros y ejecutar llamadas explícitas editables en main(). No se han autorizado entrenamientos ni despliegues en esta etapa.
- Preferencia de estilo: comentarios `#` breves y comprensibles, sin docstrings explicativos extensos ni validaciones redundantes. Conservar controles de integridad de archivos, unidades, cobertura y entradas externas.
- Antes de cambiar la arquitectura, explicar al usuario el motivo y el antes/después. La extensión `__main__.py` se comunicó para ejecutar el paquete sin efectos secundarios al importarlo.
- Comunicarse y documentar en español, conservando los nombres técnicos acordados.

## Fuentes y reorganización

- Documento rector leído completo: `docs/proyecto-investigacion/Modelo PROYECTO.pdf` (16 páginas).
- Originales: `data/raw/ana/`, `data/raw/ana-aaa/`, `data/raw/ata/`, `data/raw/inei/`.
- `data/manifests/inventario-originales.json`: rutas originales/actuales, tamaños y SHA-256 verificados durante el traslado.
- Rutas anteriores: `ANA/`, `data_ANA_AAA/`, `data_ATA/`, `data_inei/`, `docs-proyecto-investigacion/`, `delimitacion-bahia-puno/`.
- Conservar originales sin modificar. No borrar duplicados ni bloqueos sin decisión explícita. No modificar `.agents/`, `.codex/` o `.aws/` ni exponer credenciales.
- `data/raw/` y `docs/area-estudio/` permanecen locales e ignorados por Git. Por indicación explícita del usuario, `docs/proyecto-investigacion/` es versionable, incluido `Modelo PROYECTO.pdf`. No volver a excluir esa carpeta ni cambiar implícitamente la política de las otras fuentes.

## MVP externo revisado

Ruta de referencia, fuera de este repositorio:
`/home/epadev/Documents/unap-2026/proyects/proyect-prediction-eutrofizacion-deep-learning/ml_research`

Contiene `recoleccion-data/` y `train/`. Se inspeccionaron scripts, datos y salidas sin ejecutar descargas ni entrenamientos y sin modificar el MVP. No copiar automáticamente código, secretos o resultados.

Hallazgos:

1. Existen 108 TIFF Sentinel-2 L2A de 2017-01 a 2025-12, seis bandas, 1000 × 1400 píxeles, EPSG:4326, resolución efectiva aproximada de 110–120 m y extensión amplia del lago.
2. El descargador usa Copernicus Process API, ORBIT, medianas mensuales y NDCI B05/B04. Hay dos definiciones de `get_evalscript`; prevalece la segunda. La sexta banda del descargador actual es calidad, pero el limpiador la interpreta como SCL: incompatibilidad.
3. El fallback vuelve a admitir muestras descartadas por nubes cuando faltan válidas y puede reportar calidad engañosa. Revisar antes de reutilizar.
4. ERA5-Land real está en `recoleccion-data/dataset_clima/era5_titicaca_2017_2026.nc`: 108 meses de 2017–2025, malla 10 × 13, cinco variables. El nombre no demuestra cobertura de 2026.
5. Open-Meteo diario y mensual 2017–2025 procede de un punto de Puno; no representa observaciones independientes en cada nodo.
6. El flujo modular configura una ruta ERA5 inexistente. Admite respaldo Open-Meteo con radiación cero y componentes de viento fabricados desde velocidad. Los arrays guardados muestran radiación constante y clima idéntico para los 200 nodos, compatibles con ese respaldo; no se reconstruyó la procedencia completa de la ejecución.
7. Hay STGNN, LSTM, GRU y GCN, notebook y pesos. Etiqueta: NDCI normalizado del siguiente mes, con seis meses de entrada. No es concentración calibrada de clorofila-a.
8. Escaladores ajustados antes de partir toda la serie: fuga de información. El flujo modular lee TIFF originales y promedia nodos sin excluir píxeles inválidos de cada mes.
9. Nodos en coordenadas de imagen normalizadas. El grafo llamado hidrológico mide similitud espectral, no hidrodinámica observada. Las capas GAT modulares no utilizan los pesos recibidos de las aristas.
10. Notebook: R² STGNN ≈ 0,407 y LSTM ≈ 0,292. CSV modular: R² STGNN ≈ −0,281 y LSTM ≈ −1,141. Son ejecuciones distintas, sin reconciliación reproducible y ajenas a los resultados de este proyecto.
11. `shap_values.npy` modular contiene ablaciones, no SHAP. Falta XGBoost como comparador.
12. Los rasters auxiliares llamados de batimetría no acreditan profundidad validada: revisar datum, unidades y procedencia antes de usarlos.
13. Se detectaron credenciales incrustadas en el descargador externo. No reproducirlas ni copiar el archivo sin sanearlo.

## Hallazgos sobre los datos actuales

- Las 26 exportaciones XLS de calidad son principalmente de 2013 y septiembre de 2025; no contienen clorofila-a según la inspección. LTit89 tiene dos exportaciones del mismo punto/fecha; comprobar duplicidad al preparar.
- Los PDF de 2013 y marzo de 2014 sí contienen clorofila. En la página PDF 57 del informe de marzo de 2014, once puntos de la bahía interior reportan `<0.004 mg/L`. Hay diferencias de unidades entre secciones: contrastar laboratorio.
- Varios PDF escaneados requieren OCR y revisión visual. No confundir ausencia de texto extraíble con ausencia de mediciones.
- Precipitación: Puno, Capachica e Isla Taquile alcanzan fechas de 2000–2025 con vacíos; Los Uros comienza en 2017. Hay varios horarios por fecha: no sumar automáticamente como acumulados diarios.
- Cota diaria Enafer: 9466 fechas únicas dentro de 2000–2025; no implica cobertura completa ni calidad validada. Serie horaria local 2022–2024. Los reportes advierten que son datos primarios sin control de calidad.
- Los PDF de ATA son referencias de cuenca/batimetría; la imagen INEI es auxiliar sin papel predictivo definido.
- La disponibilidad local no acredita etiquetas suficientes de concentración para todo 2000–2025.

## Próximas decisiones metodológicas

1. Resolver polígono y ámbito antes de seleccionar nodos.
2. Inventariar etiquetas: estación, coordenadas, fecha, profundidad, unidad, método y censura. Distinguir NDCI de concentración física.
3. Resolver sensores 2000–2025: Sentinel-2 comienza en 2015 y no cubre todo el periodo. Fecha de lanzamiento verificada en ESA: https://www.esa.int/Applications/Observing_the_Earth/Copernicus/Sentinel-2
4. Definir frecuencia, calidad, faltantes, ventana e horizontes. 312 meses es el máximo calendario solicitado, no cobertura observada.
5. Partir cronológicamente y ajustar transformaciones solo con entrenamiento. Usar información disponible al emitir cada pronóstico.
6. Fundamentar nodos/aristas y componente temporal. Evaluar aporte del grafo con ablaciones y añadir persistencia como referencia.
7. No prometer superioridad GNN ni generalización espacial sin evaluación. Reportar métricas en unidades del objetivo y experimentos reproducibles separados.

## Arquitectura incremental

La referencia de estructura es [docs/ARQUITECTURA.md](docs/ARQUITECTURA.md): contiene el árbol completo aprobado y las reglas de implementación. Seguir sus rutas y responsabilidades en cada tarea futura. `README.md` describe el estado materializado; no confundir el árbol objetivo con funcionalidad existente.

Antes de implementar, identificar las rutas correspondientes a la tarea. Al finalizar, actualizar aquí decisiones, verificaciones y pendientes, y actualizar `README.md` si cambia el estado ejecutable. Si cambia la estructura, explicar primero el motivo y el antes/después, y registrarlo en `docs/ARQUITECTURA.md`. Crear solo contenido funcional autorizado.

## Implementación actual de adquisición

- El usuario aprobó reemplazar los módulos de proveedores agrupados por carpetas de fuente: `src/data-satelital/`, `src/data-ERA5-Land/` y `src/data-open-meteo/`. Cada una tiene un `00_pipeline.py` ejecutable y sus pasos en archivos separados; no volver a concentrarlos en un archivo único.
- El orquestador se renombró a `src/gnn_platform/pipelines/acquire_data_pipeline.py`. Ejecuta explícitamente los tres `00_pipeline.py`, en orden satélite → ERA5-Land → Open-Meteo, usando `subprocess.run`, `sys.executable` y `check=True`. Es un ejecutor breve, sin limpieza, selección por terminal, lista de despacho ni planificación.
- Para omitir una fuente, comentar mensaje y llamada en el orquestador. Para omitir un paso interno, editar el pipeline de esa fuente. Al fallar un proceso se detiene toda la secuencia.
- Entradas: `python -m gnn_platform`, `gnn-acquire` y `scripts/acquire_data.py`. El antiguo nombre `prepare_pipeline.py` y la entrada `gnn-prepare` se retiraron. `__init__.py` no debe ejecutar descargas al importar.
- Los archivos de cada fuente llevan prefijos numéricos: `00_pipeline.py` es la entrada; satélite y ERA5-Land usan `01_autenticacion.py`, `02_descarga.py` y `03_validacion.py`. Satélite añade `04_preprocesamiento.py`. Su autenticación ahora obtiene tokens CDSE desde `.env`, y descarga productos SAFE ZIP completos mediante OData. Open-Meteo público no necesita autenticación: usa `01_descarga.py`, `02_validacion.py` y `03_procesamiento.py`. Mantener esta numeración en cambios futuros y actualizar sus referencias; los imports locales utilizan `import_module`.
- Los nombres con guiones corresponden a programas independientes, no a imports escritos como `import data-satelital`. Cada proceso utiliza imports locales; no cargarlos juntos en un mismo intérprete de producción. Los servicios compartidos siguen en `gnn_platform/shared/configuration.py`, `http_client.py`, `storage.py` y `validation.py`.
- `pyproject.toml` y `uv.lock` declaran la instalación y extras `cds` / `satellite`. El paquete incluye los scripts de las tres fuentes; se comprobó la construcción del wheel. El uso habitual es el checkout con `uv sync --locked --all-extras`.
- Configuración: periodo 2000–2025 en `configs/dataset/titicaca.yaml`, AOI y puntos todavía pendientes. Open-Meteo carga los puntos con `prepare_context(load_points=True)`; satélite y CDS solo necesitan el AOI. No presentar la zona de pruebas como delimitación aprobada.
- Persistencia: originales en `data/raw/`, sidecars de solicitud/SHA-256, validación previa y reanudación sin sobrescribir. Open-Meteo genera CSV mensuales en `data/interim/open-meteo/`, conserva nulos y registra la procedencia del JSON diario.
- Fuentes activas: Sentinel-2 L2A por Copernicus OData (2015-07 a 2026-09), ERA5-Land mensual por CDS y Open-Meteo fijado en ERA5 (ambos 2000–2025). No usar NDCI como concentración calibrada. `python-dotenv` carga solo las credenciales satelitales y respeta variables exportadas; se retiró la dependencia planetary-computer.
- El pipeline satelital consulta y descarga originales. Las utilidades de máscaras e índices no se aplican todavía a escenas completas: faltan malla, recorte, compuestos y armonización. No afirmar cobertura de agua válida para 312 meses.
- Se comprobaron respuestas reales de Open-Meteo para dos días de enero de 2000 y catálogos satelitales de una pequeña zona temporal. El validador NetCDF se probó con un año del archivo real del MVP sin modificarlo. No se descargaron bandas ni se solicitó CDS autenticado durante esas comprobaciones.
- Detalles en `docs/ADQUISICION.md`. Verificar ambas suites (`tests/unit/` y `tests/integration/`) tras cambios. Sus pruebas de adquisición usan mocks o configuración temporal y no deben descargar datos ni depender del AOI personal del usuario.
- Verificación previa de la reorganización: 29 pruebas unitarias y 8 de integración local pasaron. Se verificaron sintaxis, enlaces, ausencia de carpetas vacías y presencia de las tres fuentes y el nuevo punto de entrada en el wheel. No se ejecutaron descargas reales ni se modificaron originales.
- Próximo trabajo: confirmar geometría y ubicaciones, ejecutar inventario real y decidir procesamiento espacial/temporal. No hay grafos, modelos entrenados ni servicio de inferencia.

- Renombrado autorizado: los cuatro servicios comunes están en `src/gnn_platform/shared/` y se importan desde `gnn_platform.shared`. La antigua carpeta de código `src/gnn_platform/data/` fue retirada; no recrearla como alias. La carpeta raíz `data/` continúa siendo el almacenamiento de datos y no cambia.

## Cambio de acceso satelital del 18/10/2026

Se reemplazaron la firma Azure y el acceso Planetary Computer por catálogo OData público y descarga autenticada CDSE de SAFE ZIP. No se añadieron archivos ni carpetas de proveedores: se mantienen los cinco módulos numerados. Los datos anteriores permanecen intactos; el nuevo destino es `data/raw/satellite/copernicus/sentinel-2-l2a/`. El catálogo conserva productos por UUID y sus versiones, sin decidir todavía deduplicación por adquisición.

`max_download_scenes` limita productos completos antes de autenticar. Los ZIP se validan por identidad SAFE, metadatos L2A, presencia de JP2 y CRC; SHA-256 local para reanudación. No comparar automáticamente el ZIP generado por `$value` con el tamaño/checksum del objeto del catálogo. La renovación del token se realiza antes de cada producto si expiró; no es reanudación de transferencias. No se ha comprobado acceso autenticado real ni cobertura del AOI.

Verificación del cambio Copernicus: 34 pruebas unitarias y 8 de integración local; adquisición y renovación de tokens simuladas, descarga ZIP simulada, reanudación sin nueva autenticación y ausencia de tokens en sidecars. Sin descargas reales ni comprobación de credenciales contra CDSE.

## Base mensual y experimentos E1–E4 autorizados

- Protocolo en `docs/EXPERIMENTOS.md`: E1 NDCI+meteorología; E2 NDCI+MCI+2BDA+meteorología; E3 bandas+meteorología; E4 bandas+índices+meteorología. El usuario autorizó documentar y preparar el piloto antes de procesar los 135 meses. No entrenar ni afirmar un ganador.
- Nuevos originales y catálogos organizados por mes UTC: `data/raw/satellite/copernicus/sentinel-2-l2a/<AAAA>/<MM>/`. No mover datos anteriores. Los intervalos satelitales ahora son mensuales, no anuales.
- `preprocessing/monthly_composites.py` implementa mejor adquisición, mediana por banda y medoide exacto (mínima suma de distancias euclídeas). Empates por cobertura de la escena y orden cronológico; misma máscara multibanda, nulos y conteos comunes.
- `preprocessing/monthly_pilot.py` requiere GeoTIFF BOA ya corregidos/enmascarados/alineados y manifiesto real de un mes. Guarda bandas, conteos, mapa de índices de origen y resumen con sidecars. No corrige DN, lee SAFE ni reproyecta automáticamente. El piloto usa memoria y se limita a recortes pequeños.
- `pipelines/monthly_pilot_pipeline.py`: lectura → mejor adquisición → mediana → medoide, con llamadas explícitas editables. No se integra a la descarga. Rutas MANIFEST/OUTPUT editables; sin selección por terminal.
- Banda B06 necesaria para MCI; propuesta de base E3: B02/B03/B04/B05/B06/B07/B08/B8A/B11/B12 a 20 m. Lista/malla finales y fórmula 2BDA por cerrar antes de entrenar. Si 2BDA=B05/B04, no aporta información espectral independiente de NDCI. No mezclar índices compuestos por escena con índices calculados después de componer bandas.
- Pendientes del piloto real: polígono, máscara acuática y escenas preparadas con versiones resueltas; se solicitó al usuario el AOI. Pendientes de E1–E4: etiquetas, producto meteorológico, 2026, nodos y protocolo temporal. No usar datos del mes posterior a la fecha de emisión.
- Verificación: 44 pruebas unitarias y 11 de integración local pasaron con archivos temporales. El piloto de código no es evidencia empírica del Titicaca; no se hicieron descargas ni entrenamientos.

## Referencia costera RD 862-2019 para dibujar el AOI

- El usuario solicitó un script copiable a GEE en `docs/area-estudio/` basado en `rd-0862-2019.pdf`. Se revisaron las seis páginas escaneadas visualmente. No contienen un polígono cerrado de toda la bahía ni los planos citados T-1/T-2/T-3/T-4/DT-1.
- `docs/area-estudio/delimitar_bahia_puno_gee.js` transcribe 102 hitos LMACO 3810.22 de páginas 3–4 y 24 hitos A1–A24 LMACO 3810.23 de página 5. UTM WGS84 zona 19S (`EPSG:32719`). Las uniones abiertas en orden de tabla son orientativas, no la línea oficial completa. No cerrarlas automáticamente como AOI.
- Incluye dibujo manual y creación explícita de tarea GeoJSON, con metadatos de propuesta pendiente de revisión. No se descargan imágenes, no se configura un AOI definitivo y GEE no se incorpora como proveedor de adquisición. Instrucciones y limitaciones en `docs/area-estudio/README.md`.
- Verificados los 126 puntos contra la columna geográfica impresa con PROJ: diferencia máxima 0.0005 segundos de arco. Sintaxis y lógica UI comprobadas localmente con sustitutos; no se ejecutó en GEE autenticado. Se conserva el PDF original y la política Git de esta carpeta local.

## Revisión previa a commits del 18/10/2026

Se revisaron código, configuración, documentación y exclusiones Git. Se corrigió la detección de fechas de adquisición equivalentes (`Z`/`+00:00`) del piloto y se añadió una regresión. Verificación actual: 44 pruebas unitarias y 12 de integración, con todos los extras instalados. Los límites científicos y de disponibilidad documentados siguen pendientes; no se probó autenticación real ni se descargaron datos. `.env`, originales y `docs/area-estudio/` permanecen ignorados; no forzar su inclusión en commits.
