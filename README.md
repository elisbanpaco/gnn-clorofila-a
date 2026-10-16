# Predicción espacio-temporal de clorofila-a en el lago Titicaca

Proyecto de investigación orientado a desarrollar un modelo basado en redes neuronales de grafos (GNN) para predecir la concentración de clorofila-a en la bahía del lago Titicaca, Puno.

## Estado actual

El repositorio está en la etapa de recopilación de fuentes y definición metodológica. Contiene el documento de investigación, exportaciones de ANA e informes de referencia. Todavía no contiene código de procesamiento, dependencias declaradas, modelos entrenados ni resultados de evaluación. La existencia de archivos no demuestra que incluyan mediciones de clorofila-a utilizables: su contenido, cobertura y calidad deben inventariarse.

## Objetivo y alcance

Integrar información satelital y meteorológica en un grafo espacio-temporal para predecir clorofila-a y evaluar su desempeño frente a **XGBoost y LSTM**, utilizando **RMSE, MAE y R²** sobre los mismos conjuntos de prueba y horizontes de predicción.

| Objetivo específico | Entregable verificable |
| --- | --- |
| Preprocesar datos y construir el grafo | Datos alineados por ubicación y fecha, reglas de calidad y definición de nodos y aristas |
| Diseñar y entrenar la GNN | Arquitectura, configuración, pesos y registro reproducible de entrenamiento |
| Comparar GNN, XGBoost y LSTM | Predicciones y métricas por modelo, horizonte y partición, con análisis de limitaciones |

El uso previsto es complementar el monitoreo ambiental y aportar información para la planificación de la ANA/AAA Titicaca. Su utilidad operativa deberá sustentarse con resultados; no se presupone que la GNN supere a los modelos de comparación.

## Evaluación de la propuesta

La propuesta conecta el problema ambiental con una representación espacial y temporal, e incluye comparadores y métricas comunes. La metodología del PDF es principalmente gráfica; requiere un protocolo operativo antes del entrenamiento.

| Aspecto pendiente | Decisión necesaria |
| --- | --- |
| Variable objetivo y referencia | Confirmar mediciones in situ, unidades, método de laboratorio, fechas y coordenadas. Si se usan estimaciones satelitales como etiquetas, distinguirlas de observaciones de campo y evaluar su incertidumbre. Un índice espectral por sí solo no equivale a una concentración calibrada. |
| Área de estudio | Delimitar un polígono y aclarar si se estudia la bahía interior de Puno o un ámbito mayor; el texto utiliza ambas referencias. |
| Cobertura y resolución | Definir periodo, frecuencia temporal, resolución espacial y criterios mínimos de disponibilidad tras controlar nubes y vacíos. |
| Tarea predictiva | Fijar la ventana histórica y los horizontes. Diferenciar estimación contemporánea de pronóstico futuro y usar únicamente información disponible al emitir cada pronóstico. |
| Construcción del grafo | Definir si los nodos son estaciones, píxeles o celdas; especificar vecindad, pesos, conectividad y tratamiento de nodos sin observaciones. |
| Validación | Separar entrenamiento, validación y prueba cronológicamente; ajustar imputación, normalización y selección de variables solo con entrenamiento. Añadir evaluación espacial si se pretende generalizar a sitios no observados. |
| Hipótesis | Convertir «permite predecir» y «desempeño comparable» en criterios medibles definidos antes de evaluar, con una tolerancia de comparación y análisis de variabilidad. |
| Comparación justa | Mantener datos, etiquetas, particiones y horizontes comunes; declarar el presupuesto de ajuste y añadir persistencia como referencia mínima recomendada. |
| Documentación académica | Desarrollar los conceptos del marco teórico, actualmente presentado como referencias; revisar el cronograma, que repite meses y no identifica claramente los años. |

**Primera condición de viabilidad:** comprobar que existen suficientes etiquetas de clorofila-a y coincidencias espacio-temporales con los predictores. Si no se cumple, revisar el alcance o la estrategia de obtención de etiquetas antes de elegir una arquitectura.

Esta evaluación se basa en el documento local y en el inventario del repositorio; no constituye una verificación externa de sus referencias bibliográficas ni de las condiciones de acceso a las fuentes.

## Fuentes y datos locales

| Fuente | Papel previsto o contenido local | Estado |
| --- | --- | --- |
| Copernicus Data Space Ecosystem | Información satelital, máscaras de calidad e índices | Fuente prevista en el PDF; descarga y producto por definir |
| ERA5-Land y Open-Meteo API | Variables meteorológicas | Fuentes previstas en el PDF; variables y cobertura por definir |
| `ANA/monitoreo-calidad-agua/` | Exportaciones `.xls` e imágenes de consulta | Archivos locales; contenido y unidades por verificar |
| `ANA/data-pluviometricas/` | Exportaciones `.xlsx` e imagen de consulta | Archivos locales; estaciones y cobertura por verificar |
| `ANA/data-hidrometrica/` | Exportaciones `.xlsx` e imagen de consulta | Archivos locales; estaciones y cobertura por verificar |
| `data_ANA_AAA/` | Informes PDF de monitoreo del lago Titicaca | Referencias locales; extracción y validación pendientes |
| `data_ATA/` | Documentos de batimetría y caracterización de cuenca | Referencias locales; utilidad para el grafo por evaluar |

Para cada adquisición, registrar proveedor, URL o identificador, fecha de descarga, cobertura, licencia o condiciones de uso, tamaño y checksum SHA-256. Para cada variable, documentar nombre, unidad, origen, resolución, valores faltantes y controles de calidad. Conservar los originales sin sobrescribirlos.

## Organización escalable

La estructura actual conserva las carpetas de adquisición anteriores. La siguiente estructura es **propuesta**: crear cada directorio cuando tenga contenido y migrar los datos mediante un inventario que conserve su procedencia.

```text
.
├── README.md
├── .gitignore
├── data-proyecto-investigacion/   # Documento rector versionable
├── ANA/                          # Descargas locales actuales; ignoradas
├── data_ANA_AAA/                  # Informes locales actuales; ignorados
├── data_ATA/                      # Referencias locales actuales; ignoradas
├── configs/                      # Parámetros de datos, grafo y experimentos
├── data/
│   ├── README.md                 # Instrucciones de adquisición
│   ├── manifests/                # Inventarios, checksums y procedencia
│   ├── external/                 # Fuentes auxiliares locales
│   ├── raw/                      # Originales inmutables
│   ├── interim/                  # Transformaciones intermedias
│   └── processed/                # Datos listos para modelar
├── docs/                         # Protocolo, diccionario y decisiones
├── notebooks/                    # Exploración; limpiar salidas antes de subir
├── src/gnn_clorofila/             # Ingesta, calidad, grafo, modelos y evaluación
├── tests/                        # Validaciones de datos y comportamiento
├── scripts/                      # Comandos reproducibles del flujo
├── artifacts/                    # Pesos y resultados generados locales
└── reports/                      # Informes y figuras seleccionados para Git
```

Separar configuración y código permite cambiar fuentes, periodos, grafos o modelos sin duplicar el flujo. Los notebooks deben reutilizar las funciones de `src/` cuando estas existan.

## Ruta de implementación

1. **Inventario y viabilidad:** identificar etiquetas reales, unidades, estaciones, cobertura, duplicados y permisos de uso; definir polígono y periodo viable.
2. **Protocolo:** fijar ventanas, horizontes, particiones, métricas, criterios de comparación y reglas de disponibilidad de variables.
3. **Preparación:** implementar adquisición y limpieza trazables, control de nubes, alineación espacial y temporal y tratamiento documentado de vacíos.
4. **Grafo:** construir nodos, aristas y ventanas; verificar que las entradas no contengan información futura ni etiquetas de prueba.
5. **Referencias:** ejecutar persistencia, XGBoost y LSTM bajo el mismo protocolo.
6. **GNN:** entrenar y ajustar con validación; registrar semillas, configuración, recursos y duración. Evaluar mediante ablaciones el aporte del grafo y de las fuentes.
7. **Evaluación final:** utilizar la prueba reservada para la evaluación final; reportar RMSE y MAE en la unidad del objetivo, R², tamaño de muestra y variabilidad entre ejecuciones. Documentar casos donde R² no sea calculable.
8. **Entrega:** publicar metodología, resultados seleccionados, limitaciones e instrucciones para reproducirlos.

## Reproducibilidad y ejecución

Aún no hay comandos de instalación o entrenamiento disponibles. Al implementar el código:

- Declarar la versión de Python, dependencias y un archivo de bloqueo; documentar requisitos de GPU solo cuando correspondan.
- Añadir comandos reales de adquisición, preparación, entrenamiento y evaluación, con una configuración mínima ejecutable.
- Identificar cada experimento mediante configuración, semilla, versión del código, versión o checksum de datos y particiones utilizadas.
- Guardar predicciones con ubicación, fecha de emisión, fecha objetivo, horizonte, valor observado, valor predicho y modelo.
- Validar unidades, coordenadas, duplicados, orden temporal, ausencia de fuga de información y consistencia de las métricas.

## Política de versionado

Versionar código, configuraciones sin secretos, manifiestos, documentación, notebooks limpios y resultados seleccionados en `reports/`. El PDF rector permanece versionable.

El `.gitignore` excluye las carpetas de descargas actuales, los datos masivos de la estructura propuesta, entornos, cachés, secretos y artefactos generados. Los originales permanecen en disco: ignorarlos no los elimina. Una clonación no incluirá estas fuentes; los manifiestos y las instrucciones de adquisición deberán permitir recuperarlas. Usar almacenamiento externo o un sistema de versionado de datos cuando el volumen lo justifique.

No se ignoran globalmente PDF, CSV, Excel ni imágenes: esas extensiones también sirven para documentación y muestras pequeñas. Ubicar datos de trabajo en las carpetas destinadas a ello. Una excepción de versionado debe ser explícita y contar con permisos de redistribución.

Mantener credenciales en variables de entorno o archivos locales ignorados; publicar únicamente plantillas como `.env.example` sin valores reales. Las reglas de exclusión no dejan de versionar archivos previamente rastreados: revisar `git status` antes de cada commit.

## Uso y licencia

No hay una licencia de código declarada en el repositorio. Definirla antes de distribuir el software y respetar por separado las condiciones de los datos y documentos de terceros.
