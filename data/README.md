# Fuentes locales

`raw/` conserva los archivos recibidos sin transformar. No editar ni sobrescribir los originales. Los archivos de bloqueo de LibreOffice preexistentes se conservaron; no son observaciones científicas.

| Directorio | Contenido y revisión del 17/10/2026 |
| --- | --- |
| `raw/ana/data-hidrometrica/` | Dos XLSX de Enafer y captura. Cota diaria con registros dentro de 2000–2025 y serie horaria de 2022–2024; calidad pendiente |
| `raw/ana/data-pluviometricas/` | Cuatro XLSX de Puno, Capachica, Isla Taquile y Los Uros, más captura. Vacíos y múltiples horarios por fecha; Los Uros comienza en 2017 |
| `raw/ana/monitoreo-calidad-agua/` | 26 XLS, capturas y bloqueos preexistentes. Campañas de 2013 y 2025; no se encontró clorofila-a en estas exportaciones; LTit89 aparece dos veces |
| `raw/ana-aaa/` | Nueve informes PDF. Se identificó clorofila en informes de 2013 y marzo de 2014; varios PDF requieren OCR |
| `raw/ata/` | Dos PDF de caracterización hidrológica y batimetría, como referencias físicas |
| `raw/inei/` | Imagen de censo 2025, auxiliar sin papel predictivo definido |

El PDF rector y la imagen geográfica están en `../docs/`. No se copiaron archivos del MVP anterior.

## Trazabilidad

`manifests/inventario-originales.json` registra cada archivo reubicado, ruta anterior y actual, tamaño y SHA-256 calculado antes del traslado y verificado después. Las rutas son relativas a la raíz del repositorio. La fecha del manifiesto corresponde a la reorganización, no a descarga o medición.

Los manifiestos son versionables; `raw/` permanece local. Añadir proveedor, URL, producto, fecha de adquisición, licencia y controles de calidad cuando se conozcan. No deducir fechas de observación del nombre de una descarga.

## Preparación futura

- Distinguir concentración de clorofila-a, índice NDCI y límites normativos.
- Conservar resultados censurados como `<0.004`; no tratarlos como concentraciones exactas o cero.
- Verificar unidades y métodos con los informes de ensayo antes de armonizar.
- Vincular estaciones con coordenadas y sistema de referencia; un código de punto no define su ubicación.
- Separar ausencia de datos, valores inválidos y ceros reales.
- Revisar horarios y definición de acumulación antes de agregar precipitación.
- Ajustar normalización e imputación con entrenamiento y reservar validación/prueba cronológicas.
- Crear `interim/`, `processed/` y `graphs/` solo con productos reales y trazables.
