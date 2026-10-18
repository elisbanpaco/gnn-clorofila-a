# Protocolo de bandas, compuestos mensuales y experimentos E1–E4

## Estado y alcance

Propuesta autorizada el 18/10/2026. Se implementaron la organización mensual de nuevas descargas y un piloto local de composición. No hay un método ganador, etiquetas suficientes acreditadas, entrenamiento ni resultados predictivos. La aplicación del piloto a imágenes reales sigue pendiente del polígono y de escenas alineadas con calidad validada.

El intervalo satelital es 2015-07-01 a 2026-09-30 inclusive: 135 meses calendario, no 135 meses observados. La meteorología continúa configurada para 2000–2025. Antes de usar 2026 en un modelo deberá resolverse su cobertura meteorológica y de etiquetas, sin rellenar silenciosamente con ceros ni extrapolar datos.

## Originales separados de productos mensuales

`src/data-satelital/00_pipeline.py` consulta y descarga; no crea compuestos ni índices. El catálogo ahora se consulta mes a mes. Los ZIP se organizan por fecha de adquisición UTC, manteniendo todas sus bandas y metadatos:

```text
data/raw/satellite/copernicus/sentinel-2-l2a/<AAAA>/<MM>/<inicio>_<fin>/items.json
data/raw/satellite/copernicus/sentinel-2-l2a/<AAAA>/<MM>/<producto>.SAFE.zip
```

L2A contiene reflectancia de superficie corregida por el proveedor; no son mediciones crudas del detector. Conservar el SAFE recibido sin modificar. El compuesto de un mes es un producto derivado y se guarda en `data/interim/`. Las rutas antiguas y sus archivos permanecen intactos; no se mantienen alias ni se trasladan automáticamente datos previos. Los catálogos anteriores anuales no satisfacen las nuevas solicitudes mensuales.

Los catálogos retienen versiones por UUID. Antes del piloto real, resolver baselines y duplicados de una misma adquisición; unir teselas de una misma fecha sin contarlas como observaciones temporales distintas. Guardar la relación de productos que formaron cada adquisición preparada.

## Preparación necesaria antes del piloto real

1. Confirmar polígono, ámbito y máscara de área acuática. El mapa proporcionado no es un polígono georreferenciado.
2. Seleccionar meses piloto después de inventariar: pocos registros, muchas nubes y varias observaciones útiles; incluir meses de diferentes épocas del año. No elegirlos por el resultado predictivo.
3. Conservar escala, `BOA_ADD_OFFSET`, cuantificación, nodata y baseline de cada SAFE. Transformar DN a reflectancia antes de componer. No dividir siempre por 10000 ni recortar automáticamente reflectancias negativas a cero.
4. Aplicar máscaras de calidad por adquisición. SCL no es la fracción de calidad del MVP. Excluir nubes, sombras, nieve, píxeles inválidos y evaluar contaminación de costa y brillo solar; documentar el criterio, sin asumir que solo SCL=6 reconoce toda el agua turbia o con floración.
5. Usar una máscara acuática de referencia identificada y evaluar cambios de costa. No derivarla de escenas futuras para una evaluación temporal causal.
6. Alinear reflectancias y máscaras en una malla proyectada de 20 m, propuesta inicial para las bandas de borde rojo. Promediado de área para reducir resolución de reflectancia cuando proceda; vecino próximo para QA/SCL. Validar desplazamientos y mezclar tierra/agua lo menos posible.

Estos pasos de lectura SAFE, corrección, máscaras y reproyección **no están automatizados todavía**. El piloto implementado recibe GeoTIFF ya preparados y no aplica correcciones implícitas. Una máscara equivocada sigue siendo un error aunque el programa complete su ejecución.

## Bandas comunes

Conservar todos los originales. Para la futura base mensual se propone fijar B02, B03, B04, B05, B06, B07, B08, B8A, B11 y B12: diez bandas disponibles a 10/20 m, alineadas a 20 m. Las bandas nativas a 60 m se conservan en SAFE, pero no se presentan como información observada a 20 m. La lista final se cerrará antes de entrenar.

El piloto admite un subconjunto identificado por los nombres de banda; eso no define automáticamente E3. Las pruebas temporales utilizan B04/B05/B06 y no constituyen el conjunto de investigación.

Cada observación por píxel se acepta solo si todas las bandas de la base común son válidas. E1 no recibe una máscara más permisiva que E3 por usar menos bandas. Guardar nulos y conteos; nunca recuperar píxeles nublados para completar un mes.

## Comparación mensual implementada

| Método | Regla | Procedencia |
| --- | --- | --- |
| Mejor adquisición | Mayor número de píxeles acuáticos con todas las bandas válidas | Una adquisición para todo el recorte; sus huecos permanecen |
| Mediana por banda | Mediana de los registros válidos en cada banda y píxel | Puede producir un espectro no observado |
| Medoide multibanda | Observación que minimiza la suma de distancias euclídeas a las demás observaciones válidas del píxel | Todas las bandas de cada píxel proceden de la misma adquisición |

El medoide implementado es exacto, no la aproximación de elegir el vector más cercano a la mediana por banda. Usa reflectancias en las mismas unidades, sin escaladores ajustados con toda la serie. No se declara óptimo para agua; SWIR y otras bandas pueden afectar su selección y esto debe revisarse en el piloto. La investigación de Flood estudia compuestos Landsat y respalda la propiedad espectral del método, no su superioridad en el Titicaca. [Flood, 2013](https://doi.org/10.3390/rs5126481).

Reglas comunes:

- Orden cronológico e identificadores estables de las adquisiciones.
- Una observación válida: conservarla sin promediar.
- Dos observaciones o empate del medoide: preferir la adquisición con mayor cobertura acuática global; después la primera fecha.
- Ninguna observación válida: NaN y procedencia −1. No usar meses vecinos ni interpolación silenciosa.
- Mediana de varias observaciones: procedencia −2, sin inventar una fecha única.
- Las observaciones válidas se cuentan por píxel sobre la misma máscara; el conteo no es incertidumbre calibrada.

El piloto reporta cobertura, píxeles con una o varias observaciones y sin observaciones. Conserva mapas de conteo y procedencia y una tabla de fechas en los sidecars. La inspección visual, amplitud de fechas por zona, coherencia de costa y concordancia con mediciones próximas deben completarse antes de seleccionar el método. La mayor cobertura por sí sola no determina mejor calidad. No se ha fijado un umbral mínimo de aceptación mensual.

## Cómo ejecutar el piloto local

Entrada prevista: `data/interim/satellite/pilot/manifest.json`. Editar `MANIFEST` en el ejecutor para otro mes. El manifiesto es una entrada real; no se crea vacío ni con rutas ficticias en el repositorio.

Ejemplo de su estructura (rutas relativas al manifiesto):

```json
{
  "month": "2019-01",
  "units": "BOA reflectance",
  "water_mask": "water.tif",
  "scenes": [
    {"id": "adquisicion-1", "datetime": "2019-01-08T15:00:00Z", "bands": "escena-1.tif"},
    {"id": "adquisicion-2", "datetime": "2019-01-18T15:00:00Z", "bands": "escena-2.tif"}
  ]
}
```

Cada escena debe ser un GeoTIFF multibanda de reflectancia BOA, ya corregida y enmascarada, con nodata/NaN para píxeles inválidos y nombres únicos en las descripciones de banda. `water.tif` debe tener una banda: 1 para el área acuática evaluable, 0/nodata fuera. Todos los archivos deben compartir CRS, transformada, tamaño y orden de bandas. El campo de unidades es una declaración del preparador, no una comprobación física de la reflectancia. Las teselas de una misma fecha deben unirse previamente; fechas duplicadas se rechazan.

```bash
uv run --locked --all-extras python -m gnn_platform.pipelines.monthly_pilot_pipeline
```

El ejecutor llama explícitamente a lectura → mejor adquisición → mediana → medoide. No consulta proveedores, no autentica ni descarga. Si faltan entradas, se detiene con un mensaje. El piloto limita su entrada a 256 MiB de arrays float64; usa memoria adicional y cálculo cuadrático en número de fechas. Es para recortes pequeños; el procesamiento de teselas completas por bloques sigue pendiente.

Salidas por método, creadas solo al ejecutar con contenido real:

```text
data/interim/satellite/monthly-pilot/<AAAA>/<MM>/<metodo>/bands.tif
data/interim/satellite/monthly-pilot/<AAAA>/<MM>/<metodo>/source.tif
data/interim/satellite/monthly-pilot/<AAAA>/<MM>/<metodo>/count.tif
data/interim/satellite/monthly-pilot/<AAAA>/<MM>/<metodo>/summary.json
```

Cada salida tiene sidecar de solicitud y SHA-256, hashes de entradas, fechas y nombres de banda. `source.tif` contiene índices de la lista cronológica, −1 sin fuente y −2 para mezcla de mediana. `count.tif` contiene observaciones disponibles en todas las bandas, no el número de imágenes usadas por la mejor adquisición; fuera del agua vale 0. Las salidas no se sobrescriben. Una modificación de entrada requiere otro destino o una decisión explícita sobre el producto anterior.

## Experimentos posteriores

| Experimento | Entradas | Pregunta |
| --- | --- | --- |
| E1 | NDCI + meteorología común | Referencia de representación |
| E2 | NDCI + MCI + 2BDA + meteorología común | Aporte de índices y de su representación |
| E3 | Diez bandas de reflectancia propuestas + meteorología común | Aprendizaje espectral |
| E4 | Las mismas bandas + índices + meteorología común | Aporte de índices explícitos a las bandas |

Se ha registrado el diseño, pero no se implementan ni entrenan todavía estos experimentos. Las bandas de un único método de composición, elegido con el piloto, alimentarán E1–E4. No cambiar composición y entradas al mismo tiempo en la comparación principal.

NDCI usa `(B05 − B04)/(B05 + B04)`. MCI utiliza B04/B05/B06 para medir la desviación en torno a 705 nm respecto de la línea entre 665 y 740 nm; documentar la convención de longitudes de onda antes de implementarlo. Ninguno es concentración física sin calibración. [Salls y colaboradores, 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11235139/).

La fórmula exacta de 2BDA está pendiente. Si se adopta `r = B05/B04`, entonces `NDCI = (r − 1)/(r + 1)` donde estén definidos: el cociente no incorpora nueva información espectral, aunque puede cambiar la representación para aprender. No atribuir toda mejora de E2 a información independiente de sus tres índices.

Primero componer bandas y después calcular índices. Esto no equivale a calcular índices en cada escena y promediarlos; no mezclar ambos procedimientos sin un experimento distinto.

“ERA5” debe resolverse como producto concreto: ERA5-Land CDS o ERA5 por Open-Meteo. No sustituir uno por otro silenciosamente ni tratarlos como estaciones independientes. Mantener la misma meteorología en los cuatro experimentos.

## Evaluación futura y pendientes

- Inventariar etiquetas de concentración, coordenadas, profundidad, unidad, método y censura. Los originales disponibles no acreditan etiquetas para 135 meses.
- Si el objetivo se obtiene del propio NDCI del mes objetivo, declararlo como predicción de índice; no usarlo como prueba de concentración medida.
- Si las etiquetas son campañas puntuales, definir emparejamiento temporal con adquisiciones cercanas; el compuesto mensual puede ocultar eventos breves y no coincide automáticamente con una muestra de laboratorio.
- Mismas fechas/nodos evaluables, máscara, particiones cronológicas, ventanas, horizontes y presupuesto de ajuste para E1–E4. Semillas repetidas y reporte de variabilidad.
- Ajustar transformaciones solo con entrenamiento. Elegir composición y parámetros con criterios de calidad/piloto y validación, nunca con la prueba final.
- Usar el mes completo como entrada solo después de que sus observaciones estén disponibles. No usar imágenes posteriores a la fecha de emisión ni composiciones centradas que incorporen meses futuros. Auditar también disponibilidad del archivo reprocesado si se afirma un pronóstico operativo histórico.
- Comparar RMSE, MAE y R² sobre concentración y unidades comunes cuando existan etiquetas; añadir persistencia, XGBoost y LSTM al GNN. No seleccionar solo por un R² de una ejecución.

Pendientes para el piloto real: AOI, máscara acuática, escenas reales y su preparación geoespacial. Pendientes para E1–E4: método y umbral mensual, 2BDA, producto meteorológico, cobertura de 2026, etiquetas, nodos y protocolo temporal. No hay resultados empíricos sobre qué representación gana.
