# Contexto e instrucciones para agentes

## Lectura inicial

Leer este archivo, [docs/ARQUITECTURA.md](docs/ARQUITECTURA.md), `README.md`, `data/README.md` y el estado de Git antes de trabajar. Contexto actualizado el **17 de octubre de 2026**. Actualizarlo con decisiones y resultados confirmados; distinguir pendientes de decisiones tomadas.

## Decisiones y alcance

- Investigación: GNN espacio-temporal para predecir concentración de clorofila-a en el lago Titicaca, Puno.
- Periodo confirmado por el usuario: **2000–2025 inclusive**.
- Comparadores: XGBoost y LSTM. Métricas: RMSE, MAE y R² con datos, particiones y horizontes comunes.
- Área pendiente: `docs/area-estudio/image.png` muestra diez bahías/puntos del sector peruano. Falta confirmar todas las bahías o solamente Puno y obtener polígono georreferenciado. No asumir que la línea discontinua del mapa delimita el estudio.
- Arquitectura acordada: `gnn-platform`, con este repositorio como raíz y futuro paquete `src/gnn_platform/`. No crear otra raíz anidada.
- Crear archivos y carpetas solo con contenido real. No añadir `.gitkeep`, módulos o notebooks vacíos, configuraciones ficticias ni dependencias sin uso.
- La autorización actual cubre organización y documentación. El usuario pidió previamente evaluar sin implementar código científico; esperar una instrucción posterior para implementarlo.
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

Antes de implementar, identificar las rutas correspondientes a la tarea. Al finalizar, actualizar aquí decisiones, verificaciones y pendientes, y actualizar `README.md` si cambia el estado ejecutable. Si cambia la estructura, documentar el motivo en `docs/ARQUITECTURA.md`; consultar cambios sustanciales con el usuario. Crear solo contenido funcional autorizado. Actualmente no hay instalación, entrenamiento ni servicio ejecutable.
