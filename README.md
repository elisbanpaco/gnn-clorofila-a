# GNN Platform: predicción de clorofila-a en el lago Titicaca

Investigación para desarrollar un modelo espacio-temporal basado en GNN y compararlo con XGBoost y LSTM mediante RMSE, MAE y R².

Periodo confirmado: **2000–2025, inclusive**. El área exacta está pendiente: la imagen proporcionada muestra diez bahías/puntos del sector peruano, mientras que la propuesta menciona la bahía de Puno. Falta un polígono georreferenciado aprobado.

## Estado actual

El repositorio contiene fuentes originales y documentación. Todavía no tiene código científico, dependencias, modelos entrenados ni resultados propios. Se adopta la arquitectura `gnn-platform` usando este repositorio como raíz, sin otra carpeta contenedora. Cada directorio se creará con su primer contenido real, sin archivos vacíos ni `.gitkeep`.

## Estructura existente

```text
.
├── AGENTS.md
├── README.md
├── .gitignore
├── data/
│   ├── README.md
│   ├── manifests/
│   │   └── inventario-originales.json
│   └── raw/
│       ├── ana/
│       │   ├── data-hidrometrica/
│       │   ├── data-pluviometricas/
│       │   └── monitoreo-calidad-agua/
│       ├── ana-aaa/
│       ├── ata/
│       └── inei/
└── docs/
    ├── ARQUITECTURA.md
    ├── proyecto-investigacion/
    │   └── Modelo PROYECTO.pdf
    └── area-estudio/
        └── image.png
```

Los directorios locales de herramientas `.agents/`, `.codex/` y `.aws/` se conservan sin cambios.

## Arquitectura futura acordada

El [árbol completo y las reglas de implementación](docs/ARQUITECTURA.md) son la referencia para futuras tareas. `AGENTS.md` indica a los agentes que lo lean antes de trabajar y mantengan actualizados contexto y estado al finalizar.

Los siguientes destinos se crearán progresivamente; **aún no existen**:

| Destino | Responsabilidad |
| --- | --- |
| `configs/` | YAML general, dataset Titicaca, grafos kNN/radio, modelos, entrenamiento y experimentos |
| `data/interim/`, `data/processed/`, `data/graphs/` | Transformaciones intermedias, datos preparados y grafos |
| `src/gnn_platform/data/` | Ingesta, preprocesamiento, validación y datasets |
| `src/gnn_platform/graphs/` | Nodos, aristas, construcción, validación y particiones |
| `src/gnn_platform/models/` | Modelo base, GCN, GAT, GraphSAGE, GIN y fábrica |
| `src/gnn_platform/training/` | Entrenamiento, pérdidas, optimizadores, callbacks y checkpoints |
| `src/gnn_platform/evaluation/` | Evaluación, métricas, explicación y visualización |
| `src/gnn_platform/pipelines/` | Preparación, entrenamiento e inferencia |
| `src/gnn_platform/tracking/` | Seguimiento de experimentos con MLflow |
| `src/gnn_platform/inference/` | Carga de modelos y predicción |
| `src/gnn_platform/utils/` | Registro, semillas y dispositivo |
| `scripts/` | Preparación, grafos, entrenamiento, evaluación, ajuste y predicción |
| `experiments/`, `notebooks/` | Protocolos y exploración de experimentos reales |
| `artifacts/` | Checkpoints, predicciones e informes generados |
| `tests/` | Validaciones unitarias y de integración |
| `api/`, `deployment/`, `.github/workflows/` | Servicio FastAPI, despliegue y automatización |

`pyproject.toml`, `uv.lock`, `Makefile` y `.env.example` se incorporarán con dependencias, comandos y variables reales. Las variantes de GNN requieren definir también el componente temporal. Se conservarán los comparadores XGBoost y LSTM del proyecto de investigación.

## Fuentes y continuidad

- [AGENTS.md](AGENTS.md): contexto para agentes, decisiones, revisión del MVP y pendientes.
- [data/README.md](data/README.md): contenido, limitaciones y reglas para tratar datos.
- [Inventario de originales](data/manifests/inventario-originales.json): rutas anteriores y actuales, tamaños y SHA-256 verificados al reorganizar.
- [Propuesta de investigación](<docs/proyecto-investigacion/Modelo PROYECTO.pdf>).
- [Imagen del ámbito geográfico](docs/area-estudio/image.png).

Los datos de `data/raw/` y la imagen de `docs/area-estudio/` permanecen locales e ignorados por Git. Una clonación no los incluye. Por indicación del usuario, `docs/proyecto-investigacion/` es versionable, incluido `Modelo PROYECTO.pdf`. El inventario permite identificar los originales, pero todavía no permite descargarlos automáticamente: faltan metadatos de adquisición, URL y licencias en varios casos. Versionar documentación, manifiestos, código y configuraciones sin secretos. No hay licencia de código declarada; verificar condiciones de redistribución antes de publicar fuentes.

## Próximo trabajo

1. Confirmar el área y obtener su polígono.
2. Inventariar etiquetas de clorofila-a con fechas, coordenadas, unidades, métodos y límites de cuantificación.
3. Resolver cobertura satelital compatible para 2000–2025.
4. Definir frecuencia, ventanas, horizontes, particiones cronológicas y reglas de calidad.
5. Implementar progresivamente con datos y decisiones verificadas.

No hay comandos de instalación ni entrenamiento disponibles todavía. El MVP anterior sigue como referencia externa, sin copiar código, datos ni artefactos a este repositorio.
