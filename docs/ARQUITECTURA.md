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
│   └── gnn_platform/
│       ├── __init__.py
│       ├── data/
│       │   ├── ingestion.py
│       │   ├── preprocessing.py
│       │   ├── validation.py
│       │   └── datasets.py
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
│       │   ├── prepare_pipeline.py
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
│   ├── prepare_data.py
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

## Orden de avance

Fuentes y protocolo → preparación y validación → nodos, aristas y particiones → comparadores y GNN temporal → evaluación e inferencia. Incorporar seguimiento, API y despliegue cuando las tareas los requieran. La existencia de este plan no autoriza entrenamientos, descargas ni despliegues por sí sola.
