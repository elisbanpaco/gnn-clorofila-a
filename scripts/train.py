# Entrada de entrenamiento y comparación (ejecutable en local o en Colab Pro GPU).
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gnn_platform.graphs.graph_builder import build_and_save_graph
from gnn_platform.pipelines.train_pipeline import (
    CLIPS_INDEX,
    COMPOSITES_INDEX,
    GRAPH_DIR,
    OPEN_METEO_DIR,
    REPORT_PATH,
    run_comparison,
)


def main():
    index_path = COMPOSITES_INDEX if COMPOSITES_INDEX.is_file() else CLIPS_INDEX
    # Ejecutar tanto sobre NDCI filtrado como sobre MCI para comparar estabilidad del target.
    for target_index in ("ndci", "mci"):
        out_graph = GRAPH_DIR / target_index
        out_report = REPORT_PATH.parent / f"gnn_comparison_{target_index}.json"
        print(f"\n=== TARGET: {target_index.upper()} ===", flush=True)
        meta = build_and_save_graph(index_path, OPEN_METEO_DIR, out_graph, target_index=target_index)
        print(
            f"Grafo: {meta['num_months']} meses | {meta['num_nodes']} nodos | "
            f"{meta['num_edges']} aristas | {meta['num_features']} features",
            flush=True,
        )
        run_comparison(meta["graph_npz"], report_path=out_report)


if __name__ == "__main__":
    main()
