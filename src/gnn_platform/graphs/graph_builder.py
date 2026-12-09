# Ensambla y guarda el grafo espacio-temporal listo para entrenamiento y evaluación.
from pathlib import Path
import numpy as np

from gnn_platform.graphs.edge_builder import build_spatial_edges
from gnn_platform.graphs.node_builder import build_nodes_from_clips
from gnn_platform.shared.storage import write_json


def build_and_save_graph(
    clips_index_path,
    open_meteo_dir,
    output_dir,
    *,
    block_size=10,
    min_block_water_fraction=0.5,
    min_temporal_coverage=0.6,
    k=6,
    max_distance_m=1000.0,
    target_index="ndci",
):
    nodes = build_nodes_from_clips(
        clips_index_path,
        open_meteo_dir,
        block_size=block_size,
        min_block_water_fraction=min_block_water_fraction,
        min_temporal_coverage=min_temporal_coverage,
        target_index=target_index,
    )
    edges = build_spatial_edges(
        nodes["coords"],
        k=k,
        max_distance_m=max_distance_m,
        grid_rc=nodes["grid_rc"],
        permanent_water=nodes["permanent_water"],
        shore_dist=nodes["shore_dist"],
    )

    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    npz_path = out / "bahia_puno_graph.npz"
    np.savez_compressed(
        npz_path,
        features=nodes["features"],
        target=nodes["target"],
        observed=nodes["observed"],
        coords=nodes["coords"],
        grid_rc=nodes["grid_rc"],
        shore_dist=nodes["shore_dist"],
        edge_index=edges["edge_index"],
        edge_weight=edges["edge_weight"],
        edge_attr=edges["edge_attr"],
        adj_norm=edges["adj_norm"],
        months=np.array(nodes["months"]),
        feature_names=np.array(nodes["feature_names"]),
    )
    meta = {
        "graph_npz": str(npz_path),
        "target_index": target_index,
        "crs": nodes["crs"],
        "num_months": len(nodes["months"]),
        "start_month": nodes["months"][0],
        "end_month": nodes["months"][-1],
        "num_nodes": int(nodes["coords"].shape[0]),
        "num_edges": int(edges["edge_index"].shape[1]),
        "num_features": len(nodes["feature_names"]),
        "feature_names": nodes["feature_names"],
        "observed_fraction": float(nodes["observed"].mean()),
        "block_size_px": block_size,
        "k_neighbors": k,
        "max_distance_m": max_distance_m,
        "sigma_m": edges["sigma_m"],
    }
    write_json(out / "metadata.json", meta)
    return meta
