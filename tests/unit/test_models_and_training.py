# Pruebas unitarias de los 3 modelos temporales (LSTM, GRU, TCN), ST-GCN y evaluación común.
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np

from gnn_platform.evaluation.metrics import compute_metrics, persistence_predictions


class MetricsTests(unittest.TestCase):
    def test_compute_metrics_ignores_masked_entries(self):
        yt = np.array([[1.0, 2.0], [3.0, 999.0]], dtype=np.float32)
        yp = np.array([[1.0, 2.0], [3.0, 0.0]], dtype=np.float32)
        mask = np.array([[True, True], [True, False]])
        m = compute_metrics(yt, yp, mask)
        self.assertEqual(m["n_eval"], 3)
        self.assertAlmostEqual(m["rmse"], 0.0, places=6)
        self.assertAlmostEqual(m["mae"], 0.0, places=6)
        self.assertAlmostEqual(m["r2"], 1.0, places=6)

    def test_persistence_unscales_last_step_ndci(self):
        x_scaled = np.zeros((2, 4, 3, 2), dtype=np.float32)
        x_scaled[:, -1, :, 0] = 2.0
        scaler = {"mean": np.array([0.5, 0.0], dtype=np.float32), "std": np.array([0.25, 1.0], dtype=np.float32)}
        pred = persistence_predictions(x_scaled, scaler)
        self.assertTrue(np.allclose(pred, 1.0))


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requiere extra models (torch)")
class ModelsAndPipelineTests(unittest.TestCase):
    def test_all_four_models_forward_and_train_pipeline_end_to_end(self):
        from gnn_platform.graphs.edge_builder import build_spatial_edges
        from gnn_platform.pipelines.train_pipeline import run_comparison

        rng = np.random.default_rng(7)
        t_len, n_nodes, n_feats = 24, 6, 9
        t = np.linspace(0, 4 * np.pi, t_len, dtype=np.float32)
        base = np.sin(t)[:, None] + 0.1 * rng.normal(size=(t_len, n_nodes)).astype(np.float32)
        feats = rng.normal(size=(t_len, n_nodes, n_feats)).astype(np.float32)
        feats[:, :, 0] = base
        observed = np.ones((t_len, n_nodes), dtype=bool)
        coords = np.stack([np.arange(n_nodes) * 200.0, np.zeros(n_nodes)], axis=1).astype(np.float32)
        edges = build_spatial_edges(coords, k=2, max_distance_m=500.0)
        months = np.array([f"2023-{m:02d}" for m in range(1, 13)] + [f"2024-{m:02d}" for m in range(1, 13)])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            npz_path = root / "graph.npz"
            np.savez_compressed(
                npz_path,
                features=feats,
                target=base,
                observed=observed,
                coords=coords,
                edge_index=edges["edge_index"],
                edge_attr=edges["edge_attr"],
                adj_norm=edges["adj_norm"],
                months=months,
            )
            report_path = root / "report.json"
            report = run_comparison(npz_path, report_path, window=4, horizon=1, hidden_dim=8, epochs=5, seed=7)
            self.assertTrue(report_path.is_file())
            expected = {"persistence", "lstm", "gru", "tcn", "stgcn", "stgat"}
            self.assertEqual(set(report["models"].keys()), expected)
            for name in ("lstm", "gru", "tcn", "stgcn", "stgat"):
                self.assertIsNotNone(report["models"][name]["test"]["rmse"])


if __name__ == "__main__":
    unittest.main()
