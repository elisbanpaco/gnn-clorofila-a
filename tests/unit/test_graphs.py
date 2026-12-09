# Pruebas unitarias de construcción de grafo espacial y particiones cronológicas sin fuga.
import unittest
import numpy as np

from gnn_platform.graphs.edge_builder import build_spatial_edges
from gnn_platform.graphs.splits import build_windowed_splits, fit_scaler, impute_causal


class GraphTests(unittest.TestCase):
    def test_edges_do_not_cross_land_barrier(self):
        # 3 nodos en línea; entre el nodo 0 y el 2 hay una isla (False en permanent_water).
        water = np.ones((10, 30), dtype=bool)
        water[:, 14:17] = False
        coords = np.array([[0.0, 0.0], [200.0, 0.0], [400.0, 0.0]], dtype=np.float32)
        grid_rc = np.array([[5.0, 5.0], [5.0, 12.0], [5.0, 22.0]], dtype=np.float32)
        result = build_spatial_edges(coords, k=2, max_distance_m=500.0, grid_rc=grid_rc, permanent_water=water)
        pairs = set(zip(result["edge_index"][0].tolist(), result["edge_index"][1].tolist()))
        self.assertIn((0, 1), pairs)
        self.assertIn((1, 0), pairs)
        self.assertNotIn((0, 2), pairs)
        self.assertNotIn((1, 2), pairs)
        self.assertEqual(result["adj_norm"].shape, (3, 3))
        self.assertEqual(result["edge_attr"].shape, (result["edge_index"].shape[1], 4))

    def test_scaler_uses_only_train_no_leakage(self):
        # Valores extremos en test (1000.0) no deben alterar la media/desviación de entrenamiento.
        feats = np.ones((20, 4, 2), dtype=np.float32)
        feats[15:] = 1000.0
        scaler = fit_scaler(feats, train_end=14)
        self.assertAlmostEqual(float(scaler["mean"][0]), 1.0, places=5)
        self.assertAlmostEqual(float(scaler["std"][0]), 1.0, places=5)

    def test_impute_causal_never_uses_future_values(self):
        feats = np.array([[[np.nan]], [[2.0]], [[np.nan]], [[99.0]]], dtype=np.float32)
        filled = impute_causal(feats, train_mean=np.array([0.5], dtype=np.float32))
        self.assertEqual(filled[:, 0, 0].tolist(), [0.5, 2.0, 2.0, 99.0])

    def test_windowed_splits_preserve_chronological_order_and_masks(self):
        t_len, n_nodes, n_feats = 24, 5, 3
        feats = np.arange(t_len * n_nodes * n_feats, dtype=np.float32).reshape(t_len, n_nodes, n_feats)
        target = np.arange(t_len * n_nodes, dtype=np.float32).reshape(t_len, n_nodes)
        observed = np.ones((t_len, n_nodes), dtype=bool)
        observed[20, 0] = False
        target[20, 0] = np.nan

        out = build_windowed_splits(feats, target, observed, window=6, horizon=1)
        tr = out["splits"]["train"]["target_months_idx"]
        va = out["splits"]["val"]["target_months_idx"]
        te = out["splits"]["test"]["target_months_idx"]
        self.assertTrue(tr.max() < va.min() and va.max() < te.min())
        self.assertEqual(out["splits"]["train"]["x"].shape[1:], (6, n_nodes, n_feats))
        # El target faltante del mes 20 debe quedar en False en la máscara de test.
        pos20 = int(np.where(te == 20)[0][0])
        self.assertFalse(bool(out["splits"]["test"]["mask"][pos20, 0]))


if __name__ == "__main__":
    unittest.main()
