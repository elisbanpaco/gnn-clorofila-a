# Pruebas unitarias de inferencia: valida que los checkpoints .pt reproducen el reporte oficial.
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
GRAPH_NPZ = ROOT / "data/graphs/mci/bahia_puno_graph.npz"
CKPT_DIR = ROOT / "artifacts/checkpoints/mci_w12"
REPORT_JSON = ROOT / "artifacts/reports/gnn_comparison_full.json"


@unittest.skipUnless(GRAPH_NPZ.is_file() and (CKPT_DIR / "manifest.json").is_file(), "Requiere grafo y checkpoints locales")
class InferenceCheckpointTests(unittest.TestCase):
    def test_loaded_checkpoints_reproduce_test_metrics(self):
        from gnn_platform.inference.model_loader import load_test_bundle
        from gnn_platform.inference.predictor import predict_single_test_month, predict_test_all_months

        bundle = load_test_bundle(GRAPH_NPZ, CKPT_DIR)
        self.assertEqual(len(bundle["test_months"]), 18)
        self.assertEqual(bundle["test_months"][0], "2024-07")
        self.assertEqual(bundle["test_months"][-1], "2025-12")

        report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))["mci_w12"]["models"]
        for name in ("stgat", "stgcn", "tcn", "gru", "lstm"):
            res = predict_test_all_months(bundle, name, seed="ensemble")
            mean_r2 = sum(m["r2"] for m in res["per_seed_metrics"]) / len(res["per_seed_metrics"])
            mean_rmse = sum(m["rmse"] for m in res["per_seed_metrics"]) / len(res["per_seed_metrics"])
            self.assertAlmostEqual(mean_r2, report[name]["test"]["r2"], delta=0.005)
            self.assertAlmostEqual(mean_rmse, report[name]["test"]["rmse"], delta=0.0001)

        one = predict_single_test_month(bundle, "stgat", "2025-07", seed="ensemble")
        self.assertEqual(one["y_pred"].shape, (264,))
        self.assertIsNotNone(one["month_metrics"]["r2"])


if __name__ == "__main__":
    unittest.main()
