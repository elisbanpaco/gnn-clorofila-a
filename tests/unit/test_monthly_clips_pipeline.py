# Pruebas unitarias del pipeline mensual en flujo (sin red ni archivos personales).
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from gnn_platform.pipelines.monthly_clips_pipeline import (
    list_monthly_candidates,
    process_month,
    select_clearest_product,
    select_top_products,
)


def _product(pid, name, start, cloud, online=True):
    return {
        "Id": pid,
        "Name": name,
        "Online": online,
        "ContentDate": {"Start": start},
        "Attributes": [{"Name": "cloudCover", "Value": cloud}],
    }


class MonthlyClipsPipelineTests(unittest.TestCase):
    def test_select_clearest_product_prefers_lowest_cloud_then_chronological(self):
        p1 = _product("00000000-0000-0000-0000-000000000001", "S2A_MSIL2A_20250701_T19LCC.SAFE", "2025-07-01T14:47:51Z", 12.0)
        p2 = _product("00000000-0000-0000-0000-000000000002", "S2B_MSIL2A_20250704_T19LCC.SAFE", "2025-07-04T14:47:39Z", 0.0)
        p3 = _product("00000000-0000-0000-0000-000000000003", "S2C_MSIL2A_20250709_T19LCC.SAFE", "2025-07-09T14:47:51Z", 0.0)
        p_off = _product("00000000-0000-0000-0000-000000000004", "S2A_MSIL2A_20250702_T19LCC.SAFE", "2025-07-02T14:47:51Z", 0.0, online=False)
        best = select_clearest_product([p1, p3, p_off, p2])
        self.assertEqual(best["Id"], p2["Id"])
        top = select_top_products([p1, p3, p_off, p2], max_scenes=2)
        self.assertEqual([p["Id"] for p in top], [p2["Id"], p3["Id"]])

    def test_list_monthly_candidates_filters_range(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for ym in ("2015/09", "2015/10", "2025/12", "2026/01"):
                y, m = ym.split("/")
                item_path = root / f"satellite/copernicus/sentinel-2-l2a/{y}/{m}/{y}-{m}-01_{y}-{m}-28/items.json"
                item_path.parent.mkdir(parents=True)
                p = _product("00000000-0000-0000-0000-000000000001", f"S2A_MSIL2A_{y}{m}05_T19LCC.SAFE", f"{y}-{m}-05T14:47:51Z", 5.0)
                item_path.write_text(json.dumps({"products": [p]}))
            selected = list_monthly_candidates(root, "2015-10", "2025-12")
            self.assertEqual([ym for ym, _ in selected], ["2015-10", "2025-12"])

    def test_process_month_resumes_from_cached_clip_without_downloading(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "clips"
            clip_dir = out / "2025/07/S2B_MSIL2A_20250704_T19LCC.SAFE"
            clip_dir.mkdir(parents=True)
            (clip_dir / "bands.tif").write_bytes(b"tif")
            (clip_dir / "metadata.json").write_text(json.dumps({"scene_id": "ok", "valid_water_pixels": 10, "ndci_median": 0.2}))
            product = _product("00000000-0000-0000-0000-000000000002", "S2B_MSIL2A_20250704_T19LCC.SAFE", "2025-07-04T14:47:39Z", 0.0)
            client = Mock()
            summary, status = process_month("2025-07", product, Mock(output=Path(directory)), client, Mock(), out)
            self.assertEqual(status, "cached")
            self.assertEqual(summary["valid_water_pixels"], 10)
            client.download.assert_not_called()

    def test_process_month_downloads_extracts_and_cleans_temp_zip(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "clips"
            product = _product("00000000-0000-0000-0000-000000000002", "S2B_MSIL2A_20250704_T19LCC.SAFE", "2025-07-04T14:47:39Z", 0.0)
            context = Mock(output=Path(directory) / "raw", aoi={"type": "Polygon"})
            client = Mock()
            client.download.side_effect = lambda url, path, headers=None: Path(path).write_bytes(b"zip")
            auth = Mock()
            auth.headers.return_value = {"Authorization": "Bearer test"}
            fake_summary = {"scene_id": product["Name"], "datetime": "2025-07-04T14:47:39Z", "valid_water_pixels": 100, "ndci_median": 0.3, "outputs": {"bands": "b", "water_mask": "w", "scl": "s"}}
            fake_mod = Mock(validate_product=Mock(), DOWNLOAD="https://example.org/Products")
            with patch("gnn_platform.pipelines.monthly_clips_pipeline._load_satellite_module", return_value=fake_mod), \
                 patch("gnn_platform.pipelines.monthly_clips_pipeline.extract_safe_clip", return_value=fake_summary):
                summary, status = process_month("2025-07", product, context, client, auth, out)
            self.assertEqual(status, "downloaded_and_clipped")
            self.assertEqual(summary["valid_water_pixels"], 100)
            self.assertEqual(list((out / ".tmp").glob("*")), [])


if __name__ == "__main__":
    unittest.main()
