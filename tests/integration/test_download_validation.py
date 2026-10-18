# Integración local de archivos y transporte, sin credenciales ni red.

import importlib.util
import csv
from datetime import date, timedelta
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from gnn_platform.shared.http_client import HttpClient
from gnn_platform.shared.storage import RawStore
from tests.source_loader import load_source
from gnn_platform.shared.configuration import load_config

fetch_cds = load_source("data-ERA5-Land", "02_descarga").fetch_cds
validate_netcdf = load_source("data-ERA5-Land", "03_validacion").validate_netcdf
validate_tiff = load_source("data-satelital", "03_validacion").validate_tiff

AOI = {"type": "Polygon", "coordinates": [[[-70, -16], [-69, -16], [-69, -15], [-70, -15], [-70, -16]]]}


class TransportTests(unittest.TestCase):
    def test_truncated_stream_is_not_published(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.headers = {"Content-Length": "20"}
        response.iter_content.return_value = [b"only five"]
        client = HttpClient({"retries": 0, "backoff_seconds": 0,
                             "connect_timeout_seconds": 1, "read_timeout_seconds": 1})
        self.addCleanup(client.close)
        client.request = Mock(return_value=response)
        with tempfile.TemporaryDirectory() as directory:
            store = RawStore(Path(directory))
            with self.assertRaises(ValueError):
                store.obtain("test.tif", {}, lambda p: client.download("https://example.org/test", p))
            self.assertFalse((Path(directory) / "test.tif").exists())

    def test_signed_url_not_exposed_by_http_error(self):
        import requests
        client = HttpClient({"retries": 0, "backoff_seconds": 0,
                             "connect_timeout_seconds": 1, "read_timeout_seconds": 1})
        self.addCleanup(client.close)
        client.session.request = Mock(side_effect=requests.ConnectionError("URL https://host/?sig=SECRET"))
        with self.assertRaises(RuntimeError) as result:
            client.request("GET", "https://example.org/file?sig=SECRET")
        self.assertNotIn("SECRET", str(result.exception))


class SourcePipelineTests(unittest.TestCase):
    def test_independent_sources_stop_without_aoi(self):
        root = Path(__file__).resolve().parents[2]
        # El proceso de prueba usa configuración temporal, aunque el usuario ya tenga un AOI real.
        bootstrap = """
import runpy, sys
from pathlib import Path
import gnn_platform.shared.configuration as configuration
original = configuration.prepare_context
configuration.prepare_context = lambda **kwargs: original(Path(sys.argv[1]), **kwargs)
sys.path.insert(0, str(Path(sys.argv[2]).parent))
runpy.run_path(sys.argv[2], run_name="__main__")
"""
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            config.write_text(json.dumps({"dataset": "dataset.yaml"}))
            (config.parent / "dataset.yaml").write_text(json.dumps({"start_date": "2000-01-01",
                                                                  "end_date": "2025-12-31", "aoi_geojson": None}))
            for folder in ["data-satelital", "data-ERA5-Land", "data-open-meteo"]:
                source = root / "src" / folder / "00_pipeline.py"
                result = subprocess.run([sys.executable, "-c", bootstrap, str(config), str(source)],
                                        cwd="/tmp", capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("aoi_geojson", result.stderr)
                self.assertNotIn("ModuleNotFoundError", result.stderr)

    def test_cds_pipeline_passes_authenticated_client(self):
        pipeline = load_source("data-ERA5-Land", "00_pipeline")
        with tempfile.TemporaryDirectory() as directory:
            context = Mock(output=Path(directory))
            with patch.object(pipeline, "prepare_context", return_value=context), patch.object(
                    pipeline, "cds_client") as authentication, patch.object(pipeline, "run_cds") as download:
                pipeline.main()
                self.assertIs(download.call_args.args[1], authentication.return_value)

    def test_open_meteo_monthly_output_preserves_original_and_missing_values(self):
        processing = load_source("data-open-meteo", "03_procesamiento")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "raw/open-meteo/puno/2000-01-01_2000-01-31.json"
            source.parent.mkdir(parents=True)
            dates = [(date(2000, 1, 1) + timedelta(days=i)).isoformat() for i in range(31)]
            values = [1] * 30 + [None]
            source.write_text(json.dumps({"daily_units": {"precipitation_sum": "mm"},
                                          "daily": {"time": dates, "precipitation_sum": values}}))
            original = source.read_bytes()
            context = Mock(output=root / "raw")
            paths = processing.process_downloads([source], context)
            self.assertEqual(source.read_bytes(), original)
            with paths[0].open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["precipitation_sum_valid_days"], "30")
            self.assertEqual(row["precipitation_sum_monthly_sum"], "")
            self.assertEqual(processing.process_downloads([source], context), paths)


@unittest.skipUnless(importlib.util.find_spec("h5netcdf") and importlib.util.find_spec("xarray"), "Requiere extra cds")
class NetCDFTests(unittest.TestCase):
    def write_dataset(self, path):
        import numpy as np
        import xarray as xr
        variables = {key: (("valid_time", "latitude", "longitude"), np.ones((1, 11, 11)), {"units": unit})
                     for key, unit in {"t2m": "K", "tp": "m", "ssrd": "J m**-2", "u10": "m s**-1", "v10": "m s**-1"}.items()}
        ds = xr.Dataset(variables, coords={"valid_time": [np.datetime64("2000-01-01")],
                                          "latitude": np.linspace(-15, -16, 11),
                                          "longitude": np.linspace(-70, -69, 11)})
        ds.to_netcdf(path, engine="h5netcdf")

    def test_cds_acquisition_and_validated_resume(self):
        client = Mock()
        client.retrieve.side_effect = lambda dataset, request, path: self.write_dataset(path)
        with tempfile.TemporaryDirectory() as directory:
            store = RawStore(Path(directory))
            _, dataset, _ = load_config(Path("configs/config.yaml"))
            options = dataset["era5_land"]
            path = fetch_cds(store, AOI, "2000-01-01", "2000-01-31", options, client)
            fetch_cds(store, AOI, "2000-01-01", "2000-01-31", options, client)
            self.assertEqual(client.retrieve.call_count, 1)
            self.assertTrue(path.with_name(path.name + ".meta.json").is_file())
            with self.assertRaises(ValueError):
                validate_netcdf(path, 2000, ["02"], [-70, -16, -69, -15])
            with self.assertRaises(ValueError):
                validate_netcdf(path, 2000, ["01"], [-80, -16, -69, -15])

    def test_cds_zip_not_saved_as_netcdf(self):
        client = Mock()
        client.retrieve.side_effect = lambda dataset, request, path: Path(path).write_bytes(b"PK\x03\x04not-netcdf")
        with tempfile.TemporaryDirectory() as directory:
            store = RawStore(Path(directory))
            with self.assertRaises(ValueError):
                _, dataset, _ = load_config(Path("configs/config.yaml"))
                fetch_cds(store, AOI, "2000-01-01", "2000-01-31", dataset["era5_land"], client)
            self.assertFalse(list(Path(directory).rglob("*.nc")))


@unittest.skipUnless(importlib.util.find_spec("rasterio"), "Requiere extra satellite")
class RasterTests(unittest.TestCase):
    def test_tiff_requires_crs_and_decodable_data(self):
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quality.tif"
            with rasterio.open(path, "w", driver="GTiff", height=32, width=32, count=1,
                               dtype="uint16", crs="EPSG:32719", transform=from_origin(400000, 8250000, 30, 30)) as ds:
                ds.write(np.ones((1, 32, 32), dtype=np.uint16))
            validate_tiff(path)
            invalid = Path(directory) / "invalid.tif"
            invalid.write_text("<!DOCTYPE html>not a raster")
            with self.assertRaises(rasterio.errors.RasterioIOError):
                validate_tiff(invalid)


if __name__ == "__main__":
    unittest.main()
