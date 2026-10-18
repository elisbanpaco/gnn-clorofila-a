# Regresiones científicas y de integridad, sin consultar servicios externos.

from datetime import date, timedelta
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from gnn_platform.shared.storage import RawStore
from gnn_platform.shared.validation import safe_name, validate_aoi, validate_dates, validate_points
from gnn_platform.shared.configuration import load_config
from tests.source_loader import load_source

satellite = load_source("data-satelital", "02_descarga")
quality = load_source("data-satelital", "04_preprocesamiento")
weather_validation = load_source("data-open-meteo", "02_validacion")
cds_request = load_source("data-ERA5-Land", "02_descarga").cds_request
fetch_weather = load_source("data-open-meteo", "01_descarga").fetch_weather
monthly_weather = load_source("data-open-meteo", "03_procesamiento").monthly_weather
search_products = satellite.search_products
satellite_intervals = satellite.satellite_intervals
landsat_valid_mask = quality.landsat_valid_mask
normalized_difference = quality.normalized_difference
scale_reflectance = quality.scale_reflectance
sentinel_valid_mask = quality.sentinel_valid_mask
UNITS = weather_validation.UNITS
validate_weather = weather_validation.validate_weather


AOI = {"type": "Polygon", "coordinates": [[[-70, -16], [-69, -16], [-69, -15], [-70, -15], [-70, -16]]]}


def weather(start="2000-02-01", end="2000-02-29"):
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    dates = [(first + timedelta(days=i)).isoformat() for i in range((last-first).days+1)]
    return {"utc_offset_seconds": 0, "daily_units": UNITS.copy(),
            "daily": {"time": dates, **{key: [1.0] * len(dates) for key in UNITS}}}


class ValidationTests(unittest.TestCase):
    def test_invalid_ranges(self):
        for first, last in [("1999-01-01", "2000-01-01"), ("2025-01-01", "2026-01-01"), ("2020-02-01", "2020-01-01")]:
            with self.assertRaises(ValueError):
                validate_dates(first, last)

    def test_aoi_and_points(self):
        self.assertEqual(validate_aoi({"type": "Feature", "geometry": AOI}), AOI)
        point = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"id": "puno"},
                 "geometry": {"type": "Point", "coordinates": [-69.5, -15.5]}}]}
        self.assertEqual(validate_points(point, AOI)[0]["longitude"], -69.5)
        point["features"][0]["geometry"]["coordinates"] = [-80, -10]
        with self.assertRaises(ValueError):
            validate_points(point, AOI)

    def test_self_intersecting_polygon(self):
        with self.assertRaises(ValueError):
            validate_aoi({"type": "Polygon", "coordinates": [[[0, 0], [1, 1], [0, 1], [1, 0], [0, 0]]]})

    def test_safe_ids(self):
        for value in ["../secret", "", None, "a/b"]:
            with self.assertRaises(ValueError):
                safe_name(value)

    def test_leap_year_and_missing_day(self):
        payload = weather()
        validate_weather(payload, "2000-02-01", "2000-02-29", list(UNITS))
        payload["daily"]["time"].pop()
        with self.assertRaises(ValueError):
            validate_weather(payload, "2000-02-01", "2000-02-29", list(UNITS))

    def test_units_and_nulls(self):
        payload = weather()
        payload["daily"]["precipitation_sum"][0] = None
        validate_weather(payload, "2000-02-01", "2000-02-29", list(UNITS))
        payload["daily_units"]["wind_speed_10m_mean"] = "km/h"
        with self.assertRaises(ValueError):
            validate_weather(payload, "2000-02-01", "2000-02-29", list(UNITS))

    def test_invalid_weather_value(self):
        for value in [-1, float("nan"), True]:
            payload = weather()
            payload["daily"]["precipitation_sum"][0] = value
            with self.assertRaises(ValueError):
                validate_weather(payload, "2000-02-01", "2000-02-29", list(UNITS))


class ScienceTests(unittest.TestCase):
    def test_monthly_sum_never_hides_missing_precipitation(self):
        payload = weather()
        row = monthly_weather(payload)[0]
        self.assertEqual(row["precipitation_sum_monthly_sum"], 29)
        payload["daily"]["precipitation_sum"][3] = None
        row = monthly_weather(payload)[0]
        self.assertIsNone(row["precipitation_sum_monthly_sum"])
        self.assertEqual(row["precipitation_sum_valid_days"], 28)

    def test_partial_month_is_not_complete(self):
        self.assertIsNone(monthly_weather(weather("2000-02-02", "2000-02-29"))[0]["temperature_2m_mean_monthly_mean"])

    def test_landsat_cloud_and_slc_gap(self):
        qa = np.array([0, 1, 1 << 3, 1 << 4, 1 << 5, 1 << 7], dtype=np.uint16)
        mask = landsat_valid_mask(qa, np.zeros(6, dtype=np.uint16), "landsat-7")
        np.testing.assert_array_equal(mask, [True, False, False, False, False, True])
        self.assertFalse(landsat_valid_mask(np.array([0], dtype=np.uint16), np.array([512], dtype=np.uint16), "landsat-7")[0])

    def test_cirrus_bit_depends_on_sensor(self):
        qa, sat = np.array([4], dtype=np.uint16), np.array([0], dtype=np.uint16)
        self.assertTrue(landsat_valid_mask(qa, sat, "landsat-7")[0])
        self.assertFalse(landsat_valid_mask(qa, sat, "landsat-8")[0])

    def test_scl_is_not_fractional_quality(self):
        np.testing.assert_array_equal(sentinel_valid_mask(np.arange(12, dtype=np.uint8)),
                                      [False, False, False, False, True, True, True, False, False, False, False, False])
        with self.assertRaises(ValueError):
            sentinel_valid_mask(np.array([0.1, 0.5, 1.0]))

    def test_landsat_offset_and_nodata(self):
        result = scale_reflectance(np.array([10000, 0, 10000]), [True, True, False],
                                   scale=0.0000275, offset=-0.2, nodata=0)
        self.assertAlmostEqual(result[0], .075)
        self.assertTrue(np.isnan(result[1:]).all())

    def test_zero_denominator_stays_missing(self):
        self.assertTrue(np.isnan(normalized_difference([0], [0])[0]))
        self.assertAlmostEqual(normalized_difference([3], [1])[0], .5)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.store = RawStore(self.root)

    def test_resume_verifies_content_and_request(self):
        writer = Mock(side_effect=lambda p: p.write_bytes(b"data"))
        path = self.store.obtain("file.json", {"v": 1}, writer)
        self.store.obtain("file.json", {"v": 1}, writer)
        self.assertEqual(writer.call_count, 1)
        with self.assertRaises(ValueError):
            self.store.obtain("file.json", {"v": 2}, writer)
        path.write_bytes(b"fake")
        with self.assertRaises(ValueError):
            self.store.obtain("file.json", {"v": 1}, writer)

    def test_invalid_download_not_published(self):
        with self.assertRaises(ValueError):
            self.store.obtain("bad.tif", {}, lambda p: p.write_bytes(b"not a tiff"),
                              lambda p: (_ for _ in ()).throw(ValueError("bad")))
        self.assertFalse((self.root / "bad.tif").exists())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_orphan_file_rejected(self):
        (self.root / "orphan").write_text("data")
        with self.assertRaises(ValueError):
            self.store.obtain("orphan", {}, Mock())

    def test_no_path_traversal(self):
        with self.assertRaises(ValueError):
            self.store.obtain("../escape", {}, Mock())

    def test_weather_request_pins_units_model_and_keeps_original(self):
        client = Mock()
        client.json.return_value = weather()
        options = {"model": "era5", "daily_variables": list(UNITS)}
        path = fetch_weather(client, self.store, {"id": "puno", "latitude": -15.8, "longitude": -70},
                             "2000-02-01", "2000-02-29", options)
        params = client.json.call_args.kwargs["params"]
        self.assertEqual(params["models"], "era5")
        self.assertEqual(params["wind_speed_unit"], "ms")
        self.assertEqual(json.loads(path.read_text()), weather())


def item(identifier, timestamp="2015-07-04T10:00:00Z"):
    return {"Id": f"00000000-0000-0000-0000-{identifier:012d}",
            "Name": f"S2A_MSIL2A_{identifier}.SAFE", "ContentDate": {"Start": timestamp}}


class CatalogTests(unittest.TestCase):
    def test_pagination_deduplication(self):
        client = Mock()
        next_url = satellite.CATALOG + '?$skip=1000'
        client.json.side_effect = [
            {'value': [item(1)], '@odata.nextLink': next_url},
            {'value': [item(1), item(2)]}]
        result = search_products(client, AOI, '2015-07-01', '2015-07-31', 100, 10)
        self.assertEqual(len(result['products']), 2)
        self.assertEqual(result['scene_count_by_month']['2015-07'], 2)
        query = client.json.call_args_list[0].kwargs['params']['$filter']
        self.assertIn('2015-08-01T00:00:00Z', query)
        self.assertIn('S2MSI2A', query)
        self.assertEqual(client.json.call_args.args[1], next_url)

    def test_scene_limit_does_not_silently_truncate(self):
        client = Mock()
        client.json.return_value = {'value': [item(1), item(2)]}
        with self.assertRaises(ValueError):
            search_products(client, AOI, '2015-07-01', '2015-07-31', 100, 1)

    def test_out_of_period_scene_rejected(self):
        client = Mock()
        client.json.return_value = {'value': [item(1, '2020-01-01T00:00:00Z')]}
        with self.assertRaises(ValueError):
            search_products(client, AOI, '2015-07-01', '2015-07-31', 100, 10)

    def test_external_pagination_rejected(self):
        client = Mock()
        client.json.return_value = {'value': [], '@odata.nextLink': 'https://example.org/next'}
        with self.assertRaises(ValueError):
            search_products(client, AOI, '2015-07-01', '2015-07-31', 100, 10)


class CopernicusTests(unittest.TestCase):
    def test_token_reused_and_renewed_without_changing_session_headers(self):
        auth_module = load_source('data-satelital', '01_autenticacion')
        client = Mock()
        client.json.return_value = {'access_token': 'test-token', 'expires_in': 600}
        with patch.object(auth_module, 'load_dotenv'), patch.dict('os.environ', {'COP_USER': 'test', 'COP_PASS': 'test'}):
            auth = auth_module.CopernicusAuth(client)
            self.assertEqual(auth.headers()['Authorization'], 'Bearer test-token')
            auth.headers()
            self.assertEqual(client.json.call_count, 1)
            auth.expires_at = 0
            auth.headers()
            self.assertEqual(client.json.call_count, 2)

    def test_zip_validation_rejects_missing_metadata_and_corruption(self):
        from zipfile import ZipFile
        validator = load_source('data-satelital', '03_validacion').validate_product
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'product.zip'
            with ZipFile(path, 'w') as archive:
                archive.writestr('S2.SAFE/MTD_MSIL2A.xml', '<xml/>')
                archive.writestr('S2.SAFE/GRANULE/band.jp2', b'test')
            validator(path, {'Name': 'S2.SAFE'})
            with ZipFile(path, 'w') as archive:
                archive.writestr('error.txt', 'error')
            with self.assertRaises(ValueError):
                validator(path, {'Name': 'S2.SAFE'})


    def test_download_uses_token_and_resumes_without_authenticating(self):
        from zipfile import ZipFile
        _, dataset, _ = load_config(Path('configs/config.yaml'))
        dataset['satellite'] = {**dataset['satellite'], 'start_date': '2015-07-01', 'end_date': '2015-07-31'}
        context = Mock(dataset=dataset, aoi=AOI, max_items=100, max_scenes=1)
        product = item(1)
        client = Mock()
        def write_zip(url, path, **kwargs):
            with ZipFile(path, 'w') as archive:
                root = product['Name'] + '/'
                archive.writestr(root + 'MTD_MSIL2A.xml', '<xml/>')
                archive.writestr(root + 'GRANULE/band.jp2', b'test')
        client.download.side_effect = write_zip
        with tempfile.TemporaryDirectory() as directory:
            store = RawStore(Path(directory))
            request = satellite.catalog_request('sentinel-2-l2a', AOI, '2015-07-01', '2015-07-31', dataset['satellite'], 100)
            store.obtain(satellite.catalog_relative_path('sentinel-2-l2a', '2015-07-01', '2015-07-31'), request,
                         lambda p: p.write_text(json.dumps({'products': [product]})))
            with patch.object(satellite, 'CopernicusAuth') as auth:
                auth.return_value.headers.return_value = {'Authorization': 'Bearer test-secret'}
                paths = satellite.run_assets(context, client, store)
                self.assertEqual(client.download.call_args.kwargs['headers']['Authorization'], 'Bearer test-secret')
                auth.return_value.headers.reset_mock()
                self.assertEqual(satellite.run_assets(context, client, store), paths)
                auth.return_value.headers.assert_not_called()
                self.assertEqual(client.download.call_count, 1)
                meta = Path(paths[0] + '.meta.json').read_text()
                self.assertNotIn('test-secret', meta)

    def test_product_limit_stops_before_authentication(self):
        _, dataset, _ = load_config(Path('configs/config.yaml'))
        dataset['satellite'] = {**dataset['satellite'], 'start_date': '2015-07-01', 'end_date': '2015-07-31'}
        context = Mock(dataset=dataset, aoi=AOI, max_items=100, max_scenes=1)
        with tempfile.TemporaryDirectory() as directory:
            store = RawStore(Path(directory))
            request = satellite.catalog_request('sentinel-2-l2a', AOI, '2015-07-01', '2015-07-31', dataset['satellite'], 100)
            store.obtain(satellite.catalog_relative_path('sentinel-2-l2a', '2015-07-01', '2015-07-31'), request,
                         lambda p: p.write_text(json.dumps({'products': [item(1), item(2)]})))
            with patch.object(satellite, 'CopernicusAuth') as auth:
                with self.assertRaisesRegex(ValueError, 'max_download_scenes'):
                    satellite.run_assets(context, Mock(), store)
                auth.assert_not_called()


class PipelineTests(unittest.TestCase):
    def test_full_period_and_sensor_availability(self):
        _, dataset, _ = load_config(Path("configs/config.yaml"))
        intervals = list(satellite_intervals(dataset))
        self.assertEqual(len(intervals), 135)
        self.assertEqual({j['collection'] for j in intervals}, {'sentinel-2-l2a'})
        self.assertEqual(intervals[0]['start'], '2015-07-01')
        self.assertEqual(intervals[-1]['end'], '2026-09-30')
        self.assertEqual(dataset['start_date'], '2000-01-01')
        self.assertEqual(dataset['end_date'], '2025-12-31')

    def test_missing_aoi_stops_before_network(self):
        pipeline = load_source("data-satelital", "00_pipeline")
        config, dataset, base = load_config(Path("configs/config.yaml"))
        dataset = {**dataset, "aoi_geojson": None}
        with patch("gnn_platform.shared.configuration.load_config", return_value=(config, dataset, base)), patch.object(
                pipeline, "HttpClient") as client:
            with self.assertRaisesRegex(ValueError, "aoi_geojson"):
                pipeline.main()
            client.assert_not_called()

    def test_cds_coordinate_order(self):
        _, dataset, _ = load_config(Path("configs/config.yaml"))
        request = cds_request(AOI, 2000, ["01"], dataset["era5_land"])
        self.assertEqual(request["area"], [-15, -70, -16, -69])
        self.assertEqual(request["download_format"], "unarchived")

    def test_source_pipelines_run_in_order(self):
        from gnn_platform.pipelines import acquire_data_pipeline as pipeline
        with patch.object(pipeline, "run_step") as run_step:
            pipeline.main()
        self.assertEqual([call.args[0].parent.name for call in run_step.call_args_list],
                         ["data-satelital", "data-ERA5-Land", "data-open-meteo"])

    def test_subprocess_uses_same_python_and_stops_on_error(self):
        import sys
        from gnn_platform.pipelines import acquire_data_pipeline as pipeline
        path = pipeline.SRC / "data-satelital/00_pipeline.py"
        with patch.object(pipeline.subprocess, "run") as run:
            pipeline.run_step(path)
        run.assert_called_once_with([sys.executable, str(path)], cwd=pipeline.SRC.parent, check=True)

    def test_missing_catalog_does_not_trigger_search(self):
        run_assets = satellite.run_assets
        _, dataset, _ = load_config(Path("configs/config.yaml"))
        context = Mock(dataset=dataset, aoi=AOI, start="2000-01-01", end="2000-01-31", max_items=10000)
        with tempfile.TemporaryDirectory() as directory:
            client = Mock()
            with self.assertRaisesRegex(ValueError, "Falta el catálogo"):
                run_assets(context, client, RawStore(Path(directory)))
            client.json.assert_not_called()
            self.assertFalse(list(Path(directory).iterdir()))

    def test_failure_stops_remaining_sources(self):
        import subprocess
        from gnn_platform.pipelines import acquire_data_pipeline as pipeline
        with patch.object(pipeline.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "source")) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                pipeline.main()
            self.assertEqual(run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
