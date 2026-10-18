# Piloto reproducible con GeoTIFF temporales; no son observaciones del Titicaca.
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

from gnn_platform.preprocessing.monthly_pilot import load_pilot, run_best, run_median, run_medoid


class MonthlyPilotTests(unittest.TestCase):
    def fixture(self, root):
        profile = dict(driver='GTiff', height=2, width=2, crs='EPSG:32719',
                       transform=from_origin(400000, 8250000, 20, 20))
        with rasterio.open(root / 'water.tif', 'w', count=1, dtype='uint8', **profile) as ds:
            ds.write(np.ones((1, 2, 2), dtype='uint8'))
        scenes = []
        for index, value in enumerate([0.01, 0.02, 0.9]):
            name = f'scene{index}.tif'
            with rasterio.open(root / name, 'w', count=3, dtype='float32', nodata=np.nan, **profile) as ds:
                data = np.full((3, 2, 2), value, dtype='float32')
                data[:, 1, 1] = np.nan
                ds.write(data)
                ds.descriptions = ('B04', 'B05', 'B06')
            scenes.append({'id': f'acquisition{index}', 'datetime': f'2019-01-{index + 1:02d}T15:00:00Z', 'bands': name})
        manifest = root / 'manifest.json'
        manifest.write_text(json.dumps({'month': '2019-01', 'units': 'BOA reflectance',
                                        'water_mask': 'water.tif', 'scenes': scenes}))
        return manifest

    def test_outputs_provenance_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.fixture(root)
            pilot = load_pilot(manifest)
            for method in (run_best, run_median, run_medoid):
                summary = method(pilot, root / 'output')
                self.assertEqual(summary['valid_water_fraction'], .75)
                with rasterio.open(summary['outputs']['bands']) as ds:
                    self.assertEqual(ds.descriptions, ('B04', 'B05', 'B06'))
                    self.assertEqual(ds.crs.to_epsg(), 32719)
                    self.assertTrue(np.isnan(ds.read()[:, 1, 1]).all())
                meta = json.loads(Path(summary['outputs']['bands'] + '.meta.json').read_text())
                self.assertEqual(len(meta['request']['inputs']), 5)
                self.assertEqual(len(meta['request']['scenes']), 3)
                self.assertEqual(method(pilot, root / 'output'), summary)
            # Una modificación de entrada invalida la procedencia, sin sobrescribir salidas.
            document = json.loads(manifest.read_text())
            document['note'] = 'new input version'
            manifest.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, 'Conflicto'):
                run_medoid(load_pilot(manifest), root / 'output')

    def test_dn_and_out_of_month_dates_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = self.fixture(Path(directory))
            document = json.loads(manifest.read_text())
            document['units'] = 'DN'
            manifest.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, 'BOA'):
                load_pilot(manifest)
            document['units'] = 'BOA reflectance'
            document['scenes'][0]['datetime'] = '2019-02-01T00:00:00Z'
            manifest.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, 'mes UTC'):
                load_pilot(manifest)

    def test_same_instant_in_different_utc_notation_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = self.fixture(Path(directory))
            document = json.loads(manifest.read_text())
            document['scenes'][1]['datetime'] = '2019-01-01T15:00:00+00:00'
            manifest.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, 'misma adquisición'):
                load_pilot(manifest)

    def test_source_order_and_main_stays_local(self):
        from gnn_platform.pipelines import monthly_pilot_pipeline as pipeline
        with patch.object(pipeline, 'load_pilot') as load, patch.object(pipeline, 'run_best') as best, patch.object(
                pipeline, 'run_median') as median, patch.object(pipeline, 'run_medoid') as medoid:
            manager = unittest.mock.Mock()
            manager.attach_mock(best, 'best')
            manager.attach_mock(median, 'median')
            manager.attach_mock(medoid, 'medoid')
            pipeline.main()
            self.assertEqual([c[0] for c in manager.mock_calls], ['best', 'median', 'medoid'])
            self.assertIs(best.call_args.args[0], load.return_value)
