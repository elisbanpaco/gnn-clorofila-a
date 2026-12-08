# Pruebas unitarias del extractor SAFE a GeoTIFF 20 m (sin depender de archivos locales).
import io
import unittest
import zipfile

import numpy as np

from gnn_platform.preprocessing.safe_extractor import (
    BANDS_20M,
    erode_mask,
    locate_safe_rasters,
    read_safe_metadata,
)


def _xml_sample(quant="10000", with_offsets=True):
    offsets = "".join(f'<BOA_ADD_OFFSET band_id="{i}">-1000</BOA_ADD_OFFSET>' for i in range(13)) if with_offsets else ""
    return (
        "<Level-2A_User_Product>"
        "<PRODUCT_START_TIME>2025-07-04T14:47:39.024Z</PRODUCT_START_TIME>"
        f"<BOA_QUANTIFICATION_VALUE>{quant}</BOA_QUANTIFICATION_VALUE>"
        f"{offsets}</Level-2A_User_Product>"
    )


class SafeExtractorTests(unittest.TestCase):
    def test_read_safe_metadata_parses_collection1_offsets(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("S2B_TEST.SAFE/MTD_MSIL2A.xml", _xml_sample())
        buf.seek(0)
        with zipfile.ZipFile(buf) as zf:
            meta = read_safe_metadata(zf)
        self.assertEqual(meta["quantification"], 10000.0)
        self.assertEqual(meta["offsets"]["3"], -1000.0)
        self.assertEqual(meta["datetime"], "2025-07-04T14:47:39.024Z")

    def test_read_safe_metadata_rejects_missing_xml(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("S2B_TEST.SAFE/other.txt", "x")
        buf.seek(0)
        with zipfile.ZipFile(buf) as zf:
            with self.assertRaises(ValueError):
                read_safe_metadata(zf)

    def test_locate_safe_rasters_finds_all_bands_and_scl(self):
        names = [f"S2.SAFE/GRANULE/G/IMG_DATA/R20m/T19LCC_20250704_{b}_20m.jp2" for b in BANDS_20M if b != "B08"]
        names.append("S2.SAFE/GRANULE/G/IMG_DATA/R10m/T19LCC_20250704_B08_10m.jp2")
        names.append("S2.SAFE/GRANULE/G/IMG_DATA/R20m/T19LCC_20250704_SCL_20m.jp2")
        found = locate_safe_rasters(names)
        self.assertEqual(set(found.keys()), set(BANDS_20M) | {"SCL"})
        self.assertTrue(found["B08"].endswith("_B08_10m.jp2"))

    def test_locate_safe_rasters_rejects_missing_band(self):
        with self.assertRaises(ValueError):
            locate_safe_rasters(["S2.SAFE/GRANULE/G/IMG_DATA/R20m/T19LCC_20250704_SCL_20m.jp2"])

    def test_erode_mask_removes_border_pixels(self):
        mask = np.zeros((7, 7), dtype=bool)
        mask[1:6, 1:6] = True
        eroded1 = erode_mask(mask, 1)
        self.assertEqual(int(eroded1.sum()), 9)
        self.assertTrue(eroded1[2:5, 2:5].all())
        eroded2 = erode_mask(mask, 2)
        self.assertEqual(int(eroded2.sum()), 1)
        self.assertTrue(eroded2[3, 3])


if __name__ == "__main__":
    unittest.main()
