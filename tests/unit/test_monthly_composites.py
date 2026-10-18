# Propiedades científicas del compuesto mensual, sin datos remotos.
import unittest

import numpy as np

from gnn_platform.preprocessing.monthly_composites import (
    prepare_stack, best_acquisition, median_composite, medoid_composite, summarize_composite,
)


class MonthlyCompositeTests(unittest.TestCase):
    def prepare(self, spectra):
        return prepare_stack(np.asarray(spectra, dtype=float)[:, :, None, None], np.ones((1, 1), dtype=bool))

    def test_medoid_keeps_one_observed_spectrum(self):
        values, valid, count = self.prepare([[1, 9], [4, 4], [9, 1]])
        result, source = medoid_composite(values, valid)
        np.testing.assert_array_equal(result[:, 0, 0], [4, 4])
        self.assertEqual(source[0, 0], 1)
        np.testing.assert_array_equal(result[:, 0, 0], values[source[0, 0], :, 0, 0])

    def test_median_can_make_an_unobserved_spectrum(self):
        values, valid, _ = self.prepare([[1, 8], [4, 1], [9, 4]])
        result, source = median_composite(values, valid)
        np.testing.assert_array_equal(result[:, 0, 0], [4, 4])
        self.assertEqual(source[0, 0], -2)
        self.assertFalse(any(np.array_equal(result[:, 0, 0], v[:, 0, 0]) for v in values))

    def test_partial_band_invalidates_entire_observation(self):
        values, valid, count = self.prepare([[1, np.nan], [2, 3]])
        self.assertTrue(np.isnan(values[0]).all())
        self.assertEqual(count[0, 0], 1)
        for method in (best_acquisition, median_composite, medoid_composite):
            result, source = method(values, valid)
            np.testing.assert_array_equal(result[:, 0, 0], [2, 3])
            self.assertEqual(source[0, 0], 1)

    def test_missing_water_pixel_stays_missing(self):
        values, valid, count = self.prepare([[np.nan, np.nan], [np.nan, np.nan]])
        for method in (best_acquisition, median_composite, medoid_composite):
            result, source = method(values, valid)
            self.assertTrue(np.isnan(result).all())
            self.assertEqual(source[0, 0], -1)
            summary = summarize_composite(result, source, count, [[True]])
            self.assertEqual(summary['valid_water_fraction'], 0)
            self.assertEqual(summary['pixels_without_observations'], 1)

    def test_two_observations_tie_prefers_better_scene_coverage(self):
        values = np.array([[[[1, np.nan]]], [[[3, 4]]]], dtype=float)
        values, valid, _ = prepare_stack(values, [[True, True]])
        result, source = medoid_composite(values, valid)
        np.testing.assert_array_equal(source, [[1, 1]])
        np.testing.assert_array_equal(result, [[[3, 4]]])

    def test_exact_tie_prefers_first_chronological_observation(self):
        values, valid, _ = self.prepare([[1, 2], [3, 4]])
        _, source = medoid_composite(values, valid)
        self.assertEqual(source[0, 0], 0)

    def test_best_scene_does_not_fill_its_gaps_from_other_dates(self):
        data = np.array([[[[1, 2, np.nan]]], [[[np.nan, np.nan, 3]]]])
        values, valid, count = prepare_stack(data, [[True, True, True]])
        result, source = best_acquisition(values, valid)
        self.assertTrue(np.isnan(result[0, 0, 2]))
        self.assertEqual(source[0, 2], -1)
        self.assertEqual(count[0, 2], 1)

    def test_land_is_excluded_without_discarding_negative_reflectance(self):
        data = np.array([[[[-0.01, 999]]]])
        values, valid, count = prepare_stack(data, [[True, False]])
        self.assertEqual(values[0, 0, 0, 0], -0.01)
        self.assertTrue(np.isnan(values[0, 0, 0, 1]))
        self.assertEqual(count[0, 1], 0)

    def test_medoid_matches_direct_pairwise_definition(self):
        rng = np.random.default_rng(42)
        data = rng.random((5, 3, 2, 3))
        data[0, :, 0, 0] = np.nan
        values, valid, _ = prepare_stack(data, np.ones((2, 3), dtype=bool))
        result, source = medoid_composite(values, valid)
        for row in range(2):
            for col in range(3):
                candidates = np.flatnonzero(valid[:, row, col])
                spectra = values[candidates, :, row, col]
                score = np.linalg.norm(spectra[:, None] - spectra[None, :], axis=2).sum(axis=1)
                expected = candidates[score.argmin()]
                self.assertEqual(source[row, col], expected)
                np.testing.assert_array_equal(result[:, row, col], values[expected, :, row, col])

    def test_bad_shapes_and_empty_water_are_rejected(self):
        with self.assertRaises(ValueError):
            prepare_stack(np.zeros((2, 2, 2)), np.ones((2, 2)))
        with self.assertRaises(ValueError):
            prepare_stack(np.zeros((2, 2, 2, 2)), np.zeros((2, 2)))
