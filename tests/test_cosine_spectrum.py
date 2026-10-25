import unittest

import numpy as np
from numpy.testing import assert_allclose

from Signal_Analysis.SignalAnalysis import group_cosine_spectrum


class CosineSpectrumTests(unittest.TestCase):
    def test_opposite_signs_degeneracies_and_zero_keep_the_same_signal(self):
        energies = np.array([-1., 1., 1., -2., 2., 0., 0.])
        weights = np.array([.1, .2, .05, .15, .1, .3, .1])
        frequencies, grouped = group_cosine_spectrum(energies, weights)
        assert_allclose(frequencies, [0, 1, 2], rtol=0, atol=1e-15)
        assert_allclose(grouped, [.4, .35, .25], rtol=0, atol=1e-15)
        times = np.linspace(-50, 50, 301)
        assert_allclose(np.cos(np.outer(times, frequencies)) @ grouped,
                        np.cos(np.outer(times, energies)) @ weights, rtol=0, atol=1e-13)

    def test_nearby_distinct_and_weak_lines_are_retained(self):
        frequencies, weights = group_cosine_spectrum(
            [-.07, .075, .35], [.7499, .25, .0001])
        assert_allclose(frequencies, [.07, .075, .35], rtol=0, atol=1e-15)
        assert_allclose(weights, [.7499, .25, .0001], rtol=0, atol=1e-15)

    def test_numerical_degeneracy_uses_weighted_mean_without_chaining(self):
        frequencies, weights = group_cosine_spectrum(
            [1, -1.000000006, 1.000000012], [.2, .3, .5], atol=1e-8)
        assert_allclose(frequencies, [1.0000000036, 1.000000012], rtol=0, atol=1e-15)
        assert_allclose(weights, [.5, .5], rtol=0, atol=1e-15)

    def test_zero_weight_modes_are_omitted_without_rescaling(self):
        frequencies, weights = group_cosine_spectrum([1, -2, 2], [0, .2, .3])
        assert_allclose(frequencies, [2])
        assert_allclose(weights, [.5])

    def test_invalid_inputs_are_rejected(self):
        for energies, weights in [([1, 2], [.5 + .4j, .5 - .4j]),
                                  ([1, 2], [-.2, 1.2]), ([1, 2], [.5]),
                                  ([1, np.nan], [.5, .5])]:
            with self.subTest(energies=energies, weights=weights), self.assertRaises(ValueError):
                group_cosine_spectrum(energies, weights)


if __name__ == "__main__":
    unittest.main()
