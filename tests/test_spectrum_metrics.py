import unittest

import numpy as np

from Signal_Analysis.SignalAnalysis import get_error, get_error_components


class SpectrumMetricTests(unittest.TestCase):
    def test_exact_and_zero_frequency_reconstruction(self):
        self.assertEqual(get_error([.4, .6], [0, 1], [.4, .6], [0, 1]), 0)
        self.assertEqual(get_error([1], [0], [1], [0]), 0)

    def test_missing_weak_peak_has_small_explicit_penalty(self):
        scores = get_error_components([.999], [1], [.999, .001], [1, 2])
        self.assertAlmostEqual(scores["error_missing"], .001)
        self.assertAlmostEqual(scores["reconstruction_error"], .001)
        self.assertAlmostEqual(get_error([1], [1], [.999, .001], [1, 2]), .002)

    def test_extra_dc_peak_is_penalized(self):
        scores = get_error_components([1, .2], [1, 0], [1], [1])
        self.assertEqual(scores["error_omega"], 0)
        self.assertEqual(scores["error_c_k"], 0)
        self.assertAlmostEqual(scores["error_extra"], .2)
        self.assertAlmostEqual(scores["reconstruction_error"], .2)

    def test_duplicate_peaks_are_merged_before_matching(self):
        for weights in [[1, .2], [.2, 1]]:
            scores = get_error_components(weights, [1, 1], [1], [1])
            self.assertAlmostEqual(scores["reconstruction_error"], .2)
            self.assertEqual(scores["matched_peaks"], 1)
            self.assertEqual(scores["extra_peaks"], 0)

    def test_cosine_sign_pairs_and_zero_weight_peaks(self):
        self.assertEqual(get_error([.3, .7, 0], [-1, 1, 2], [1], [1]), 0)

    def test_recovered_peak_cannot_be_reused(self):
        scores = get_error_components([.5], [.55], [.5, .5], [.54, .56])
        self.assertEqual(scores["matched_peaks"], 1)
        self.assertEqual(scores["missing_peaks"], 1)
        self.assertAlmostEqual(scores["error_missing"], .5)
        self.assertAlmostEqual(scores["error_omega"], .5 * .01 / np.pi)

    def test_matching_can_leave_both_peaks_unmatched(self):
        scores = get_error_components([1], [2], [1], [0], frequency_scale=.1)
        self.assertEqual(scores["matched_peaks"], 0)
        self.assertEqual(scores["missing_peaks"], 1)
        self.assertEqual(scores["extra_peaks"], 1)
        self.assertEqual(scores["reconstruction_error"], 2)

    def test_empty_estimate_loses_all_reference_weight(self):
        scores = get_error_components([], [], [.4, .6], [0, 1])
        self.assertEqual(scores["reconstruction_error"], 1)
        self.assertEqual(scores["missing_peaks"], 2)

    def test_zero_reference_frequency_shift_is_finite(self):
        self.assertAlmostEqual(get_error([1], [.1], [1], [0], frequency_scale=2), .05)

    def test_scale_uses_sampling_interval(self):
        score = get_error([1], [.6], [1], [.5], frequency_scale=np.pi/.2)
        self.assertAlmostEqual(score, .1*.2/np.pi)

    def test_common_weight_rescaling_and_permutation_invariance(self):
        p, w = np.array([.2, .8]), np.array([.3, 1.2])
        q, v = np.array([.18, .7, .05]), np.array([.31, 1.25, 2.])
        expected = get_error(q, v, p, w)
        self.assertAlmostEqual(get_error(q[::-1], v[::-1], p[::-1], w[::-1]), expected)
        self.assertAlmostEqual(get_error(3*q, v, 3*p, w), expected)

    def test_assignment_agrees_with_exhaustive_partial_matching(self):
        rng = np.random.default_rng(35)
        w = np.array([.2, .8, 1.7])
        v = np.array([.3, 1.5])
        for scale in [.03, .5, np.pi]:
            p, q = rng.uniform(.1, 1, 3), rng.uniform(.1, 1, 2)
            total = p.sum()

            def brute_force(i, used):
                if i == len(p):
                    return sum(q[j] for j in range(len(q)) if j not in used) / total
                costs = [p[i]/total + brute_force(i+1, used)]
                for j in range(len(q)):
                    if j not in used:
                        pair = ((p[i]+q[j])/2 * abs(w[i]-v[j])/scale + abs(p[i]-q[j]))/total
                        costs.append(pair + brute_force(i+1, used | {j}))
                return min(costs)

            scores = get_error_components(q, v, p, w, frequency_scale=scale)
            self.assertAlmostEqual(scores["reconstruction_error"], brute_force(0, set()))
            self.assertAlmostEqual(scores["reconstruction_error"], sum(scores[k] for k in
                ["error_omega", "error_c_k", "error_missing", "error_extra"]))

    def test_invalid_inputs_are_rejected(self):
        for q, v, p, w in [([-.1], [1], [1], [1]), ([1j], [1], [1], [1]),
                            ([1], [np.nan], [1], [1]), ([1, 2], [1], [1], [1]),
                            ([1], [1], [], []), ([1], [1], [0], [1])]:
            with self.subTest(q=q, v=v, p=p, w=w), self.assertRaises(ValueError):
                get_error(q, v, p, w)
        for scale in [0, -1, np.inf, np.nan]:
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                get_error([1], [1], [1], [1], frequency_scale=scale)


if __name__ == "__main__":
    unittest.main()
