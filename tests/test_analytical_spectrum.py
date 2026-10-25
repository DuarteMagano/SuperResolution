import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cvxpy as cp
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from Signal_Analysis.AnalyticalSpectrum import (
    SpectrumEstimate, anm_lambda, compare_spectra, recover_dft,
    recover_noiseless_anm, window_study,
)
from Signal_Analysis.SignalAnalysis import get_error


def probability(time, frequencies, weights):
    return .5 * (1 + np.cos(np.outer(time, frequencies)) @ weights)


class AnalyticalSpectrumTests(unittest.TestCase):
    def test_short_window_notebook_cell_refreshes_cached_metric_functions(self):
        import Signal_Analysis.AnalyticalSpectrum as analytical_spectrum
        import Signal_Analysis.SignalAnalysis as signal_analysis

        notebook = json.loads((Path(__file__).resolve().parents[1]
                               / "report_Heisenberg.ipynb").read_text())
        source = next("".join(cell["source"]) for cell in notebook["cells"]
                      if cell["cell_type"] == "code"
                      and "short_rows, short_estimates =" in "".join(cell["source"]))
        # Simulate a kernel that imported the previous metric before file edits.
        stale = Mock(side_effect=AssertionError("cached function used"))
        plot = Mock()
        plot.subplots.return_value = Mock(), Mock()
        with tempfile.TemporaryDirectory() as directory:
            namespace = dict(np=np, pd=pd, plt=plot, window_study=stale,
                             cosine_frequencies=np.array([.4]), c=np.array([1.]),
                             T=1., short_half_windows=np.array([3, 4]),
                             rank_rtol=1e-11, dft_peak_rtol=1e-6,
                             error_target=.1, analysis_dir=Path(directory))
            with patch.object(analytical_spectrum, "window_study", stale), \
                 patch.object(analytical_spectrum, "compare_spectra", stale), \
                 patch.object(signal_analysis, "get_error_components", stale):
                exec(compile(source, "short_window_notebook_cell", "exec"), namespace)
            results = namespace["short_results"]
            self.assertEqual(len(results), 4)
            self.assertTrue(np.isfinite(results["reconstruction_error"]).all())
            assert_allclose(results["reconstruction_error"],
                            results["error_omega"] + results["error_c_k"]
                            + results["error_unmatched"])
            self.assertTrue((Path(directory) / "short_window_errors.csv").exists())
        stale.assert_not_called()

    def test_single_line_with_nonunit_period(self):
        time = .7 * np.arange(-3, 4)
        result = recover_noiseless_anm(time, probability(time, [.61], [1]))
        assert_allclose(result.frequencies, [.61], atol=1e-10, rtol=0)
        assert_allclose(result.weights, [1], atol=1e-10, rtol=0)

    def test_close_and_weak_lines_without_true_order(self):
        time = np.arange(-40, 41)
        frequencies = [.13, .54, .56, 1.23]
        weights = [.0004, .748, .25, .0016]
        result = recover_noiseless_anm(time, probability(time, frequencies, weights))
        assert_allclose(result.frequencies, frequencies, atol=1e-8, rtol=0)
        assert_allclose(result.weights, weights, atol=1e-8, rtol=0)
        self.assertEqual(result.rank, 8)

    def test_full_rank_short_window_is_unresolved(self):
        time = np.arange(-2, 3)
        result = recover_noiseless_anm(time, probability(time, [.4, 1.2], [.3, .7]))
        self.assertEqual(result.frequencies.size, 0)
        self.assertIn("unresolved", result.status)

    def test_zero_and_nyquist_lines(self):
        time = np.arange(-8, 9)
        frequencies = [0, .8, np.pi]
        weights = [.2, .3, .5]
        result = recover_noiseless_anm(time, probability(time, frequencies, weights))
        assert_allclose(result.frequencies, frequencies, atol=1e-9, rtol=0)
        assert_allclose(result.weights, weights, atol=1e-9, rtol=0)

    def test_nonpositive_or_asymmetric_data_are_rejected(self):
        time = np.arange(-4, 5)
        bad = probability(time, [.5], [1])
        bad[0] += .02
        with self.assertRaises(ValueError):
            recover_noiseless_anm(time, bad)
        with self.assertRaises(ValueError):
            recover_noiseless_anm(time, probability(time, [.5, 1.5], [1.5, -.5]))

    def test_dft_recovers_native_grid_lines_and_weights(self):
        time = .3 * np.arange(-20, 21)
        frequencies = 2 * np.pi * np.array([3, 8]) / (time.size * .3)
        result = recover_dft(time, probability(time, frequencies, [.25, .75]))
        assert_allclose(result.frequencies, frequencies, atol=1e-10, rtol=0)
        assert_allclose(result.weights, [.25, .75], atol=1e-10, rtol=0)

    def test_one_peak_cannot_match_two_true_lines(self):
        result = SpectrumEstimate(np.array([.55]), np.array([1.]), "test", 0)
        scores = compare_spectra(result, [.54, .56], [.75, .25])
        self.assertFalse(scores["all_lines_below_target"])
        self.assertEqual(scores["missing_lines"], 1)
        self.assertGreaterEqual(scores["frequency_error"], .25)

    def test_notebook_metric_uses_shared_get_error(self):
        rng = np.random.default_rng(23)
        truth, weights = np.array([.2, .6, 1.4]), np.array([.1, .65, .25])
        for n_peaks in [1, 2, 3, 5]:
            result = SpectrumEstimate(rng.uniform(.05, 2, n_peaks),
                                      rng.uniform(.01, .5, n_peaks), "test", 0)
            scores = compare_spectra(result, truth, weights)
            expected = get_error(result.weights, result.frequencies, weights, truth)
            self.assertAlmostEqual(scores["reconstruction_error"], expected, places=14)
            self.assertAlmostEqual(scores["reconstruction_error"],
                                   scores["error_omega"] + scores["error_c_k"]
                                   + scores["error_missing"] + scores["error_extra"])

    def test_extra_peak_penalty_scales_with_its_weight(self):
        result = SpectrumEstimate(np.array([.5, 1.5]), np.array([1., .2]), "test", 0)
        scores = compare_spectra(result, [.5], [1.])
        self.assertEqual(scores["error_omega"], 0)
        self.assertEqual(scores["error_c_k"], 0)
        self.assertAlmostEqual(scores["error_extra"], .2)

    def test_missing_all_peaks_has_finite_penalty(self):
        result = SpectrumEstimate(np.array([]), np.array([]), "unresolved", 1)
        scores = compare_spectra(result, [.5], [1.])
        self.assertEqual(scores["reconstruction_error"], 1)
        self.assertFalse(scores["metric_below_target"])

    def test_aggregate_metric_and_all_lines_criterion_are_separate(self):
        result = SpectrumEstimate(np.array([.5]), np.array([.999]), "test", 0)
        scores = compare_spectra(result, [.5, 1.], [.999, .001])
        self.assertTrue(scores["metric_below_target"])
        self.assertFalse(scores["all_lines_below_target"])

    def test_zero_frequency_reference_has_defined_limit(self):
        correct = SpectrumEstimate(np.array([0.]), np.array([1.]), "test", 0)
        incorrect = SpectrumEstimate(np.array([.5]), np.array([1.]), "test", 0)
        self.assertEqual(compare_spectra(correct, [0.], [1.])["reconstruction_error"], 0)
        self.assertAlmostEqual(compare_spectra(incorrect, [0.], [1.])["reconstruction_error"], .5/np.pi)

    def test_lambda_rule_is_zero_without_noise_and_scales_with_sigma(self):
        self.assertEqual(anm_lambda(3), 0)
        self.assertAlmostEqual(anm_lambda(81, .02), 2 * anm_lambda(81, .01))
        self.assertGreater(anm_lambda(81, .01), anm_lambda(41, .01))

    def test_positive_moment_solution_agrees_with_atomic_norm_sdp(self):
        # Independent standard atomic-norm SDP (unnormalized complex atoms).
        # The center observation bounds the norm from below; a positive measure
        # attains it. This verifies the specialized branch against the full SDP.
        time = np.arange(-4, 5)
        prob = probability(time, [.4, 1.1], [.3, .7])
        y = prob - .5
        n = len(y)
        matrix = cp.Variable((n, n), hermitian=True)
        scalar = cp.Variable()
        constraints = [matrix[1:, 1:] == matrix[:-1, :-1]]
        constraints += [cp.bmat([[matrix, y[:, None]], [y[None, :], cp.reshape(scalar, (1, 1), order="C")]]) >> 0]
        problem = cp.Problem(cp.Minimize(cp.real(cp.trace(matrix)) / (2*n) + scalar/2), constraints)
        problem.solve(solver=cp.SCS, eps=1e-8, max_iters=100000)
        self.assertEqual(problem.status, "optimal")
        self.assertAlmostEqual(problem.value, .5, places=6)
        result = recover_noiseless_anm(time, prob)
        self.assertAlmostEqual(result.weights.sum()/2, problem.value, places=6)
        self.assertLess(result.relative_residual, 1e-8)


if __name__ == "__main__":
    unittest.main()
