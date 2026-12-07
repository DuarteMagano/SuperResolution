import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from Signal_Analysis.AnalyticalSpectrum import (
    SpectrumEstimate, anm_lambda, compare_spectra, recover_dft,
    estimate_from_anm_support, window_study,
)
from Signal_Analysis.SignalAnalysis import Atomic_Norm_Minimization, get_error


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
                             anm_lam=0.0, anm_num_nu=501, rank_rtol=1e-6,
                             solver_eps=1e-8, max_iters=30000,
                             refinement_max_shift_bins=1., refinement_tol=1e-12,
                             refinement_max_nfev=300,
                             signal_analysis=signal_analysis, analytical_spectrum=analytical_spectrum,
                             dft_peak_rtol=1e-6,
                             error_target=.1, frequency_error_target=.1, analysis_dir=Path(directory))
            with patch.object(analytical_spectrum, "window_study", stale), \
                 patch.object(analytical_spectrum, "compare_spectra", stale), \
                 patch.object(signal_analysis, "get_error_components", stale):
                exec(compile(source, "short_window_notebook_cell", "exec"), namespace)
            results = namespace["short_results"]
            self.assertEqual(len(results), 4)
            self.assertTrue(np.isfinite(results["reconstruction_error"]).all())
            assert_allclose(results["reconstruction_error"],
                            results["error_transport"]
                            + results["error_unmatched"])
            self.assertTrue((Path(directory) / "short_window_errors.csv").exists())
        stale.assert_not_called()

    def test_window_scan_calls_existing_anm_class_with_centered_signal(self):
        time = .7 * np.arange(-4, 5)
        prob = probability(time, [.61], [1])
        with patch("Signal_Analysis.SignalAnalysis.Atomic_Norm_Minimization") as model:
            model.return_value.get_spectrum.return_value = (np.array([-.61, .61]), np.ones(2))
            model.return_value.spectrum_status_ = "primal SDP support (optimal)"
            model.return_value.rank_ = 2
            model.return_value.support_is_nonunique_ = False
            model.return_value.support_diagnostics_ = {"method": "primal_subspace"}
            rows, estimates = window_study([.61], [1], .7, [4], methods=("ANM",),
                                           anm_lam=.02, anm_num_nu=501, rank_rtol=1e-6)
        args = model.call_args.args
        assert_allclose(args[0], time)
        assert_allclose(args[1], prob - .5)
        model.return_value.get_spectrum.assert_called_once_with(
            -np.pi/.7, np.pi/.7, lam=.02, num_nu=501, plot=False, return_coeff=True, method="primal",
            rank_rtol=1e-6, solver_eps=1e-8, max_iters=30000,
        )
        assert_allclose(estimates["ANM", 4].frequencies, [.61])
        assert_allclose(estimates["ANM", 4].weights, [1])
        self.assertEqual(rows[0]["lambda"], .02)

    def test_support_adapter_fits_physical_probability_weights(self):
        time = np.arange(-20, 21)
        prob = probability(time, [.4, 1.2], [.25, .75])
        result = estimate_from_anm_support(
            time, prob, [1.2, -.4, .4, -1.2],
        )
        assert_allclose(result.frequencies, [.4, 1.2], atol=1e-12)
        assert_allclose(result.weights, [.25, .75], atol=1e-12)

    def test_support_adapter_preserves_close_lines_without_grid_clustering(self):
        time = np.arange(-40, 41)
        expected = np.array([.54, .56])
        result = estimate_from_anm_support(
            time, probability(time, expected, [.3, .7]), np.r_[-expected, expected],
        )
        assert_allclose(result.frequencies, expected)
        assert_allclose(result.weights, [.3, .7], atol=1e-10)

    def test_actual_class_single_line_with_nonunit_period(self):
        time = .7 * np.arange(-8, 9)
        prob = probability(time, [.61], [1])
        model = Atomic_Norm_Minimization(time, prob - .5)
        frequencies, magnitudes = model.get_spectrum(
            -np.pi/.7, np.pi/.7, lam=.01, num_nu=2001, threshold=.01,
            plot=False, return_coeff=True,
        )
        result = estimate_from_anm_support(time, prob, frequencies)
        self.assertLess(np.min(abs(result.frequencies - .61)), 2*np.pi/(.7*2000))
        self.assertLess(result.relative_residual, .01)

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

    def test_merged_close_pair_can_fit_curve_without_resolving_lines(self):
        # A finite window cannot make the strict matching score a curve error.
        time = np.arange(-8, 9)
        frequencies = np.array([.77299562, .77463512])
        weights = np.array([.75, .25])
        prob = probability(time, frequencies, weights)
        merged = np.array([weights @ frequencies])
        result = estimate_from_anm_support(time, prob, merged)
        scores = compare_spectra(result, frequencies, weights)
        self.assertGreater(scores["matching_error"], .49)
        self.assertLess(scores["reconstruction_error"], .001)
        self.assertFalse(scores["all_lines_below_target"])
        self.assertLess(result.relative_residual, 1e-5)

        # Independently evaluate the notebook's spectral model by a Fourier sum.
        import ast
        notebook = json.loads((Path(__file__).resolve().parents[1]
                               / "report_Heisenberg.ipynb").read_text())
        source = next("".join(cell["source"]) for cell in notebook["cells"]
                      if cell.get("id") == "live-window-reconstruction")
        function = next(node for node in ast.parse(source).body
                        if isinstance(node, ast.FunctionDef)
                        and node.name == "reconstructed_spectrum")
        namespace = {"np": np}
        exec(compile(ast.Module(body=[function], type_ignores=[]),
                     "notebook_spectrum", "exec"), namespace)
        spectrum = namespace["reconstructed_spectrum"]
        omega = np.linspace(-np.pi, np.pi, 1000, endpoint=False)
        fitted = .5 * np.cos(np.outer(time, result.frequencies)) @ result.weights
        direct = abs(np.exp(-1j * np.outer(omega, time)) @ fitted) / time.size
        curve = spectrum(omega, result.frequencies, result.weights, time)
        assert_allclose(curve, direct, atol=1e-14)
        reference = spectrum(omega, frequencies, weights, time)
        self.assertLess(np.linalg.norm(curve - reference) / np.linalg.norm(reference), 1e-5)

    def test_notebook_metric_uses_shared_get_error(self):
        rng = np.random.default_rng(23)
        truth, weights = np.array([.2, .6, 1.4]), np.array([.1, .65, .25])
        for n_peaks in [1, 2, 3, 5]:
            result = SpectrumEstimate(rng.uniform(.05, 2, n_peaks),
                                      rng.uniform(.01, .5, n_peaks), "test", 0)
            scores = compare_spectra(result, truth, weights)
            expected = get_error(result.weights, result.frequencies, weights, truth, metric="flat")
            self.assertAlmostEqual(scores["reconstruction_error"], expected, places=14)
            self.assertAlmostEqual(scores["reconstruction_error"],
                                   scores["error_transport"]
                                   + scores["error_missing"] + scores["error_extra"])

    def test_extra_peak_penalty_scales_with_its_weight(self):
        result = SpectrumEstimate(np.array([.5, 1.5]), np.array([1., .2]), "test", 0)
        scores = compare_spectra(result, [.5], [1.])
        self.assertEqual(scores["error_transport"], 0)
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

    def test_frequency_target_is_independent_of_flat_distance_target(self):
        result = SpectrumEstimate(np.array([.54]), np.array([1.]), "test", 0)
        scores = compare_spectra(result, [.5], [1.], target=.01, frequency_target=.1)
        self.assertFalse(scores["metric_below_target"])
        self.assertTrue(scores["all_lines_below_target"])

    def test_zero_frequency_reference_has_defined_limit(self):
        correct = SpectrumEstimate(np.array([0.]), np.array([1.]), "test", 0)
        incorrect = SpectrumEstimate(np.array([.5]), np.array([1.]), "test", 0)
        self.assertEqual(compare_spectra(correct, [0.], [1.])["reconstruction_error"], 0)
        self.assertAlmostEqual(compare_spectra(incorrect, [0.], [1.])["reconstruction_error"], .5/np.pi)

    def test_lambda_rule_is_zero_without_noise_and_scales_with_sigma(self):
        self.assertEqual(anm_lambda(3), 0)
        self.assertAlmostEqual(anm_lambda(81, .02), 2 * anm_lambda(81, .01))
        self.assertGreater(anm_lambda(81, .01), anm_lambda(41, .01))



if __name__ == "__main__":
    unittest.main()
