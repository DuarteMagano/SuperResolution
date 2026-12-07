import inspect
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from Signal_Analysis.AnalyticalSpectrum import (
    SpectrumEstimate, compare_spectra, fit_probability_weights, recover_dft,
    refine_spectrum, window_study,
)


def probability(time, frequencies, weights):
    return .5 * (1 + np.cos(np.outer(time, frequencies)) @ weights)


def initial_estimate(time, prob, frequencies, status="test"):
    frequencies = np.asarray(frequencies, dtype=float)
    weights, residual = fit_probability_weights(time, prob, frequencies)
    return SpectrumEstimate(frequencies, weights, status, residual)


class SpectrumRefinementTests(unittest.TestCase):
    def test_off_bin_tone_frequency_and_weight_are_recovered(self):
        time = .7 * np.arange(-80, 81)
        prob = probability(time, [.773], [.8])
        initial = recover_dft(time, prob)
        refined = refine_spectrum(time, prob, initial)
        assert_allclose(refined.frequencies, [.773], atol=1e-10)
        assert_allclose(refined.weights, [.8], atol=1e-10)
        self.assertLess(refined.relative_residual, 1e-10)
        self.assertGreater(initial.relative_residual, .01)
        assert_allclose(refined.initial_frequencies, initial.frequencies)
        assert_allclose(refined.initial_weights, initial.weights)
        self.assertIsNone(initial.initial_frequencies)  # Input not mutated.

    def test_multiple_frequencies_shifted_times_and_nonunit_sampling(self):
        time = 1.3 + .4 * np.arange(151)
        prob = probability(time, [.61, 1.3], [.3, .5])
        initial = initial_estimate(time, prob, [.62, 1.28])
        refined = refine_spectrum(time, prob, initial)
        assert_allclose(refined.frequencies, [.61, 1.3], atol=1e-9)
        assert_allclose(refined.weights, [.3, .5], atol=1e-9)
        self.assertAlmostEqual(refined.weights.sum(), .8)  # No forced normalization.

    def test_dc_and_nyquist_starts_can_move_inward(self):
        time = .7 * np.arange(-40, 41)
        nyquist = np.pi/.7
        for start, truth in [(0., .025), (nyquist, nyquist-.025)]:
            with self.subTest(start=start):
                prob = probability(time, [truth], [.9])
                initial = initial_estimate(time, prob, [start])
                refined = refine_spectrum(time, prob, initial)
                assert_allclose(refined.frequencies, [truth], atol=1e-9)
                assert_allclose(refined.weights, [.9], atol=1e-9)

    def test_same_start_and_settings_give_same_fit_for_dft_and_anm(self):
        time = np.arange(-50, 51)
        prob = probability(time, [.73, 1.7], [.8, .2])
        fits = [refine_spectrum(time, prob, initial_estimate(time, prob, [.72, 1.71], method))
                for method in ["native DFT peaks", "primal SDP support (optimal)"]]
        assert_allclose(fits[0].frequencies, fits[1].frequencies, atol=0, rtol=0)
        assert_allclose(fits[0].weights, fits[1].weights, atol=0, rtol=0)
        self.assertEqual(fits[0].refinement_nfev, fits[1].refinement_nfev)

    def test_close_modes_do_not_stop_at_a_small_initial_gradient(self):
        time = np.arange(-40, 41)
        frequencies = np.array([.773, .77464, 1.2479, 2.7955])
        weights = np.array([.7496, .25, .00002, .00038])
        prob = .5 * (1 + np.sum(weights * np.cos(time[:, None] * frequencies), axis=-1))
        initial = initial_estimate(time, prob,
            frequencies + np.array([-2e-8, -6e-8, -3e-8, -2e-9]))
        # With gtol=1e-12 this used to exit after one evaluation without moving.
        refined = refine_spectrum(time, prob, initial)
        self.assertGreater(refined.refinement_nfev, 1)
        self.assertLess(refined.relative_residual, initial.relative_residual * 1e-3)
        self.assertLess(refined.relative_residual, 1e-13)
        assert_allclose(refined.frequencies, frequencies, rtol=0, atol=1e-9)

    def test_refinement_never_calls_the_reference_error_metric(self):
        time = np.arange(-40, 41)
        prob = probability(time, [.78], [1])
        initial = initial_estimate(time, prob, [.76])
        with patch("Signal_Analysis.AnalyticalSpectrum.get_error_components",
                   side_effect=AssertionError("reference scoring entered the fit")):
            refined = refine_spectrum(time, prob, initial)
        self.assertLess(refined.relative_residual, initial.relative_residual)
        self.assertEqual(list(inspect.signature(refine_spectrum).parameters),
                         ["time", "probability", "estimate", "max_shift_bins", "tol", "max_nfev"])

    def test_common_frequency_bound_is_enforced_and_reported(self):
        time = np.arange(-40, 41)
        prob = probability(time, [.82], [1])
        initial = initial_estimate(time, prob, [.78])
        refined = refine_spectrum(time, prob, initial, max_shift_bins=.05)
        maximum_shift = .05 * 2*np.pi/len(time)
        self.assertLessEqual(abs(refined.frequencies[0]-.78), maximum_shift+1e-12)
        self.assertEqual(refined.refinement_bound_hits, 1)
        self.assertLessEqual(refined.relative_residual, initial.relative_residual)

    def test_evaluation_limit_is_not_reported_as_convergence(self):
        time = np.arange(-40, 41)
        prob = probability(time, [.78], [1])
        initial = initial_estimate(time, prob, [.76])
        refined = refine_spectrum(time, prob, initial, max_nfev=1)
        self.assertEqual(refined.refinement_nfev, 1)
        self.assertFalse(refined.refinement_converged)
        self.assertLessEqual(refined.relative_residual, initial.relative_residual)

    def test_worse_candidate_keeps_the_original_sample_fit(self):
        time = np.arange(-40, 41)
        prob = probability(time, [.78], [1])
        initial = initial_estimate(time, prob, [.779])
        candidate = SimpleNamespace(x=np.array([1., 1.]), message="mock candidate",
                                    nfev=1, success=True)
        with patch("Signal_Analysis.AnalyticalSpectrum.least_squares", return_value=candidate):
            refined = refine_spectrum(time, prob, initial)
        assert_allclose(refined.frequencies, initial.frequencies)
        assert_allclose(refined.weights, initial.weights)
        self.assertIn("original fit retained", refined.refinement_status)

    def test_no_modes_are_added_to_an_empty_or_incomplete_support(self):
        time = np.arange(-20, 21)
        prob = probability(time, [.4, 1.], [.8, .2])
        empty = SpectrumEstimate(np.array([]), np.array([]), "unresolved", 1.)
        with patch("Signal_Analysis.AnalyticalSpectrum.least_squares") as solve:
            refined = refine_spectrum(time, prob, empty)
        solve.assert_not_called()
        self.assertEqual(len(refined.frequencies), 0)
        one = refine_spectrum(time, prob, initial_estimate(time, prob, [.41]))
        self.assertLessEqual(len(one.frequencies), 1)

    def test_comparison_preserves_unrefined_error_for_separate_evaluation(self):
        time = np.arange(-30, 31)
        prob = probability(time, [.75], [1])
        initial = initial_estimate(time, prob, [.73])
        refined = refine_spectrum(time, prob, initial)
        before = compare_spectra(initial, [.75], [1])
        after = compare_spectra(refined, [.75], [1])
        self.assertAlmostEqual(after['unrefined_error'], before['reconstruction_error'])
        self.assertLess(after['reconstruction_error'], 1e-9)
        self.assertIn('refinement_nfev', after)

    def test_explicit_initial_estimates_skip_only_the_initial_extraction(self):
        time = np.arange(-30, 31)
        prob = probability(time, [.75], [1])
        raw = initial_estimate(time, prob, [.73])
        with patch('Signal_Analysis.SignalAnalysis.Atomic_Norm_Minimization') as model:
            rows, estimates = window_study([.75], [1], 1., [30], methods=('ANM',), refine=True,
                                          initial_estimates={('ANM',30):raw})
        model.assert_not_called()
        self.assertLess(rows[0]['reconstruction_error'], 1e-9)
        self.assertGreater(rows[0]['refinement_nfev'], 0)
        with self.assertRaisesRegex(ValueError, 'unrefined'):
            window_study([.75], [1], 1., [30], methods=('ANM',), initial_estimates=estimates)

    def test_invalid_inputs_and_settings(self):
        time = np.arange(-5, 6); prob = probability(time, [.7], [1])
        initial = initial_estimate(time, prob, [.72])
        for settings in [dict(max_shift_bins=0), dict(max_shift_bins=np.nan), dict(tol=0),
                         dict(tol=np.nan), dict(max_nfev=0), dict(max_nfev=1.5),
                         dict(max_nfev=np.inf)]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                refine_spectrum(time, prob, initial, **settings)
        for frequencies in [[-1], [np.pi+.1], [np.nan]]:
            with self.subTest(frequencies=frequencies), self.assertRaises(ValueError):
                refine_spectrum(time, prob, SpectrumEstimate(np.array(frequencies), np.array([1.]), '', 1.))

    def test_window_study_uses_identical_samples_to_the_live_simulation(self):
        from Quantum_Simulation.Floquet import Floquet_Heisenberg_Simulation

        time = .7 * np.arange(-12, 13)
        frequencies = np.array([.773, .775, 1.25, 2.8])
        weights = np.array([.7496, .25, .00002, .00038])
        live_probability = Floquet_Heisenberg_Simulation.analytical_distribution(
            None, time, frequencies, weights,
        )
        initial = initial_estimate(time, live_probability, [.774, 1.25, 2.8])
        with patch('Signal_Analysis.AnalyticalSpectrum.refine_spectrum',
                   wraps=refine_spectrum) as fit:
            window_study(frequencies, weights, .7, [12], methods=('DFT',), refine=True,
                         initial_estimates={('DFT', 12): initial})
        np.testing.assert_array_equal(fit.call_args.args[0], time)
        np.testing.assert_array_equal(fit.call_args.args[1], live_probability)


if __name__ == '__main__':
    unittest.main()
