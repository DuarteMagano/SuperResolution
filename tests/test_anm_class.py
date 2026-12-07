"""Regression tests for the ANM SDP and support extraction, without oracle order."""

import unittest
from unittest.mock import patch

import cvxpy as cp
import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import toeplitz

from Signal_Analysis.SignalAnalysis import Atomic_Norm_Minimization
from Signal_Analysis.AnalyticalSpectrum import estimate_from_anm_support, compare_spectra


class ANMClassTests(unittest.TestCase):
    def test_toeplitz_matrix_conjugates_upper_diagonals(self):
        model = Atomic_Norm_Minimization(np.arange(3), np.ones(3))
        column = np.array([1., .2 + .3j, -.1 + .4j])
        matrix = model.cp_toeplitz(cp.Constant(column)).value
        assert_allclose(matrix, toeplitz(column))
        assert_allclose(matrix, matrix.conj().T)

    def test_both_heisenberg_references_recover_close_and_weak_lines(self):
        cases = [
            ([.1345587414603318, .5402065516748903, .559955048475876, 1.2347203416110613],
             [.00036467880953391826, .7481635077716666, .25, .001471813418802967]),
            ([.08669635, .11117168, 2.73755966, 2.93542770],
             [.74607112, .25, .00070419, .00322469]),
        ]
        time = np.arange(-40, 41)
        for frequencies, weights in cases:
            with self.subTest(frequencies=frequencies):
                prob = .5 * (1 + np.cos(np.outer(time, frequencies)) @ weights)
                model = Atomic_Norm_Minimization(time, prob - .5)
                support, dual = model.get_spectrum(-np.pi, np.pi, 0., plot=False, return_coeff=True)
                result = estimate_from_anm_support(time, prob, support)
                self.assertEqual(model.solver_status_, "optimal")
                self.assertEqual(model.rank_, 8)
                assert_allclose(result.frequencies, frequencies, atol=2e-6, rtol=0)
                assert_allclose(result.weights, weights, atol=1e-5, rtol=0)
                assert_allclose(dual, 1., atol=1e-5)
                self.assertLess(result.relative_residual, 1e-6)
                self.assertLess(compare_spectra(result, frequencies, weights)["reconstruction_error"], 2e-5)

    def test_complex_amplitudes_shifted_time_and_nonunit_spacing(self):
        time = 3.2 + .7*np.arange(21)
        frequencies = np.array([-.7, 1.1])
        amplitudes = np.array([.3+.2j, .6-.1j])
        signal = np.exp(1j*np.outer(time, frequencies)) @ amplitudes
        model = Atomic_Norm_Minimization(time, signal)
        support = model.get_spectrum(-np.pi/.7, np.pi/.7, 0., plot=False)
        order = np.argsort(support)
        assert_allclose(support[order], frequencies, atol=1e-6)
        assert_allclose(model.amplitudes_[order], amplitudes, atol=1e-6)
        self.assertAlmostEqual(model.solver_diagnostics_["objective"], sum(abs(amplitudes)), places=6)
        assert_allclose(model.denoised_signal_, signal, atol=1e-7)

    def test_primal_support_does_not_depend_on_plot_grid_or_dual_threshold(self):
        time = np.arange(-8, 9)
        model = Atomic_Norm_Minimization(time, .5*np.cos(.613*time))
        coarse = model.get_spectrum(-np.pi, np.pi, 0., num_nu=9, threshold=.5, plot=False)
        fine = model.get_spectrum(-np.pi, np.pi, 0., num_nu=5000, threshold=.001, plot=False)
        assert_allclose(np.sort(coarse), [-.613, .613], atol=1e-6)
        assert_allclose(np.sort(coarse), np.sort(fine), atol=1e-10)

    def test_noisy_objective_and_lambda_preserve_units_under_scaling(self):
        rng = np.random.default_rng(18)
        time = np.arange(-8, 9)
        clean = np.exp(.73j*time)
        observed = clean + .03*(rng.normal(size=time.size) + 1j*rng.normal(size=time.size))
        models = []
        for scale in (1., 7.):
            model = Atomic_Norm_Minimization(time, scale*observed)
            model.get_spectrum(-np.pi, np.pi, .25*scale, plot=False)
            models.append(model)
        assert_allclose(models[1].denoised_signal_/7, models[0].denoised_signal_, atol=1e-6)
        assert_allclose(models[1].toeplitz_matrix_/7, models[0].toeplitz_matrix_, atol=1e-6)
        self.assertLess(np.linalg.norm(models[0].denoised_signal_-clean), np.linalg.norm(observed-clean))

    def test_zero_signal_and_explicit_unresolved_full_rank(self):
        zero = Atomic_Norm_Minimization(np.arange(5), np.zeros(5))
        self.assertEqual(zero.get_spectrum(-np.pi, np.pi, 0., plot=False).size, 0)
        self.assertFalse(zero.support_is_nonunique_)
        self.assertEqual(zero.support_diagnostics_["method"], "zero_rank")
        full = Atomic_Norm_Minimization(np.arange(3), [0., 1., 0.])
        self.assertEqual(full.get_spectrum(-np.pi, np.pi, 0., plot=False,
                                          full_rank_strategy="unresolved").size, 0)
        self.assertEqual(full.rank_, 3)
        self.assertEqual(full.support_diagnostics_["method"], "unresolved")

    def test_short_positive_cosine_windows_have_certified_nonunique_support(self):
        # A dominant unresolved pair and two weak lines; no order is supplied
        # to the estimator, and exact individual-mode recovery is not asserted.
        frequencies = np.array([.7729956176152987, .774635119679793,
                                1.2478560981058586, 2.7954868354010447])
        weights = np.array([.7495948534566572, .249999999999902,
                           .000020615376768120844, .0003845311666715563])
        for half_window in range(1, 5):
            with self.subTest(half_window=half_window):
                time = np.arange(-half_window, half_window + 1)
                prob = .5 * (1 + np.sum(weights * np.cos(time[:, None] * frequencies), axis=-1))
                model = Atomic_Norm_Minimization(time, prob - .5)
                # The fallback must leave the optimized SDP matrix intact.
                solve = model.get_u_atomic_norm_minimization
                original_matrices = []

                def capture_matrix(*args, **kwargs):
                    result = solve(*args, **kwargs)
                    original_matrices.append(model.toeplitz_matrix_.copy())
                    return result

                with patch.object(model, "get_u_atomic_norm_minimization", side_effect=capture_matrix):
                    support = model.get_spectrum(-np.pi, np.pi, 0., plot=False)
                self.assertEqual(model.rank_, len(time))
                self.assertTrue(model.support_is_nonunique_)
                self.assertIn("nonunique", model.spectrum_status_.lower())
                expected_method = ("positive_cosine_gauss" if half_window % 2
                                   else "positive_cosine_radau")
                self.assertEqual(model.support_diagnostics_["method"], expected_method)
                assert_allclose(model.toeplitz_matrix_, original_matrices[0], atol=0, rtol=0)
                result = estimate_from_anm_support(time, prob, support,
                                                  status=model.spectrum_status_, rank=model.rank_)
                self.assertGreater(result.frequencies.size, 0)
                self.assertTrue(np.all(result.weights >= 0))
                self.assertLess(result.relative_residual, 1e-6)
                self.assertAlmostEqual(result.weights.sum(), weights.sum(), places=6)
                reconstructed = np.exp(1j * np.outer(time, support)) @ model.amplitudes_
                assert_allclose(reconstructed, model.denoised_signal_, atol=1e-6, rtol=0)
                self.assertLess(abs(np.sum(abs(model.amplitudes_)) - model.atomic_norm_value_), 1e-6)
                self.assertLess(model.support_diagnostics_["relative_sample_residual"], 1e-6)
                self.assertAlmostEqual(model.support_diagnostics_["atomic_mass"],
                                       model.atomic_norm_value_, places=6)
                self.assertLess(abs(model.support_diagnostics_["atomic_norm_gap"]), 1e-6)

    def test_full_rank_vandermonde_preserves_time_origin_and_aliases(self):
        # This shifted complex signal is outside the centered positive-cosine
        # model. Its optimal full-rank lifting still has valid atomic measures.
        dt = .7
        time = 3.2 + dt * np.arange(3)
        signal = np.array([0., 1j, 0.])
        for strategy in ("auto", "vandermonde"):
            for left in (-np.pi / dt, .37):
                with self.subTest(strategy=strategy, left=left):
                    model = Atomic_Norm_Minimization(time, signal)
                    right = left + 2 * np.pi / dt
                    support = model.get_spectrum(left, right, 0., plot=False,
                                                 full_rank_strategy=strategy)
                    self.assertEqual(model.rank_, len(time))
                    self.assertTrue(model.support_is_nonunique_)
                    self.assertEqual(model.support_diagnostics_["method"], "full_rank_vandermonde")
                    self.assertEqual(support.size, len(time))
                    self.assertTrue(np.all(support >= left - 1e-10))
                    self.assertTrue(np.all(support < right + 1e-10))
                    reconstructed = np.exp(1j * np.outer(time, support)) @ model.amplitudes_
                    assert_allclose(reconstructed, signal, atol=1e-6, rtol=0)
                    self.assertAlmostEqual(np.sum(abs(model.amplitudes_)),
                                           model.atomic_norm_value_, places=6)

    def test_positive_cosine_shortcut_requires_centered_real_positive_moments(self):
        cases = [
            (np.arange(3), np.array([0., 1., 0.])),
            (np.arange(-1, 2), np.array([0., 1j, 0.])),
            (np.arange(-1, 2), np.array([0., -1., 0.])),
            # Even with positive central mass, these moments do not admit a
            # nonnegative cosine measure of that mass.
            (np.arange(-2, 3), np.array([-.9, .9, 1., .9, -.9])),
        ]
        for time, signal in cases:
            with self.subTest(time=time, signal=signal):
                model = Atomic_Norm_Minimization(time, signal)
                support = model.get_spectrum(-np.pi, np.pi, 0., plot=False)
                self.assertFalse(model.support_diagnostics_["method"].startswith("positive_cosine"))
                reconstructed = np.exp(1j * np.outer(time, support)) @ model.amplitudes_
                assert_allclose(reconstructed, signal, atol=1e-6, rtol=0)

    def test_short_window_ambiguity_is_reported_instead_of_claiming_true_order(self):
        time = .6 * np.arange(-1, 2)
        frequencies = np.array([.5, 1.3])
        weights = np.array([.7, .3])
        signal = np.cos(np.outer(time, frequencies)) @ weights
        equivalent_frequency = np.arccos(weights @ np.cos(.6 * frequencies)) / .6
        assert_allclose(signal, np.cos(equivalent_frequency * time), atol=1e-15)
        results = []
        for observed in (signal, np.cos(equivalent_frequency * time)):
            model = Atomic_Norm_Minimization(time, observed)
            support = model.get_spectrum(-np.pi / .6, np.pi / .6, 0., plot=False)
            self.assertTrue(model.support_is_nonunique_)
            self.assertEqual(model.support_diagnostics_["method"], "positive_cosine_gauss")
            results.append(np.sort(support))
        assert_allclose(results[0], results[1], atol=1e-6, rtol=0)
        assert_allclose(results[0], [-equivalent_frequency, equivalent_frequency], atol=1e-6, rtol=0)

    def test_explicit_vandermonde_and_auto_represent_the_same_atomic_optimum(self):
        time = np.arange(-1, 2)
        signal = np.array([.4, 1., .4])
        for strategy, method in (("auto", "positive_cosine_gauss"),
                                 ("vandermonde", "full_rank_vandermonde")):
            with self.subTest(strategy=strategy):
                model = Atomic_Norm_Minimization(time, signal)
                support = model.get_spectrum(-np.pi, np.pi, 0., plot=False,
                                             full_rank_strategy=strategy)
                self.assertEqual(model.support_diagnostics_["method"], method)
                self.assertTrue(model.support_is_nonunique_)
                assert_allclose(np.exp(1j * np.outer(time, support)) @ model.amplitudes_,
                                signal, atol=1e-6, rtol=0)
                self.assertAlmostEqual(np.sum(abs(model.amplitudes_)), 1., places=6)

    def test_large_penalty_zero_solution_is_not_mistaken_for_weak_lines(self):
        time = np.arange(-8, 9)
        model = Atomic_Norm_Minimization(time, np.exp(.73j*time))
        support = model.get_spectrum(-np.pi, np.pi, 100., plot=False)
        self.assertEqual(support.size, 0)
        self.assertLess(np.linalg.norm(model.denoised_signal_), 1e-6)

    def test_zero_and_nyquist_lines(self):
        time = np.arange(-8, 9)
        frequencies = [0., .8, np.pi]
        weights = [.2, .3, .5]
        prob = .5*(1 + np.cos(np.outer(time, frequencies)) @ weights)
        model = Atomic_Norm_Minimization(time, prob-.5)
        support = model.get_spectrum(-np.pi, np.pi, 0., plot=False)
        result = estimate_from_anm_support(time, prob, support)
        assert_allclose(result.frequencies, frequencies, atol=1e-6)
        assert_allclose(result.weights, weights, atol=1e-6)

    def test_legacy_dual_path_remains_explicitly_available(self):
        time = .7*np.arange(-8, 9)
        model = Atomic_Norm_Minimization(time, .5*np.cos(.61*time))
        support, magnitude = model.get_spectrum(-np.pi/.7, np.pi/.7, .01,
                                                plot=False, method="dual", return_coeff=True,
                                                num_nu=1001)
        self.assertGreater(support.size, 0)
        self.assertTrue(np.all(abs(magnitude-1) < .01))

    def test_invalid_inputs_and_failed_solver_are_explicit(self):
        with self.assertRaises(ValueError):
            Atomic_Norm_Minimization([0., 1., 3.], [1., 2., 3.])
        model = Atomic_Norm_Minimization(np.arange(5), np.ones(5))
        with self.assertRaises(ValueError):
            model.get_spectrum(-np.pi, np.pi, -1., plot=False)
        with self.assertRaises(ValueError):
            model.get_spectrum(-np.pi, np.pi, 0., plot=False, full_rank_strategy="rank_guess")
        with patch.object(cp.Problem, "solve", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "finite solution"):
                model.get_spectrum(-np.pi, np.pi, 0., plot=False)


if __name__ == "__main__":
    unittest.main()
