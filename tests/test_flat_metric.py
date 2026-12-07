import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import linprog
from scipy.stats import wasserstein_distance

from Signal_Analysis.SignalAnalysis import get_error, get_error_components


class FlatMetricTests(unittest.TestCase):
    def score(self, q, v, p, w, **kwargs):
        return get_error(q, v, p, w, metric="flat", **kwargs)

    def test_exact_sign_grouping_duplicates_and_permutation(self):
        self.assertEqual(self.score([.3, .4, .3, 0], [-1, 0, 1, 2], [.6, .4], [1, 0]), 0)

    def test_missing_and_extra_weight_are_not_renormalized(self):
        self.assertEqual(self.score([.5], [.3], [1], [.3]), .5)
        self.assertAlmostEqual(self.score([1.2], [.3], [1], [.3]), .2)
        self.assertEqual(self.score([], [], [.3, .7], [0, 1]), 1)

    def test_small_weight_errors_at_identical_locations_survive_solver_tolerance(self):
        self.assertAlmostEqual(self.score([1 - 1e-12], [.3], [1], [.3]),
                               1e-12, delta=1e-16)

    def test_merging_close_lines_has_displacement_cost(self):
        for delta in [.1, .01, .001, 1e-5]:
            with self.subTest(delta=delta):
                # Move 0.75 by delta/4 and 0.25 by 3*delta/4.
                self.assertAlmostEqual(self.score([1], [.5 + delta/4], [.75, .25],
                                                  [.5, .5 + delta], frequency_scale=1),
                                       .375 * delta, places=12)

    def test_split_and_merge_have_same_cost_for_equal_mass(self):
        a = self.score([1], [.5], [.4, .6], [.4, .6])
        b = self.score([.4, .6], [.4, .6], [1], [.5])
        self.assertAlmostEqual(a, b)

    def test_far_displacement_can_delete_and_create(self):
        parts = get_error_components([1], [3], [1], [0], frequency_scale=1, metric="flat")
        self.assertEqual(parts["error_transport"], 0)
        self.assertEqual(parts["error_missing"], 1)
        self.assertEqual(parts["error_extra"], 1)
        self.assertEqual(parts["reconstruction_error"], 2)

    def test_zero_frequency_and_frequency_scale(self):
        self.assertAlmostEqual(self.score([1], [.6], [1], [0], frequency_scale=2), .3)
        self.assertAlmostEqual(self.score([1], [.6], [1], [.5], frequency_scale=np.pi/.2),
                               .1*.2/np.pi)

    def test_common_weight_scaling_and_permutation(self):
        p, w = np.array([.3, .7]), np.array([.2, .8])
        q, v = np.array([.2, .5, .1]), np.array([.1, .6, .9])
        expected = self.score(q, v, p, w)
        for scale in [1e-12, 1, 3, 1e12]:
            self.assertAlmostEqual(self.score(scale*q[::-1], v[::-1], scale*p, w), expected)

    def test_balanced_distance_agrees_with_independent_wasserstein(self):
        rng = np.random.default_rng(23)
        for _ in range(20):
            p, q = rng.uniform(.1, 1, 4), rng.uniform(.1, 1, 6)
            p, q = p/p.sum(), q/q.sum()
            w, v = rng.random(4), rng.random(6)
            self.assertAlmostEqual(self.score(q, v, p, w, frequency_scale=1),
                                   wasserstein_distance(w, v, p, q), places=12)

    def test_unbalanced_distance_agrees_with_independent_pairwise_transport(self):
        rng = np.random.default_rng(42)
        for scale in [.1, 1, np.pi]:
            for _ in range(5):
                p, q = rng.uniform(.1, 1, 3), rng.uniform(.1, 1, 4)
                w, v = rng.uniform(0, 2, 3), rng.uniform(0, 2, 4)
                n, m = len(p), len(q)
                costs = np.r_[(abs(w[:, None]-v)/scale).ravel(), np.ones(n+m)]
                constraints = np.zeros((n+m, n*m+n+m))
                for i in range(n):
                    constraints[i, i*m:(i+1)*m] = 1
                for j in range(m):
                    constraints[n+j, j:n*m:m] = 1
                constraints[:, n*m:] = np.eye(n+m)
                solution = linprog(costs, A_eq=constraints, b_eq=np.r_[p, q],
                                   bounds=(0, None), method="highs")
                self.assertTrue(solution.success)
                parts = get_error_components(q, v, p, w, frequency_scale=scale, metric="flat")
                self.assertAlmostEqual(parts["reconstruction_error"], solution.fun/p.sum(), places=11)
                self.assertAlmostEqual(parts["reconstruction_error"],
                                       parts["error_transport"]+parts["error_missing"]+parts["error_extra"])

    def test_distance_agrees_with_bounded_lipschitz_dual(self):
        p, w = np.array([.2, .8]), np.array([0, .9])
        q, v = np.array([.1, .5, .2]), np.array([.1, .8, 4.])
        z = np.r_[w, v]
        constraints, bounds = [], []
        for i in range(len(z)):
            for j in range(i):
                row = np.zeros(len(z)); row[i] = 1; row[j] = -1
                constraints.extend([row, -row]); bounds.extend([abs(z[i]-z[j])]*2)
        dual = linprog(-np.r_[p, -q], A_ub=constraints, b_ub=bounds,
                       bounds=[(-1, 1)]*len(z), method="highs")
        self.assertTrue(dual.success)
        assert_allclose(self.score(q, v, p, w, frequency_scale=1), -dual.fun, atol=1e-12)

    def test_invalid_inputs_and_metric(self):
        for q, v, p, w in [([-.1], [1], [1], [1]), ([1j], [1], [1], [1]),
                            ([1], [np.nan], [1], [1]), ([1, 2], [1], [1], [1]),
                            ([1], [1], [], []), ([1], [1], [0], [1])]:
            with self.subTest(q=q, v=v, p=p, w=w), self.assertRaises(ValueError):
                self.score(q, v, p, w)
        for scale in [0, -1, np.inf, np.nan]:
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                self.score([1], [1], [1], [1], frequency_scale=scale)
        with self.assertRaises(ValueError):
            get_error([1], [1], [1], [1], metric="unknown")

    def test_failed_optimization_is_not_reported_as_small_error(self):
        with patch("Signal_Analysis.SignalAnalysis.linprog") as solve:
            solve.return_value.success = False
            solve.return_value.message = "test failure"
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                self.score([1], [.4], [1], [.5])


if __name__ == "__main__":
    unittest.main()
