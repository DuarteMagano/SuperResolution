"""Regression checks for Floquet modes and stroboscopic probability weights.

Run with: .venv/bin/python -m unittest discover -s tests -v
"""

import unittest
import json
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import Mock

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp

from Quantum_Simulation.Floquet import Floquet_Heisenberg_Simulation
from Signal_Analysis.SignalAnalysis import group_cosine_spectrum


class FloquetHeisenbergTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reproduce the notebook's three-spin, degenerate Floquet spectrum.
        rng = np.random.RandomState(2026)
        n = 3
        h = rng.uniform(1, -1, size=n)
        J = rng.uniform(1, -1, size=(n, n, 3))
        cls.simulation = Floquet_Heisenberg_Simulation(1, [h, J], dimension=n)
        cls.energies, cls.modes = cls.simulation.analytical_solution()

        # Independent dense construction, in Qiskit's little-endian ordering.
        paulis = [np.array([[0, 1], [1, 0]]),
                  np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]

        def embed(pauli, site):
            matrix = np.ones((1, 1))
            for q in reversed(range(n)):
                matrix = np.kron(matrix, pauli if q == site else np.eye(2))
            return matrix

        drive = sum(h[i] * embed(paulis[0], i) for i in range(n))
        interaction = sum(
            J[i, i + 1, k] * (embed(p, i) @ embed(p, i + 1))
            for i in range(n - 1) for k, p in enumerate(paulis)
        )
        d = 2 ** n

        def rhs(t, y):
            H = interaction + np.cos(2 * np.pi * t) * drive
            return (-1j * H @ y.reshape(d, d)).ravel()

        solution = solve_ivp(rhs, (0, 1), np.eye(d, dtype=complex).ravel(),
                             method="DOP853", rtol=2e-13, atol=2e-15)
        if not solution.success:
            raise RuntimeError(solution.message)
        cls.propagator = solution.y[:, -1].reshape(d, d)

    def test_probability_weights_are_not_squared_again(self):
        times = np.array([-2, 0, 1, 3])
        expected = 0.5 * (1 + 0.2 * np.cos(0.3 * times)
                          + 0.8 * np.cos(1.2 * times))
        actual = self.simulation.analytical_distribution(times, [0.3, 1.2], [0.2, 0.8])
        assert_allclose(actual, expected, rtol=0, atol=1e-15)
        self.assertAlmostEqual(
            self.simulation.analytical_distribution(0, [0.3, 1.2], [0.2, 0.8]), 1)

    def test_degenerate_modes_are_orthonormal_and_solve_eigenproblem(self):
        self.assertTrue(np.any(np.diff(np.sort(self.energies)) < 1e-9))
        assert_allclose(self.modes.conj().T @ self.modes, np.eye(8), rtol=0, atol=1e-12)
        assert_allclose(self.propagator @ self.modes,
                        self.modes * np.exp(-1j * self.energies), rtol=0, atol=1e-10)

    def test_signal_matches_direct_propagation_for_initial_states(self):
        rng = np.random.default_rng(7)
        arbitrary = rng.normal(size=8) + 1j * rng.normal(size=8)
        arbitrary /= np.linalg.norm(arbitrary)
        times = np.arange(-50, 51)
        for state in [np.eye(8)[0], arbitrary]:
            with self.subTest(state=state):
                weights = np.abs(self.modes.conj().T @ state) ** 2
                self.assertAlmostEqual(weights.sum(), 1, places=12)
                actual = self.simulation.analytical_distribution(times, self.energies, weights)
                expected = [0.5 * (1 + np.vdot(
                    state, np.linalg.matrix_power(self.propagator, int(m)) @ state).real)
                    for m in times]
                assert_allclose(actual, expected, rtol=0, atol=1e-9)

    def test_degenerate_weights_can_be_summed(self):
        times = np.arange(-50, 51)
        weights = np.abs(self.modes[0]) ** 2
        merged_energies, merged_weights = group_cosine_spectrum(self.energies, weights)
        assert_allclose(merged_weights.sum(), weights.sum(), rtol=0, atol=1e-14)
        assert_allclose(
            self.simulation.analytical_distribution(times, merged_energies, merged_weights),
            self.simulation.analytical_distribution(times, self.energies, weights),
            rtol=0, atol=1e-10)

    def test_real_weights_in_complex_storage_are_accepted(self):
        times = np.arange(-5, 6)
        weights = np.array([0.2, 0.8], dtype=complex)
        expected = self.simulation.analytical_distribution(times, [0.3, 1.2], weights.real)
        actual = self.simulation.analytical_distribution(times, [0.3, 1.2], weights)
        assert_allclose(actual, expected, rtol=0, atol=1e-15)
        self.assertFalse(np.iscomplexobj(actual))

    def test_notebook_plot_overwrites_stale_complex_amplitudes(self):
        notebook = json.loads((Path(__file__).resolve().parents[1]
                               / "report_Heisenberg.ipynb").read_text())
        sources = ["".join(cell["source"]) for cell in notebook["cells"]
                   if cell["cell_type"] == "code"]
        namespace = {"np": np, "Floquet_Heisenberg_Simulation": Floquet_Heisenberg_Simulation,
                     "plt": Mock(), "display": Mock(), "Math": lambda text: text}
        helper = next(s for s in sources if "import group_cosine_spectrum" in s)
        setup = next(s for s in sources if "np.random.seed(" in s and "FS_noisless =" in s)
        plot = next(s for s in sources if 'plt.title(f"Analytical Distribution' in s)
        with redirect_stdout(StringIO()):
            exec(helper, namespace)
            exec(setup, namespace)
            # Reproduce the reported kernel state, including an imaginary part
            # far too large to be roundoff. The plot must rebuild valid weights.
            for _ in range(2):
                namespace["c"] = np.array([0.5 + 0.419115j, 0.5 - 0.419115j])
                namespace["quasienergies"] = np.array([0.1, 0.2])
                exec(plot, namespace)
                weights = namespace["c"]
                self.assertFalse(np.iscomplexobj(weights))
                self.assertTrue(np.all(weights >= 0))
                self.assertAlmostEqual(weights.sum(), 1, places=12)
                zero = np.flatnonzero(namespace["t"] == 0)[0]
                self.assertAlmostEqual(namespace["P_analytical"][zero], 1, places=12)
                self.assertTrue(np.all(namespace["cosine_frequencies"] >= 0))
                # Grouping must preserve the signal from all signed modes.
                raw = namespace["FS_noisless"].analytical_distribution(
                    namespace["t"], namespace["quasienergies"], namespace["mode_weights"])
                assert_allclose(namespace["P_analytical"], raw, rtol=0, atol=1e-10)

    def test_invalid_weights_are_rejected(self):
        for weights in [[0.2, 0.2], [-0.2, 1.2], [0.2j, 0.8], [np.nan, 0.8]]:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                self.simulation.analytical_distribution(0, [0.3, 1.2], weights)


if __name__ == "__main__":
    unittest.main()
