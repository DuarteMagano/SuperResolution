import matplotlib.pyplot as plt
import numpy as np
import cvxpy as cp
import scipy
from sklearn.linear_model import Lasso
from scipy.linalg import toeplitz
from tqdm import trange
from scipy.optimize import curve_fit, lsq_linear, linear_sum_assignment, linprog
from scipy.sparse import diags, eye, hstack
from functools import partial
import Quantum_Simulation
from IPython.display import clear_output
import os

class Fourier_Transform():
    def __init__(self, t, signal, norm = 1):
        self.t = t
        self.signal = signal
        self.norm = norm

    def get_DFT(self, plot = True, w_exp=[], *, normalize=True):
        """Return angular-frequency bins and magnitudes.

        normalize=True preserves unit-peak scaling. normalize=False returns
        |FFT(signal)|/N, so heights can be compared with exponential coefficients.
        The optional constructor norm scales either representation.
        """
        F_w = np.abs(np.fft.fft(self.signal, self.signal.size))
        scale = max(float(np.max(F_w)), np.finfo(float).tiny) if normalize else self.signal.size
        F_w /= (scale * self.norm)
        omega = np.fft.fftfreq(self.t.size, self.t[1] - self.t[0]) * 2 * np.pi
        index_sorted = np.argsort(omega)
        omega, F_w = omega[index_sorted], F_w[index_sorted]

        if not plot:
            return omega, F_w
        
        plt.plot(omega, F_w)
        plt.xlabel(r"$\omega$")
        plt.ylabel(r"$|F(\omega)|$")
        if w_exp:
            for w in w_exp:
                plt.axvline(x=w, color="red", ls=":")
                plt.axvline(x=-w, color="red", ls=":")
    
        return omega, F_w



class Compressive_Sensing():
    def __init__(self, m):
        self.m = m
    
    def get_spectrum(self, t, signal, lam):
        n = signal.size
        x = cp.Variable(n, complex=True)
        index = np.random.choice(n, self.m, replace=False)
        A = np.fft.fft(np.eye(n))[index] / np.sqrt(n)
        L = 1/2 * cp.norm2(A @ x - signal[index]) ** 2 + lam * cp.norm1(x)

        problem = cp.Problem(cp.Minimize(L))
        problem.solve(solver=cp.SCS, verbose=False)
        return x.value


    def plot_result(self, t, signal, lam = 1e-6, plot = True, w_exp = []):
        x = self.get_spectrum(t, signal -1/2, lam)
        F_w = np.abs(x)
        F_w /= np.max(F_w)
        omega = np.fft.fftfreq(t.size, t[1] - t[0]) * 2 * np.pi

        if not plot:
            return omega[np.argsort(F_w)][::-1], F_w[np.argsort(F_w)][::-1]

        plt.plot(omega, F_w)
        plt.xlabel(r"$\omega$")
        plt.ylabel(r"$|F(\omega)|$")
        if w_exp:
            for w in w_exp:
                plt.axvline(x=w, color="red", ls=":")
    
        return omega[np.argsort(F_w)][::-1], F_w[np.argsort(F_w)][::-1]


class Atomic_Norm_Minimization():
    # Included in notebook cache provenance when support extraction changes.
    support_extraction_version = 2

    def __init__(self, t, z):
        self.t = np.asarray(t, dtype=float)
        self.z = np.asarray(z, dtype=complex)
        if (self.t.ndim != 1 or self.z.shape != self.t.shape or self.t.size < 3
                or not np.all(np.isfinite(self.t)) or not np.all(np.isfinite(self.z))):
            raise ValueError("t and z must be matching finite 1D arrays with >=3 samples")
        self.dt = self.t[1] - self.t[0]
        if self.dt <= 0 or not np.allclose(np.diff(self.t), self.dt, rtol=1e-9, atol=1e-12):
            raise ValueError("ANM requires an increasing, uniformly sampled time grid")
        self.n = self.z.size


    def cp_toeplitz(self, u):
        """Hermitian Toeplitz matrix with u as its first column."""
        offsets = np.arange(self.n)[:, None] - np.arange(self.n)[None, :]
        entries = cp.reshape(u[np.abs(offsets).ravel()], (self.n, self.n), order="C")
        return (cp.multiply(offsets > 0, entries)
                + cp.multiply(offsets < 0, cp.conj(entries))
                + cp.multiply(offsets == 0, cp.real(entries)))


    def cp_build_block_matrix_ADMM(self, U, x, t):
        x_col = cp.reshape(x, (self.n, 1), order = 'C')             
        x_row = cp.reshape(cp.conj(x), (1, self.n), order = 'C')  
        t_mat = cp.reshape(t, (1, 1), order = 'C')                        
        return cp.bmat([
            [U,     x_col],
            [x_row, t_mat]
            ])


    def Lagrangian(self, x, u, t, Sigma, S):
        z = cp.Constant(self.z)
        U = self.cp_toeplitz(u)
        L1 = 0.5 * cp.sum_squares(x - z) + self.lamb / 2 * (1 / self.n * cp.trace(U) + t)
        M = self.cp_build_block_matrix_ADMM(U, x, t)
        L2 = cp.trace(Sigma.H @ (S - M))
        L3 = self.rho / 2 * cp.norm(S - M) ** 2
        return cp.real(L1 + L2 + L3)
    

    def atomic_norm_admm(self, lam=1.0, rho=1.0, max_iter=100, tol=1e-4):
        n = self.n
        Sigma = np.zeros((n + 1, n + 1), dtype=complex)
        S = np.zeros((n + 1, n + 1), dtype=complex)

        for iter_num in trange(max_iter, desc=f"ADMM Iterations lambda = {lam} "):
        # === Step 1: Minimize over x, u, t with Toeplitz constraints ===
            x = cp.Variable(n, complex=True)
            u = cp.Variable(n, complex=True)
            t = cp.Variable()
            Toeplitz_u = cp.Variable((n, n), hermitian=True)

        # Toeplitz constraints: Toeplitz_u[i, i+k] = u[k] and hermitian symmetry
            toeplitz_constraints = []
            for k in range(n):
                for i in range(n - k):
                    toeplitz_constraints.append(Toeplitz_u[i, i + k] == u[k])
                    toeplitz_constraints.append(Toeplitz_u[i + k, i] == cp.conj(u[k]))

        # Construct lifted matrix X = [[Toeplitz_u, x], [x^H, t]]
            X_cvx = cp.bmat([
            [Toeplitz_u, cp.reshape(x, (n, 1))],
            [cp.reshape(cp.conj(x), (1, n)), cp.reshape(t, (1, 1))]])

            Delta1 = S - X_cvx

        # ADMM subproblem objective
            obj1 = (
            0.5 * cp.sum_squares(x - self.z)
            + lam / 2 * (cp.trace(Toeplitz_u) / n + t)
            + cp.real(cp.trace(Sigma.conj().T @ Delta1))
            + (rho / 2) * cp.norm(Delta1, 'fro') ** 2)

            prob1 = cp.Problem(cp.Minimize(obj1), toeplitz_constraints)
            prob1.solve(solver=cp.SCS, verbose=False)

            if x.value is None:
                raise ValueError("CVXPY failed to solve the subproblem in Step 1")

        # Extract solution from Step 1
            x_val = x.value
            u_val = u.value
            t_val = t.value
            Toeplitz_val = toeplitz(np.conj(u_val), u_val)  # Hermitian Toeplitz
            X_val = np.block([
            [Toeplitz_val, x_val.reshape(-1, 1)],
            [x_val.conj().reshape(1, -1), np.array([[t_val]])]])

        # === Step 2: PSD projection (replaces full SDP) ===
        # Y = X - (1/rho) * Sigma
            Y = X_val - (1 / rho) * Sigma

        # Hermitian safety check
            Y = (Y + Y.conj().T) / 2

            eigvals, eigvecs = np.linalg.eigh(Y)
            eigvals_clipped = np.clip(eigvals, 0, None)  # project negative eigvals to 0
            S = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.conj().T

        # === Step 3: Dual variable update ===
            Sigma += rho * (S - X_val)

        # === Convergence check ===
            primal_residual = np.linalg.norm(S - X_val, 'fro')
            if primal_residual < tol:
                break

        return x_val
    

    def get_u_atomic_norm_minimization(self, x, lam=0.0, *, solver_eps=1e-8, max_iters=30000):
        """Solve the primal ANM SDP and return its Toeplitz first column.

        lam=0 minimizes the atomic norm subject to exact sample interpolation.
        lam>0 minimizes .5*||x-z||_2**2 + lam*||x||_A. Both use an optimized
        Hermitian Toeplitz matrix, not a matrix formed from observed moments.
        Inputs are scaled for the solver; lambda and outputs retain their units.
        """
        data = np.asarray(x, dtype=complex)
        if data.shape != (self.n,) or not np.all(np.isfinite(data)):
            raise ValueError("x must contain one finite complex value per sample")
        self._validate_solver_parameters(lam, solver_eps, max_iters)
        scale = float(np.max(np.abs(data)))
        if scale == 0:
            self.toeplitz_matrix_ = np.zeros((self.n, self.n), dtype=complex)
            self.denoised_signal_ = np.zeros(self.n, dtype=complex)
            self.dual_coefficients_ = np.zeros(self.n, dtype=complex)
            self.solver_status_ = "zero signal"
            self.atomic_norm_value_ = 0.0
            self.solver_diagnostics_ = {"status": "zero signal", "objective": 0., "iterations": 0}
            return self.toeplitz_matrix_[:, 0].copy()
        observed = data / scale
        penalty = lam / scale
        signal = cp.Variable(self.n, complex=True)
        u = cp.Variable(self.n, complex=True)
        scalar = cp.Variable()
        matrix = self.cp_toeplitz(u)
        atomic_norm = (cp.real(u[0]) + scalar) / 2
        constraints = [self.cp_build_block_matrix_ADMM(matrix, signal, scalar) >> 0]
        if lam == 0:
            interpolation = signal == observed
            constraints.append(interpolation)
            objective = atomic_norm
        else:
            objective = .5 * cp.sum_squares(cp.abs(signal - observed)) + penalty * atomic_norm
        problem = cp.Problem(cp.Minimize(objective), constraints)
        problem.solve(solver=cp.SCS, eps=solver_eps, max_iters=max_iters)
        self._check_solution(problem, matrix.value, signal.value)
        self.toeplitz_matrix_ = np.asarray(matrix.value) * scale
        self.denoised_signal_ = np.asarray(signal.value) * scale
        self.atomic_norm_value_ = float(atomic_norm.value * scale)
        self.dual_coefficients_ = (-np.asarray(interpolation.dual_value) if lam == 0
                                  else (observed - signal.value) / penalty)
        self.solver_status_ = problem.status
        self.solver_diagnostics_ = {
            "status": problem.status,
            "objective": float(problem.value * (scale if lam == 0 else scale**2)),
            "iterations": problem.solver_stats.num_iters, "solver_eps": solver_eps,
            "max_iters": max_iters,
        }
        return self.toeplitz_matrix_[:, 0].copy()

    @staticmethod
    def _validate_solver_parameters(lam, solver_eps, max_iters):
        if not np.isfinite(lam) or lam < 0:
            raise ValueError("lam must be finite and nonnegative")
        if not np.isfinite(solver_eps) or solver_eps <= 0:
            raise ValueError("solver_eps must be finite and positive")
        if int(max_iters) != max_iters or max_iters < 1:
            raise ValueError("max_iters must be a positive integer")

    @staticmethod
    def _check_solution(problem, *values):
        if (problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
                or any(value is None or not np.all(np.isfinite(value)) for value in values)):
            raise RuntimeError(f"ANM solver did not return a finite solution: {problem.status}")
    


    def cp_build_block_matrix_Polynomial(self, H, p):
        p_col = cp.reshape(p, (self.n, 1), order = 'C')             
        p_row = cp.conj(cp.transpose(p_col))
        one = cp.reshape(1, (1, 1), order = 'C')        
        return cp.bmat([
            [H,     p_col],
            [p_row, one]
            ])
    

    def get_polynomial(self, x, noise = False, lam = 0, *, solver_eps=1e-8, max_iters=30000):
        self._validate_solver_parameters(lam, solver_eps, max_iters)
        x = cp.Constant(x)
        p = cp.Variable(self.n, complex = True)
        H = cp.Variable((self.n, self.n), hermitian = True)
        L = cp.real(cp.conj(x) @ p)
        constraints = [self.cp_build_block_matrix_Polynomial(H, p) >> 0]
        constraints.append(cp.sum(cp.diag(H)) == 1)
        for k in range(1, self.n):
            constraints.append(cp.sum(cp.diag(H, k)) == 0)

        if noise:
            L = L - lam / 2 * cp.norm2(p) ** 2
            #L = cp.real(cp.conj(x - lam * p) @ p) - lam * cp.norm2(p)
            
        problem = cp.Problem(cp.Maximize(L), constraints)
        problem.solve(solver=cp.SCS, eps=solver_eps, max_iters=max_iters)
        self._check_solution(problem, p.value)
        self.solver_status_ = problem.status
        self.solver_diagnostics_ = {
            "status": problem.status, "objective": float(problem.value),
            "iterations": problem.solver_stats.num_iters,
            "solver_eps": solver_eps, "max_iters": max_iters,
        }
        return p.value
    
    def scale_signal(self, x, T, w_in, w_f):
        dw = (self.n - 1) * np.pi / T - (w_f - w_in) 
        t = np.linspace(-T, T, self.n)
        return (dw, np.exp(- 1j * (w_in - dw / 2) * t) * x)      
    
    def scale_freq(self, nu, w_in, w_f, dw):
        return (w_in - dw / 2  + nu * (w_f - w_in + dw)) #* (self.n) / (self.n-1)   #shift

    def _support_certificate(self, frequencies, solver_eps, amplitudes=None):
        """Check a candidate against the SDP signal and atomic norm, never truth."""
        design = np.exp(1j * np.outer(self.t, frequencies))
        if amplitudes is None:
            amplitudes = np.linalg.lstsq(design, self.denoised_signal_, rcond=None)[0]
        scale = max(float(np.max(np.abs(self.denoised_signal_))), np.finfo(float).tiny)
        residual = float(np.linalg.norm(design @ amplitudes - self.denoised_signal_)
                         / max(np.linalg.norm(self.denoised_signal_), np.finfo(float).tiny))
        mass = float(np.sum(np.abs(amplitudes)))
        gap = float(abs(mass - self.atomic_norm_value_))
        tolerance = max(20 * solver_eps, 100 * self.n * np.finfo(float).eps)
        valid = (np.all(np.isfinite(amplitudes)) and np.isfinite(residual)
                 and residual <= tolerance
                 and gap <= tolerance * max(scale, self.atomic_norm_value_))
        return valid, {"relative_sample_residual": residual, "atomic_mass": mass,
                       "atomic_norm_gap": gap, "certificate_tolerance": tolerance}

    @staticmethod
    def _gaussian_cosine_moments(moments):
        """Gaussian quadrature in a Chebyshev basis for 2*q supplied moments."""
        q = len(moments) // 2
        i, j = np.indices((q, q))
        plus, minus = i + j, np.abs(i - j)
        gram = (moments[plus] + moments[minus]) / 2
        shifted = (moments[plus + 1] + moments[np.abs(plus - 1)]
                   + moments[minus + 1] + moments[np.abs(minus - 1)]) / 4
        nodes, vectors = scipy.linalg.eigh(shifted, gram)
        weights = (gram[0] @ vectors) ** 2
        return nodes, weights

    def _positive_cosine_support(self, solver_eps):
        """Certify a compact positive-cosine representative of an ANM optimum.

        On an odd grid centered at zero, even real samples are Chebyshev
        moments under x=cos(omega*dt). Gauss (odd M) or Radau with fixed
        x=-1 (even M) represents all moments. A positive measure whose mass
        equals z(0) attains the atomic-norm lower bound |z(0)|. This selects
        an alternative optimal completion, not the original SDP matrix's
        decomposition, and does NOT identify a unique physical spectrum.
        """
        if self.n % 2 == 0 or not np.allclose(self.t, -self.t[::-1], rtol=1e-10, atol=1e-10*self.dt):
            return None
        scale = float(np.max(np.abs(self.denoised_signal_)))
        if scale == 0:
            return None
        data = self.denoised_signal_ / scale
        tolerance = max(20 * solver_eps, 100 * self.n * np.finfo(float).eps)
        M = self.n // 2
        if (np.max(abs(data.imag)) > tolerance or np.max(abs(data - data[::-1])) > tolerance
                or data[M].real <= tolerance):
            return None
        moments = (data[M:].real + data[M::-1].real) / 2
        try:
            if M % 2:
                nodes, weights = self._gaussian_cosine_moments(moments)
                method = "positive_cosine_gauss"
            else:
                k = np.arange(M)
                modified = moments[k] + (moments[k + 1] + moments[abs(k - 1)]) / 2
                nodes, weights = self._gaussian_cosine_moments(modified)
                if np.any(nodes + 1 <= 100 * np.finfo(float).eps):
                    return None
                weights = weights / (1 + nodes)
                nodes = np.r_[nodes, -1.]
                weights = np.r_[weights, moments[0] - weights.sum()]
                method = "positive_cosine_radau"
        except (np.linalg.LinAlgError, ValueError):
            return None
        if (not np.all(np.isfinite(nodes)) or not np.all(np.isfinite(weights))
                or np.any(abs(nodes) > 1 + tolerance) or np.any(weights < -tolerance)):
            return None
        frequencies = np.arccos(np.clip(nodes, -1., 1.)) / self.dt
        weights = np.maximum(weights, 0.) * scale
        support, amplitudes = [], []
        endpoint_tolerance = 100 * np.finfo(float).eps / self.dt
        for frequency, weight in zip(frequencies, weights):
            if weight == 0:
                continue
            if frequency <= endpoint_tolerance or abs(frequency - np.pi/self.dt) <= endpoint_tolerance:
                support.append(frequency)
                amplitudes.append(weight)
            else:
                support.extend([-frequency, frequency])
                amplitudes.extend([weight/2, weight/2])
        support = np.asarray(support)
        if support.size == 0:
            return None
        valid, diagnostics = self._support_certificate(support, solver_eps, np.asarray(amplitudes))
        if not valid:
            return None
        return support, {"method": method, "nonunique": True, **diagnostics}

    def _full_rank_vandermonde_support(self, matrix, solver_eps):
        """Decompose the original full-rank ANM matrix with a fixed DC anchor.

        T - p*a*a.H is PSD of rank N-1 for p=1/(a.H*T^-1*a). Appending the
        anchor to its Vandermonde support gives one nonunique decomposition.
        """
        anchor = np.ones(self.n, dtype=complex)
        power = 1 / np.real(np.vdot(anchor, np.linalg.solve(matrix, anchor)))
        reduced = matrix - power * np.outer(anchor, anchor.conj())
        _, vectors = np.linalg.eigh((reduced + reduced.conj().T) / 2)
        basis = vectors[:, 1:]
        roots = np.linalg.eigvals(np.linalg.lstsq(basis[:-1], basis[1:], rcond=None)[0])
        support = np.r_[0., np.angle(roots)/self.dt]
        atoms = np.exp(1j * np.outer(np.arange(self.n)*self.dt, support))
        powers = np.linalg.lstsq(np.vstack([atoms.real, atoms.imag]),
                                np.r_[matrix[:, 0].real, matrix[:, 0].imag], rcond=None)[0]
        reconstructed = (atoms * powers) @ atoms.conj().T
        matrix_residual = float(np.linalg.norm(reconstructed - matrix) / np.linalg.norm(matrix))
        valid, diagnostics = self._support_certificate(support, solver_eps)
        tolerance = diagnostics["certificate_tolerance"]
        if (not valid or matrix_residual > tolerance
                or np.any(powers < -tolerance * abs(matrix[0, 0]))):
            return None
        return support, {"method": "full_rank_vandermonde", "nonunique": True,
                         "matrix_relative_residual": matrix_residual, **diagnostics}

    def get_spectrum(self, left_lim, right_lim, lam, num_nu=250, threshold=1e-2,
                     w_exp=None, plot=True, return_coeff=False, *, method="primal",
                     solver_eps=1e-8, max_iters=30000, rank_rtol=1e-6,
                     full_rank_strategy="auto"):
        """Recover signed angular frequencies using this class's ANM SDP.

        The default primal path extracts support from the optimized Toeplitz
        matrix, so flat dual polynomials do not require peak picking. Numerical
        rank uses max(rank_rtol, 10*solver_eps). For full rank, auto first tries
        a certified positive-cosine representative, then a decomposition of
        the original matrix. These are explicitly nonunique. 'vandermonde'
        skips the cosine representative; 'unresolved' retains empty output.
        The original optimized matrix and rank are preserved. No true
        model order or frequencies are used (w_exp is only a plot annotation).

        method='dual' retains thresholded dual-grid extraction. num_nu controls
        plotting/the dual grid; threshold applies only to method='dual'. Limits
        select an output band no wider than one sampling alias period; they do
        not impose a frequency prior on the SDP. Shifted uniform grids work.

        return_coeff still returns dual magnitudes, NOT probability weights.
        Fitted complex amplitudes of the denoised signal are in amplitudes_.
        """
        self._validate_solver_parameters(lam, solver_eps, max_iters)
        alias_period = 2*np.pi/self.dt
        if (not np.isfinite(left_lim) or not np.isfinite(right_lim)
                or right_lim <= left_lim or right_lim-left_lim > alias_period*(1+1e-10)):
            raise ValueError("frequency limits must span at most one sampling alias period")
        if int(num_nu) != num_nu or num_nu < 3:
            raise ValueError("num_nu must be an integer >= 3")
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("threshold must be finite and positive")
        if not np.isfinite(rank_rtol) or rank_rtol <= 0:
            raise ValueError("rank_rtol must be finite and positive")
        if full_rank_strategy not in ("auto", "vandermonde", "unresolved"):
            raise ValueError("full_rank_strategy must be auto, vandermonde, or unresolved")
        sample_index_time = np.arange(self.n)*self.dt
        self.amplitudes_ = np.array([], dtype=complex)
        self.support_is_nonunique_ = False
        self.support_diagnostics_ = {}
        if method == "primal":
            self.get_u_atomic_norm_minimization(self.z, lam, solver_eps=solver_eps, max_iters=max_iters)
            matrix = (self.toeplitz_matrix_ + self.toeplitz_matrix_.conj().T)/2
            values, vectors = np.linalg.eigh(matrix)
            cutoff = max(max(rank_rtol, 10*solver_eps)*max(values[-1], 0.),
                         10*solver_eps*np.max(np.abs(self.z)))
            self.rank_ = int(np.count_nonzero(values > cutoff))
            self.eigenvalues_ = values
            if self.rank_ == 0:
                omega_k = np.array([])
                self.support_diagnostics_ = {"method": "zero_rank", "nonunique": False}
                self.spectrum_status_ = f"zero primal rank ({self.solver_status_})"
            elif self.rank_ == self.n:
                self.support_is_nonunique_ = True
                result = self._positive_cosine_support(solver_eps) if full_rank_strategy == "auto" else None
                if result is None and full_rank_strategy != "unresolved":
                    try:
                        result = self._full_rank_vandermonde_support(matrix, solver_eps)
                    except (np.linalg.LinAlgError, ValueError):
                        result = None
                if result is None:
                    omega_k = np.array([])
                    self.support_diagnostics_ = {"method": "unresolved", "nonunique": True}
                    reason = "disabled" if full_rank_strategy == "unresolved" else "certificate failed"
                    self.spectrum_status_ = f"unresolved: full primal rank; {reason} ({self.solver_status_})"
                else:
                    omega_k, self.support_diagnostics_ = result
                    self.spectrum_status_ = (f"nonunique {self.support_diagnostics_['method']} representative "
                                             f"({self.solver_status_})")
            else:
                basis = vectors[:, -self.rank_:]
                shift = np.linalg.lstsq(basis[:-1], basis[1:], rcond=None)[0]
                roots = np.linalg.eigvals(shift)
                omega_k = np.angle(roots)/self.dt
                self.support_diagnostics_ = {"method": "primal_subspace", "nonunique": False}
                self.spectrum_status_ = f"primal SDP support ({self.solver_status_})"
            if omega_k.size:
                omega_k = (omega_k - left_lim) % alias_period + left_lim
                omega_k[np.isclose(omega_k, left_lim+alias_period, rtol=0, atol=1e-10/self.dt)] = left_lim
                design = np.exp(1j*np.outer(self.t, omega_k))
                amplitudes = np.linalg.lstsq(design, self.denoised_signal_, rcond=None)[0]
                inside = omega_k <= right_lim + 1e-10/self.dt
                omega_k, amplitudes = omega_k[inside], amplitudes[inside]
                order = np.argsort(-np.abs(amplitudes), kind="stable")
                omega_k, self.amplitudes_ = omega_k[order], amplitudes[order]
            self.solver_diagnostics_["support_extraction"] = self.support_diagnostics_.copy()
            p = self.dual_coefficients_
            P_k = abs(np.exp(-1j*np.outer(omega_k, sample_index_time)) @ p)
        elif method == "dual":
            p = self.get_polynomial(self.z, noise=True, lam=lam,
                                    solver_eps=solver_eps, max_iters=max_iters)
            grid = np.linspace(left_lim, right_lim, int(num_nu))
            magnitude = abs(np.exp(-1j*np.outer(grid, sample_index_time)) @ p)
            accepted = abs(1-magnitude) < threshold
            order = np.argsort(-magnitude[accepted], kind="stable")
            omega_k, P_k = grid[accepted][order], magnitude[accepted][order]
            self.spectrum_status_ = f"dual grid ({self.solver_status_})"
        else:
            raise ValueError("method must be 'primal' or 'dual'")
        if plot:
            grid = np.linspace(left_lim, right_lim, int(num_nu))
            magnitude = abs(np.exp(-1j*np.outer(grid, sample_index_time)) @ p)
            plt.plot(grid, magnitude, label="Dual magnitude")
            plt.axhline(y=1, color="green")
            for frequency in omega_k:
                plt.axvline(frequency, color="tab:blue", ls=":", alpha=.5)
            for frequency in (() if w_exp is None else w_exp):
                plt.axvline(frequency, color="red", ls=":")
                plt.axvline(-frequency, color="red", ls=":")
            plt.xlabel(r"$\omega$")
            plt.ylabel(r"$|P(\omega)|$")
        return (omega_k, P_k) if return_coeff else omega_k

# Analysis Error
def remove_near_freq(omega_k, P_k, threshold=0.01 * 2 * np.pi):

    idx_sorted = np.argsort(omega_k)
    omega_sorted = omega_k[idx_sorted]
    P_sorted = P_k[idx_sorted]

    keep = np.ones(len(omega_sorted), dtype=bool)

    for i in range(len(omega_sorted)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(omega_sorted)):
            if not keep[j]:
                continue
            if np.abs(omega_sorted[j] - omega_sorted[i]) < threshold:
                if P_sorted[i] >= P_sorted[j]:
                    keep[j] = False
                else:
                    keep[i] = False
                    break  

    return omega_sorted[keep], P_sorted[keep]

def fit_cosine_sum(t, signal, omega):
    A = np.column_stack([np.cos(w * t) for w in omega])
    c_fit, residuals, rank, s = np.linalg.lstsq(A, signal, rcond=None)
    return c_fit



def get_ck(time, signal, omega_k, max_ck=1):
    signal = 2 * signal - 1    
    A = np.column_stack([np.cos(w * time) for w in omega_k])
    bounds = (0, max_ck)
    result = lsq_linear(A, signal, bounds=bounds)
    return result.x

#def get_ck(time, signal, omega_k, max_ck = 1):                 ######## for Gaussian
#     signal = 2 * signal - 1    
#     A = np.column_stack([np.cos(w * time) for w in omega_k])
#     c_fit, residuals, rank, s = np.linalg.lstsq(A, signal, rcond=None)
#     c_fit[c_fit > max_ck] = 1
#     return c_fit


def select_w_k_and_c_k(w_k, c_k, threshold=0.1, expected_number_w_k=None):
    c_k = c_k[np.argsort(w_k)]
    w_k, c_k = remove_near_freq(w_k, c_k, threshold=0.2)
    c_k /= np.sum(c_k)
    w_k, c_k = w_k[w_k > 0], c_k[w_k > 0]
    if expected_number_w_k is None:
        return w_k, c_k
    w_k, c_k = w_k[np.argsort(c_k)][-expected_number_w_k:], c_k[np.argsort(c_k)][-expected_number_w_k:]
    return w_k, c_k


def group_cosine_spectrum(quasienergies, weights, atol=1e-8):
    """Return sorted nonnegative cosine frequencies and summed weights.

    Merge degeneracies and opposite-sign frequencies, since cos(-w*t)=cos(w*t).
    Floquet quasienergies should already be in the principal zone [-pi/T, pi/T].
    weights must be probabilities (squared mode overlaps), not amplitudes.
    atol is an absolute frequency tolerance for numerical degeneracy, not the
    spectral resolution of a finite observation window. Each group's full
    frequency span is at most atol; its representative is a weighted mean.
    Exactly zero-weight groups are omitted; other weights are never rescaled.
    """
    frequencies = np.real_if_close(np.asarray(quasienergies))
    weights = np.real_if_close(np.asarray(weights))
    if frequencies.ndim != 1 or weights.shape != frequencies.shape:
        raise ValueError("quasienergies and weights must be matching 1D arrays")
    if np.iscomplexobj(frequencies) or not np.all(np.isfinite(frequencies)):
        raise ValueError("quasienergies must be finite real numbers")
    if (np.iscomplexobj(weights) or not np.all(np.isfinite(weights))
            or np.any(weights < 0)):
        raise ValueError("weights must be finite nonnegative probabilities, not amplitudes")
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")

    frequencies = np.abs(frequencies)
    order = np.argsort(frequencies)
    frequencies, weights = frequencies[order], weights[order]
    grouped_frequencies, grouped_weights = [], []
    i = 0
    while i < frequencies.size:
        j = i + 1
        while j < frequencies.size and frequencies[j] - frequencies[i] <= atol:
            j += 1
        total_weight = weights[i:j].sum()
        if total_weight > 0:
            grouped_frequencies.append(np.average(frequencies[i:j], weights=weights[i:j]))
            grouped_weights.append(total_weight)
        i = j
    return np.asarray(grouped_frequencies), np.asarray(grouped_weights)


def select_unique_quasienergies(w_k, c_k, threshold=1e-6):
    w_k = np.asarray(w_k)
    c_k = np.asarray(c_k)

    order = np.argsort(w_k)
    w_k = w_k[order]
    c_k = c_k[order]

    w_sel = []
    c_sel = []
    i = 0
    n = len(w_k)

    while i < n:
        j = i + 1
        while j < n and abs(w_k[j] - w_k[i]) <= threshold:
            j += 1

        group = np.arange(i, j)
        best_idx = group[np.argmax(c_k[group])]
        w_sel.append(w_k[best_idx])
        c_sel.append(np.sum(c_k[group]))

        i = j

    return np.array(w_sel), np.array(c_sel)


def _flat_error_components(truth, p, estimated, q, frequency_scale):
    """Flat distance on the frequency line, divided by the reference mass.

    Solve the 1D transport problem as flow between adjacent sorted locations.
    A unit of mass costs distance/frequency_scale to move, or 1 to create/delete.
    This sparse LP is equivalent to the pairwise transport formulation of
    generalized Wasserstein-1 (Piccoli--Rossi, arXiv:1304.7014).
    """
    total = p.sum()
    locations, indices = np.unique(np.r_[truth, estimated], return_inverse=True)
    balance = np.zeros(locations.size)
    np.add.at(balance, indices[:len(p)], p / total)
    np.add.at(balance, indices[len(p):], -q / total)
    # Cancel weight at identical locations, then scale the residual mass so
    # tiny amplitude errors are not discarded by an absolute LP tolerance.
    mass_scale = np.abs(balance).sum()
    transport = missing = extra = 0.0
    if mass_scale > 0:
        size = locations.size
        gaps = np.diff(locations) / frequency_scale
        incidence = diags([np.ones(size - 1), -np.ones(size - 1)],
                          [0, -1], shape=(size, size - 1), format="csc")
        constraints = hstack([incidence, -incidence, eye(size), -eye(size)], format="csc")
        costs = np.r_[gaps, gaps, np.ones(2 * size)]
        solution = linprog(
            costs, A_eq=constraints, b_eq=balance / mass_scale,
            bounds=(0, None), method="highs",
            options={"primal_feasibility_tolerance": 1e-10,
                     "dual_feasibility_tolerance": 1e-10},
        )
        if not solution.success:
            raise RuntimeError(f"Flat-distance transport failed: {solution.message}")
        flow_end = 2 * (size - 1)
        transport = float(costs[:flow_end] @ solution.x[:flow_end] * mass_scale)
        missing = float(solution.x[flow_end:flow_end + size].sum() * mass_scale)
        extra = float(solution.x[flow_end + size:].sum() * mass_scale)
    return {"error_transport": transport, "error_missing": missing,
            "error_extra": extra, "error_unmatched": missing + extra,
            "reconstruction_error": transport + missing + extra}


def get_error_components(c_k, omega_k, c_k_exp, omega_k_exp, *,
                         frequency_scale=np.pi, group_atol=1e-8, metric="matching"):
    """Cosine-spectrum error: metric='flat' or legacy metric='matching'.

    'flat' is generalized Wasserstein-1: move weight at cost |w-v|/frequency_scale
    per unit, or delete/create it at unit cost, then divide by reference mass S.
    Weight may split across several peaks. Returns error_transport,
    error_missing, error_extra, error_unmatched and reconstruction_error.
    No independent probability normalization or finite-window smoothing is used.

    The default 'matching' preserves earlier callers and returns the original
    coefficient-sensitive partial 1:1 score, described below. The Heisenberg
    analysis explicitly selects 'flat' as its primary metric.

    Group |omega| degeneracies and sum nonnegative probability weights first.
    With reference total S, a real-to-real match (i,j) costs
      ((p_i+q_j)/2)*abs(w_i-v_j)/(S*frequency_scale) + abs(p_i-q_j)/S.
    An unmatched reference costs p_i/S; an unmatched estimate costs q_j/S.
    An augmented linear assignment minimizes the total over partial matchings.
    No weights are renormalized. frequency_scale must be fixed across a study;
    use pi/dt for samples spaced by dt (default pi assumes dt=1).

    Returns scalar components and counts after grouping. See README.md for the
    formula, interpretation, edge cases and usage examples.
    """
    if metric not in ("matching", "flat"):
        raise ValueError("metric must be 'flat' or 'matching'")
    if not np.isfinite(frequency_scale) or frequency_scale <= 0:
        raise ValueError("frequency_scale must be finite and positive")
    truth, p = group_cosine_spectrum(omega_k_exp, c_k_exp, atol=group_atol)
    estimated, q = group_cosine_spectrum(omega_k, c_k, atol=group_atol)
    total = p.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("The reference must have finite positive total probability weight")
    if not np.isfinite(q.sum()):
        raise ValueError("The estimate must have finite total probability weight")
    if metric == "flat":
        return _flat_error_components(truth, p, estimated, q, frequency_scale)
    n, m = len(p), len(q)
    frequency_cost = ((p[:, None] + q[None, :]) / (2 * total)
                      * (abs(truth[:, None] - estimated[None, :]) / frequency_scale))
    coefficient_cost = abs(p[:, None] - q[None, :]) / total

    # Dedicated dummy column/row for each missing/extra peak. The dummy-to-
    # dummy block fills unused slots at zero cost. Infinite entries forbid
    # assigning a peak to another peak's missing/extra slot.
    cost = np.full((n + m, n + m), np.inf)
    cost[:n, :m] = frequency_cost + coefficient_cost
    cost[np.arange(n), m + np.arange(n)] = p / total
    cost[n + np.arange(m), np.arange(m)] = q / total
    cost[n:, m:] = 0
    rows, columns = linear_sum_assignment(cost)
    matched = (rows < n) & (columns < m)
    true_indices, estimated_indices = rows[matched], columns[matched]
    missing, extra = np.ones(n, dtype=bool), np.ones(m, dtype=bool)
    missing[true_indices] = False
    extra[estimated_indices] = False

    error_omega = float(frequency_cost[true_indices, estimated_indices].sum())
    error_c_k = float(coefficient_cost[true_indices, estimated_indices].sum())
    error_missing = float(p[missing].sum() / total)
    error_extra = float(q[extra].sum() / total)
    return {
        "error_omega": error_omega, "error_c_k": error_c_k,
        "error_missing": error_missing, "error_extra": error_extra,
        "error_unmatched": error_missing + error_extra,
        "reconstruction_error": error_omega + error_c_k + error_missing + error_extra,
        "matched_peaks": int(matched.sum()), "missing_peaks": int(missing.sum()),
        "extra_peaks": int(extra.sum()),
    }


def get_error(c_k, omega_k, c_k_exp, omega_k_exp, *, frequency_scale=np.pi,
              group_atol=1e-8, metric="matching"):
    """Return the selected spectrum error; use metric='flat' for flat distance."""
    return get_error_components(c_k, omega_k, c_k_exp, omega_k_exp,
                                frequency_scale=frequency_scale,
                                group_atol=group_atol, metric=metric)["reconstruction_error"]


# PROBABLY THERE IS A BUG WITH THE FIT!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
def study_error(time, signal, c_k_exp, omega_k_exp, lam, left_lim = -np.pi, right_lim = np.pi, dt = 1, num_vu = 250, threshold=0.01) :
    num_points = np.size(signal) * dt
    Anm = Atomic_Norm_Minimization(time, signal)
    dw, x = Anm.scale_signal(signal, num_points / 2, left_lim , right_lim )
    p = Anm.get_polynomial(x, noise=True, lam=lam)
    nu = np.linspace(0, 1, num_vu)
    P = np.abs([np.sum(np.exp(-1j * 2 * np.pi * v * np.arange(np.size(x))) * p) for v in nu])
    P /= P.max()
    omega_Anm = Anm.scale_freq(nu, left_lim, right_lim, dw)

    filter = np.abs(1 - P)
    omega_ordered =  omega_Anm[np.argsort(filter)]
    P_ordered = P[np.argsort(filter)]
    omega_k = omega_ordered[np.abs(1 - P_ordered) < threshold]
    P_k = P_ordered[np.abs(1 - P_ordered) < threshold]

    omega_k = remove_near_freq(omega_k, P_k)[0]
    omega_k = omega_k[omega_k > 0]
    c_k = get_ck(time, signal, omega_k)        #######
    return get_error(c_k, omega_k, c_k_exp, omega_k_exp, frequency_scale=np.pi/dt), omega_k, c_k


