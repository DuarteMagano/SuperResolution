"""Noiseless cosine-spectrum analysis for report_Heisenberg.ipynb.

The positive-moment branch is specific to real, even, fully sampled analytical
Hadamard signals. It extracts a noiseless atomic-norm solution through the
Caratheodory--Fejer/Vandermonde decomposition, not a noisy SDP approximation.
References and the reduction are documented in the notebook's Section 2.1.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import toeplitz
from scipy.optimize import linear_sum_assignment, nnls
from scipy.signal import find_peaks

from Signal_Analysis.SignalAnalysis import group_cosine_spectrum, get_error_components


@dataclass
class SpectrumEstimate:
    frequencies: np.ndarray
    weights: np.ndarray
    status: str
    relative_residual: float
    rank: int = 0
    eigenvalues: np.ndarray = field(default_factory=lambda: np.array([]))
    grid: np.ndarray = field(default_factory=lambda: np.array([]))
    magnitude: np.ndarray = field(default_factory=lambda: np.array([]))


def anm_lambda(n_samples, noise_std=0.0):
    """Gaussian-noise rule for 1/2 ||y-x||_2^2 + lambda ||x||_A.

    Uses Bhaskar--Tang--Recht (2013), Eq. (3.5), for unnormalized atoms
    exp(i*w*t). noise_std is the per-sample standard deviation in y=P-1/2,
    not the standard deviation of 2P-1. The formula is a noise-based scale,
    not an oracle frequency-error optimum. For exact data return 0, meaning
    use constrained noiseless ANM, NOT unregularized least squares alone.
    """
    if int(n_samples) != n_samples or n_samples < 1:
        raise ValueError("n_samples must be a positive integer")
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and nonnegative")
    if noise_std == 0:
        return 0.0
    if n_samples <= 3:
        raise ValueError("The finite-sample Gaussian rule requires n_samples > 3")
    log_n = np.log(n_samples)
    return float(noise_std * (1 + 1 / log_n)
                 * np.sqrt(n_samples * (log_n + np.log(4 * np.pi * log_n))))


def _samples(time, probability):
    time = np.asarray(time, dtype=float)
    probability = np.real_if_close(np.asarray(probability))
    if time.ndim != 1 or probability.shape != time.shape or time.size < 3:
        raise ValueError("time and probability must be matching 1D arrays with >=3 samples")
    if np.iscomplexobj(probability) or not np.all(np.isfinite(probability)):
        raise ValueError("probability must be finite and real")
    dt = time[1] - time[0]
    if not np.all(np.isfinite(time)) or dt <= 0 or not np.allclose(np.diff(time), dt):
        raise ValueError("time must be a finite increasing uniform grid")
    return time, probability.astype(float), dt


def fit_probability_weights(time, probability, frequencies):
    """Fit 2P-1 = sum p_k*cos(w_k*t), with nonnegative p and no rescaling."""
    frequencies = np.asarray(frequencies)
    if frequencies.size == 0:
        return np.array([]), 1.0
    design = np.cos(np.outer(time, frequencies))
    target = 2 * np.asarray(probability) - 1
    weights, residual = nnls(design, target, maxiter=max(100, 10 * frequencies.size))
    return weights, float(residual / max(np.linalg.norm(target), np.finfo(float).eps))


def recover_noiseless_anm(time, probability, rank_rtol=1e-11):
    """Extract the positive noiseless ANM measure from its observed moments.

    For y_m=P(m*dt)-1/2, y_m=sum_g p_g*cos(w_g*m*dt)/2. Its two-sided
    exponential coefficients are nonnegative, so ||y||_A=y_0. The observed
    Toeplitz matrix C_ij=y_(i-j) is PSD. If rank(C)<size(C), its positive
    Vandermonde measure is unique and is an exact atomic-norm minimizer.
    The shift-invariance eigenproblem computes this decomposition without an
    SDP solve or a dual-polynomial peak threshold. No true frequencies, true
    weights, or true model order enter this estimator.
    """
    time, probability, dt = _samples(time, probability)
    n = time.size
    middle = n // 2
    if n % 2 != 1 or not np.allclose(time, dt * np.arange(-middle, middle + 1)):
        raise ValueError("Noiseless positive-moment ANM needs the full symmetric grid -M..M")
    if not np.allclose(probability, probability[::-1], rtol=0, atol=1e-11):
        raise ValueError("Noiseless positive-moment ANM requires an even signal")
    if not np.isfinite(rank_rtol) or rank_rtol <= 0:
        raise ValueError("rank_rtol must be finite and positive")
    y = probability - .5
    moment_matrix = toeplitz(y[middle:])
    eigenvalues, eigenvectors = np.linalg.eigh(moment_matrix)
    scale = max(abs(eigenvalues).max(), np.finfo(float).eps)
    cutoff = max(rank_rtol, 10 * len(eigenvalues) * np.finfo(float).eps) * scale
    if eigenvalues[0] < -10 * cutoff:
        raise ValueError("Moment matrix is not PSD: use a noisy ANM model for these data")
    rank = int(np.count_nonzero(eigenvalues > cutoff))
    if rank == 0 or rank == len(eigenvalues):
        return SpectrumEstimate(np.array([]), np.array([]), "unresolved: full/zero rank",
                                1.0, rank, eigenvalues)
    basis = eigenvectors[:, -rank:]
    shift = np.linalg.lstsq(basis[:-1], basis[1:], rcond=None)[0]
    roots = np.linalg.eigvals(shift)
    signed = np.angle(roots) / dt
    frequencies, _ = group_cosine_spectrum(signed, np.ones(rank), atol=1e-7 / dt)
    weights, residual = fit_probability_weights(time, probability, frequencies)
    keep = weights > 0
    return SpectrumEstimate(frequencies[keep], weights[keep], "resolved numerical rank",
                            residual, rank, eigenvalues)


def recover_dft(time, probability, peak_rtol=1e-6):
    """Local peaks on the native DFT bins; no padding or true model order.

    Fit probability weights jointly on the original samples, rather than
    treating peak heights (which suffer leakage) as normalized probabilities.
    """
    time, probability, dt = _samples(time, probability)
    if not np.isfinite(peak_rtol) or not 0 <= peak_rtol < 1:
        raise ValueError("peak_rtol must lie in [0, 1)")
    grid = 2 * np.pi * np.fft.rfftfreq(time.size, dt)
    magnitude = abs(np.fft.rfft(probability - .5)) / time.size
    padded = np.r_[-np.inf, magnitude, -np.inf]
    indices = find_peaks(padded, height=peak_rtol * magnitude.max())[0] - 1
    frequencies = grid[indices]
    weights, residual = fit_probability_weights(time, probability, frequencies)
    keep = weights > 0
    return SpectrumEstimate(frequencies[keep], weights[keep], "native DFT peaks", residual,
                            grid=grid, magnitude=magnitude)


def reconstruction_error_components(estimate, reference_frequencies, reference_weights,
                                    frequency_scale=np.pi):
    """Shared partial-matching metric; no duplicate scoring implementation."""
    return get_error_components(
        estimate.weights, estimate.frequencies, reference_weights, reference_frequencies,
        frequency_scale=frequency_scale,
    )


def compare_spectra(estimate, reference_frequencies, reference_weights, dt=1, target=.1):
    """Partial-matching metric plus separate all-lines frequency diagnostics.

    reconstruction_error optimizes frequency, coefficient and unmatched costs. The
    additional frequency_error diagnostic uses one-to-one matching, reference
    weights and errors capped at 1; missing lines receive error 1. Its separate
    all-lines criterion requires every frequency, with no extras, to pass 10%.
    At zero frequency this diagnostic uses pi/dt as its absolute error scale.
    """
    truth = np.asarray(reference_frequencies)
    weights = np.asarray(reference_weights)
    scale = np.where(truth > 1e-12 / dt, truth, np.pi / dt)
    errors = np.full(truth.size, np.inf)
    fitted_weights = np.zeros(truth.size)
    matched_columns = np.array([], dtype=int)
    if estimate.frequencies.size:
        cost = abs(truth[:, None] - estimate.frequencies[None, :]) / scale[:, None]
        rows, matched_columns = linear_sum_assignment(cost)
        errors[rows] = cost[rows, matched_columns]
        fitted_weights[rows] = estimate.weights[matched_columns]
    unmatched = np.ones(estimate.weights.size, dtype=bool)
    unmatched[matched_columns] = False
    total = weights.sum()
    weighted_error = float(weights @ np.minimum(errors, 1) / total)
    weight_error = float((abs(fitted_weights - weights).sum()
                          + estimate.weights[unmatched].sum()) / total)
    complete = estimate.frequencies.size == truth.size and np.all(errors < target)
    combined = reconstruction_error_components(estimate, truth, weights, frequency_scale=np.pi/dt)
    return {**combined, "metric_below_target": bool(combined["reconstruction_error"] < target),
            "frequency_error": weighted_error, "worst_frequency_error": float(errors.max()),
            "weight_error": weight_error, "n_lines": int(estimate.frequencies.size),
            "missing_lines": max(0, int(truth.size - estimate.frequencies.size)),
            "extra_lines": max(0, int(estimate.frequencies.size - truth.size)),
            "all_lines_below_target": bool(complete), "signal_residual": estimate.relative_residual}


def window_study(reference_frequencies, reference_weights, period, half_windows,
                 methods=("DFT", "ANM"), rank_rtol=1e-11, peak_rtol=1e-6):
    """Generate ideal samples, estimate without truth, then score against truth."""
    rows = []
    estimates = {}
    for m in half_windows:
        if int(m) != m or m < 1:
            raise ValueError("half_windows must contain positive integer period counts")
        time = period * np.arange(-int(m), int(m) + 1)
        probability = .5 * (1 + np.cos(np.outer(time, reference_frequencies)) @ reference_weights)
        for method in methods:
            if method == "ANM":
                estimate = recover_noiseless_anm(time, probability, rank_rtol)
            elif method == "DFT":
                estimate = recover_dft(time, probability, peak_rtol)
            else:
                raise ValueError("method must be DFT or ANM")
            row = {"method": method, "half_window_periods": int(m),
                   "half_window": float(m * period), "n_samples": time.size,
                   "lambda": anm_lambda(time.size) if method == "ANM" else np.nan,
                   "rank": estimate.rank, "status": estimate.status}
            row.update(compare_spectra(estimate, reference_frequencies, reference_weights, period))
            rows.append(row)
            estimates[method, int(m)] = estimate
    return rows, estimates
