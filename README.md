# SuperResolution

Super resolution techniques for quantum simulation.

## Model I: Two-level system driven by Circular Polarized Field

- We are working the Hamiltonian of eq 5.1 of the thesis report., for which you’ve calculated the quasi energies. But there is still some confusion about the numerical values… So, write down what are the numerical values for parameters that you are using for the simulation and what are the numerical values of the quasi-energies (and corresponding periods).
- Plot the **analytical** signal for the span of several periods (no trotter error, no hardware noise).
- Recover the frequencies from DFT and ANM, plotting the reconstruction error as a function of the time window (similar to your plot 5.4.a). Write down explicitly the parameters of your simulation. Be careful choosing the hyperparameter lambda. Make sure that, for large enought times, the error in the DFT converges to that of the ANM. Conclude what is the minimum time  window for which the ANM provides “good” results.
- Fixing the time window to the value concluded in the previous point, try out different trotter formulas. You can test first and second orders, and permute the order of the terms. No need to go to a very high number of Trotter steps (this will never be used on hardware). Show the signal as a function of time and the corresponding error. (Do not include hardware noise: the gate decomposition is not relevant at this point)
- Do the same as above, but plot the reconstruction error from both the DFT and the ANM.
- Repeat the previous two points, but now with some gate error. See qiskit guidelines on how to introduce noise. Repeat for different levels of noise.
- Select the Trotter formula that achieves the smallest DFT and ANM reconstruction errors (the best formulas might not be the same for the two methods).
- Focusing on those formulas, do a detailed rounded of gate optimization. Ask for help!

## Model II: Heisenberg model with three qubits

## Model III: Single-impurity model

## Write paper


# Documentation 

## Project structure
- README.md — project overview, usage and documentation.
- requirements.txt - libraries used
- report.ipynb — notebook with results.
- Files/ — results of quantum simulations in txt files
- Quantum_Simulation/ — core simulation code:
  - Floquet.py — driven two-level (Floquet) model implementations.
  - HeisenbergTimeIndependent.py — time-independent Heisenberg 3-qubit model.
- Signal_Analysis/ — analysis routines:
  - SignalAnalysis.py — DFT/ANM/CS implementations, frequency extraction and error metrics.
- utils/ — miscellaneous helpers:
  - NoiseVisualization.py — functions to visualize noise models in quantum hardware.



## Spectral reconstruction error

The reconstruction score measures frequency displacement, coefficient mismatch,
missing peaks, and extra peaks. It is implemented by `get_error_components` and
`get_error` in [SignalAnalysis.py](Signal_Analysis/SignalAnalysis.py).
[AnalyticalSpectrum.py](Signal_Analysis/AnalyticalSpectrum.py) uses the same
implementation for the DFT/ANM window studies in `report_Heisenberg.ipynb`.

### Inputs and frequency scale

Write the reference and estimated cosine spectra as

$$
P_0(t)=\frac12\left(1+\sum_i p_i\cos(\omega_i t)\right),\qquad
\widehat P_0(t)=\frac12\left(1+\sum_j q_j\cos(\nu_j t)\right).
$$

The coefficients are **nonnegative probability weights**, not complex amplitudes
or raw DFT heights. Before matching, the implementation groups equal absolute
frequencies, including opposite-sign pairs, and sums their weights. The default
absolute grouping tolerance is `1e-8` in angular-frequency units. Exactly
zero-weight groups are omitted. Supply frequencies in the principal sampled
band; the function folds signs but does not fold arbitrary sampling aliases.

Let $S=\sum_i p_i>0$. The weights are not automatically normalized: an incorrect
estimated total weight remains part of the error. Choose a fixed positive angular
frequency scale $\Omega_s$ for the entire comparison. For sampling interval
$\Delta t$, the notebook uses the Nyquist frequency
$\Omega_s=\pi/\Delta t$. In the stroboscopic analysis, $\Delta t=T$.
The API default `frequency_scale=np.pi` assumes unit sampling interval.

This scale stays fixed when the observation window changes and remains defined
for a reference consisting only of a zero-frequency peak.

### Definition

For a **partial one-to-one matching** $\mathcal M$, define

$$
E_\omega(\mathcal M)=\frac{1}{S}\sum_{(i,j)\in\mathcal M}
\frac{p_i+q_j}{2}\frac{|\omega_i-\nu_j|}{\Omega_s},
$$

$$
E_c(\mathcal M)=\frac{1}{S}\sum_{(i,j)\in\mathcal M}|p_i-q_j|,
\qquad
E_{\mathrm{missing}}(\mathcal M)=\frac{1}{S}\sum_{i\text{ unmatched}}p_i,
\qquad
E_{\mathrm{extra}}(\mathcal M)=\frac{1}{S}\sum_{j\text{ unmatched}}q_j.
$$

The returned score is

$$
E=\min_{\mathcal M}\left(E_\omega+E_c+E_{\mathrm{missing}}+E_{\mathrm{extra}}\right).
$$

A peak is never reused. Matching is optimized for the **combined cost**, rather
than choosing nearest frequencies first. Peaks can remain unmatched even when
the two spectra contain the same number of peaks, if missing-plus-extra cost is
lower than pairing them. Frequency displacement is weighted by the average of
the true and estimated coefficients. Missing and extra penalties depend on
weight, including at zero frequency.

This is a normalized reconstruction score, not a claim that all mathematical
metric axioms hold. Leaving every peak unmatched gives the bound
$0\leq E\leq1+\sum_j q_j/S$; if both spectra have the same total weight, $E\leq2$.
The notebook's `E < 0.1` threshold applies to this aggregate score. It does **not**
mean that every frequency has less than 10% relative error. A separate all-lines
diagnostic checks that stricter condition. Small-weight missing peaks may
appropriately contribute little to the aggregate score.

### Assignment implementation

With $n$ reference peaks and $m$ estimated peaks, the function constructs an
$(n+m)\times(n+m)$ cost matrix:

1. The upper-left block contains the pair costs from $E_\omega+E_c$.
2. Each reference has its own dummy column with cost $p_i/S$ for a missing peak.
3. Each estimate has its own dummy row with cost $q_j/S$ for an extra peak.
4. Dummy-to-dummy costs are zero; invalid dummy assignments have infinite cost.

[`scipy.optimize.linear_sum_assignment`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)
finds the minimum-cost assignment. The implementation tracks matched **indices**
and returns each contribution and the matched/missing/extra peak counts after
grouping. An empty estimate gives $E=1$. An empty or zero-total-weight reference,
negative/nonfinite weights, complex amplitudes, or a nonpositive/nonfinite
frequency scale raises `ValueError`.

### Usage

```python
import numpy as np
from Signal_Analysis.SignalAnalysis import get_error, get_error_components

# c_hat and c_true contain probability weights. Use the actual sample spacing.
error = get_error(c_hat, omega_hat, c_true, omega_true,
                  frequency_scale=np.pi / T)
parts = get_error_components(c_hat, omega_hat, c_true, omega_true,
                             frequency_scale=np.pi / T)

# Scalar fields: error_omega, error_c_k, error_missing, error_extra,
# error_unmatched (missing + extra), reconstruction_error,
# matched_peaks, missing_peaks, extra_peaks.
```

Examples with unit sampling interval:

```python
# Missing a weak peak incurs only its missing weight.
get_error([0.999], [1.0], [0.999, 0.001], [1.0, 2.0])  # 0.001

# An extra DC peak is penalized, even though its frequency is zero.
get_error([1.0, 0.2], [1.0, 0.0], [1.0], [1.0])  # 0.2

# Duplicate-frequency weights are summed, independent of input order.
get_error([1.0, 0.2], [1.0, 1.0], [1.0], [1.0])  # approximately 0.2

# No reconstructed peaks: all reference weight is missing.
get_error([], [], [1.0], [0.0])  # 1.0
```

The four positional arguments remain compatible with earlier calls, but the
score replaces the old nearest-neighbour definition. Previous numerical scores
and threshold crossings are not directly comparable; rerun the analysis after
updating. The notebook records the scale and metric in its saved parameters.

Regression tests cover the counterexamples above, one-to-one matching, sign and
duplicate grouping, zero-frequency references, invalid inputs, permutation and
weight-scale invariance, and agreement with exhaustive partial matching on small
spectra:

```bash
.venv/bin/python -m unittest discover -s tests -v
MPLCONFIGDIR=/tmp/superresolution-mpl .venv/bin/python scripts/run_heisenberg_analytical_section.py
```

## Setup
Run these commands to create and activate a virtual environment, then install packages from `requirements.txt`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To access IBM Quantum Processors, create secret.json with following content
{
    "TOKEN": "your_token",
    "INSTANCE":"your_instance"
}

To generate a token and an instance sign in on https://quantum.cloud.ibm.com/
