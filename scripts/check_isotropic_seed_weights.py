"""Sweep the notebook's isotropic three-spin model without changing its seed.

Run: MPLCONFIGDIR=/tmp/superresolution-mpl .venv/bin/python scripts/check_isotropic_seed_weights.py
"""

import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Quantum_Simulation.Floquet import Floquet_Heisenberg_Simulation
from Signal_Analysis.SignalAnalysis import group_cosine_spectrum


def evaluate_seed(seed, rtol=1e-11, atol=1e-13):
    rng = np.random.RandomState(seed)
    h = rng.uniform(1, -1, size=3)
    scalar_J = rng.uniform(-1, 1, size=(3, 3))
    J = np.repeat(scalar_J[..., None], 3, axis=-1)
    simulation = Floquet_Heisenberg_Simulation(1, [h, J], dimension=3)
    energies, modes = simulation.analytical_solution(rtol=rtol, atol=atol)
    frequencies, weights = group_cosine_spectrum(energies, np.abs(modes[0]) ** 2)
    expected_frequency = abs(scalar_J[0, 1] + scalar_J[1, 2])
    protected = np.argmin(abs(frequencies - expected_frequency))
    if abs(frequencies[protected] - expected_frequency) > 1e-8:
        raise AssertionError(f"Protected line not found for seed {seed}")
    other_indices = np.delete(np.arange(weights.size), protected)
    other_indices = other_indices[np.argsort(weights[other_indices])[::-1]]
    other_weights = weights[other_indices]
    if len(other_weights) != 3:
        raise AssertionError(f"Expected four distinct cosine lines for seed {seed}")
    if not np.isclose(weights.sum(), 1, rtol=0, atol=1e-10):
        raise AssertionError(f"Weights not normalized for seed {seed}")
    row = {"seed": seed, "h0": h[0], "h1": h[1], "h2": h[2],
           "J01": scalar_J[0, 1], "J12": scalar_J[1, 2],
           "protected_frequency": frequencies[protected],
           "protected_weight": weights[protected],
           "largest_other_weight": other_weights[0],
           "second_other_weight": other_weights[1],
           "third_other_weight": other_weights[2],
           "combined_small_weights": other_weights[1:].sum()}
    for i, (frequency, weight) in enumerate(zip(frequencies, weights)):
        row[f"frequency_{i}"] = frequency
        row[f"weight_{i}"] = weight
    return row


def main():
    output = ROOT / "Files" / "isotropic_seed_sweep"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(500):
        rows.append(evaluate_seed(seed))
        if (seed + 1) % 100 == 0:
            print(f"Completed {seed + 1}/500 seeds", flush=True)
    previous_example = evaluate_seed(2026)
    with (output / "weights.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows + [previous_example])

    dominant = np.array([row["largest_other_weight"] for row in rows])
    small = np.array([row["combined_small_weights"] for row in rows])
    worst = sorted(rows, key=lambda row: row["combined_small_weights"], reverse=True)[:5]
    # Check the exceptional cases at tighter integration tolerances.
    tight_errors = {}
    for row in worst:
        tight = evaluate_seed(row["seed"], rtol=2e-13, atol=2e-15)
        keys = ["protected_weight", "largest_other_weight",
                "second_other_weight", "third_other_weight"]
        error = max(abs(row[key] - tight[key]) for key in keys)
        tight_errors[str(row["seed"])] = error
        if error > 1e-8:
            raise AssertionError(f"Tighter integration changed weights for seed {row['seed']}")
    summary = {
        "seeds": "0 through 499; seed 2026 saved separately in CSV",
        "dimension": 3, "T": 1, "initial_state": "|000>",
        "largest_other_weight_quantiles": {
            str(q): float(np.quantile(dominant, q)) for q in [0, .1, .25, .5, .75, .9, 1]},
        "small_weight_sum_below_threshold": {
            str(threshold): {"count": int(np.sum(small < threshold)),
                             "fraction": float(np.mean(small < threshold))}
            for threshold in [.0001, .001, .01, .05, .1]},
        "max_protected_weight_error": float(max(abs(row["protected_weight"] - .25) for row in rows)),
        "worst_five": worst,
        "tight_integration_weight_changes": tight_errors,
        "seed_2026": previous_example,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    axes[0].hist(dominant, bins=np.linspace(0, .75, 31), color="#3875a8", edgecolor="white")
    axes[0].axvline(.75, color="#c55a31", linestyle="--", label="All remaining weight in one line")
    axes[0].set(xlabel="Largest weight excluding the protected 0.25 line",
                ylabel="Number of seeds", title="Distribution across 500 seeds")
    axes[0].legend(fontsize=8)
    axes[1].scatter(np.arange(500), small, s=10, alpha=.65, color="#3875a8")
    axes[1].axhline(.01, color="#c55a31", linestyle="--", label="Combined weight = 0.01")
    axes[1].set(xlabel="Random seed", ylabel="Combined weight of the two smaller lines",
                yscale="log", title="How negligible are the other two lines?")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(output / "seed_weights.png", dpi=180)
    plt.close(fig)
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in ["worst_five", "seed_2026"]}, indent=2))
    print("seed | protected | largest other | next | smallest", flush=True)
    for row in [rows[0], rows[1], rows[2], previous_example, *worst]:
        print(f"{row['seed']:4d} | {row['protected_weight']:.9f} | "
              f"{row['largest_other_weight']:.9f} | {row['second_other_weight']:.9f} | "
              f"{row['third_other_weight']:.9f}")
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
