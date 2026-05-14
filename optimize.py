"""
Parameter optimisation using the trained EnergyMLP as a surrogate model.

Strategy
--------
The surrogate model predicts [co2_kg_h, thermal_efficiency] for any combination
of operating parameters. The objective function minimises a weighted sum:

    J = w_co2 * (co2_kg_h / co2_ref) - w_eff * (thermal_efficiency / eff_ref)

where the reference values centre the two terms on the same scale.

To avoid getting stuck in local minima, the optimiser is run from
`n_restarts` random starting points inside the feasible bounds; the global
best result is reported.

Controllable parameters (optimisation variables)
-------------------------------------------------
  turbine_inlet_temp  [900, 1100] °C
  ambient_temp        [-6,   37]  °C   (treated as controllable scenario variable)
  load_factor         [0.4,  1.0] fraction
  compressor_ratio    [10,   18]  dimensionless
  fuel_flow           [10,   30]  kg/s
  ambient_humidity    [24,  100]  %
"""

import numpy as np
import matplotlib.pyplot as plt
import joblib
import torch
from scipy.optimize import minimize, Bounds

from model import EnergyMLP
from preprocessing import FEATURE_COLS, TARGET_COLS


# Objective weights (must sum to 1.0)
W_CO2 = 0.6    # penalise CO2 more heavily than lost efficiency
W_EFF = 0.4

# Normalisation references (mid-range operating-point values, original units)
CO2_REF = 150_000.0   # kg/h — approximate mid-range for this turbine class
EFF_REF  = 0.38       # fraction — mid-range thermal efficiency

BOUNDS = [
    (900.0,  1100.0),   # turbine_inlet_temp [°C]
    (-6.0,    37.0),    # ambient_temp [°C]
    (0.4,     1.0),     # load_factor
    (10.0,   18.0),     # compressor_ratio
    (10.0,   30.0),     # fuel_flow [kg/s]
    (24.0,  100.0),     # ambient_humidity [%]
]

PARAM_LABELS = [
    "Turbine inlet temp [°C]",
    "Ambient temp [°C]",
    "Load factor",
    "Compressor ratio",
    "Fuel flow [kg/s]",
    "Ambient humidity [%]",
]


def _load_artifacts(
    model_path: str = "model.pth",
    scaler_x_path: str = "scaler_X.pkl",
    scaler_y_path: str = "scaler_y.pkl",
) -> tuple[EnergyMLP, object, object]:
    model = EnergyMLP()
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    scaler_X = joblib.load(scaler_x_path)
    scaler_y = joblib.load(scaler_y_path)
    return model, scaler_X, scaler_y


def _predict(
    params: np.ndarray,
    model: EnergyMLP,
    scaler_X,
    scaler_y,
) -> tuple[float, float]:
    """Return (co2_kg_h, thermal_efficiency) for a single operating point."""
    x_scaled = scaler_X.transform(params.reshape(1, -1))
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32)
    with torch.no_grad():
        y_scaled = model(x_tensor).numpy()
    co2, eff = scaler_y.inverse_transform(y_scaled)[0]
    return float(co2), float(eff)


def _objective(params: np.ndarray, model, scaler_X, scaler_y) -> float:
    co2, eff = _predict(params, model, scaler_X, scaler_y)
    # Minimise CO2 while maximising efficiency (subtract efficiency term)
    return W_CO2 * (co2 / CO2_REF) - W_EFF * (eff / EFF_REF)


def optimize_parameters(
    n_restarts: int = 10,
    model_path: str = "model.pth",
    scaler_x_path: str = "scaler_X.pkl",
    scaler_y_path: str = "scaler_y.pkl",
    plot_path: str = "optimierung_ergebnis.png",
) -> dict:
    """
    Find the operating-point that minimises CO2 while maximising efficiency.

    Parameters
    ----------
    n_restarts : int
        Number of random restarts for the L-BFGS-B optimiser.
    model_path, scaler_x_path, scaler_y_path : str
        Paths to saved model and scaler artefacts.
    plot_path : str
        Where to save the comparison bar chart.

    Returns
    -------
    dict
        Keys: 'params', 'co2_kg_h', 'thermal_efficiency', 'objective_value'
    """
    model, scaler_X, scaler_y = _load_artifacts(model_path, scaler_x_path, scaler_y_path)
    print(f"Loaded model from '{model_path}'\n")

    rng    = np.random.default_rng(seed=0)
    lo     = np.array([b[0] for b in BOUNDS])
    hi     = np.array([b[1] for b in BOUNDS])

    best_result = None
    best_score  = float("inf")

    print(f"Running {n_restarts} optimisation restarts …")
    for i in range(n_restarts):
        x0 = rng.uniform(lo, hi)
        result = minimize(
            fun=_objective,
            x0=x0,
            args=(model, scaler_X, scaler_y),
            method="L-BFGS-B",
            bounds=BOUNDS,
            options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8},
        )
        if result.fun < best_score:
            best_score  = result.fun
            best_result = result

    opt_params = best_result.x
    opt_co2, opt_eff = _predict(opt_params, model, scaler_X, scaler_y)

    # Baseline: mid-range operating point
    mid_params = (lo + hi) / 2.0
    mid_co2, mid_eff = _predict(mid_params, model, scaler_X, scaler_y)

    print("\n── Optimisation result ──────────────────────────────────")
    for label, val in zip(PARAM_LABELS, opt_params):
        print(f"  {label:<30} {val:>10.3f}")
    print(f"\n  Predicted CO2 emissions : {opt_co2:>10,.1f} kg/h")
    print(f"  Predicted efficiency    : {opt_eff:>10.4f}  ({opt_eff*100:.2f} %)")
    print(f"\n  Baseline CO2 emissions  : {mid_co2:>10,.1f} kg/h  (mid-range point)")
    print(f"  Baseline efficiency     : {mid_eff:>10.4f}  ({mid_eff*100:.2f} %)")
    co2_reduction = 100 * (mid_co2 - opt_co2) / mid_co2 if mid_co2 else 0
    eff_gain      = 100 * (opt_eff - mid_eff) / mid_eff  if mid_eff else 0
    print(f"\n  CO2 reduction : {co2_reduction:+.1f} %")
    print(f"  Efficiency gain: {eff_gain:+.1f} %")
    print("─────────────────────────────────────────────────────────")

    # ── Comparison bar chart ──────────────────────────────────────────────────
    categories   = ["CO2 (kg/h)", "Efficiency (×10⁴)"]
    baseline_vals = [mid_co2,       mid_eff * 1e4]
    optimal_vals  = [opt_co2,       opt_eff * 1e4]

    x_pos = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x_pos - width / 2, baseline_vals, width, label="Baseline (mid-range)", color="#5B8DB8")
    ax.bar(x_pos + width / 2, optimal_vals,  width, label="Optimised",           color="#2E8B57")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(categories)
    ax.set_title("Baseline vs. Optimised operating point")
    ax.set_ylabel("Value")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Comparison chart saved: {plot_path}")

    return {
        "params":            dict(zip(FEATURE_COLS, opt_params)),
        "co2_kg_h":          opt_co2,
        "thermal_efficiency": opt_eff,
        "objective_value":   best_score,
    }


if __name__ == "__main__":
    optimize_parameters()
