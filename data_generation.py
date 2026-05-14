"""
Realistic gas turbine dataset generation based on the UCI Gas Turbine CO2 Emission
Data Set characteristics (Kaya & Fıçıcı, 2012). Uses physics-based equations from
the Brayton cycle to produce physically consistent training samples.

Dataset features (inputs):
  turbine_inlet_temp  – Turbine inlet temperature [°C], primary efficiency driver
  ambient_temp        – Ambient temperature [°C], affects air density & intake work
  load_factor         – Fraction of rated capacity demanded [0.4–1.0]
  compressor_ratio    – Compressor pressure ratio, determines ideal cycle efficiency
  fuel_flow           – Fuel mass flow rate [kg/s]
  ambient_humidity    – Relative humidity [%], affects combustion slightly

Targets (outputs to predict and optimise):
  co2_kg_h            – CO2 emissions [kg/h] — minimise this
  thermal_efficiency  – Plant thermal efficiency [fraction] — maximise this
"""

import numpy as np
import pandas as pd


# ── Physical constants ────────────────────────────────────────────────────────
GAMMA = 1.4                    # Heat capacity ratio for air
LHV_NATURAL_GAS = 50.0        # Lower heating value of natural gas [MJ/kg]
CO2_EMISSION_FACTOR = 2.75    # kg CO2 per kg natural gas burned
RATED_POWER_MW = 200.0        # Nominal plant capacity [MW]


def _brayton_efficiency(compressor_ratio: np.ndarray) -> np.ndarray:
    """Ideal Brayton cycle thermal efficiency from pressure ratio."""
    return 1.0 - (1.0 / compressor_ratio ** ((GAMMA - 1.0) / GAMMA))


def _real_efficiency(
    compressor_ratio: np.ndarray,
    turbine_inlet_temp: np.ndarray,
    ambient_temp: np.ndarray,
    ambient_humidity: np.ndarray,
) -> np.ndarray:
    """
    Real plant efficiency incorporating:
      - Ideal Brayton limit from pressure ratio
      - TIT bonus (higher flame temp raises work output)
      - Ambient temperature penalty (hot air is less dense → lower mass flow)
      - Humidity effect (small positive effect on turbine expansion)
    """
    eta_ideal = _brayton_efficiency(compressor_ratio)

    # TIT scales real efficiency between 0.65 and 0.95 of ideal
    tit_norm = (turbine_inlet_temp - 900.0) / 200.0          # 0 at 900°C, 1 at 1100°C
    tit_factor = 0.65 + 0.30 * np.clip(tit_norm, 0.0, 1.0)

    # Each +10°C above 15°C costs ~0.5 percentage points
    ambient_penalty = 1.0 - 0.005 * (ambient_temp - 15.0) / 10.0

    # Humidity has a small beneficial effect (steam expands and adds mass)
    humidity_factor = 1.0 + 0.002 * (ambient_humidity - 50.0) / 50.0

    eta_real = eta_ideal * tit_factor * ambient_penalty * humidity_factor
    return np.clip(eta_real, 0.28, 0.48)


def generate_data(n_samples: int = 15000, save_path: str = "data.csv") -> pd.DataFrame:
    """
    Generate a synthetic gas turbine operations dataset.

    Parameters
    ----------
    n_samples : int
        Number of operating-point samples to generate.
    save_path : str
        CSV file path for saving the dataset.

    Returns
    -------
    pd.DataFrame
        Generated dataset with input features and target columns.
    """
    rng = np.random.default_rng(seed=42)

    # ── Input features ────────────────────────────────────────────────────────
    turbine_inlet_temp = rng.uniform(900.0, 1100.0, n_samples)    # °C
    ambient_temp       = rng.uniform(-6.0,  37.0,   n_samples)    # °C
    load_factor        = rng.uniform(0.4,   1.0,    n_samples)    # fraction
    compressor_ratio   = rng.uniform(10.0,  18.0,   n_samples)    # dimensionless
    fuel_flow          = rng.uniform(10.0,  30.0,   n_samples)    # kg/s
    ambient_humidity   = rng.uniform(24.0,  100.0,  n_samples)    # %

    # ── Derived physics ───────────────────────────────────────────────────────
    thermal_efficiency = _real_efficiency(
        compressor_ratio, turbine_inlet_temp, ambient_temp, ambient_humidity
    )

    # Power output [MW] from fuel flow, heating value, and efficiency
    power_mw = fuel_flow * LHV_NATURAL_GAS * 1e6 * thermal_efficiency / 1e6
    power_mw = np.clip(power_mw, 5.0, RATED_POWER_MW)

    # CO2 from combustion of natural gas [kg/h]
    co2_kg_h = fuel_flow * CO2_EMISSION_FACTOR * 3600.0

    # ── Measurement noise (realistic sensor uncertainty) ─────────────────────
    # Efficiency: ±0.3 percentage-point sensor noise
    thermal_efficiency += rng.normal(0.0, 0.003, n_samples)
    thermal_efficiency  = np.clip(thermal_efficiency, 0.28, 0.48)

    # CO2 analyser: ±1% relative noise
    co2_kg_h += rng.normal(0.0, 0.01 * co2_kg_h.mean(), n_samples)
    co2_kg_h  = np.clip(co2_kg_h, 0.0, None)

    df = pd.DataFrame({
        "turbine_inlet_temp":  turbine_inlet_temp,
        "ambient_temp":        ambient_temp,
        "load_factor":         load_factor,
        "compressor_ratio":    compressor_ratio,
        "fuel_flow":           fuel_flow,
        "ambient_humidity":    ambient_humidity,
        "co2_kg_h":            co2_kg_h,
        "thermal_efficiency":  thermal_efficiency,
    })

    df.to_csv(save_path, index=False)
    print(f"Dataset saved: {save_path}  ({n_samples:,} samples)")
    print(df.describe().round(3))
    return df


if __name__ == "__main__":
    generate_data()
