"""
AI-Driven Gas Turbine Optimisation — Full Pipeline
====================================================
This script orchestrates four sequential steps to train a neural network
surrogate model and then use it to find operating parameters that minimise
CO2 emissions while maximising thermal efficiency.

════════════════════════════════════════════════════════════════════════════════
HOW TO TRAIN THE MODEL
════════════════════════════════════════════════════════════════════════════════

Quick start (re-run the entire pipeline):
    python main.py

Run individual steps:
    python data_generation.py   # generate / regenerate the dataset
    python preprocessing.py     # re-split and re-scale the data
    python train.py             # retrain the neural network
    python optimize.py          # find the optimal operating point

Adjusting key hyperparameters in main():
────────────────────────────────────────

1. Dataset size
   generate_data(n_samples=15000, ...)
   More samples → smoother gradients, slower generation.
   Recommended range: 10 000 – 50 000.

2. Training epochs
   train_model(epochs=150, ...)
   The early-stopping mechanism will halt training earlier if the validation
   loss does not improve, so setting epochs high is safe.

3. Batch size
   train_model(batch_size=64, ...)
   Smaller batches → noisier but sometimes better-generalising gradients.
   Powers of 2 (32, 64, 128) work best with GPU memory alignment.

4. Learning rate
   train_model(learning_rate=1e-3, ...)
   The ReduceLROnPlateau scheduler will halve this automatically when training
   stalls, so 1e-3 is a robust default. If val-loss diverges, try 3e-4.

5. Early-stopping patience
   train_model(patience=15, ...)
   Number of consecutive epochs without improvement before stopping.
   Increase to 20-30 if your loss curve is noisy.

6. Optimisation restarts
   optimize_parameters(n_restarts=10, ...)
   L-BFGS-B is a local method, so multiple random starts help escape local
   minima. Increase to 25-50 for a thorough global search.

════════════════════════════════════════════════════════════════════════════════
UNDERSTANDING THE OUTPUT FILES
════════════════════════════════════════════════════════════════════════════════

  data.csv                — 15 000 gas turbine operating-point samples.
                            Features: turbine_inlet_temp, ambient_temp,
                            load_factor, compressor_ratio, fuel_flow,
                            ambient_humidity.
                            Targets: co2_kg_h, thermal_efficiency.

  scaler_X.pkl / scaler_y.pkl
                          — StandardScaler objects fitted on the training split.
                            Load these with joblib.load() whenever you want to
                            call the model at inference time so that inputs are
                            normalised the same way as during training.

  model.pth               — Best model weights (lowest validation loss epoch).
                            Load with:
                              model = EnergyMLP()
                              model.load_state_dict(torch.load("model.pth"))
                              model.eval()

  lernkurve.png           — Train / validation MSE loss curves.
                            A good run shows both curves converging and val-loss
                            tracking train-loss closely (no overfitting gap).

  optimierung_ergebnis.png
                          — Bar chart comparing baseline (mid-range) vs. the
                            optimised operating point for CO2 and efficiency.

════════════════════════════════════════════════════════════════════════════════
INTERPRETING THE RESULTS
════════════════════════════════════════════════════════════════════════════════

The optimiser maximises thermal efficiency and minimises CO2 simultaneously.
Expected findings based on gas turbine physics:

  • Higher turbine inlet temperature (TIT) → better efficiency (Brayton limit).
  • Lower ambient temperature → denser intake air → higher mass flow → more power
    per unit fuel → lower CO2 intensity.
  • Higher compressor ratio → better ideal efficiency, up to metallurgical limits.
  • Lower fuel flow → lower absolute CO2; the optimiser balances this against
    still meeting the load demand.

A test-set R² above 0.95 indicates that the surrogate is trustworthy enough
to guide the optimisation. If R² is lower, increase n_samples or epochs.
"""

import time

from data_generation import generate_data
from preprocessing   import load_and_preprocess
from train           import train_model
from optimize        import optimize_parameters


def main() -> None:
    separator = "=" * 60
    print(separator)
    print("  AI-Driven Gas Turbine CO2 Optimisation Pipeline")
    print(separator)

    # ── Step 1: Generate dataset ──────────────────────────────────────────────
    # Produces a physics-based synthetic dataset modelled on the UCI Gas Turbine
    # CO2 Emission Data Set. Increase n_samples for higher model accuracy.
    print("\n[1/4] Generating gas turbine dataset …")
    t0 = time.perf_counter()
    generate_data(n_samples=15000, save_path="data.csv")
    print(f"      Done in {time.perf_counter() - t0:.1f}s\n")

    # ── Step 2: Preprocess ────────────────────────────────────────────────────
    # Splits the dataset into 70 / 15 / 15 (train / val / test) and fits
    # StandardScalers on the training split only, preventing data leakage.
    print("[2/4] Preprocessing and splitting data …")
    t0 = time.perf_counter()
    load_and_preprocess(data_path="data.csv")
    print(f"      Done in {time.perf_counter() - t0:.1f}s\n")

    # ── Step 3: Train the surrogate model ─────────────────────────────────────
    # Trains an MLP with BatchNorm, Adam, ReduceLROnPlateau, and early stopping.
    # The best checkpoint (lowest val-loss) is saved to model.pth.
    # Target: test R² > 0.95 on both co2_kg_h and thermal_efficiency.
    print("[3/4] Training EnergyMLP surrogate model …")
    t0 = time.perf_counter()
    train_model(
        epochs=150,
        batch_size=64,
        learning_rate=1e-3,
        patience=15,
    )
    print(f"      Done in {time.perf_counter() - t0:.1f}s\n")

    # ── Step 4: Optimise operating parameters ─────────────────────────────────
    # Uses SciPy L-BFGS-B with multiple random restarts to find the operating
    # point that minimises the weighted objective:
    #   J = 0.6 * (co2 / co2_ref) - 0.4 * (efficiency / eff_ref)
    # Adjust the weights W_CO2 / W_EFF in optimize.py to change the trade-off.
    print("[4/4] Optimising plant operating parameters …")
    t0 = time.perf_counter()
    optimize_parameters(n_restarts=10)
    print(f"      Done in {time.perf_counter() - t0:.1f}s\n")

    print(separator)
    print("  Pipeline complete.  Output files:")
    print("    data.csv                  – dataset")
    print("    scaler_X.pkl / scaler_y.pkl – normalisation scalers")
    print("    model.pth                 – best model weights")
    print("    lernkurve.png             – loss curves")
    print("    optimierung_ergebnis.png  – optimisation comparison chart")
    print(separator)


if __name__ == "__main__":
    main()
