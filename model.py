"""
EnergyMLP — Multi-layer perceptron for gas turbine performance prediction.

Predicts CO2 emissions and thermal efficiency from six operating-point features.
BatchNorm after each hidden layer accelerates convergence and improves
generalisation on the heterogeneous gas-turbine feature scales.
"""

import torch
import torch.nn as nn


class EnergyMLP(nn.Module):
    """
    MLP for predicting gas turbine CO2 emissions and thermal efficiency.

    Architecture
    ------------
    Input (6) → [Linear → BatchNorm → ReLU] × 3 → Dropout → Output (2)

    Input features
    --------------
    turbine_inlet_temp, ambient_temp, load_factor,
    compressor_ratio, fuel_flow, ambient_humidity

    Output targets
    --------------
    co2_kg_h, thermal_efficiency
    """

    N_INPUTS  = 6
    N_OUTPUTS = 2

    def __init__(self, dropout_rate: float = 0.2) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(self.N_INPUTS, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Dropout(p=dropout_rate),
            nn.Linear(64, self.N_OUTPUTS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Run inference (eval mode, no gradient tracking)."""
        self.eval()
        with torch.no_grad():
            return self.forward(x)


if __name__ == "__main__":
    model = EnergyMLP()
    print(model)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTrainable parameters: {n_params:,}")

    sample_input  = torch.randn(8, EnergyMLP.N_INPUTS)
    sample_output = model.predict(sample_input)
    print(f"Input shape:  {sample_input.shape}")
    print(f"Output shape: {sample_output.shape}")
