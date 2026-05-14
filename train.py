"""
Training loop for EnergyMLP.

Features:
  - Early stopping (patience-based) to halt when validation loss stops improving
  - ReduceLROnPlateau scheduler — halves learning rate when progress stalls
  - Reports MSE, MAE, RMSE, and R² on the held-out test set
  - Saves the best checkpoint (lowest validation loss), not just the last epoch
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import EnergyMLP
from preprocessing import load_and_preprocess


def _r2_score(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """Coefficient of determination (R²) across all output dimensions."""
    ss_res = ((y_true - y_pred) ** 2).sum().item()
    ss_tot = ((y_true - y_true.mean(0)) ** 2).sum().item()
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def train_model(
    epochs: int = 150,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    patience: int = 15,
    model_path: str = "model.pth",
    plot_path: str = "lernkurve.png",
) -> EnergyMLP:
    """
    Train EnergyMLP and save the best checkpoint.

    Parameters
    ----------
    epochs : int
        Maximum number of training epochs.
    batch_size : int
        Mini-batch size for stochastic gradient descent.
    learning_rate : float
        Initial Adam learning rate.
    patience : int
        Early-stopping patience: training stops if validation loss does not
        improve for this many consecutive epochs.
    model_path : str
        Where to save the best model weights.
    plot_path : str
        Where to save the loss-curve PNG.

    Returns
    -------
    EnergyMLP
        Model loaded with the best (lowest val-loss) weights.
    """
    X_train, X_val, X_test, y_train, y_val, y_test, _, _ = load_and_preprocess()

    # Convert to tensors
    to_tensor = lambda a: torch.tensor(a, dtype=torch.float32)
    X_train, X_val, X_test = map(to_tensor, (X_train, X_val, X_test))
    y_train, y_val, y_test = map(to_tensor, (y_train, y_val, y_test))

    train_loader = DataLoader(
        TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True
    )

    model     = EnergyMLP()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=7
    )

    train_losses: list[float] = []
    val_losses:   list[float] = []

    best_val_loss = float("inf")
    epochs_no_improve = 0

    print(f"Training: up to {epochs} epochs, batch={batch_size}, lr={learning_rate}")
    print(f"Early stopping patience: {patience} epochs\n")

    for epoch in range(epochs):
        # ── Training phase ────────────────────────────────────────────────────
        model.train()
        batch_losses = []
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        train_loss = float(np.mean(batch_losses))

        # ── Validation phase ──────────────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()

        scheduler.step(val_loss)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # ── Checkpoint: keep the best model weights ───────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), model_path)
        else:
            epochs_no_improve += 1

        if (epoch + 1) % 10 == 0:
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch+1:3d}/{epochs}  "
                f"train={train_loss:.4f}  val={val_loss:.4f}  "
                f"lr={lr_now:.2e}"
            )

        if epochs_no_improve >= patience:
            print(f"\nEarly stopping at epoch {epoch + 1} (patience={patience})")
            break

    # ── Test-set evaluation with best weights ─────────────────────────────────
    model.load_state_dict(torch.load(model_path))
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test)
        test_mse  = criterion(y_pred, y_test).item()
        test_mae  = (y_pred - y_test).abs().mean().item()
        test_rmse = test_mse ** 0.5
        test_r2   = _r2_score(y_test, y_pred)

    print(f"\n── Test-set metrics (normalised space) ──")
    print(f"  MSE:  {test_mse:.5f}")
    print(f"  MAE:  {test_mae:.5f}")
    print(f"  RMSE: {test_rmse:.5f}")
    print(f"  R²:   {test_r2:.5f}")
    print(f"Best model saved: {model_path}")

    # ── Loss curve plot ───────────────────────────────────────────────────────
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train loss (MSE)")
    plt.plot(val_losses,   label="Validation loss (MSE)")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss (normalised)")
    plt.title("EnergyMLP — Learning curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Loss curve saved: {plot_path}")

    return model


if __name__ == "__main__":
    train_model()
