import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

from model import EnergyMLP
from preprocessing import load_and_preprocess

def train_model(epochs=100, batch_size=64, learning_rate=0.001):

    
    X_train, X_val, X_test, y_train, y_val, y_test, _, _ = load_and_preprocess()

     
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_val   = torch.tensor(X_val,   dtype=torch.float32)
    X_test  = torch.tensor(X_test,  dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    y_val   = torch.tensor(y_val,   dtype=torch.float32)
    y_test  = torch.tensor(y_test,  dtype=torch.float32)

     
    train_dataset = TensorDataset(X_train, y_train)
    train_loader  = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

     
    model     = EnergyMLP()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_losses = []
    val_losses   = []

    print(f"Training gestartet: {epochs} Epochen, Batch-Größe {batch_size}\n")

    for epoch in range(epochs):
         
        model.train()
        batch_losses = []
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        train_loss = np.mean(batch_losses)

        # Validierungsphase
        model.eval()
        with torch.no_grad():
            val_predictions = model(X_val)
            val_loss = criterion(val_predictions, y_val).item()

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Fortschritt alle 10 Epochen ausgeben
        if (epoch + 1) % 10 == 0:
            print(f"Epoche {epoch+1:3d}/{epochs}  |  Trainingsverlust: {train_loss:.4f}  |  Validierungsverlust: {val_loss:.4f}")

    # Testgenauigkeit berechnen
    model.eval()
    with torch.no_grad():
        test_predictions = model(X_test)
        test_loss = criterion(test_predictions, y_test).item()
    print(f"\nTestverlust (MSE): {test_loss:.4f}")

     
    torch.save(model.state_dict(), "model.pth")
    print("Modell gespeichert: model.pth")

     
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Trainingsverlust")
    plt.plot(val_losses,   label="Validierungsverlust")
    plt.xlabel("Epoche")
    plt.ylabel("MSE-Verlust")
    plt.title("Lernkurve – EnergyMLP")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("lernkurve.png")
    print("Lernkurve gespeichert: lernkurve.png")
    plt.show()

    return model

if __name__ == "__main__":
    train_model()