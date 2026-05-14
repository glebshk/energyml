import torch
import numpy as np
import joblib
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from model import EnergyMLP

def optimize_parameters():

    # Trainiertes Modell laden
    model = EnergyMLP()
    model.load_state_dict(torch.load("model.pth"))
    model.eval()
    print("Modell geladen: model.pth")

    # Scaler laden (für korrekte Normalisierung der Eingabe)
    scaler_X = joblib.load("scaler_X.pkl")
    scaler_y = joblib.load("scaler_y.pkl")
    print("Scaler geladen: scaler_X.pkl, scaler_y.pkl\n")

    # Zielfunktion: gewichtete Summe aus CO2 und Kosten minimieren
    def objective(params):
        # Eingabe normalisieren
        params_scaled = scaler_X.transform([params])
        x = torch.tensor(params_scaled, dtype=torch.float32)

        # Modellvorhersage
        with torch.no_grad():
            pred_scaled = model(x).numpy()

        # Rücktransformation in Originaleinheiten
        pred = scaler_y.inverse_transform(pred_scaled)[0]
        co2  = pred[0]
        cost = pred[1]

        # Gewichtete Zielfunktion: 50% CO2 + 50% Kosten (normiert)
        return 0.5 * (co2 / 500) + 0.5 * (cost / 100000)

    # Startwerte und Grenzen der Optimierungsvariablen
    x0 = [500, 20, 50, 0.45]   # Startwerte: Last, Temperatur, Preis, Wirkungsgrad

    bounds = [
        (100, 1000),    # Last in MW
        (-10, 40),      # Temperatur in °C
        (20,  80),      # Brennstoffpreis in €/MWh
        (0.3, 0.6)      # Wirkungsgrad
    ]

    print("Optimierung läuft...")
    result = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 1000, "ftol": 1e-9}
    )

    # Optimale Parameter ausgeben
    opt = result.x
    print("\n--- Optimierungsergebnis ---")
    print(f"Systemlast:        {opt[0]:.2f} MW")
    print(f"Temperatur:        {opt[1]:.2f} °C")
    print(f"Brennstoffpreis:   {opt[2]:.2f} €/MWh")
    print(f"Wirkungsgrad:      {opt[3]:.4f}")

    # Vorhersage mit optimalen Parametern
    opt_scaled = scaler_X.transform([opt])
    x_opt = torch.tensor(opt_scaled, dtype=torch.float32)
    with torch.no_grad():
        pred_opt = scaler_y.inverse_transform(model(x_opt).numpy())[0]

    print(f"\nVorhergesagte CO2-Emissionen:  {pred_opt[0]:.2f} kg/h")
    print(f"Vorhergesagte Betriebskosten:  {pred_opt[1]:.2f} €/h")

    # Vergleich: Startwerte vs. optimale Werte plotten
    labels   = ["CO2 (kg/h)", "Kosten (€/h)"]
    start_scaled = scaler_X.transform([x0])
    with torch.no_grad():
        pred_start = scaler_y.inverse_transform(
            model(torch.tensor(start_scaled, dtype=torch.float32)).numpy()
        )[0]

    x_pos = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x_pos - width/2, pred_start, width, label="Startwerte")
    ax.bar(x_pos + width/2, pred_opt,   width, label="Optimierte Werte")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_title("Vergleich: Startwerte vs. optimierte Systemparameter")
    ax.set_ylabel("Wert")
    ax.legend()
    ax.grid(axis="y")
    plt.tight_layout()
    plt.savefig("optimierung_ergebnis.png")
    print("\nDiagramm gespeichert: optimierung_ergebnis.png")
    plt.show()

    return result

if __name__ == "__main__":
    optimize_parameters()