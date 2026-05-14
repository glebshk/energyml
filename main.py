"""
Neuronales Netz zur Optimierung von Energiesystemen
=====================================================
Dieses Skript führt die gesamte Pipeline aus:
  1. Synthetische Trainingsdaten generieren
  2. Daten vorverarbeiten und normalisieren
  3. MLP-Modell trainieren
  4. Systemparameter optimieren (min. CO2 + Kosten)

Technologien: Python, PyTorch, NumPy, Pandas, SciPy, Matplotlib
Autor: Eigenes Projekt / GitHub (2026)
"""

import time
from data_generation import generate_data
from preprocessing   import load_and_preprocess
from train           import train_model
from optimize        import optimize_parameters

def main():
    print("=" * 55)
    print("  Neuronales Netz zur Optimierung von Energiesystemen")
    print("=" * 55)

    # --- Schritt 1: Daten generieren ---
    print("\n[1/4] Synthetische Daten werden generiert...")
    start = time.time()
    generate_data(n_samples=10000, save_path="data.csv")
    print(f"      Fertig in {time.time() - start:.1f}s\n")

    # --- Schritt 2: Vorverarbeitung ---
    print("[2/4] Daten werden vorverarbeitet...")
    start = time.time()
    load_and_preprocess(data_path="data.csv")
    print(f"      Fertig in {time.time() - start:.1f}s\n")

    # --- Schritt 3: Modell trainieren ---
    print("[3/4] MLP-Modell wird trainiert...")
    start = time.time()
    train_model(epochs=100, batch_size=64, learning_rate=0.001)
    print(f"      Fertig in {time.time() - start:.1f}s\n")

    # --- Schritt 4: Optimierung ---
    print("[4/4] Systemparameter werden optimiert...")
    start = time.time()
    optimize_parameters()
    print(f"      Fertig in {time.time() - start:.1f}s\n")

    # --- Abschluss ---
    print("=" * 55)
    print("  Pipeline abgeschlossen!")
    print("  Gespeicherte Dateien:")
    print("    data.csv               – Trainingsdaten")
    print("    scaler_X.pkl           – Eingabe-Scaler")
    print("    scaler_y.pkl           – Ausgabe-Scaler")
    print("    model.pth              – Trainiertes Modell")
    print("    lernkurve.png          – Lernkurve")
    print("    optimierung_ergebnis.png – Optimierungsdiagramm")
    print("=" * 55)

if __name__ == "__main__":
    main()