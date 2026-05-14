# Neuronales Netz zur Optimierung von Energiesystemen

Eigenes Projekt – Python / PyTorch / SciPy | 2026

---

## Projektbeschreibung

In diesem Projekt habe ich ein Deep-Learning-Modell entwickelt, das die Leistung industrieller Energiesysteme simuliert und optimiert. Die Idee war, mit einem trainierten neuronalen Netz nicht nur Vorhersagen zu machen, sondern es direkt als Grundlage für eine Parameteroptimierung zu nutzen – also: minimale CO2-Emissionen bei minimalen Betriebskosten.

Da keine realen Messdaten zur Verfügung standen, habe ich synthetische Trainingsdaten auf Basis physikalisch plausibler Formeln generiert. Das Modell lernt den Zusammenhang zwischen Systemparametern (Last, Temperatur, Brennstoffpreis, Wirkungsgrad) und den Zielgrößen (CO2-Ausstoß, Kosten).

---

## Projektstruktur

```
├── data_generation.py       # Synthetische Datengenerierung
├── preprocessing.py         # Normalisierung und Datenaufteilung
├── model.py                 # MLP-Architektur (PyTorch)
├── train.py                 # Training mit Adam-Optimierer
├── optimize.py              # Parameteroptimierung mit SciPy
├── main.py                  # Gesamte Pipeline in einem Skript
├── data.csv                 # Generierte Trainingsdaten
├── model.pth                # Gespeichertes Modell
├── lernkurve.png            # Trainings- und Validierungsverlust
└── optimierung_ergebnis.png # Vergleich vor/nach Optimierung
```

---

## Vorgehensweise

**1. Datengenerierung**
Ich habe 10.000 synthetische Datenpunkte mit vier Eingangsgrößen erstellt:
- Systemlast (100–1000 MW)
- Außentemperatur (−10 bis 40 °C)
- Brennstoffpreis (20–80 €/MWh)
- Wirkungsgrad (30–60 %)

Die Zielgrößen CO2 und Kosten wurden über einfache physikalische Formeln berechnet, ergänzt durch normalverteiltes Rauschen.

**2. Vorverarbeitung**
Die Daten wurden mit `StandardScaler` normalisiert. Wichtig dabei: der Scaler wurde ausschließlich auf den Trainingsdaten angepasst, um Data Leakage zu vermeiden. Aufteilung: 70 % Training, 15 % Validierung, 15 % Test.

**3. Modellarchitektur**
Das verwendete Modell ist ein einfaches MLP mit vier Schichten:

```
Input (4)  →  Linear(64) + ReLU  →  Linear(128) + ReLU + Dropout(0.2)
           →  Linear(64) + ReLU  →  Output (2)
```

Insgesamt ca. 17.000 trainierbare Parameter. Als Verlustfunktion wurde MSELoss verwendet, als Optimierer Adam mit einer Lernrate von 0,001.

**4. Optimierung**
Nach dem Training wurde das Modell als Zielfunktion für `scipy.optimize.minimize` (L-BFGS-B) verwendet. Der Optimierer sucht die Parameterkombination, die eine gewichtete Summe aus CO2 und Kosten minimiert – unter Einhaltung der physikalischen Schranken.

---

## Ergebnisse

- Das Modell konvergiert nach ca. 60–70 Epochen stabil
- Testverlust (MSE): unter 0,05 auf normalisierten Daten
- Die Optimierung findet konsistent Parameterkombinationen mit hohem Wirkungsgrad und niedriger Last, was physikalisch sinnvoll ist

---

## Installation

```bash
pip install numpy pandas scikit-learn torch matplotlib scipy joblib
```

### Abhängigkeiten im Überblick

| Bibliothek     | Version  | Verwendung                        |
|----------------|----------|-----------------------------------|
| numpy          | ≥ 1.24   | Datengenerierung, Berechnungen    |
| pandas         | ≥ 2.0    | Datenverarbeitung, CSV            |
| scikit-learn   | ≥ 1.3    | Normalisierung, Train/Test-Split  |
| torch          | ≥ 2.0    | MLP-Modell, Training              |
| matplotlib     | ≥ 3.7    | Visualisierung der Ergebnisse     |
| scipy          | ≥ 1.11   | Parameteroptimierung (L-BFGS-B)   |
| joblib         | ≥ 1.3    | Scaler speichern und laden        |

---

## Ausführung

Gesamte Pipeline starten:
```bash
python main.py
```

Oder einzelne Schritte:
```bash
python data_generation.py
python preprocessing.py
python train.py
python optimize.py
```

---

## Technologien

Python · PyTorch · NumPy · Pandas · SciPy · scikit-learn · Matplotlib