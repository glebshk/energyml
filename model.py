import torch
import torch.nn as nn

class EnergyMLP(nn.Module):
    """
    Mehrschichtiges Perzeptron (MLP) zur Vorhersage von
    CO2-Emissionen und Betriebskosten eines Energiesystems.

    Eingabe:  4 Merkmale  (Last, Temperatur, Brennstoffpreis, Wirkungsgrad)
    Ausgabe:  2 Zielgrößen (CO2, Kosten)
    """

    def __init__(self):
        super(EnergyMLP, self).__init__()

        self.network = nn.Sequential(
            # Eingabeschicht → erste versteckte Schicht
            nn.Linear(4, 64),
            nn.ReLU(),

            # Erste → zweite versteckte Schicht
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(p=0.2),    

            # Zweite → dritte versteckte Schicht
            nn.Linear(128, 64),
            nn.ReLU(),

            # Ausgabeschicht: CO2 und Kosten
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":
     
    model = EnergyMLP()
    print("Modellarchitektur:")
    print(model)

    # Anzahl der trainierbaren Parameter berechnen
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTrainierbare Parameter: {params:,}")

    # Testdurchlauf mit zufälligen Eingabedaten
    test_input = torch.randn(8, 4)    
    test_output = model(test_input)
    print(f"Eingabeform:  {test_input.shape}")
    print(f"Ausgabeform:  {test_output.shape}")