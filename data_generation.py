import numpy as np
import pandas as pd

def generate_data(n_samples=10000, save_path="data.csv"):
    np.random.seed(42)

    # Synthetische Eingangsparameter des Energiesystems
    load        = np.random.uniform(100, 1000, n_samples)       
    temperature = np.random.uniform(-10, 40,  n_samples)       
    fuel_price  = np.random.uniform(20,  80,  n_samples)        
    efficiency  = np.random.uniform(0.3, 0.6, n_samples)        

    # CO2-Emissionen (kg/h) – abhängig von Last und Wirkungsgrad + Rauschen 
    co2  = load * (1 - efficiency) * 0.5 + np.random.normal(0, 5, n_samples)

    # Betriebskosten (€/h) – Last * Brennstoffpreis / Wirkungsgrad + Rauschen 
    cost = load * fuel_price / efficiency + np.random.normal(0, 100, n_samples)

    df = pd.DataFrame({
        "load":        load,
        "temperature": temperature,
        "fuel_price":  fuel_price,
        "efficiency":  efficiency,
        "co2":         co2,
        "cost":        cost
    })

    df.to_csv(save_path, index=False)
    print(f"Данные сохранены: {save_path}  ({n_samples} строк)")
    print(df.describe().round(2))
    return df

if __name__ == "__main__":
    generate_data()