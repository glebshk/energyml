import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib

def load_and_preprocess(data_path="data.csv"):
    # Daten aus CSV-Datei laden
    df = pd.read_csv(data_path)
    print(f"Geladene Zeilen: {len(df)}")

    # Eingabemerkmale (X) und Zielgrößen (y)
    X = df[["load", "temperature", "fuel_price", "efficiency"]].values
    y = df[["co2", "cost"]].values

    # Aufteilung: 70% Training, 15% Validierung, 15% Test
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42)
    X_val,   X_test, y_val,   y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42)

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train = scaler_X.fit_transform(X_train)
    X_val   = scaler_X.transform(X_val)
    X_test  = scaler_X.transform(X_test)

    y_train = scaler_y.fit_transform(y_train)
    y_val   = scaler_y.transform(y_val)
    y_test  = scaler_y.transform(y_test)

    joblib.dump(scaler_X, "scaler_X.pkl")
    joblib.dump(scaler_y, "scaler_y.pkl")
    print("Scaler gespeichert: scaler_X.pkl, scaler_y.pkl")

    print(f"Training: {X_train.shape[0]}  Validierung: {X_val.shape[0]}  Test: {X_test.shape[0]}")

    return X_train, X_val, X_test, y_train, y_val, y_test, scaler_X, scaler_y

if __name__ == "__main__":
    load_and_preprocess()