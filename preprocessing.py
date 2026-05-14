"""
Data loading, splitting, and normalisation for the gas turbine dataset.

Split strategy: 70 % train / 15 % validation / 15 % test.
Scalers are fitted ONLY on the training split to prevent data leakage,
then applied (transform only) to validation and test splits.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


FEATURE_COLS = [
    "turbine_inlet_temp",
    "ambient_temp",
    "load_factor",
    "compressor_ratio",
    "fuel_flow",
    "ambient_humidity",
]

TARGET_COLS = ["co2_kg_h", "thermal_efficiency"]


def load_and_preprocess(
    data_path: str = "data.csv",
    scaler_x_path: str = "scaler_X.pkl",
    scaler_y_path: str = "scaler_y.pkl",
    random_state: int = 42,
) -> tuple:
    """
    Load the CSV dataset, normalise features and targets, and split into
    train / validation / test sets.

    Parameters
    ----------
    data_path : str
        Path to the CSV dataset file.
    scaler_x_path : str
        Where to save the fitted feature scaler.
    scaler_y_path : str
        Where to save the fitted target scaler.
    random_state : int
        Seed for reproducible splits.

    Returns
    -------
    tuple
        (X_train, X_val, X_test, y_train, y_val, y_test, scaler_X, scaler_y)
        All X/y arrays are float32 numpy arrays, normalised to zero mean / unit std.
    """
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df):,} rows from '{data_path}'")

    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df[TARGET_COLS].values.astype(np.float32)

    # Two-stage split to get 70 / 15 / 15
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=random_state
    )

    # Fit scalers on training data only
    scaler_X = StandardScaler().fit(X_train)
    scaler_y = StandardScaler().fit(y_train)

    X_train = scaler_X.transform(X_train)
    X_val   = scaler_X.transform(X_val)
    X_test  = scaler_X.transform(X_test)

    y_train = scaler_y.transform(y_train)
    y_val   = scaler_y.transform(y_val)
    y_test  = scaler_y.transform(y_test)

    joblib.dump(scaler_X, scaler_x_path)
    joblib.dump(scaler_y, scaler_y_path)

    print(
        f"Split: train={len(X_train):,}  val={len(X_val):,}  test={len(X_test):,}"
    )
    print(f"Scalers saved: {scaler_x_path}, {scaler_y_path}")

    return X_train, X_val, X_test, y_train, y_val, y_test, scaler_X, scaler_y


if __name__ == "__main__":
    load_and_preprocess()
