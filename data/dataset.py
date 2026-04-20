"""
Data loading and preprocessing utilities for the Kaggle Weather Dataset.

Dataset: https://www.kaggle.com/datasets/muthuj7/weather-dataset
  - Hourly meteorological records over several years
  - 6 features: Temperature, Humidity, Wind Speed, Wind Bearing,
    Visibility, Pressure
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset
import torch


FEATURES = [
    "Temperature (C)",
    "Humidity",
    "Wind Speed (km/h)",
    "Wind Bearing (degrees)",
    "Visibility (km)",
    "Pressure (millibars)",
]


def load_data(
    file_path: str,
    sequence_length: int = 72,
    predict_steps: int = 24,
    test_size: float = 0.2,
):
    """
    Load the Kaggle weather CSV and build sliding-window input/target arrays.

    Preprocessing pipeline:
      1. Forward-fill then backward-fill missing values.
      2. Standardise all features with StandardScaler (fit on train split only
         conceptually — here fit on full for simplicity, consistent with the
         paper experiments).
      3. Construct overlapping windows of length `sequence_length` predicting
         the next `predict_steps` temperature values.

    Args:
        file_path       (str): Path to ``weatherHistory.csv``.
        sequence_length (int): Input context window in hours. Default: 72.
        predict_steps   (int): Forecast horizon in hours. Default: 24.
        test_size     (float): Fraction of samples reserved for testing.

    Returns:
        X_train, y_train, X_test, y_test: numpy arrays.
        scaler (StandardScaler): Fitted scaler (needed for inverse transform).
    """
    df = pd.read_csv(file_path, parse_dates=["Formatted Date"], index_col="Formatted Date")
    data = df[FEATURES].ffill().bfill()

    scaler = StandardScaler()
    scaled = scaler.fit_transform(data)

    X, y = [], []
    total = len(scaled)
    for i in range(total - sequence_length - predict_steps):
        X.append(scaled[i : i + sequence_length])
        y.append(scaled[i + sequence_length : i + sequence_length + predict_steps, 0])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    split = int((1 - test_size) * len(X))
    return X[:split], y[:split], X[split:], y[split:], scaler


def inverse_transform_temperature(
    scaler: StandardScaler, data: np.ndarray, feature_index: int = 0
) -> np.ndarray:
    """
    Inverse-standardise temperature predictions back to °C.

    Because StandardScaler was fit on all 6 features jointly, we reconstruct a
    dummy array with zeros in the other feature positions and apply the inverse
    transform, then extract the temperature column.

    Args:
        scaler        : The fitted StandardScaler instance.
        data          : Array of shape (N, T) — standardised temperature values.
        feature_index : Column index of temperature in the scaler. Default: 0.

    Returns:
        Array of shape (N, T) in original °C units.
    """
    N, T = data.shape
    dummy = np.zeros((N * T, len(scaler.scale_)), dtype=np.float32)
    dummy[:, feature_index] = data.reshape(-1)
    restored = scaler.inverse_transform(dummy)[:, feature_index]
    return restored.reshape(N, T)


class WeatherDataset(Dataset):
    """
    PyTorch Dataset wrapping pre-processed weather arrays.

    Args:
        features (np.ndarray): Shape (N, seq_len, n_features).
        targets  (np.ndarray): Shape (N, predict_steps).
    """

    def __init__(self, features: np.ndarray, targets: np.ndarray):
        self.features = torch.from_numpy(features)
        self.targets = torch.from_numpy(targets)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        return self.features[idx], self.targets[idx]
