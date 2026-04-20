"""
LSTM baseline model for weather forecasting.

Two stacked LSTM layers with inter-layer dropout and a linear output head.
Used as the comparative baseline against Transformer-based architectures.
"""

import torch
import torch.nn as nn


class WeatherLSTM(nn.Module):
    """
    Stacked LSTM network for multivariate weather time-series forecasting.

    Architecture:
        LSTM (layer 1)  ->  Dropout  ->  LSTM (layer 2)  ->  Linear output

    Args:
        input_size  (int): Number of input features.
        output_size (int): Number of future time steps to predict.
        hidden_size (int): LSTM hidden state dimension. Default: 128.
        num_layers  (int): Number of stacked LSTM layers. Default: 2.
        dropout   (float): Dropout probability between LSTM layers. Default: 0.2.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_size)
        Returns:
            out: (batch, output_size)
        """
        out, _ = self.lstm(x)          # (batch, seq_len, hidden_size)
        return self.fc(out[:, -1, :])  # use the last time step
