"""
Base Transformer model for weather forecasting (without positional encoding).
Serves as the baseline in ablation studies.
"""

import torch
import torch.nn as nn


class WeatherTransformer(nn.Module):
    """
    Encoder-only Transformer for multivariate weather time-series forecasting.

    Architecture:
        input_proj  ->  Dropout  ->  TransformerEncoder  ->  Dropout  ->  output_proj

    Args:
        input_size  (int): Number of input features (e.g. 6 meteorological variables).
        output_size (int): Number of future time steps to predict.
        d_model     (int): Internal embedding dimension. Default: 128.
        nhead       (int): Number of attention heads. Default: 8.
        num_layers  (int): Number of encoder layers. Default: 2.
        dropout   (float): Dropout probability (applied before and after projection). Default: 0.22.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 2,
        dropout: float = 0.22,
    ):
        super().__init__()
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            self.encoder_layer, num_layers=num_layers
        )
        self.input_proj = nn.Linear(input_size, d_model)
        self.output_proj = nn.Linear(d_model, output_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        """
        Args:
            src: (batch, seq_len, input_size)
        Returns:
            out: (batch, output_size)
        """
        src = self.dropout(self.input_proj(src))
        memory = self.transformer_encoder(src)
        return self.output_proj(self.dropout(memory[:, -1, :]))
