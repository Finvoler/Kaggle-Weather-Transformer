"""
Unified training script for all weather forecasting models.

Usage examples
--------------
# Train best model (CNN-Transformer with full attention):
python train.py --model cnn_transformer --data path/to/weatherHistory.csv

# Train with sparse attention variant:
python train.py --model cnn_transformer_sparse --data path/to/weatherHistory.csv

# Train LSTM baseline:
python train.py --model lstm --data path/to/weatherHistory.csv

# Train base Transformer (ablation — no positional encoding):
python train.py --model base_transformer --data path/to/weatherHistory.csv

# Train enhanced Transformer (sparse attention, with PE):
python train.py --model sparse_transformer --data path/to/weatherHistory.csv
"""

import argparse
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import mean_squared_error

from data import load_data, WeatherDataset, inverse_transform_temperature
from models import (
    WeatherTransformer,
    EnhancedWeatherTransformer,
    CNNTransformer,
    WeatherLSTM,
)
from models.cnn_transformer import CNNTransformerSparse


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def build_model(name: str, input_size: int, output_size: int, args) -> nn.Module:
    if name == "base_transformer":
        return WeatherTransformer(
            input_size=input_size,
            output_size=output_size,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )
    elif name == "sparse_transformer":
        return EnhancedWeatherTransformer(
            input_size=input_size,
            output_size=output_size,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dropout=args.dropout,
            window_size=args.window_size,
        )
    elif name == "cnn_transformer_sparse":
        return CNNTransformerSparse(
            input_size=input_size,
            output_size=output_size,
            d_model=args.d_model,
            cnn_channels=args.cnn_channels,
            kernel_size=args.kernel_size,
            nhead=args.nhead,
            num_layers=args.num_layers,
            window_size=args.window_size,
            dropout=args.dropout,
        )
    elif name == "cnn_transformer":
        return CNNTransformer(
            input_size=input_size,
            output_size=output_size,
            d_model=args.d_model,
            cnn_channels=args.cnn_channels,
            kernel_size=args.kernel_size,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )
    elif name == "lstm":
        return WeatherLSTM(
            input_size=input_size,
            output_size=output_size,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )
    else:
        raise ValueError(f"Unknown model: {name}")


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- Data ---
    X_train, y_train, X_test, y_test, scaler = load_data(
        args.data,
        sequence_length=args.seq_len,
        predict_steps=args.pred_steps,
        test_size=args.test_size,
    )
    train_loader = DataLoader(
        WeatherDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True, pin_memory=True
    )
    test_loader = DataLoader(
        WeatherDataset(X_test, y_test), batch_size=args.batch_size, shuffle=False, pin_memory=True
    )

    # --- Model ---
    model = build_model(args.model, X_train.shape[-1], args.pred_steps, args).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model} | Trainable params: {n_params:,}")

    # --- Optimiser ---
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=3, factor=0.5, min_lr=1e-6
    )
    criterion = nn.MSELoss()

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, f"best_{args.model}.pth")

    best_val_loss = float("inf")
    patience_counter = 0
    train_losses, val_losses = [], []

    print(f"Training for up to {args.epochs} epochs (patience={args.patience}) ...")
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        # ---- train ----
        model.train()
        epoch_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            optimizer.step()
            epoch_loss += loss.item()

        # ---- validate ----
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                val_loss += criterion(model(x), y).item()

        epoch_loss /= len(train_loader)
        val_loss /= len(test_loader)
        scheduler.step(val_loss)

        train_losses.append(epoch_loss)
        val_losses.append(val_loss)

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Train {epoch_loss:.4f} | Val {val_loss:.4f} | LR {lr_now:.2e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    elapsed = time.time() - t0
    print(f"Training finished in {elapsed:.1f}s  |  Best val loss: {best_val_loss:.4f}")

    # --- Evaluate best model ---
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    preds_list, acts_list = [], []

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            p = inverse_transform_temperature(scaler, model(x).cpu().numpy())
            a = inverse_transform_temperature(scaler, y.numpy())
            preds_list.append(p)
            acts_list.append(a)

    predictions = np.vstack(preds_list)
    actuals = np.vstack(acts_list)
    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    print(f"Test RMSE: {rmse:.2f} °C")

    # --- Save plots ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(train_losses, label="Train Loss")
    axes[0].plot(val_losses, label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].set_title(f"{args.model} — Training Curve")
    axes[0].legend()

    idx = 0
    axes[1].plot(actuals[idx], label="Actual Temperature")
    axes[1].plot(predictions[idx], "--", label="Predicted Temperature")
    axes[1].set_xlabel("Time Steps (h)")
    axes[1].set_ylabel("Temperature (°C)")
    axes[1].set_title(f"24-h Forecast  (RMSE={rmse:.2f} °C)")
    axes[1].legend()

    fig.tight_layout()
    plot_path = os.path.join(args.save_dir, f"{args.model}_results.png")
    fig.savefig(plot_path, dpi=150)
    print(f"Plot saved to {plot_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train weather forecasting models")

    # Data
    parser.add_argument("--data", type=str, required=True, help="Path to weatherHistory.csv")
    parser.add_argument("--seq_len", type=int, default=72, help="Input sequence length (hours)")
    parser.add_argument("--pred_steps", type=int, default=24, help="Forecast horizon (hours)")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test split fraction")

    # Model selection
    parser.add_argument(
        "--model",
        type=str,
        default="cnn_transformer",
        choices=[
            "base_transformer",
            "sparse_transformer",
            "cnn_transformer_sparse",
            "cnn_transformer",
            "lstm",
        ],
        help="Model architecture to train",
    )

    # Shared architecture hypers
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--window_size", type=int, default=24, help="Sparse attention window")

    # CNN-specific
    parser.add_argument("--cnn_channels", type=int, default=128)
    parser.add_argument("--kernel_size", type=int, default=3)

    # LSTM-specific
    parser.add_argument("--hidden_size", type=int, default=128)

    # Training hypers
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--clip_grad", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=4, help="Early-stopping patience")

    # Output
    parser.add_argument("--save_dir", type=str, default="checkpoints")

    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
