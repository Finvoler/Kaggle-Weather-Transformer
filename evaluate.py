"""
Evaluate a trained model checkpoint and generate prediction plots.

Usage
-----
python evaluate.py --model cnn_transformer \
                   --ckpt checkpoints/best_cnn_transformer.pth \
                   --data path/to/weatherHistory.csv
"""

import argparse
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error

from data import load_data, WeatherDataset, inverse_transform_temperature
from models import WeatherTransformer, EnhancedWeatherTransformer, CNNTransformer, WeatherLSTM
from models.cnn_transformer import CNNTransformerSparse


MODEL_MAP = {
    "base_transformer": WeatherTransformer,
    "sparse_transformer": EnhancedWeatherTransformer,
    "cnn_transformer_sparse": CNNTransformerSparse,
    "cnn_transformer": CNNTransformer,
    "lstm": WeatherLSTM,
}


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, X_test, y_test, scaler = load_data(
        args.data,
        sequence_length=args.seq_len,
        predict_steps=args.pred_steps,
        test_size=args.test_size,
    )
    test_loader = DataLoader(
        WeatherDataset(X_test, y_test), batch_size=256, shuffle=False
    )

    ModelClass = MODEL_MAP[args.model]
    # Build with default hypers (override via extra flags if needed)
    model_kwargs = dict(
        input_size=X_test.shape[-1],
        output_size=args.pred_steps,
    )
    if args.model in ("base_transformer", "sparse_transformer",
                      "cnn_transformer", "cnn_transformer_sparse"):
        model_kwargs.update(d_model=args.d_model, nhead=args.nhead,
                            num_layers=args.num_layers, dropout=args.dropout)
    if args.model in ("sparse_transformer", "cnn_transformer_sparse"):
        model_kwargs["window_size"] = args.window_size
    if args.model in ("cnn_transformer", "cnn_transformer_sparse"):
        model_kwargs.update(cnn_channels=args.cnn_channels, kernel_size=args.kernel_size)
    if args.model == "lstm":
        model_kwargs.update(hidden_size=args.hidden_size,
                            num_layers=args.num_layers, dropout=args.dropout)

    model = ModelClass(**model_kwargs).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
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
    mae = mean_absolute_error(actuals, predictions)
    print(f"{'='*40}")
    print(f"Model    : {args.model}")
    print(f"Checkpoint: {args.ckpt}")
    print(f"Test RMSE: {rmse:.4f} °C")
    print(f"Test MAE : {mae:.4f} °C")
    print(f"{'='*40}")

    os.makedirs(args.save_dir, exist_ok=True)

    # --- Plot 1: 100-step prediction overlay ---
    plt.figure(figsize=(14, 5))
    plt.plot(actuals[:100, 0], label="Actual Temperature", linewidth=1.5)
    plt.plot(predictions[:100, 0], "--", label="Predicted Temperature", linewidth=1.5)
    plt.xlabel("Time Steps (h)")
    plt.ylabel("Temperature (°C)")
    plt.title(f"{args.model} — 24-h Temperature Forecast  (RMSE={rmse:.2f} °C)")
    plt.legend()
    plt.tight_layout()
    out1 = os.path.join(args.save_dir, f"{args.model}_forecast.png")
    plt.savefig(out1, dpi=150)
    print(f"Forecast plot saved: {out1}")

    # --- Plot 2: Error distribution ---
    errors = np.abs(actuals - predictions).flatten()
    plt.figure(figsize=(8, 5))
    plt.hist(errors, bins=50, edgecolor="white", alpha=0.8)
    plt.xlabel("Absolute Error (°C)")
    plt.ylabel("Frequency")
    plt.title(f"Error Distribution — {args.model}")
    plt.axvline(errors.mean(), color="red", linestyle="--", label=f"Mean={errors.mean():.2f} °C")
    plt.legend()
    plt.tight_layout()
    out2 = os.path.join(args.save_dir, f"{args.model}_error_dist.png")
    plt.savefig(out2, dpi=150)
    print(f"Error distribution saved: {out2}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained weather forecasting model")
    parser.add_argument("--model", type=str, required=True, choices=list(MODEL_MAP.keys()))
    parser.add_argument("--ckpt", type=str, required=True, help="Path to .pth checkpoint")
    parser.add_argument("--data", type=str, required=True, help="Path to weatherHistory.csv")
    parser.add_argument("--seq_len", type=int, default=72)
    parser.add_argument("--pred_steps", type=int, default=24)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--window_size", type=int, default=24)
    parser.add_argument("--cnn_channels", type=int, default=128)
    parser.add_argument("--kernel_size", type=int, default=3)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--save_dir", type=str, default="outputs")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
