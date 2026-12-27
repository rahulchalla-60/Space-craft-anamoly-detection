"""Offline inference on raw telemetry for a known channel."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.phase2.reconstruction import CONFIG, OUT as DATA, starts, WIDTH
from src.phase3.baseline import OUT as BASE, scores
from src.phase4.train import Autoencoder, score_windows, OUT as LSTM

MODELS = {"global": "Global AE", "individual": "Individual AE",
          "multivariate": "Multivariate AE", "baseline": "Rolling Z"}


def intervals(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(mask, bool), False]))
    return [(int(a), int(b - 1)) for a, b in edges.reshape(-1, 2)]


def predict(channel, raw, mode="global"):
    if mode not in MODELS or channel not in set(pd.read_csv(DATA / "manifest.csv").channel):
        raise ValueError("Unknown model or channel")
    with np.load(DATA / f"{channel}.npz") as d:
        mean, scale = float(d["mean"]), float(d["scale"])
        features = d["train"].shape[1]
        if int(d["width"]) != WIDTH:
            raise ValueError("Window configuration differs from prepared data")
    raw = np.asarray(raw)
    if raw.ndim == 1:
        raw = raw[:, None]
    allowed = {features} if mode == "multivariate" else {1, features}
    if raw.ndim != 2 or raw.shape[1] not in allowed or not np.isfinite(raw).all():
        raise ValueError(f"Expected finite telemetry with columns in {allowed}")
    x = raw[:, :features if mode == "multivariate" else 1].astype(np.float32, copy=True)
    x[:, 0] = (raw[:, 0].astype(float) - mean) / scale
    folder = BASE if mode == "baseline" else LSTM / mode
    with np.load(folder / f"{channel}.npz") as saved:
        threshold = float(saved["threshold"])
    table = pd.DataFrame({"sample": np.arange(len(x)), "F0": raw[:, 0]})
    if mode == "baseline":
        if len(x) <= CONFIG["rolling_window"]:
            raise ValueError("Not enough samples for baseline warm-up")
        errors = scores(x[:, 0])
    else:
        idx = starts(len(x))[:, None] + np.arange(WIDTH)
        name = {"individual": channel, "global": "shared", "multivariate": f"features_{features}"}[mode]
        checkpoint = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)
        model = Autoencoder(checkpoint["features"])
        model.load_state_dict(checkpoint["weights"])
        model.eval()
        errors, estimate, _ = score_windows(model, x[idx], idx)
        table["reconstruction"] = estimate * scale + mean
    table["score"] = errors
    table["threshold"] = threshold
    table["alert"] = errors > threshold
    table["valid"] = np.isfinite(errors)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channel")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=list(MODELS), default="global")
    args = parser.parse_args()
    torch.set_num_threads(CONFIG["threads"])
    predict(args.channel, np.load(args.input, allow_pickle=False), args.model).to_csv(
        args.output, index=False, mode="x")
