"""CPU LSTM reconstruction experiments. Run as python -m src.phase4.train."""
import argparse
import copy
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.phase2.reconstruction import CONFIG, OUT as DATA, load_windows

OUT = DATA.parent / "lstm"
BATCH, EPOCHS, PATIENCE = CONFIG["batch"], CONFIG["epochs"], CONFIG["patience"]


class Autoencoder(nn.Module):
    def __init__(self, features):
        super().__init__()
        hidden = CONFIG["hidden"]
        self.encoder = nn.LSTM(features, hidden, batch_first=True)
        self.decoder = nn.LSTM(hidden, hidden, batch_first=True)
        self.output = nn.Linear(hidden, features)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        repeated = hidden[-1].unsqueeze(1).expand(-1, x.size(1), -1)
        decoded, _ = self.decoder(repeated)
        return self.output(decoded)


def loss(model, x):
    errors = (model(x) - x).square()
    telemetry = errors[:, :, 0].mean()
    if x.size(2) == 1:
        return telemetry
    return telemetry + errors[:, :, 1:].mean()


def fit(channels, multi, path):
    torch.manual_seed(CONFIG["seed"])
    def pool(split):
        return torch.from_numpy(np.concatenate([load_windows(c, split, multi)[0] for c in channels]))

    train, val = pool("train"), pool("validation")
    model = Autoencoder(train.size(2))
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    history = []
    best, best_epoch = float("inf"), 0
    weights = None
    start = perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.
        for ids in torch.randperm(len(train)).split(BATCH):
            optimizer.zero_grad()
            objective = loss(model, train[ids])
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += objective.item() * len(ids)
        model.eval()
        with torch.no_grad():
            value = sum(loss(model, x).item() * len(x) for x in val.split(BATCH)) / len(val)
        history.append(dict(epoch=epoch, train=total/len(train), validation=value))
        if value < best:
            best, best_epoch = value, epoch
            weights = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= PATIENCE:
            break
    if weights is None:
        raise ValueError("No finite validation loss")
    seconds = perf_counter() - start
    model.load_state_dict(weights)
    torch.save(dict(features=train.size(2), weights=weights), path.with_suffix(".pt"))
    metadata = dict(channels=channels, seconds=seconds, best_epoch=best_epoch,
                    best_loss=best, history=history, **CONFIG)
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    print(path.name, len(history), "epochs", round(seconds, 2), "s", flush=True)
    return model


def aggregate(values, indices):
    positions = (indices - indices.min()).ravel()
    counts = np.bincount(positions)
    if not counts.all():
        raise ValueError("Missing timestamp")
    return np.bincount(positions, weights=values.ravel()) / counts


@torch.inference_mode()
def reconstruct(model, channel, split, multi):
    x, indices, _ = load_windows(channel, split, multi)
    return score_windows(model, x, indices)


@torch.inference_mode()
def score_windows(model, x, indices):
    start = perf_counter()
    output = torch.cat([model(batch)[:, :, 0] for batch in torch.from_numpy(x).split(BATCH)]).numpy()
    seconds = perf_counter() - start
    errors = aggregate(np.square(output - x[:, :, 0]), indices)
    if not np.isfinite(errors).all():
        raise ValueError(f"Invalid scores for {channel}")
    return errors, aggregate(output, indices), seconds


def run(directory, name, channels, multi=False):
    directory.mkdir(parents=True, exist_ok=True)
    model = fit(channels, multi, directory / name)
    for channel in channels:
        val, _, _ = reconstruct(model, channel, "validation", multi)
        threshold = float(np.quantile(val, CONFIG["quantile"]))
        scores, estimate, seconds = reconstruct(model, channel, "test", multi)
        np.savez_compressed(directory / f"{channel}.npz", scores=scores, threshold=threshold,
                            predictions=scores > threshold, reconstruction=estimate,
                            validation=val, inference_seconds=seconds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(CONFIG["threads"])
    if args.pilot:
        run(OUT / "pilot", "P-2", ["P-2"])
        return
    frame = pd.read_csv(DATA / "manifest.csv")
    for channel in frame.channel:
        run(OUT / "individual", channel, [channel])
    run(OUT / "global", "shared", frame.channel.tolist())
    for width, group in frame.groupby("features"):
        run(OUT / "multivariate", f"features_{width}", group.channel.tolist(), True)


if __name__ == "__main__":
    main()
