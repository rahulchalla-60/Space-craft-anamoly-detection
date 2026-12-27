"""Prepare compact, channel-specific autoencoder data from validated NASA arrays."""
import ast
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "artifacts/processed/reconstruction"
CONFIG = json.loads((ROOT / "configs/experiment.json").read_text())
WIDTH, STRIDE = CONFIG["width"], CONFIG["stride"]
if not 0 < STRIDE <= WIDTH or not 0 < CONFIG["train_fraction"] < 1:
    raise ValueError("Invalid stride, window or split")


def starts(n):
    if n < WIDTH:
        raise ValueError(f"Only {n} samples for a {WIDTH}-step window")
    # Anchor the last window at the end so no timestamps are lost.
    return np.unique(np.r_[0:n-WIDTH+1:STRIDE, n-WIDTH])


def load_windows(channel, split, multivariate=False):
    """Return reconstruction inputs (= targets), original indices and optional labels."""
    with np.load(OUT / f"{channel}.npz") as archive:
        values = archive[split]
        if not multivariate:
            values = values[:, :1]
        indices = archive[split + "_starts"][:, None] + np.arange(int(archive["width"]))
        offset = int(archive["cut"]) if split == "validation" else 0
        labels = archive["labels"][indices] if split == "test" and "labels" in archive else None
        return values[indices - offset], indices, labels


def prepare(channel, train, test, intervals):
    if train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1]:
        raise ValueError(f"Incompatible shapes: {channel}")
    cut = int(len(train) * CONFIG["train_fraction"])
    scaler = StandardScaler().fit(train[:cut, :1])
    if scaler.mean_ is None or scaler.scale_ is None or scaler.var_ is None:
        raise ValueError(f"Missing fitted scaling statistics for {channel}")
    mean = float(scaler.mean_[0])
    arrays: dict[str, int | float | np.ndarray] = {
        "cut": cut, "width": WIDTH, "mean": mean, "scale": float(scaler.scale_[0]),
    }
    row: dict[str, str | int | float | bool] = {
        "channel": channel, "features": train.shape[1], "labelled": bool(intervals),
        "train_mean": mean, "train_std": float(np.sqrt(scaler.var_[0])),
    }
    for split, raw, offset in (("train", train[:cut], 0),
                               ("validation", train[cut:], cut), ("test", test, 0)):
        values = raw.astype(np.float32, copy=True)
        values[:, :1] = scaler.transform(raw[:, :1])
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite data: {channel}/{split}")
        arrays[split] = values
        window_starts = starts(len(raw)) + offset
        arrays[split + "_starts"] = window_starts
        row[split + "_samples"] = len(raw)
        row[split + "_windows"] = len(window_starts)
        row[split + "_min"] = raw[:, 0].min()
        row[split + "_max"] = raw[:, 0].max()
    if intervals:
        mask = np.zeros(len(test), dtype=bool)
        for first, last in intervals:
            if not 0 <= first <= last < len(test):
                raise ValueError(f"Invalid interval for {channel}")
            mask[first:last + 1] = True
        arrays["labels"] = mask
    return arrays, row


def main():
    annotations = {}
    with (DATA / "labeled_anomalies.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            annotations.setdefault(record["chan_id"], []).extend(
                ast.literal_eval(record["anomaly_sequences"]))
    channels = {p.stem for p in (DATA / "train").glob("*.npy")}
    if channels != {p.stem for p in (DATA / "test").glob("*.npy")} or not channels:
        raise ValueError("Expected matching train/test channel sets")
    if set(annotations) != channels - {"T-10"}:
        raise ValueError("Unexpected label coverage; rerun label validation")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for channel in sorted(channels):
        train, test = (np.load(DATA / split / f"{channel}.npy") for split in ("train", "test"))
        arrays, row = prepare(channel, train, test, annotations.get(channel))
        np.savez_compressed(OUT / f"{channel}.npz", allow_pickle=True, **arrays)
        rows.append(row)
    with (OUT / "manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "channels prepared:", OUT)


if __name__ == "__main__":
    main()
