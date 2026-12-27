"""Rebuild lightweight snapshots after training: python -m deployment.export."""
import numpy as np
import pandas as pd

from deployment.snapshot import BUNDLE, DATA, MODELS, ROOT, START, TAIL


def export(channel):
    name = f"{channel}.npz"
    f0 = np.load(ROOT / "data/test" / f"{channel}.npy")[:, 0]
    forecast = np.load(ROOT / "data/2018-05-19_15.00.10/y_hat" / f"{channel}.npy")
    residual = np.abs(f0[START:-TAIL] - forecast)
    proxy = np.zeros(len(f0), bool)
    proxy[START:-TAIL] = residual > np.quantile(residual, .99)
    payload = {"F0": f0, "nasa_proxy": proxy}
    with np.load(DATA / name) as source:
        if "labels" in source:
            payload["labels"] = source["labels"]
        mean, scale = float(source["mean"]), float(source["scale"])
    for mode in MODELS:
        folder = DATA.parent / ("baseline_v2" if mode == "baseline" else f"lstm/{mode}")
        with np.load(folder / name) as saved:
            payload[mode + "_score"] = saved["scores"]
            payload[mode + "_threshold"] = saved["threshold"]
            payload[mode + "_alert"] = saved["predictions"]
            if mode != "baseline":
                payload[mode + "_reconstruction"] = saved["reconstruction"] * scale + mean
    np.savez_compressed(BUNDLE / name, **payload)


if __name__ == "__main__":
    BUNDLE.mkdir(exist_ok=True)
    for channel in pd.read_csv(DATA / "manifest.csv").channel:
        export(channel)
