from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts/processed/reconstruction"
RESULTS = DATA.parent / "comparison"
BUNDLE = ROOT / "deployment/data"
START, TAIL = 250, 10
MODELS = {"global": "Global AE", "individual": "Individual AE",
          "multivariate": "Multivariate AE", "baseline": "Rolling Z"}


def intervals(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(mask, bool), False]))
    return [(int(a), int(b - 1)) for a, b in edges.reshape(-1, 2)]


def load_channel(channel):
    runs = {}
    with np.load(BUNDLE / f"{channel}.npz", allow_pickle=False) as archive:
        f0 = archive["F0"]
        for mode in MODELS:
            table = pd.DataFrame({"sample": np.arange(len(f0)), "F0": f0})
            if mode != "baseline":
                table["reconstruction"] = archive[mode + "_reconstruction"]
            table["score"] = archive[mode + "_score"]
            table["threshold"] = float(archive[mode + "_threshold"])
            table["alert"] = archive[mode + "_alert"]
            table["valid"] = np.isfinite(table.score)
            runs[mode] = table
        labels = archive["labels"] if "labels" in archive else None
        return runs, labels, archive["nasa_proxy"]
