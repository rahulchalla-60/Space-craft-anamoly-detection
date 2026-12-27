"""Verify saved checkpoints and produce illustrative offline detection plots."""
import json

import matplotlib
import numpy as np
import pandas as pd
import torch

from src.phase4.train import CONFIG, DATA, OUT, Autoencoder, reconstruct

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(folder, channel, data, result):
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 5), sharex=True, layout="constrained")
    top.plot(data["test"][:, 0], lw=.9, label="Observed F0")
    top.plot(result["reconstruction"], lw=.9, label="Reconstruction", color="#00856b")
    bottom.plot(result["scores"], lw=.8, label="Squared error")
    bottom.axhline(float(result["threshold"]), ls="--", color="#bb4700", label="Validation cutoff")
    bottom.set_yscale("symlog", linthresh=.001)
    bottom.set_xlabel("Test sample")
    for ax in (top, bottom):
        ax.fill_between(np.arange(len(data["labels"])), 0, 1, where=data["labels"],
                        transform=ax.get_xaxis_transform(), color="orange", alpha=.22, label="Label")
        ax.legend(ncol=3, fontsize=8)
    bottom.scatter(np.flatnonzero(result["predictions"]), result["scores"][result["predictions"]],
                   color="crimson", s=5, label="Alert")
    bottom.legend(ncol=4, fontsize=8)
    fig.suptitle(f"{channel} | {folder.name} LSTM autoencoder")
    fig.savefig(folder / f"{channel}.png", dpi=130)
    plt.close(fig)


def main():
    torch.set_num_threads(CONFIG["threads"])
    expected = set(pd.read_csv(DATA / "manifest.csv").channel)
    rows = []
    for mode in ("individual", "global", "multivariate"):
        folder = OUT / mode
        seen = set()
        for path in sorted(folder.glob("*.pt")):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            model = Autoencoder(checkpoint["features"])
            model.load_state_dict(checkpoint["weights"])
            model.eval()
            meta = json.loads(path.with_suffix(".json").read_text())
            for channel in meta["channels"]:
                if channel in seen:
                    raise ValueError(f"Duplicate channel: {channel}")
                seen.add(channel)
                with np.load(DATA / f"{channel}.npz") as data, np.load(folder / f"{channel}.npz") as result:
                    scores, estimate, _ = reconstruct(model, channel, "test", mode == "multivariate")
                    np.testing.assert_allclose(scores, result["scores"])
                    np.testing.assert_allclose(estimate, result["reconstruction"])
                    np.testing.assert_equal(len(scores), len(data["test"]))
                    np.testing.assert_equal(len(result["validation"]), len(data["validation"]))
                    threshold = float(np.quantile(result["validation"], CONFIG["quantile"]))
                    np.testing.assert_equal(threshold, float(result["threshold"]))
                    np.testing.assert_array_equal(scores > threshold, result["predictions"])
                    if channel in {"P-2", "M-1"}:
                        plot(folder, channel, data, result)
                    rows.append(dict(mode=mode, model=path.stem, channel=channel,
                                     threshold=threshold, alerts=int(result["predictions"].sum()),
                                     validation_mse=float(result["validation"].mean()),
                                     inference_seconds=float(result["inference_seconds"])))
        if seen != expected:
            raise ValueError(f"Channel mismatch: {seen ^ expected}")
        print(mode, len(seen), "verified")
    pd.DataFrame(rows).to_csv(OUT / "manifest.csv", index=False)


if __name__ == "__main__":
    main()
