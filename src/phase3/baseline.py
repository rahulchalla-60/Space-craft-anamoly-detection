"""Run from the repository root: python -m src.phase3.baseline"""
import matplotlib
import numpy as np
import pandas as pd

from src.phase2.reconstruction import CONFIG, OUT as INPUT

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = INPUT.parent / "baseline_v2"
WINDOW = CONFIG["rolling_window"]
QUANTILE = CONFIG["quantile"]


def scores(series, width=WINDOW):
    x = np.asarray(series, dtype=np.float64)
    history = np.lib.stride_tricks.sliding_window_view(x[:-1], width)
    mean = history.mean(axis=1)
    std = history.std(axis=1)
    result = np.full(len(x), np.nan)
    # Flat histories: use one normalized unit rather than dividing by zero.
    result[width:] = np.abs(x[width:] - mean) / np.where(std > 0, std, 1.0)
    return result


def calibrate(train, validation):
    history = train[-WINDOW:]
    val = scores(np.concatenate((history, validation)))[len(history):]
    return float(np.nanquantile(val, QUANTILE))


def metrics(tp, fp, tn, fn):
    return dict(precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                f1=2 * tp / max(2 * tp + fp + fn, 1), fpr=fp / max(fp + tn, 1))


def evaluate(labels, predictions):
    truth = labels[WINDOW:].astype(bool)
    pred = predictions[WINDOW:].astype(bool)
    counts = dict(tp=int(sum(truth & pred)), fp=int(sum(~truth & pred)),
                  tn=int(sum(~truth & ~pred)), fn=int(sum(truth & ~pred)))
    return {**counts, **metrics(**counts)}


def plot(channel, x, z, threshold, labels, pred):
    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True, layout="constrained")
    axes[0].plot(x, lw=.8, color="#24476b", label="Normalized F0")
    axes[1].plot(z, lw=.8, color="#087971", label="Absolute rolling Z")
    axes[1].axhline(threshold, color="#91400c", ls="--", label=f"Validation cutoff {threshold:.3g}")
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].set_xlabel("Test sample index")
    hits = np.flatnonzero(pred)
    axes[0].scatter(hits, x[hits], color="#be3b29", s=9, label="Alert")
    edges = np.flatnonzero(np.diff(np.r_[False, labels, False]))
    for ax in axes:
        ax.axvspan(0, WINDOW, color="grey", alpha=.18, label="Warm-up")
        for i, (start, end) in enumerate(edges.reshape(-1, 2)):
            ax.axvspan(start, end, color="#efa827", alpha=.24, label="Label" if not i else None)
        ax.legend(ncol=4, fontsize=8, loc="upper right")
    fig.suptitle(f"{channel} | Causal rolling baseline")
    fig.savefig(OUT / f"{channel}.png", dpi=140)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, thresholds = [], []
    manifest = pd.read_csv(INPUT / "manifest.csv")
    for channel in manifest.channel:
        with np.load(INPUT / f"{channel}.npz") as data:
            threshold = calibrate(data["train"][:, 0], data["validation"][:, 0])
            x = data["test"][:, 0]
            z = scores(x)
            pred = z > threshold
            thresholds.append(dict(channel=channel, threshold=threshold, alerts=int(pred.sum())))
            np.savez_compressed(OUT / f"{channel}.npz", scores=z, predictions=pred,
                                valid=np.isfinite(z), threshold=threshold)
            if channel == "T-10":
                continue
            labels = data["labels"]
            rows.append(dict(channel=channel, **evaluate(labels, pred)))
            if channel in {"P-2", "M-1", "E-2", "S-1"}:
                plot(channel, x, z, threshold, labels, pred)

    frame = pd.DataFrame(rows)
    pd.DataFrame(thresholds).to_csv(OUT / "thresholds.csv", index=False)
    frame.to_csv(OUT / "channels.csv", index=False)
    totals = {name: int(frame[name].sum()) for name in ("tp", "fp", "tn", "fn")}
    micro = metrics(**totals)
    macro = frame[list(micro)].mean().to_dict()
    summary = pd.DataFrame([dict(aggregation="micro", **totals, **micro),
                            dict(aggregation="macro", **{str(key): value for key, value in macro.items()})])
    summary.to_csv(OUT / "summary.csv", index=False)
    print(len(thresholds), "scored;", len(rows), "evaluated")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
