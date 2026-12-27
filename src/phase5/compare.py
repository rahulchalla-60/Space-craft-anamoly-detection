"""Matched offline comparison. Run python -m src.phase5.compare."""
import ast
import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.phase2.reconstruction import ROOT, OUT as DATA
from src.phase3.baseline import OUT as BASE, scores, calibrate, metrics

NASA = ROOT / "data/2018-05-19_15.00.10"
LSTM = DATA.parent / "lstm"
OUT = DATA.parent / "comparison"
MODES = ("individual", "global", "multivariate")
START, TAIL = 250, 10


def annotations():
    result = {}
    for _, r in pd.read_csv(ROOT / "data/labeled_anomalies.csv").iterrows():
        kinds = r["class"].strip("[]").split(",")
        for (a, b), kind in zip(ast.literal_eval(r.anomaly_sequences), kinds, strict=True):
            result.setdefault(r.chan_id, []).append((a, b, kind.strip()))
    return result


def measure(pred, intervals):
    truth = np.zeros(len(pred), dtype=bool)
    events = []
    for first, last, kind in intervals:
        lo, hi = max(0, first - START), min(len(pred), last + 1 - START)
        if hi <= lo:
            continue
        truth[lo:hi] = True
        hits = np.flatnonzero(pred[lo:hi])
        events.append(dict(kind=kind, first=first, last=last, hit=int(bool(hits.size)),
                           delay=int(hits[0]) + lo + START - first if hits.size else np.nan,
                           covered=len(hits), length=hi-lo))
    counts = dict(tp=int((pred & truth).sum()), fp=int((pred & ~truth).sum()),
                  tn=int((~pred & ~truth).sum()), fn=int((~pred & truth).sum()))
    return {**counts, **metrics(**counts)}, events, truth


def summarize(frame, events):
    rows = []
    for model, group in frame.groupby("model"):
        counts = {k: int(group[k].sum()) for k in ("tp", "fp", "tn", "fn")}
        e = events[events.model == model]
        rows.append(dict(model=model, **counts, **metrics(**counts), macro_f1=group.f1.mean(),
                         mean_ap=group.ap.mean(), hits=e.hit.sum(), events=len(e),
                         event_recall=e.hit.mean(), median_delay=e.delay.median()))
    return pd.DataFrame(rows)


def costs(manifest):
    times = pd.read_csv(LSTM / "manifest.csv")
    rows = []
    for mode in MODES:
        paths = list((LSTM / mode).glob("*.pt"))
        seconds = sum(json.loads(p.with_suffix(".json").read_text())["seconds"] for p in paths)
        rows.append(dict(model=mode, models=len(paths), bytes=sum(p.stat().st_size for p in paths),
                         fit_s=seconds, inference_s=times.loc[times["mode"] == mode, "inference_seconds"].sum()))
    fit = inference = 0.
    for channel in manifest.channel:
        with np.load(DATA / f"{channel}.npz") as d:
            train, val, test = (d[k][:, 0] for k in ("train", "validation", "test"))
            start = perf_counter()
            cutoff = calibrate(train, val)
            fit += perf_counter() - start
            start = perf_counter()
            pred = scores(test) > cutoff
            inference += perf_counter() - start
            with np.load(BASE / f"{channel}.npz") as saved:
                np.testing.assert_array_equal(pred, saved["predictions"])
    rows.append(dict(model="baseline", models=0, bytes=0, fit_s=fit, inference_s=inference))
    paths = list((NASA / "models").glob("*.h5"))
    rows.append(dict(model="NASA", models=len(paths), bytes=sum(p.stat().st_size for p in paths)))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    labels = annotations()
    manifest = pd.read_csv(DATA / "manifest.csv")
    if set(manifest.channel) - {"T-10"} != set(labels):
        raise ValueError("Check label coverage")
    rows, events, sensitivity, budget = [], [], [], []
    for channel, original in labels.items():
        intervals = original
        if channel == "P-2":
            intervals = [(min(a for a, _, _ in original), max(b for _, b, _ in original), "point")]
        raw = np.load(ROOT / "data/test" / f"{channel}.npy")[START:-TAIL, 0]
        forecast = np.load(NASA / "y_hat" / f"{channel}.npy")
        if forecast.shape != raw.shape:
            raise ValueError(f"Forecast alignment: {channel}")
        for model in ("baseline", *MODES, "NASA"):
            if model == "NASA":
                score = np.abs(raw - forecast)
                pred = None
            else:
                folder = BASE if model == "baseline" else LSTM / model
                with np.load(folder / f"{channel}.npz") as d:
                    score = d["scores"][START:-TAIL]
                    pred = d["predictions"][START:-TAIL]
            if score.shape != raw.shape or not np.isfinite(score).all():
                raise ValueError(f"Invalid scores: {model}/{channel}")
            key = dict(model=model, channel=channel)
            # Fixed offline alert budget; do not break ties by timestamp.
            ranked = score > np.quantile(score, .99)
            stats, hits, truth = measure(ranked, intervals)
            ap = average_precision_score(truth, score)
            budget.append(dict(**key, **stats, ap=ap, hits=sum(e["hit"] for e in hits)))
            if pred is None:
                pred = ranked
                key["model"] = "NASA_top1pct"
            stats, hits, truth = measure(pred, intervals)
            with np.load(DATA / f"{channel}.npz") as d:
                np.testing.assert_array_equal(truth, d["labels"][START:-TAIL])
            rows.append(dict(**key, **stats, ap=ap))
            events.extend(dict(**key, **e) for e in hits)
            if channel == "P-2":
                for variant in [intervals, *[[item] for item in original]]:
                    values, event, _ = measure(pred, variant)
                    sensitivity.append(dict(**key, **values, **event[0]))
    frame, details = pd.DataFrame(rows), pd.DataFrame(events)
    summary = summarize(frame, details)
    kinds = details.groupby(["model", "kind"]).agg(hits=("hit", "sum"), events=("hit", "size"),
        median_delay=("delay", "median"), covered=("covered", "sum"), length=("length", "sum")).reset_index()
    kinds["point_recall"] = kinds.covered / kinds.length
    delta = frame.pivot(index="channel", columns="model", values="f1")
    delta["global_minus_individual"] = delta["global"] - delta.individual
    budget_frame = pd.DataFrame(budget)
    ranked_rows = []
    for model, group in budget_frame.groupby("model"):
        counts = {k: int(group[k].sum()) for k in ("tp", "fp", "tn", "fn")}
        ranked_rows.append(dict(model=model, **counts, **metrics(**counts),
                                mean_ap=group.ap.mean(), hits=group.hits.sum()))
    for name, table in dict(summary=summary, channels=frame, events=details, classes=kinds,
                            p2=pd.DataFrame(sensitivity), costs=costs(manifest),
                            ranking=pd.DataFrame(ranked_rows), differences=delta.reset_index()).items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
