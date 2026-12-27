# Phase 4 — Offline reconstruction

Run from the root after Phase 2: `python -m src.phase4.train --pilot` for P-2,
`python -m src.phase4.train` for the full experiment, then `python -m src.phase4.review`
to reload the checkpoints, verify test outputs and build the [manifest](../processed/lstm/manifest.csv).
The pilot is separate and excluded from totals.

| Experiment | Models | CPU wall seconds in training and validation loops |
|---|---:|---:|
| Individual F0 | 82 | 24.70 |
| Shared F0 | 1 | 25.72 |
| Shared by feature width (25, 55) | 2 | 14.96 + 9.68 |

Two CPU threads, seed 42, batch 128, Adam 0.003, gradient norm capped at 1.
Each encoder compresses 32 samples into its final 16-dimensional hidden state.
The decoder receives that state at each step and projects its 16 outputs to the input width.
Train up to 25 epochs with patience 4, retaining the minimum validation loss.
Pool windows only after splitting by channel and time. Longer series contribute more windows.
Loss is F0 MSE plus mean command MSE when commands are present.
The multivariate models change both input and pooling group, so differences cannot
be attributed solely to commands.

For all three experiments average overlapping F0 squared errors per timestamp, then
alert above each channel's 99th validation percentile. Test labels are not used for fitting.
Scores are offline: windows may include later samples. A flat training signal
limits what an individual model can learn. T-10 is scored but has no metric labels.
Each model has a PT checkpoint and JSON learning history. NPZ files contain validation
errors, test scores, normalized reconstructions, predictions, thresholds and forward times.
All 246 test outputs reproduced after checkpoint reload. See P-2 and M-1 plots in each
experiment folder. Compare on matched timestamps in Phase 5.
