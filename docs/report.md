# Can a shared LSTM detect spacecraft telemetry anomalies?

[Live explorer](https://space-craft-anamoly-detection.streamlit.app/) · [Project overview](../README.md) · [Presentation](presentation.html)

## Conclusion

A shared model is a practical choice for reviewing many streams. It needs one checkpoint rather than 82, flags 4,257 fewer normal timestamps and finds four more events than the individual models. The trade-off is a fall in pooled timestamp F1 from 40.22% to 36.11%. If the goal is to flag the greatest number of events, the two multivariate models found 98 of 104. None of these results establishes operational safety.

## Data and label policy

The source is the [Telemanom release](https://github.com/khundman/telemanom) accompanying Hundman et al., [Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding](https://arxiv.org/abs/1802.04431). We use the supplied train/test partitions. F0 is the anonymized measurement. Remaining columns describe command activity, not independent sensors.

| Layout | Streams | Labelled | Columns |
|---|---:|---:|---|
| SMAP | 54 | 54 | F0 + 24 indicators |
| MSL | 28 | 27 | F0 + 54 indicators |

The 82 annotation rows cover 81 unique streams. T-10 is grouped with MSL by feature width and never scored against assumed labels. P-2 has two overlapping labels; their inclusive union [5300, 6575] counts as one event. This reduces 105 original intervals to 104 evaluation events. With fixed global predictions, P-2 F1 is 77.02% under the union, 77.48% for [5350, 6575] and 80.35% for [5300, 6420]. [Sensitivity results](../artifacts/processed/comparison/p2.csv)

## System architecture

```mermaid
flowchart LR
  A[Raw channel arrays] --> B[Chronological split and F0 scaling]
  B --> C[Rolling baseline]
  B --> D[32-step windows per channel]
  D --> E[Individual, shared and multivariate LSTMs]
  C --> F[Validation cutoffs and test alerts]
  E --> F
  F --> G[Matched evaluation]
  H[Reference labels] --> G
  I[NASA forecasts] --> G
  G --> J[Comparison tables]
  F --> K[Snapshot export]
  H --> K
  I --> K
  K --> L[Streamlit explorer]
  J --> L
```

**Training and inference** use raw arrays, fitted statistics and checkpoints. **The public app** uses snapshots and tables, without loading PyTorch. The app cannot retrain models or process a new upload.

## Experimental design

1. Split each training stream chronologically at 80% before creating windows. Fit per-channel StandardScaler on the earlier segment of F0 only. Use the same mean and scale for validation and test. Preserve command values. For 16 constant fitting segments the scale defaults to one.
2. Use length 32, stride 8 and an end-aligned final window. No window crosses a channel or partition boundary. The shortest validation series has 63 samples. The run produced 19,453 training, 4,704 validation and 63,565 test windows.
3. For the baseline, compare F0 with the previous 250 samples using absolute rolling Z. Use one normalized unit when variance is zero. The baseline uses past history; the autoencoders are retrospective.
4. Train 82 individual F0 models, one pooled F0 model and two multivariate models grouped by feature width. Longer streams contribute more windows. Test labels never set the threshold.

### Model architecture

```text
32 × F input → LSTM encoder (16 units) → final 16-value hidden state
             → repeat 32 times → LSTM decoder (16 units)
             → linear projection to F → 32 × F reconstruction
```

F is 1, 25 or 55. For univariate inputs the loss is F0 mean squared error (MSE). For multivariate inputs add the mean MSE over command columns. Use Adam at 0.003, batch size 128, gradient norm limit 1, seed 42 and two CPU threads. Retain the lowest validation loss over up to 25 epochs, stopping after four epochs without improvement. [Configuration](../configs/experiment.json) · [Training history](../artifacts/processed/lstm/)

For each timestamp average its **squared F0 errors** across windows. Squaring after averaging reconstructions would give a different score. For each detector and channel, flag scores strictly above the 99th percentile of validation scores. A 99th percentile cutoff does not guarantee a 1% false-positive rate on new data.

## Evaluation and findings

Match NASA forecast coverage by excluding the first 250 and final 10 samples per channel. This leaves 63,628 anomalous and 424,867 normal samples. No point adjustment: detecting one sample does not mark the whole event correct. Delay is the first flagged offset among hit events, in samples. Windows can use up to 31 later observations, so delay is not live latency.

| Model | Micro F1 | Macro F1 | False positives | Events hit | Median delay | Fit (s) | Forward or score (s) | Weights (bytes) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rolling Z | 22.18% | 14.54% | 18,583 | 88 | 26 | 0.05 | 0.487 | 0 |
| Individual | 40.22% | 23.24% | 32,650 | 92 | 13.5 | 24.70 | 0.725 | 1,407,146 |
| Shared | 36.11% | 26.66% | 28,393 | 96 | 14 | 25.72 | 0.519 | 17,205 |
| Multivariate | 37.66% | 24.87% | 30,946 | 98 | 18.5 | 24.64 | 0.808 | 60,938 |

Micro F1 pools timestamps; macro F1 weights channels equally. The shared model improved F1 on 46 channels, lost on 30 and tied on five. Its checkpoint is smaller and its forward pass faster, but it did not train faster. Times are single local CPU measurements across all 82 channels, excluding disk I/O and autoencoder error aggregation. Baseline fit means calibration. [Metrics](../artifacts/processed/comparison/summary.csv) · [Costs](../artifacts/processed/comparison/costs.csv) · [Channel differences](../artifacts/processed/comparison/differences.csv)

### NASA comparison

Rank absolute errors from the provided forecasts alongside the four local scores. Mean per-channel average precision was 41.17% for shared F0 and 40.58% for NASA. When each method flags scores strictly above its own per-channel test 99th percentile, NASA leads on micro F1 (6.88% versus 6.22% for shared F0). This offline comparison uses the full unlabelled test distribution. It is neither the original NASA detector nor the fixed validation rule. The evidence does not demonstrate that reconstruction generally beats forecasting. [Ranking table](../artifacts/processed/comparison/ranking.csv)

### Failure cases and future work

- **D-5:** all three neural approaches flagged every evaluated sample, including 7,317 false positives. Check distribution shifts and add a persistent-alert warning before considering deployment for operations.
- **G-1:** every detector missed the 121-sample contextual event. Multivariate models hit 38 of 43 contextual events overall but covered only 8.4% of their labelled timestamps.
- **Attribution:** adding commands also changed the pooling groups. Repeat F0-only training within the same two groups to isolate the effect of commands.
- **Reliability:** repeat across seeds, reserve independent calibration data and compare causal scoring on a new holdout. Do not optimize against these reported test outcomes.

## Reproduce the experiment

Use Python 3.11 (tested on Windows with 3.11.9). From the repository root, activate the environment in the [README](../README.md) and run `python -m pip install -r requirements-training.txt`. The dependency files pin direct versions. Hardware and library differences can change timings and near-threshold results.

Obtain the [original data and model outputs](https://github.com/khundman/telemanom) and arrange them as follows. Each channel has its own file; do not nest another data directory inside the first.

```text
data/
  train/P-2.npy                       (and 81 other channels)
  test/P-2.npy
  labeled_anomalies.csv
  2018-05-19_15.00.10/
    y_hat/P-2.npy
    models/P-2.h5
    smoothed_errors/P-2.npy
    params.log
```

The following commands rebuild outputs in place. Preserve prior experiments before rerunning. The older forecasting scripts are not part of this workflow.

```sh
python scripts/04_profile_all_channels.py
python scripts/07_validate_labels.py
python -m src.phase2.reconstruction
python -m src.phase3.baseline
python -m src.phase4.train
python -m src.phase4.review
python -m src.phase5.compare
python -m deployment.export
python -m unittest discover -s tests
```

For new data from a known channel, use the saved training statistics and cutoffs after restoring the intermediate arrays:

```sh
python -m src.phase6.inference P-2 data/test/P-2.npy scores.csv --model global
```

Choose a new output filename. See the [input contract](../artifacts/reports/phase6_usage.md). Refresh the snapshots and comparison CSVs together after rerunning. The dashboard-only snapshot test checks the stored decisions against all five sets of matched counts; the full suite additionally checks preprocessing, scoring, model gradients and inference replay.
