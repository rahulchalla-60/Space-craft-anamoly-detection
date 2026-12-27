# Phase 5: Spacecraft anomaly detection

**One shared F0 model is the best compact option.** It detects four more events than the 82 individual models, with 4,257 fewer false-positive timestamps and about 82 times less checkpoint storage. It loses 4.11 percentage points of pooled F1 and takes slightly longer to train. Prefer individual models for timestamp coverage or the two multivariate models for event coverage. None is ready for unattended alerting.

## Validation-calibrated detectors

| Detector | Precision | Recall | Micro F1 | Macro F1 | False positives | FPR | Events hit | Median delay (samples) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rolling Z | 35.56% | 16.12% | 22.18% | 14.54% | 18,583 | 4.37% | 88/104 | 26 |
| Individual F0 | 42.60% | 38.09% | 40.22% | 23.24% | 32,650 | 7.68% | 92/104 | 13.5 |
| Global F0 | 41.66% | 31.86% | 36.11% | 26.66% | 28,393 | 6.68% | 96/104 | 14 |
| Multivariate | 41.49% | 34.48% | 37.66% | 24.87% | 30,946 | 7.28% | 98/104 | 18.5 |

The global model improves F1 on 46 channels, loses on 30 and ties on five. The biggest changes are M-7 (+56.65 percentage points) and D-12 (−92.10). Macro F1 weights channels equally; pooling counts favors long anomalies. Multivariate training also changes pooling groups, so these results cannot isolate the effect of commands.

## NASA forecast benchmark

The [supplied log](../../data/2018-05-19_15.00.10/params.log) reports 84 TP, 11 FP and 21 FN under its own event protocol (88.42% precision, 80% recall). These are not timestamp predictions. Do not compare that precision directly with the table above.

For a common offline ranking test, use absolute F0 forecast error from NASA's saved predictions, absolute rolling Z for the baseline and reconstruction MSE for autoencoders. Rank within each channel. Mean average precision (AP) averages channel AP without a cutoff. The second test flags scores strictly above each channel's test-score 99th percentile, retaining ties below or at the cutoff as non-alerts. This uses the full unlabelled test distribution, not test labels, and is not a deployment threshold or the original NASA detector.

| Score | Mean AP | Top-tail micro F1 | Events hit |
|---|---:|---:|---:|
| NASA forecast error | 40.58% | 6.88% | 96 |
| Rolling Z | 27.23% | 5.28% | 86 |
| Individual | 35.03% | 5.77% | 86 |
| Global | 41.17% | 6.22% | 98 |
| Multivariate | 38.60% | 5.96% | 93 |

NASA leads on restricted-alert F1; global narrowly leads on mean AP. The small gap is not evidence of statistical superiority. A roughly 1% alert budget cannot cover most positive timestamps when 13% are labelled anomalous. See [ranking](../processed/comparison/ranking.csv). In other CSVs NASA_top1pct always means this proxy.

## Evaluation rules

81 labelled channels, 488,495 samples, 63,628 positives. Exclude T-10. Use original inclusive intervals, merging P-2 into one event. Follow [Telemanom window construction](https://github.com/khundman/telemanom/blob/master/telemanom/channel.py): begin at zero-based index 250 and exclude the final ten samples for every detector. Check forecast lengths and Phase 2 masks against the CSV. Eleven events extend into the omitted tail; evaluate only visible portions.

Average squared F0 errors over all overlapping 32-step windows at each timestamp, not squared error of the averaged reconstruction. Keep Phase 3 and 4 validation cutoffs fixed. No point adjustment or event padding. A hit means at least one alert in the interval. Delay counts samples to the first hit among detected events only. Reconstructions can use up to 31 later samples, so delay is retrospective, not live latency. False positives count samples, not distinct incidents. Zero denominators score zero.

## Errors and sensitivity

- D-5: every AE alerts on all 7,368 evaluated samples, including 7,317 false positives. One event hit hides a 100% false-positive rate. Investigate train/test shifts before deployment without tuning on these labels.
- G-1: every method misses the entire 121-sample contextual event. The global model never alerts here.
- Point/contextual hits: baseline 58/61 and 30/43; individual 59/61 and 33/43; global 59/61 and 37/43; multivariate 60/61 and 38/43. Multivariate detects 38 contextual events but covers only 8.4% of contextual timestamps versus 14.7% for rolling Z.
- P-2 F1 for union / [5350,6575] / [5300,6420]: global 77.02/77.48/80.35%; multivariate 74.43/75.21/77.96%; individual 54.37/54.55/50.15%; baseline 4.51/4.39/5.01%; NASA proxy 11.80/12.10/13.32%. The ordering holds with unchanged predictions.

## Resource costs on this laptop

| Detector | Fit or calibration (s) | Inference (s) | Checkpoint bytes |
|---|---:|---:|---:|
| Rolling Z | 0.051 | 0.487 | 0 |
| Individual | 24.70 | 0.725 | 1,407,146 |
| Global | 25.72 | 0.519 | 17,205 |
| Multivariate | 24.64 | 0.808 | 60,938 |
| NASA | unavailable | unavailable | 90,909,248 |

All 82 channels, excluding pilot. AE times are recorded training/validation loops and forward passes; rolling times are a local calibration and scoring replay. Excludes disk I/O, preprocessing and AE error aggregation. Single-run timings vary. Sizes exclude scalers and thresholds; H5 and PT serialization differ. NASA supplied forecasts, not comparable timing measurements.

Run `python -m src.phase5.compare` after Phases 2–4, then `python -m unittest discover -s tests`. [Detailed results](../processed/comparison/) include per-channel metrics, event delays, classes, sensitivity, cost, ranking and paired F1 differences.
