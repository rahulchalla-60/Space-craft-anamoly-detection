# Phase 3: Rolling baseline

After Phase 2, run `python -m src.phase3.baseline` then `python -m unittest discover -s tests` from the project root. [Outputs](../processed/baseline_v2/) include per-channel score, prediction and validity arrays, thresholds, channel metrics, summary and four plots. Legacy results remain separate.

Score normalized F0 against the preceding 250 samples, excluding the current observation. Use absolute deviation divided by population standard deviation (one normalized unit for flat history). Seed validation with up to 250 training samples and omit incomplete histories. Flag scores strictly above each channel's 99th validation percentile. No test labels enter calibration. For 18 channels the cutoff is zero, so any nonzero deviation triggers an alert. This is not a guaranteed 1% test false-positive rate.

Test history starts fresh. Ignore the first 250 samples per channel, including for future matched comparisons. Score 82 channels; exclude T-10 from metrics and use the P-2 union. Across 489,305 evaluated timestamps:

| Micro metric | Legacy | Updated |
|---|---:|---:|
| Precision | 14.71% | 35.52% |
| Recall | 7.51% | 16.12% |
| F1 | 9.95% | 22.18% |
| False-positive rate | 6.53% | 4.38% |

The legacy detector used a maximum across features, included the current point in rolling statistics and used a fixed cutoff of 3. Multiple changes prevent attributing gains to calibration alone. The new detector still misses 53,462 positive timestamps. These are pointwise results, not event detection rates. Macro F1 is 14.53%; undefined ratios count as zero.
