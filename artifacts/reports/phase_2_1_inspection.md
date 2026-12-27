# Phase 2.1 — Input Data Inspection Report

**Date:** 2026-11-11  
**Dataset:** NASA SMAP/MSL Spacecraft Telemetry  
**Script:** `src/preprocessing/inspect_input_data.py`

---

## 1. Executive Summary

This report documents the inspection of raw training arrays, testing arrays, and ground-truth anomaly labels prior to preprocessing or normalization. No data transformations or sliding-window operations were performed during this inspection step.

---

## 2. Telemetry Array Overview

### Channel Counts
- **Total Training Channels:** 82 `.npy` files detected in `data/train/`.
- **Total Testing Channels:** 82 `.npy` files detected in `data/test/`.
- **Matching Files:** All 82 channel filenames match 1:1 between `train/` and `test/`.

### Data Types & Data Integrity
- **Data Type:** `float64` across all 82 training and 82 testing files.
- **Missing Values (NaN):** 0 across all training and testing arrays.
- **Infinite Values (Inf):** 0 across all training and testing arrays.

---

## 3. Shape Patterns & Dimensions

### Time Steps (Sequence Lengths)
- **Training Sequences:**
  - Minimum time steps: 312 (`D-12`)
  - Maximum time steps: 4,308 (`P-10`)
  - Average time steps: ~2,399
- **Testing Sequences:**
  - Minimum time steps: 670 (`T-10`)
  - Maximum time steps: 8,640 (`A-1`, `A-2`, etc.)
  - Average time steps: ~6,222
  - Testing sequences are on average ~2.6× longer than training sequences.

### Feature Dimensionality
Channels strictly fall into two distinct feature size categories corresponding to spacecraft mission architecture:
- **25 Features (54 channels):** SMAP (Soil Moisture Active Passive satellite) channels consisting of 1 continuous telemetry feature ($F_0$) + 24 binary command features ($F_1 \dots F_{24}$).
- **55 Features (28 channels):** MSL (Mars Science Laboratory rover) channels consisting of 1 continuous telemetry feature ($F_0$) + 54 binary command features ($F_1 \dots F_{54}$).
- Feature counts match identically between train and test sets for every channel.

---

## 4. Value Ranges & Extrema

- **Training Sets:**
  - Most channels are bounded within `[-1.0000, 1.0000]`.
  - Global Training Minimum: `-1.4772`
  - Global Training Maximum: `4.1627`
- **Testing Sets:**
  - Most normal regions are bounded within `[-1.0000, 1.0000]`.
  - Global Testing Minimum: `-1.4242`
  - Global Testing Maximum: `258.1081`
  - Anomalous test sequences display dramatic out-of-distribution excursions (e.g., `M-6` spikes to `258.1081` during anomaly periods, while its training set remains strictly within `[-1.0, 1.0]`).

---

## 5. Anomaly Label Metadata (`labeled_anomalies.csv`)

### Columns
`['chan_id', 'spacecraft', 'anomaly_sequences', 'class', 'num_values']`

### Dimensions & Completeness
- **Shape:** `(82, 5)` (82 rows, 5 columns)
- **Missing Values:** 0 across all columns.

### First 10 Records Preview
| chan_id | spacecraft | anomaly_sequences | class | num_values |
|---|---|---|---|---|
| P-1 | SMAP | `[[2149, 2349], [4536, 4844], [3539, 3779]]` | `[contextual, contextual, contextual]` | 8505 |
| S-1 | SMAP | `[[5300, 5747]]` | `[point]` | 7331 |
| E-1 | SMAP | `[[5000, 5030], [5610, 6086]]` | `[contextual, contextual]` | 8516 |
| E-2 | SMAP | `[[5598, 6995]]` | `[point]` | 8532 |
| E-3 | SMAP | `[[5094, 8306]]` | `[point]` | 8307 |
| E-4 | SMAP | `[[5450, 8261]]` | `[point]` | 8354 |
| E-5 | SMAP | `[[5600, 5920]]` | `[point]` | 8294 |
| E-6 | SMAP | `[[5610, 5675]]` | `[point]` | 8300 |
| E-7 | SMAP | `[[5394, 5674]]` | `[point]` | 8310 |
| E-8 | SMAP | `[[5400, 6022]]` | `[point]` | 8532 |

---

## 6. Notable Observations & Preprocessing Considerations

1. **Univariate Representation ($F_0$) for Initial Experiments:**
   Because SMAP channels have 25 features and MSL channels have 55 features, training a unified Global LSTM Autoencoder across all channels is directly enabled by using telemetry feature $F_0$ (the primary continuous sensor reading).
2. **Channel-Count Nuance (`P-2` vs `T-10`):**
   - The CSV contains 82 rows representing 81 unique channel IDs due to duplicate annotations for `P-2` (`[5350, 6575]` and `[5300, 6420]`).
   - Telemetry channel `T-10` exists in both `train/` and `test/` (shape `425` and `670` steps respectively, 55 features), but has no entry in `labeled_anomalies.csv`.
3. **Clean Baseline:**
   Zero NaN or infinite values confirms that no imputation or NaN filtering is required prior to sliding window generation.

