# Phase 1: Exploratory Data Analysis (EDA) Report
## Spacecraft Anomaly Detection using NASA SMAP/MSL Dataset

**Project:** Spacecraft Anomaly Detection  
**Phase:** Phase 1 — Dataset Understanding and Exploratory Data Analysis  
**Status:** Completed

---

## 1. Project Overview

The objective of this project is to develop a time-series anomaly detection system using spacecraft telemetry data from the NASA SMAP (Soil Moisture Active Passive) and MSL (Mars Science Laboratory) datasets.

The system aims to learn patterns from historical telemetry and identify unusual behavior in unseen telemetry sequences.

The project will investigate statistical anomaly detection and LSTM Autoencoder-based approaches.

The main research question is:

> Can a shared LSTM Autoencoder detect spacecraft telemetry anomalies as effectively as separate per-channel LSTM Autoencoders, while reducing model-management and computational overhead?

---

## 2. Dataset Overview

The dataset contains telemetry sequences from two spacecraft:

- SMAP (Soil Moisture Active Passive)
- MSL (Mars Science Laboratory)

Each channel is represented by a separate NumPy `.npy` file.

The dataset contains the following components:

| Component | Description |
|---|---|
| `data/train/` | Training telemetry sequences |
| `data/test/` | Testing telemetry sequences |
| `labeled_anomalies.csv` | Ground-truth anomaly intervals |
| `models/` | Previously supplied model artifacts |
| `y_hat/` | Previously generated prediction artifacts |
| `smoothed_errors/` | Previously generated error artifacts |

The training and testing arrays contain numerical time-series data.

---

## 3. Dataset Statistics

### 3.1 Channel Distribution

The dataset contains:

| Spacecraft | Number of channels |
|---|---:|
| SMAP | 54 |
| MSL layout | 28 |
| **Total** | **82** |

There are 82 training files and 82 testing files. The 55 SMAP and 27 MSL annotation rows count P-2 twice and omit T-10. The dashboard groups unlabelled T-10 with MSL by its 55-feature layout.

The channel names are identifiers such as `P-2`, `S-1`, `E-2`, and `M-1`.

The available dataset does not establish the exact physical sensor identity for every channel. Therefore, this project treats the channels as anonymized telemetry streams rather than assigning unsupported physical meanings such as temperature, voltage, or current.

### 3.2 Array Dimensions

The telemetry arrays have different sequence lengths and feature dimensions.

Observed feature dimensions include:

- 25 features per time step.
- 55 features per time step.

The number of time steps also varies between channels.

A telemetry sequence can be represented mathematically as:

\[
X \in \mathbb{R}^{T \times F}
\]

Where:

- \(T\) represents the number of time steps.
- \(F\) represents the number of features.

Example:

For channel E-2:

- Training shape: `(2880, 25)`
- Testing shape: `(8532, 25)`

For channel M-1:

- Training shape: `(2209, 55)`
- Testing shape: `(2277, 55)`

The complete channel statistics are available in:

`artifacts/reports/channel_profile.csv`

---

## 4. Feature Understanding

The dataset contains telemetry and command-related features.

The first feature, F0, represents the monitored telemetry measurement.

The remaining features represent one-hot encoded command information.

| Dataset | Telemetry feature | Command features | Total features |
|---|---|---|---:|
| SMAP | F0 | F1–F24 | 25 |
| MSL | F0 | F1–F54 | 55 |

The exact physical meaning of the monitored measurement and the identities of individual command features are not established by the available channel data.

For the initial experiments, F0 will be used as the primary input feature.

Command features may be investigated in later experiments.

---

## 5. Anomaly Label Analysis

The anomaly annotations are provided in:

`data/labeled_anomalies.csv`

The CSV contains the following columns:

| Column | Description |
|---|---|
| `chan_id` | Channel identifier |
| `spacecraft` | SMAP or MSL |
| `anomaly_sequences` | Start and end indices of anomaly intervals |
| `class` | Anomaly class |
| `num_values` | Number of test telemetry values |

### 5.1 Label Statistics

The dataset contains:

- 82 CSV records.
- 81 unique channel IDs.
- 105 total anomaly intervals.
- 62 point anomaly intervals.
- 43 contextual anomaly intervals.

Anomaly class distribution:

| Class | Number of intervals |
|---|---:|
| Point | 62 |
| Contextual | 43 |
| **Total** | **105** |

A point anomaly represents an unusual event identified by the dataset's point-anomaly category.

A contextual anomaly represents behavior that is unusual relative to its surrounding temporal context.

The provided anomaly intervals are used as ground truth for model evaluation.

---

## 6. Data Validation

Data validation was performed across the available channels.

The following checks were completed:

1. Verified that training and testing files exist.
2. Verified that channel names match between training and testing directories.
3. Checked array shapes and feature dimensions.
4. Checked for missing numerical values.
5. Checked for infinite values.
6. Verified that CSV sequence lengths match the corresponding test-array lengths.
7. Verified that the number of anomaly classes matches the number of intervals.
8. Checked that all anomaly intervals fall within the corresponding test-array boundaries.

### 6.1 Validation Results

| Validation check | Result |
|---|---|
| Training files | 82 |
| Testing files | 82 |
| Matching channel names | Yes |
| NaN values | None detected |
| Infinite values | None detected |
| Sequence length mismatches | None detected |
| Invalid anomaly boundaries | None detected |
| Interval/class count mismatches | None detected |

### 6.2 Duplicate P-2 Annotation

The CSV contains two records for the same SMAP channel, P-2.

The two anomaly intervals are:

- `[5350, 6575]`
- `[5300, 6420]`

Both records refer to the same test array:

`data/test/P-2.npy`

The test array has shape `(8209, 25)`.

Further inspection showed that the telemetry behavior changes substantially around the region covered by these annotations.

However, the available telemetry does not establish which annotation is definitively correct.

**Evaluation policy:** Preserve the original CSV. For every detector, use the union [5300, 6575] inclusive as one event (1,276 timestamps). This is a convention, not a verified correction. Recompute metrics separately with each original interval, keeping predictions fixed.

### 6.3 Unlabelled Channel

The channel T-10 exists in the training and testing directories but does not have a corresponding record in the anomaly-label CSV.

Its absence from the label file does not establish that it contains only normal telemetry.

Exclude T-10 from label-based metrics for every detector. Do not count its timestamps as true negatives. This leaves 81 labelled channels.

---

## 7. Representative Channel Analysis

Four representative channels were selected to inspect different telemetry patterns and anomaly classes.

### 7.1 P-2 — SMAP

| Property | Value |
|---|---|
| Training shape | `(2821, 25)` |
| Testing shape | `(8209, 25)` |
| Anomaly intervals | 2 |
| Anomaly class | Point |

Observations:

- Training F0 values are concentrated around approximately -0.94.
- Testing telemetry remains near a similar negative range for much of the sequence.
- Around the labeled anomaly region, the signal exhibits repeated positive spikes reaching values close to +1.
- The signal subsequently returns toward its earlier negative range.

The two supplied annotation intervals overlap but have different boundaries.

The original annotations will be retained for later sensitivity analysis.

### 7.2 S-1 — SMAP

| Property | Value |
|---|---|
| Training shape | `(2818, 25)` |
| Testing shape | `(7331, 25)` |
| Anomaly interval | `[5300, 5747]` |
| Anomaly class | Point |

Observations:

- Training telemetry contains repeated transitions between negative and positive values.
- Most of the testing sequence exhibits a similar repetitive pattern.
- Inside the labeled anomaly interval, the signal shows a sustained downward change toward -1.
- The telemetry subsequently returns toward its earlier repeating pattern.

### 7.3 E-2 — SMAP

| Property | Value |
|---|---|
| Training shape | `(2880, 25)` |
| Testing shape | `(8532, 25)` |
| Anomaly interval | `[5598, 6995]` |
| Anomaly class | Point |

Observations:

- Training telemetry exhibits repeated rising and falling patterns.
- Testing telemetry follows a similar pattern before the labeled anomaly interval.
- Inside the labeled region, the signal changes significantly, reaching values close to +1 and then dropping toward approximately -0.9.
- The signal exhibits a different pattern during and after the transition.

### 7.4 M-1 — MSL

| Property | Value |
|---|---|
| Training shape | `(2209, 55)` |
| Testing shape | `(2277, 55)` |
| Anomaly interval | `[1110, 2250]` |
| Anomaly class | Contextual |

Observations:

- The training telemetry contains multiple operating patterns.
- The testing telemetry exhibits a sustained change in behavior inside the labeled anomaly interval.
- The anomaly is characterized by a temporal pattern change rather than necessarily an extreme value at every time step.
- M-1 contains 55 features, unlike the 25-feature SMAP examples.

This channel demonstrates why temporal context can be important for anomaly detection.

### 7.5 Representative Channel Comparison

| Channel | Spacecraft | Features | Anomaly class |
|---|---|---:|---|
| P-2 | SMAP | 25 | Point |
| S-1 | SMAP | 25 | Point |
| E-2 | SMAP | 25 | Point |
| M-1 | MSL | 55 | Contextual |

The generated plots are stored in:

`artifacts/plots/`

The representative channel profile is stored in:

`artifacts/reports/representative_channel_profile.csv`

---

## 8. Existing Model Artifacts

The dataset includes previously generated artifacts:

- 82 `.h5` model files.
- 82 `y_hat` prediction files.
- 82 `smoothed_errors` files.

These artifacts are available for reference.

Their exact alignment and interpretation have not yet been fully established for this project.

The main experiments will be developed independently so that the results can be evaluated and compared consistently.

---

## 9. Key EDA Observations

The exploratory analysis produced the following observations:

1. The dataset contains 82 telemetry channels from SMAP and MSL.
2. Channel sequence lengths vary.
3. Feature dimensions vary between 25 and 55.
4. F0 is the monitored telemetry measurement.
5. Remaining features represent command-related information.
6. The dataset contains 105 labeled anomaly intervals.
7. Both point and contextual anomaly classes are present.
8. Telemetry behavior differs significantly between channels.
9. Several labeled anomalies are associated with visible changes in temporal behavior.
10. The P-2 channel contains conflicting annotation intervals.
11. The exact physical identity of each channel's monitored measurement is not available from the current dataset information.

These observations influence preprocessing, model input design, and evaluation strategy.

---

## 10. Decisions for the Next Phase

Based on the EDA, the following implementation decisions have been made.

### 10.1 Initial Feature Selection

Start with F0 only.

This keeps the initial experiments focused on the monitored telemetry measurement.

Command features can be included in separate experiments later.

### 10.2 Preprocessing

The preprocessing phase will investigate:

- Training-data scaling.
- Training and validation splitting.
- Sliding-window generation.
- Sequence and timestamp alignment.
- Data leakage prevention.

Scaling parameters must be fitted using training data only.

### 10.3 Model Development

The planned model experiments are:

1. Statistical anomaly detection baseline.
2. Per-channel LSTM Autoencoder.
3. Global LSTM Autoencoder.

The per-channel and global models will be compared using consistent evaluation procedures.

### 10.4 Evaluation

The models will be evaluated using:

- Precision.
- Recall.
- F1-score.
- False-positive rate.
- Detection delay.
- Inference time.
- Model size.

Threshold selection must not use test labels.

The P-2 annotation ambiguity will be documented and evaluated separately.

---

## 11. Conclusion

Phase 1 established an understanding of the NASA SMAP/MSL dataset, its structure, numerical features, anomaly labels, and channel-level variations.

The dataset is suitable for investigating time-series anomaly detection using statistical and deep learning approaches.

However, the physical meaning of individual channel measurements is not fully available. The project will therefore focus on learning numerical telemetry patterns and detecting deviations from those patterns rather than diagnosing physical spacecraft failures.

The dataset inspection and representative visualizations provide the foundation for the next phase.

**Phase 1: Dataset Understanding and EDA — Completed.**

**Next Phase: Preprocessing and Sliding-Window Generation.**
