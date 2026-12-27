# Spacecraft Anomaly Detection
## Simplified Project Roadmap and Implementation Tasks

### Project objective

Develop an engineering-level spacecraft telemetry anomaly detection system using NASA's SMAP/MSL dataset.

Build and compare:

1. Per-channel LSTM Autoencoder
2. Global LSTM Autoencoder
3. Statistical anomaly detection baseline

Evaluate their ability to detect anomalous telemetry using ground-truth anomaly intervals.

The supplied `.h5`, `y_hat`, and `smoothed_errors` artifacts are optional reference material. Reproducing the supplied forecasting models is not a mandatory project objective.

---

# Phase 0: Project Setup

**Objective:** Establish a reproducible development environment.

Status: Completed.

- [x] Create project repository.
- [x] Initialize Git.
- [x] Create Python virtual environment.
- [x] Create `requirements.txt`.
- [x] Create project directory structure.
- [x] Download and organize NASA SMAP/MSL dataset.
- [x] Verify dependencies and record environment versions.
- [x] Add a README describing the project.

**Deliverable:** Reproducible project environment.

---

# Phase 1: Dataset Understanding and EDA

**Objective:** Understand the dataset, telemetry characteristics, and anomaly labels before developing models.

Status: Nearly complete.

### 1. Dataset inspection

- [x] Inspect dataset directory structure.
- [x] Count training and testing channels.
- [x] Identify matching train/test channel names.
- [x] Inspect array dimensions and data types.
- [x] Profile all channels.
- [x] Check NaN and infinite values.

### 2. Label inspection

- [x] Inspect `labeled_anomalies.csv`.
- [x] Understand point and contextual anomaly labels.
- [x] Count anomaly intervals.
- [x] Validate interval/class alignment.
- [x] Validate sequence lengths and interval boundaries.
- [x] Investigate duplicate P-2 annotations.
- [x] Document the unlabelled T-10 channel.

### 3. Visualization

- [x] Visualize P-2 telemetry.
- [x] Visualize anomaly intervals.
- [x] Inspect command features.
- [x] Compare telemetry behavior across P-2 regions.
- [x] Visualize representative SMAP and MSL channels.
- [x] Compare representative point and contextual anomalies.
- [x] Summarize feature dimensions and sequence lengths.

### 4. Documentation

- [x] Create `phase1_eda_report.md`.
- [x] Document dataset limitations and duplicate annotations.
- [x] Record the final evaluation-label policy.

**Deliverable:** Dataset EDA report and representative visualizations.

**Important:** No model training in this phase.

---

# Phase 2: Data Preprocessing and Window Generation

**Objective:** Convert raw telemetry into sequences suitable for LSTM models.

### 1. Data preparation

- [x] Load training and testing telemetry.
- [x] Select the initial model input representation.
- [x] Begin with telemetry feature F0 for a consistent univariate experiment.
- [x] Inspect train/test value ranges.
- [x] Determine whether additional scaling is necessary.
- [x] If scaling is required, fit transformations using training data only.
- [x] Preserve channel identifiers and original time indices.

### 2. Sliding-window generation

- [x] Understand sequence length and stride.
- [x] Implement sliding-window generation.
- [x] Generate training windows.
- [x] Generate validation windows.
- [x] Generate test windows.
- [x] Track the original timestamp corresponding to each window.
- [x] Verify window shapes and reconstruction alignment.

### 3. Training/validation split

- [x] Split training telemetry chronologically.
- [x] Use an initial portion for model training.
- [x] Reserve a later portion for validation.
- [x] Avoid randomly mixing overlapping windows across train and validation.
- [x] Ensure test data is not used for fitting preprocessing transformations.

**Deliverable:** Reusable preprocessing and window-generation pipeline.

Use [reconstruction preprocessing](src/phase2/reconstruction.py) instead of the legacy forecasting scripts. See [Phase 2 results](artifacts/reports/phase2_reconstruction.md).

---

# Phase 3: Statistical Baseline

**Objective:** Establish a simple reference detector before introducing neural networks.

### Tasks

- [x] Implement a rolling-statistics anomaly detector.
- [x] Calculate rolling mean and standard deviation.
- [x] Derive anomaly scores from deviations from normal behavior.
- [x] Determine thresholds using training/validation data.
- [x] Generate anomaly predictions for test sequences.
- [x] Visualize anomaly scores against ground-truth intervals.
- [x] Calculate precision, recall, F1-score and false-positive rate.

**Deliverable:** Statistical baseline with evaluation results.

See [Phase 3 results](artifacts/reports/phase3_baseline.md).

This provides a reference point for determining whether LSTM models offer measurable improvements.

---

# Phase 4: LSTM Autoencoder Experiments

**Objective:** Develop and compare two neural anomaly detection architectures.

## Experiment 1: Per-channel LSTM Autoencoder

- [x] Design an LSTM encoder.
- [x] Design a decoder that reconstructs input sequences.
- [x] Train one model per channel.
- [x] Train using normal training telemetry.
- [x] Validate reconstruction performance.
- [x] Calculate reconstruction errors.
- [x] Determine anomaly thresholds using validation errors.
- [x] Generate test anomaly scores.
- [x] Visualize detected anomalies.
- [x] Save trained models and experiment results.

## Experiment 2: Global LSTM Autoencoder

- [x] Design a shared LSTM encoder-decoder architecture.
- [x] Define a consistent representation across channels.
- [x] Begin with the same univariate F0 input representation.
- [x] Combine training windows from multiple channels.
- [x] Preserve channel identity and ensure channels do not cross-contaminate windows.
- [x] Train one shared model.
- [x] Validate reconstruction performance.
- [x] Calculate reconstruction errors.
- [x] Determine anomaly thresholds using validation data.
- [x] Generate test anomaly scores.
- [x] Save the trained global model and experiment results.

### Optional extension

After the initial univariate experiments:

- [x] Investigate multivariate telemetry and command-feature inputs.
- [x] Compare univariate and multivariate results in Phase 5.

**Deliverable:** Two trained LSTM autoencoder approaches and their anomaly scores.

See [Phase 4 training results](artifacts/reports/phase4_training.md).

---

# Phase 5: Model Evaluation and Comparison

**Objective:** Determine which approach detects anomalies more effectively and efficiently.

### 1. Evaluation

- [x] Evaluate the statistical baseline.
- [x] Evaluate per-channel autoencoders.
- [x] Evaluate the global autoencoder.
- [x] Calculate precision.
- [x] Calculate recall.
- [x] Calculate F1-score.
- [x] Calculate false-positive rate.
- [x] Measure detection delay.
- [x] Record model size.
- [x] Measure inference time.

### 2. Evaluation correctness

- [x] Evaluate predictions against original timestamp-level labels.
- [x] Document how window-level scores become timestamp-level scores.
- [x] Avoid threshold tuning on test labels.
- [x] Report point-wise metrics.
- [x] Report event-level detection performance.
- [x] Document any point-adjustment convention.
- [x] Evaluate P-2 using both supplied annotation alternatives as a sensitivity analysis.

### 3. Comparative analysis

See the [comparison report](artifacts/reports/phase5_comparison.md) and [matched metrics](artifacts/processed/comparison/summary.csv).

### 4. Error analysis

- [x] Inspect false positives.
- [x] Inspect missed anomalies.
- [x] Identify channels with poor performance.
- [x] Compare point and contextual anomaly detection.
- [x] Investigate whether global learning helps or hurts particular channels.

**Deliverable:** Model comparison report with experimental results and conclusions.

---

# Phase 6: Engineering Pipeline and Deployment

**Objective:** Turn the best-performing model into a usable anomaly detection system.

### 1. Engineering pipeline

- [x] Organize preprocessing code.
- [x] Organize model training code.
- [x] Organize inference code.
- [x] Implement anomaly scoring.
- [x] Implement threshold application.
- [x] Save model configurations and experiment metadata.
- [x] Add basic tests for preprocessing and inference.
- [x] Make experiments reproducible through configuration files.

### 2. Dashboard

- [x] Build a lightweight dashboard.
- [x] Select a spacecraft and channel.
- [x] Display telemetry time series.
- [x] Display anomaly scores.
- [x] Highlight detected anomaly intervals.
- [x] Display evaluation metrics.

- [x] Compare model predictions.

[Local dashboard and inference guide](artifacts/reports/phase6_usage.md)

# Phase 7: Final documentation

- [x] Document system architecture.
- [x] Document model architectures.
- [x] Document preprocessing.
- [x] Document experimental methodology.
- [x] Document evaluation results.
- [x] Record limitations and future improvements.
- [x] Prepare final project presentation.

[README](README.md) · [Technical report](docs/report.md) · [Slide deck](docs/presentation.html) · [Live dashboard](https://space-craft-anamoly-detection.streamlit.app/)

**Deliverable:** Reproducible anomaly detection pipeline, dashboard and final project report.

---

# Final Project Deliverables

1. Dataset EDA report.
2. Preprocessing and sliding-window pipeline.
3. Statistical anomaly detection baseline.
4. Per-channel LSTM Autoencoder.
5. Global LSTM Autoencoder.
6. Comparative evaluation report.
7. Reproducible inference pipeline.
8. Interactive anomaly visualization dashboard.
9. Final technical documentation.

# Scope Control: What We Are NOT Building

To avoid over-engineering, the following are outside the initial project scope:

- Reproduction of supplied `.h5` forecasting models as a mandatory experiment.
- Distributed model training.
- Kafka or real-time streaming infrastructure.
- Kubernetes or microservices.
- Cloud deployment.
- Complicated model ensembles.
- Multiple unnecessary autoencoder architectures.
- Separate dashboards for each model.
- Research into every individual channel.

These can be considered later only if experimental results justify them.

# Implementation Rules

1. Complete one phase before moving to the next.
2. Every experiment must have a measurable objective.
3. Reuse preprocessing, evaluation and visualization utilities.
4. Preserve original dataset files and labels.
5. Do not use test labels to tune model thresholds.
6. Record model configurations and results.
7. Prefer simple implementations before adding complexity.
8. Do not add infrastructure without a demonstrated need.

**Primary research question:**

Can a shared LSTM Autoencoder detect spacecraft telemetry anomalies as effectively as separate per-channel LSTM Autoencoders, while reducing model-management and computational overhead?
