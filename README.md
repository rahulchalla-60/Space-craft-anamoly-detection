# Spacecraft Anomaly Detection

**[Open the live dashboard](https://space-craft-anamoly-detection.streamlit.app/)** · [Technical report](docs/report.md) · [Presentation](docs/presentation.html) · [Results](artifacts/processed/comparison/)

Can one shared LSTM autoencoder replace 82 channel-specific models? On NASA’s SMAP and MSL telemetry, the shared model detected **96 of 104 labelled events** versus 92 for individual models and used **98.8% less checkpoint storage**. It also missed more anomalous samples. Which model to choose depends on whether you need to notice an event or trace its full duration.

This is a completed **offline research project**. The Streamlit app explores precomputed results. It does not monitor live spacecraft or diagnose hardware faults.

## Try the dashboard

Start with **SMAP → P-2 → Global AE**. Gold shading marks the reference event and coral dots mark alerts. Switch to **Labelled events** to see how much of the event was covered, then try **D-5** to see why an event hit alone can be misleading.

![Global autoencoder reconstruction and anomaly scores for P-2](artifacts/processed/lstm/global/P-2.png)

## Results

The comparison uses 488,495 matched samples across 81 labelled channels. Precision, recall and F1 below pool timestamps. One alert within a labelled interval counts as an event hit.

| Detector | Precision | Recall | F1 | Events hit | False-positive rate |
|---|---:|---:|---:|---:|---:|
| Rolling Z | 35.56% | 16.12% | 22.18% | 88/104 | **4.37%** |
| Individual LSTM | **42.60%** | **38.09%** | **40.22%** | 92/104 | 7.68% |
| Shared LSTM | 41.66% | 31.86% | 36.11% | 96/104 | 6.68% |
| Multivariate LSTM | 41.49% | 34.48% | 37.66% | **98/104** | 7.28% |

NASA’s saved forecasts are a [separate ranking benchmark](artifacts/reports/phase5_comparison.md). The dashboard’s NASA strip is not the original NASA alert stream.

## Run locally

Use Python 3.11. From PowerShell:

```powershell
git clone https://github.com/rahulchalla-60/Space-craft-anamoly-detection.git
cd Space-craft-anamoly-detection
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

Open [localhost:8501](http://localhost:8501). Stop with Ctrl+C. On macOS or Linux, use `python3.11 -m venv .venv` and `.venv/bin/python` in place of the Windows interpreter.

The dashboard needs only [four direct dependencies](requirements.txt), the [82 snapshots](deployment/data/) and tracked CSV tables. No original NASA download, GPU or API key is needed. For Streamlit Community Cloud select branch `main`, entry point `dashboard.py` and Python 3.11.

## Verify or reproduce

With the virtual environment active, run the dashboard-only check on a fresh clone:

```sh
python -m unittest discover -s tests -p test_snapshot.py
```

For fresh inference, training or the full test suite, install [training dependencies](requirements-training.txt) and follow the [data setup and reproduction steps](docs/report.md#reproduce-the-experiment). The original [Telemanom data](https://github.com/khundman/telemanom) and intermediate arrays are not in Git. The dashboard snapshots alone cannot retrain the models.

## Project guide

| Area | Entry point |
|---|---|
| Dataset inspection and label policy | [EDA report](artifacts/reports/phase1_eda_report.md) · [scripts](scripts/) |
| Configuration and preprocessing | [Settings](configs/experiment.json) · [Reconstruction windows](src/phase2/reconstruction.py) |
| Detection and evaluation | [Rolling baseline](src/phase3/baseline.py) · [Training](src/phase4/train.py) · [Comparison](src/phase5/compare.py) |
| Application | [Inference](src/phase6/inference.py) · [Snapshot export](deployment/export.py) · [Dashboard](dashboard.py) |
| Verification | [Tests](tests/) · [Completion checklist](tasks.md) |

For the [slide deck](docs/presentation.html), open the file locally in a browser. Use arrow keys to present or print to PDF.
