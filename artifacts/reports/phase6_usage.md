# Local dashboard and inference

The [hosted explorer](https://space-craft-anamoly-detection.streamlit.app/) and local dashboard both read precomputed snapshots. They do not run the neural networks. For the dashboard alone, install requirements.txt. For fresh inference and training, install requirements-training.txt and follow the [data setup guide](../../docs/report.md#reproduce-the-experiment).

From the repository root with the project environment active:

    python -m streamlit run dashboard.py --server.address 127.0.0.1

Open http://127.0.0.1:8501. Select a mission, channel and detector. Zoom the aligned
plots by dragging. Download the selected detector's full sample series as CSV.
Alert ranges use inclusive indices. The top metrics use the saved Phase 5 matched
range, not the zoom region. Blank strips indicate unavailable scores. NASA is a
recorded forecast-error proxy only; unlabelled T-10 has no channel metrics.

For new raw numeric NPY data from a known channel:

    python -m src.phase6.inference P-2 data/test/P-2.npy scores.csv --model global

Choose global, individual, multivariate or baseline. Specify a new output path.
Supply F0 alone or the original feature matrix; multivariate requires the full
matrix in training order. AEs need 32 samples, the rolling baseline needs 251.
Uses saved training statistics, checkpoints and channel validation cutoffs;
no labels or refitting required. Offline reconstructions may use later samples.

The [experiment configuration](../../configs/experiment.json) records the settings
for the existing run. To rebuild, run these modules via python -m in order:
src.phase2.reconstruction, src.phase3.baseline, src.phase4.train,
src.phase4.review, src.phase5.compare, deployment.export. Keep the NASA matching interval fixed
and rolling history at 250 for the published comparison. Rebuilding replaces
generated results. Restart Streamlit after changes to clear cached runs.
Run tests with python -m unittest discover -s tests.
