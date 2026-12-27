# Phase 2: Reconstruction data

From the project root, run `python src/phase2/reconstruction.py`, then
`python -m unittest discover -s tests -p test_reconstruction.py`.
Use [the manifest](../processed/reconstruction/manifest.csv) rather than legacy forecasting outputs.

Each channel uses its first floor(80%) training samples for fitting, the rest for validation, and the original test file for evaluation. F0 ranges differ by channel, so use per-channel StandardScaler on the fitting segment only. Save mean and scale for inference. Keep command indicators unchanged. Do not clip extreme values.

16 channels have constant fitting F0. Their scale is 1 and their fitting signal becomes zero. Report these separately when interpreting model results; a per-channel F0 model has no training variation to learn. Do not estimate variance from test data.

Window width 32 fits even D-12's 63 validation samples. Stride 8 with a final end-aligned window covers every sample. Counts: 19,453 training, 4,704 validation, 63,565 test. These overlap and are not independent observations.

Import load_windows from src.phase2.reconstruction. It returns values (windows, 32, features), original sample indices, and optional test masks. Use values as both inputs and targets. Default F0 width is 1; multivariate=True keeps 25 or 55 columns, so group compatible widths. Archives store each split once plus starts. Average overlapping errors by original index before offline scoring. P-2 uses the inclusive union; T-10 has no labels.
