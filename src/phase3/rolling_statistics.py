from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# =====================================================
# CONFIGURATION
# =====================================================
ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = ROOT / "artifacts" / "processed" / "normalized" / "test"
OUTPUT_DIR = ROOT / "artifacts" / "processed" / "statistics" / "test"

ROLLING_WINDOW = 250


# =====================================================
# ROLLING STATISTICS CALCULATION
# =====================================================
def calculate_rolling_statistics(data, window_size=ROLLING_WINDOW):
    """
    Calculate causal trailing rolling mean and standard deviation for each feature.

    For timestamp t, uses observations from index (t - window_size + 1) to t.
    The first window_size rows (indices 0 to window_size - 1) contain NaN.
    Row window_size is the first row with valid statistics.
    """
    n_samples, n_features = data.shape
    rolling_mean = np.full((n_samples, n_features), np.nan, dtype=np.float32)
    rolling_std = np.full((n_samples, n_features), np.nan, dtype=np.float32)

    # Vectorized calculation using sliding_window_view along time axis
    windows = sliding_window_view(data, window_shape=window_size, axis=0)
    # windows shape: (n_samples - window_size + 1, n_features, window_size)
    # window 0: data[0:window_size] (ends at window_size - 1)
    # window 1: data[1:window_size + 1] (ends at window_size)
    rolling_mean[window_size:] = np.mean(windows, axis=-1)[1:].astype(np.float32)
    rolling_std[window_size:] = np.std(windows, axis=-1)[1:].astype(np.float32)

    return rolling_mean, rolling_std


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    test_files = sorted(TEST_DIR.glob("*.npy"))

    print("=" * 65)
    print("PHASE 3.1 — ROLLING MEAN AND STANDARD DEVIATION")
    print("=" * 65)
    print(f"Found {len(test_files)} channels in {TEST_DIR}")
    print(f"Rolling window size: {ROLLING_WINDOW}\n")

    processed = 0
    for file_path in test_files:
        channel = file_path.stem

        # Load normalized test telemetry.
        data = np.load(
            file_path,
            mmap_mode="r"
        )
        if data.ndim != 2:
            raise ValueError(
                f"Invalid data shape for {channel}: {data.shape}"
            )
        if data.shape[0] <= ROLLING_WINDOW:
            print(
                f"Skipping {channel}: insufficient observations"
            )
            continue

        print(f"Processing: {channel}")
        # Calculate rolling mean and standard deviation.
        rolling_mean, rolling_std = calculate_rolling_statistics(
            np.asarray(data)
        )
        # Save statistics.
        np.save(
            OUTPUT_DIR / f"{channel}_rolling_mean.npy",
            rolling_mean
        )
        np.save(
            OUTPUT_DIR / f"{channel}_rolling_std.npy",
            rolling_std
        )
        valid_rows = int(np.isfinite(rolling_mean[:, 0]).sum())
        print(
            f"  Data shape: {data.shape} | "
            f"Mean shape: {rolling_mean.shape} | "
            f"Std shape: {rolling_std.shape} | "
            f"Valid rows: {valid_rows}"
        )
        processed += 1

    print("=" * 65)
    print(f"Processed channels: {processed}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("\nPhase 3.1 completed successfully!")


if __name__ == "__main__":
    main()

