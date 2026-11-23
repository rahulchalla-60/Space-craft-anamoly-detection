from pathlib import Path
import numpy as np

# =====================================================
# CONFIGURATION
# =====================================================
ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = ROOT / "artifacts" / "processed" / "normalized" / "test"
STATS_DIR = ROOT / "artifacts" / "processed" / "statistics" / "test"
EPSILON = 1e-8


# =====================================================
# Z-SCORE CALCULATION
# =====================================================
def calculate_zscore(data, rolling_mean, rolling_std):
    if data.shape != rolling_mean.shape:
        raise ValueError("Data and rolling mean shapes differ")
    if data.shape != rolling_std.shape:
        raise ValueError("Data and rolling std shapes differ")

    # Calculate absolute deviation from rolling mean.
    deviation = np.abs(data - rolling_mean)

    # Calculate Z-score using maximum with EPSILON to prevent division by zero.
    zscore = deviation / np.maximum(rolling_std, EPSILON)

    return zscore.astype(np.float32)


def main():
    test_files = sorted(TEST_DIR.glob("*.npy"))
    print("=" * 65)
    print("PHASE 3.2 — ROLLING Z-SCORE CALCULATION")
    print("=" * 65)
    print(f"Found {len(test_files)} channels in {TEST_DIR}\n")

    processed = 0
    for file_path in test_files:
        channel = file_path.stem
        mean_file = STATS_DIR / f"{channel}_rolling_mean.npy"
        std_file = STATS_DIR / f"{channel}_rolling_std.npy"

        if not mean_file.exists() or not std_file.exists():
            print(f"Skipping {channel}: statistics files missing")
            continue

        data = np.load(file_path)
        rolling_mean = np.load(mean_file)
        rolling_std = np.load(std_file)

        zscore = calculate_zscore(data, rolling_mean, rolling_std)

        out_file = STATS_DIR / f"{channel}_zscore.npy"
        np.save(out_file, zscore)

        valid_rows = int(np.isfinite(zscore[:, 0]).sum())
        min_val = float(np.nanmin(zscore))
        max_val = float(np.nanmax(zscore))
        print(
            f"Processing: {channel:<6} | Shape: {zscore.shape} | "
            f"Valid rows: {valid_rows:<5} | Min: {min_val:8.4f} | Max: {max_val:10.4f}"
        )
        processed += 1

    print("=" * 65)
    print(f"Processed channels: {processed}")
    print(f"Z-score files saved in: {STATS_DIR}")
    print("\nPhase 3.2 completed successfully!")


if __name__ == "__main__":
    main()

