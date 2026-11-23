from pathlib import Path
import numpy as np

# =====================================================
# CONFIGURATION
# =====================================================
ROOT = Path(__file__).resolve().parents[2]
STATS_DIR = ROOT / "artifacts" / "processed" / "statistics" / "test"
THRESHOLD = 3.0


# =====================================================
# ANOMALY SCORE & PREDICTION FUNCTIONS
# =====================================================
def calculate_anomaly_scores(zscore):
    """
    Calculate timestamp-level anomaly score as the maximum Z-score across features.
    Initial invalid timestamps remain NaN.
    """
    scores = np.full(zscore.shape[0], np.nan, dtype=np.float32)
    valid_mask = np.isfinite(zscore[:, 0])
    if np.any(valid_mask):
        scores[valid_mask] = np.max(zscore[valid_mask], axis=1).astype(np.float32)
    return scores


def generate_predictions(scores, threshold=THRESHOLD):
    """
    Generate binary predictions (0 = Normal, 1 = Anomaly).
    Predictions for invalid initial timestamps are 0.
    """
    predictions = np.zeros(scores.shape[0], dtype=np.int8)
    valid_mask = np.isfinite(scores)
    predictions[valid_mask] = (scores[valid_mask] > threshold).astype(np.int8)
    return predictions


# =====================================================
# PROCESS ALL CHANNELS
# =====================================================
def main():
    zscore_files = sorted(
        STATS_DIR.glob("*_zscore.npy")
    )
    if not zscore_files:
        raise FileNotFoundError("No Z-score files found")

    print("=" * 65)
    print("PHASE 3.3 - ANOMALY PREDICTION GENERATION")
    print("=" * 65)

    processed = 0
    for file_path in zscore_files:
        channel = file_path.name.replace(
            "_zscore.npy", ""
        )
        print(f"Processing: {channel}")

        zscore = np.load(file_path)

        # Step 1: Generate timestamp-level anomaly scores.
        scores = calculate_anomaly_scores(zscore)

        # Step 2: Generate binary predictions.
        predictions = generate_predictions(
            scores,
            THRESHOLD
        )

        # Step 3: Save results.
        np.save(
            STATS_DIR / f"{channel}_anomaly_scores.npy",
            scores
        )
        np.save(
            STATS_DIR / f"{channel}_predictions.npy",
            predictions
        )

        valid_count = int(np.isfinite(scores).sum())
        anomaly_count = int(predictions.sum())
        print(
            f"  Valid timestamps: {valid_count} | "
            f"Predicted anomalies: {anomaly_count} | "
            f"Threshold: {THRESHOLD}"
        )
        processed += 1

    print("=" * 65)
    print(f"Processed channels: {processed}")
    print(f"Threshold: {THRESHOLD}")
    print("\nPhase 3.3 completed successfully!")


if __name__ == "__main__":
    main()

