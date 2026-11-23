import ast
from pathlib import Path
import numpy as np
import pandas as pd

# =====================================================
# CONFIGURATION
# =====================================================
ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "data" / "labeled_anomalies.csv"
TEST_DIR = ROOT / "artifacts" / "processed" / "normalized" / "test"
INPUT_DIR = ROOT / "artifacts" / "processed" / "sequences" / "test" / "inputs"
TARGET_DIR = ROOT / "artifacts" / "processed" / "sequences" / "test" / "targets"
OUTPUT_DIR = ROOT / "artifacts" / "processed" / "labels"

WINDOW_SIZE = 250
PREDICTION_SIZE = 10
STRIDE = 10


# =====================================================
# 1. LOAD ANOMALY INTERVALS
# =====================================================
def load_anomaly_intervals():
    """
    Load and parse anomaly intervals from CSV.
    Combines duplicate channel annotations (such as P-2) into a single list of intervals.
    """
    df = pd.read_csv(CSV_PATH)
    intervals_by_channel = {}

    for _, row in df.iterrows():
        chan_id = str(row["chan_id"]).strip()
        seqs = row["anomaly_sequences"]
        if isinstance(seqs, str):
            intervals = ast.literal_eval(seqs)
        else:
            intervals = seqs

        if chan_id not in intervals_by_channel:
            intervals_by_channel[chan_id] = []
        intervals_by_channel[chan_id].extend(intervals)

    return intervals_by_channel


# =====================================================
# 2. GENERATE LABELS FOR A CHANNEL
# =====================================================
def generate_channel_labels(channel, test_data, intervals):
    """
    Generate point-level, window-level, and sequence-level labels.

    Parameters:
        channel: str, channel identifier
        test_data: np.ndarray, test telemetry array of shape (T, features)
        intervals: list of [start, end] intervals (inclusive endpoints)
    """
    seq_len = len(test_data)

    # 1. Point-level / Timestep labels
    timestep_labels = np.zeros(seq_len, dtype=np.int8)
    for interval in intervals:
        start, end = int(interval[0]), int(interval[1])
        # Ensure interval bounds are within array range
        start = max(0, start)
        end = min(seq_len - 1, end)
        # Both start and end are inclusive
        timestep_labels[start:end + 1] = 1

    # 2. Window-level labels (sliding windows matching Phase 2.4)
    input_window_labels = []
    target_labels = []

    for i in range(
        0,
        seq_len - WINDOW_SIZE - PREDICTION_SIZE + 1,
        STRIDE
    ):
        # Input window: [i : i + WINDOW_SIZE]
        input_window_labels.append(timestep_labels[i:i + WINDOW_SIZE])
        # Target window: [i + WINDOW_SIZE : i + WINDOW_SIZE + PREDICTION_SIZE]
        target_labels.append(
            timestep_labels[i + WINDOW_SIZE:i + WINDOW_SIZE + PREDICTION_SIZE]
        )

    input_window_labels = np.array(input_window_labels, dtype=np.int8)
    target_labels = np.array(target_labels, dtype=np.int8)

    # 3. Sequence-level binary labels (1 if window contains any anomaly, 0 otherwise)
    if len(input_window_labels) > 0:
        input_sequence_labels = (input_window_labels.any(axis=1)).astype(np.int8)
        target_sequence_labels = (target_labels.any(axis=1)).astype(np.int8)
    else:
        input_sequence_labels = np.empty((0,), dtype=np.int8)
        target_sequence_labels = np.empty((0,), dtype=np.int8)

    return {
        "timestep_labels": timestep_labels,
        "input_window_labels": input_window_labels,
        "target_labels": target_labels,
        "input_sequence_labels": input_sequence_labels,
        "target_sequence_labels": target_sequence_labels,
    }


def main():
    print("=" * 70)
    print("PHASE 2.5 — ANOMALY LABEL PREPARATION")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    intervals_by_channel = load_anomaly_intervals()
    print(f"Loaded anomaly intervals for {len(intervals_by_channel)} channels.")

    test_files = sorted(TEST_DIR.glob("*.npy"))
    print(f"Discovered {len(test_files)} test telemetry files.")

    channels_with_anomalies = 0
    unlabelled_channels = []

    for idx, test_file in enumerate(test_files, start=1):
        channel = test_file.stem
        test_data = np.load(test_file)

        if channel in intervals_by_channel:
            intervals = intervals_by_channel[channel]
            channels_with_anomalies += 1
        else:
            intervals = []
            unlabelled_channels.append(channel)

        labels = generate_channel_labels(channel, test_data, intervals)

        # Sanity check against Phase 2.4 sequences
        input_seq_file = INPUT_DIR / f"{channel}_X.npy"
        if input_seq_file.exists():
            expected_num_seq = np.load(input_seq_file, mmap_mode="r").shape[0]
            assert labels["input_window_labels"].shape[0] == expected_num_seq, (
                f"Sequence count mismatch for {channel}: "
                f"{labels['input_window_labels'].shape[0]} vs {expected_num_seq}"
            )
            assert labels["target_labels"].shape[0] == expected_num_seq
            assert labels["input_sequence_labels"].shape[0] == expected_num_seq
            assert labels["target_sequence_labels"].shape[0] == expected_num_seq

        # Save arrays
        np.save(OUTPUT_DIR / f"{channel}_timestep_labels.npy", labels["timestep_labels"])
        np.save(OUTPUT_DIR / f"{channel}_input_window_labels.npy", labels["input_window_labels"])
        np.save(OUTPUT_DIR / f"{channel}_target_labels.npy", labels["target_labels"])
        np.save(OUTPUT_DIR / f"{channel}_input_sequence_labels.npy", labels["input_sequence_labels"])
        np.save(OUTPUT_DIR / f"{channel}_target_sequence_labels.npy", labels["target_sequence_labels"])

        n_anom_pts = int(np.sum(labels["timestep_labels"] == 1))
        n_anom_input_windows = int(np.sum(labels["input_sequence_labels"] == 1))
        n_anom_target_windows = int(np.sum(labels["target_sequence_labels"] == 1))

        print(
            f"[{idx:02d}/{len(test_files)}] {channel} | "
            f"Timesteps: {len(labels['timestep_labels'])} (Anom: {n_anom_pts}) | "
            f"Windows: {labels['input_window_labels'].shape[0]} "
            f"(Input Anom: {n_anom_input_windows}, Target Anom: {n_anom_target_windows})"
        )

    print("\n" + "=" * 70)
    print("LABEL PREPARATION COMPLETED")
    print("=" * 70)
    print(f"Total test channels processed: {len(test_files)}")
    print(f"Channels with labeled anomalies: {channels_with_anomalies}")
    if unlabelled_channels:
        print(f"Unlabelled channels (no annotations in CSV): {', '.join(unlabelled_channels)}")
        print("Note: Unlabelled channels are generated as all-zero masks and should be excluded from ground-truth evaluation.")
    print(f"Labels saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

