from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = PROJECT_ROOT / "artifacts" / "processed" / "normalized" / "train"
TEST_DIR = PROJECT_ROOT / "artifacts" / "processed" / "normalized" / "test"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "processed" / "sequences"
TRAIN_OUTPUT = OUTPUT_DIR / "train"
TEST_INPUT_OUTPUT = OUTPUT_DIR / "test" / "inputs"
TEST_TARGET_OUTPUT = OUTPUT_DIR / "test" / "targets"

WINDOW_SIZE = 250
PREDICTION_SIZE = 10
STRIDE = 10


def create_forecasting_sequences(data):
    """
    Input: Previous 250 time steps
    Target: Next 10 time steps
    """
    X = []
    y = []
    for i in range(
        0,
        len(data) - WINDOW_SIZE - PREDICTION_SIZE + 1,
        STRIDE
    ):
        X.append(data[i:i + WINDOW_SIZE])
        y.append(data[i + WINDOW_SIZE:i + WINDOW_SIZE + PREDICTION_SIZE])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def main():
    print("=" * 70)
    print("PHASE 2.4 — SLIDING-WINDOW SEQUENCE GENERATION (STRIDE = 10)")
    print("=" * 70)

    TRAIN_OUTPUT.mkdir(parents=True, exist_ok=True)
    TEST_INPUT_OUTPUT.mkdir(parents=True, exist_ok=True)
    TEST_TARGET_OUTPUT.mkdir(parents=True, exist_ok=True)

    train_files = sorted(TRAIN_DIR.glob("*.npy"))
    print(f"Discovered {len(train_files)} training files.")

    for idx, train_file in enumerate(train_files, start=1):
        channel = train_file.stem
        test_file = TEST_DIR / train_file.name

        if not test_file.exists():
            print(f"Skipping {channel}: test file not found.")
            continue

        train_data = np.load(train_file)
        test_data = np.load(test_file)

        # Generate training sequences (inputs and targets)
        X_train, y_train = create_forecasting_sequences(train_data)

        # Generate testing sequences (inputs and targets)
        X_test, y_test = create_forecasting_sequences(test_data)

        # Save arrays
        np.save(TRAIN_OUTPUT / f"{channel}_X.npy", X_train)
        np.save(TRAIN_OUTPUT / f"{channel}_y.npy", y_train)
        np.save(TEST_INPUT_OUTPUT / f"{channel}_X.npy", X_test)
        np.save(TEST_TARGET_OUTPUT / f"{channel}_y.npy", y_test)

        print(
            f"[{idx:02d}/{len(train_files)}] {channel} | "
            f"Train X: {X_train.shape} | Train y: {y_train.shape} | "
            f"Test X: {X_test.shape} | Test y: {y_test.shape}"
        )

    print("\n" + "=" * 70)
    print("SEQUENCE GENERATION COMPLETED")
    print("=" * 70)
    print(f"Train sequences saved to:       {TRAIN_OUTPUT}")
    print(f"Test input sequences saved to:  {TEST_INPUT_OUTPUT}")
    print(f"Test target sequences saved to: {TEST_TARGET_OUTPUT}")


if __name__ == "__main__":
    main()
