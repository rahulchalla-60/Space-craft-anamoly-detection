from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# CONFIGURATION
# =====================================================
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "artifacts" / "processed" / "normalized" / "test"
LABEL_DIR = ROOT / "artifacts" / "processed" / "labels"
STATS_DIR = ROOT / "artifacts" / "processed" / "statistics" / "test"
OUTPUT_DIR = ROOT / "artifacts" / "processed" / "evaluation" / "plots"

CHANNEL = "P-2"
THRESHOLD = 3.0


# =====================================================
# LOAD DATA
# =====================================================
def load_data(channel):
    data = np.load(DATA_DIR / f"{channel}.npy")
    ground_truth = np.load(LABEL_DIR / f"{channel}_timestep_labels.npy")
    scores = np.load(STATS_DIR / f"{channel}_anomaly_scores.npy")
    predictions = np.load(STATS_DIR / f"{channel}_predictions.npy")
    return data, ground_truth, scores, predictions


# =====================================================
# PLOT VISUALIZATION
# =====================================================
def plot_baseline_visualization(channel=CHANNEL):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data, ground_truth, scores, predictions = load_data(channel)
    time = np.arange(len(data))

    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)

    # Subplot 1: Normalized Feature 0 Telemetry
    axes[0].plot(
        time,
        data[:, 0],
        color="tab:blue",
        linewidth=0.8,
        label="Normalized Feature 0"
    )
    axes[0].set_title(f"{channel} - Normalized Feature 0 Telemetry", fontsize=12)
    axes[0].set_ylabel("Telemetry Value")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="upper right")

    # Subplot 2: Statistical Anomaly Score & Threshold
    axes[1].plot(
        time,
        scores,
        color="tab:purple",
        linewidth=0.8,
        label="Statistical Anomaly Score (Max Z-score)"
    )
    axes[1].axhline(
        THRESHOLD,
        color="red",
        linestyle="--",
        linewidth=1.2,
        label=f"Threshold = {THRESHOLD}"
    )
    axes[1].set_title(f"{channel} - Statistical Anomaly Score (Rolling Z-score)", fontsize=12)
    axes[1].set_ylabel("Anomaly Score")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="upper right")

    # Subplot 3: Ground Truth vs Predicted Labels
    axes[2].step(
        time,
        ground_truth,
        where="post",
        color="green",
        linewidth=1.3,
        label="Ground Truth Anomaly"
    )
    axes[2].step(
        time,
        predictions,
        where="post",
        color="red",
        linestyle="--",
        linewidth=1.0,
        alpha=0.85,
        label=f"Predicted Anomaly (Score > {THRESHOLD})"
    )
    axes[2].set_title(f"{channel} - Ground Truth vs Predicted Labels", fontsize=12)
    axes[2].set_xlabel("Time Step (Index)")
    axes[2].set_ylabel("Label (0=Normal, 1=Anomaly)")
    axes[2].set_ylim(-0.1, 1.2)
    axes[2].set_yticks([0, 1])
    axes[2].grid(alpha=0.3)
    axes[2].legend(loc="upper right")

    fig.tight_layout()

    output_path = OUTPUT_DIR / f"{channel}_baseline_visualization.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nVisualization saved successfully to:\n  {output_path}")

    # Summary statistics for inspection
    print("\n" + "=" * 55)
    print(f"SUMMARY FOR {channel}:")
    print("=" * 55)
    print(f"Total time steps:       {len(data)}")
    print(f"Initial NaN rows:       {np.isnan(scores[:250]).sum()} / 250")
    print(f"Valid anomaly scores:   {np.isfinite(scores).sum()}")
    print(f"Ground-truth anomalies: {int(np.sum(ground_truth == 1))}")
    print(f"Predicted anomalies:    {int(np.sum(predictions == 1))}")
    overlap = int(np.sum((ground_truth == 1) & (predictions == 1)))
    print(f"True positive overlap:  {overlap}")
    print(f"False positives:        {int(np.sum((ground_truth == 0) & (predictions == 1)))}")
    print(f"False negatives:        {int(np.sum((ground_truth == 1) & (predictions == 0)))}")


def main():
    print("=" * 65)
    print("PHASE 3.5 - STATISTICAL BASELINE VISUALIZATION")
    print("=" * 65)
    plot_baseline_visualization(CHANNEL)
    print("\nPhase 3.5 completed successfully!")


if __name__ == "__main__":
    main()

