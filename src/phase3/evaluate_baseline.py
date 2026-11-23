from pathlib import Path
import numpy as np
import pandas as pd

# =====================================================
# CONFIGURATION
# =====================================================
ROOT = Path(__file__).resolve().parents[2]
LABEL_DIR = ROOT / "artifacts" / "processed" / "labels"
STATS_DIR = ROOT / "artifacts" / "processed" / "statistics" / "test"
OUTPUT_DIR = ROOT / "artifacts" / "processed" / "evaluation"

UNLABELLED_CHANNELS = {"T-10"}
WARMUP_STEPS = 250


# =====================================================
# METRIC CALCULATION
# =====================================================
def calculate_metrics(y_true, y_pred):
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pred_files = sorted(STATS_DIR.glob("*_predictions.npy"))
    if not pred_files:
        raise FileNotFoundError("No prediction files found in stats directory.")

    print("=" * 75)
    print("PHASE 3.4 - STATISTICAL BASELINE EVALUATION")
    print("=" * 75)

    channel_records = []
    total_tp = 0
    total_fp = 0
    total_tn = 0
    total_fn = 0

    for pred_file in pred_files:
        channel = pred_file.name.replace("_predictions.npy", "")

        if channel in UNLABELLED_CHANNELS:
            print(f"\nSkipping {channel}: no ground-truth labels")
            continue

        label_file = LABEL_DIR / f"{channel}_timestep_labels.npy"
        if not label_file.exists():
            print(f"\nSkipping {channel}: label file missing ({label_file.name})")
            continue

        y_pred = np.load(pred_file)
        y_true = np.load(label_file)

        if len(y_pred) != len(y_true):
            raise ValueError(
                f"Length mismatch for {channel}: pred={len(y_pred)}, true={len(y_true)}"
            )

        # Exclude initial warm-up timestamps (first 250 steps)
        y_true_eval = y_true[WARMUP_STEPS:]
        y_pred_eval = y_pred[WARMUP_STEPS:]

        metrics = calculate_metrics(y_true_eval, y_pred_eval)

        total_tp += metrics["tp"]
        total_fp += metrics["fp"]
        total_tn += metrics["tn"]
        total_fn += metrics["fn"]

        record = {
            "channel": channel,
            "total_timesteps": len(y_true),
            "evaluated_timesteps": len(y_true_eval),
            "tp": metrics["tp"],
            "fp": metrics["fp"],
            "tn": metrics["tn"],
            "fn": metrics["fn"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "fpr": metrics["fpr"],
        }
        channel_records.append(record)

        print(f"\nEvaluating: {channel}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1:        {metrics['f1']:.4f}")
        print(f"  FPR:       {metrics['fpr']:.4f}")

    channel_df = pd.DataFrame(channel_records)
    channel_df.to_csv(OUTPUT_DIR / "baseline_channel_metrics.csv", index=False)

    # Calculate Micro Averages
    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if (micro_precision + micro_recall) > 0
        else 0.0
    )
    micro_fpr = total_fp / (total_fp + total_tn) if (total_fp + total_tn) > 0 else 0.0

    # Calculate Macro Averages
    macro_precision = float(channel_df["precision"].mean())
    macro_recall = float(channel_df["recall"].mean())
    macro_f1 = float(channel_df["f1"].mean())
    macro_fpr = float(channel_df["fpr"].mean())

    summary_records = [
        {
            "aggregation": "micro",
            "tp": total_tp,
            "fp": total_fp,
            "tn": total_tn,
            "fn": total_fn,
            "precision": micro_precision,
            "recall": micro_recall,
            "f1": micro_f1,
            "fpr": micro_fpr,
        },
        {
            "aggregation": "macro",
            "tp": np.nan,
            "fp": np.nan,
            "tn": np.nan,
            "fn": np.nan,
            "precision": macro_precision,
            "recall": macro_recall,
            "f1": macro_f1,
            "fpr": macro_fpr,
        },
    ]
    summary_df = pd.DataFrame(summary_records)
    summary_df.to_csv(OUTPUT_DIR / "baseline_summary.csv", index=False)

    print("\n" + "=" * 75)
    print("OVERALL STATISTICAL BASELINE RESULTS")
    print("=" * 75)
    print("\nMICRO AVERAGE")
    print(f"TP          : {total_tp}")
    print(f"FP          : {total_fp}")
    print(f"TN          : {total_tn}")
    print(f"FN          : {total_fn}")
    print(f"Precision   : {micro_precision:.4f}")
    print(f"Recall      : {micro_recall:.4f}")
    print(f"F1          : {micro_f1:.4f}")
    print(f"FPR         : {micro_fpr:.4f}")

    print("\nMACRO AVERAGE")
    print(f"Precision   : {macro_precision:.4f}")
    print(f"Recall      : {macro_recall:.4f}")
    print(f"F1          : {macro_f1:.4f}")
    print(f"FPR         : {macro_fpr:.4f}")

    print(f"\nChannels evaluated: {len(channel_records)}")
    print("\nResults saved to:")
    print(f"  Channel metrics: {OUTPUT_DIR / 'baseline_channel_metrics.csv'}")
    print(f"  Summary metrics: {OUTPUT_DIR / 'baseline_summary.csv'}")
    print("\nPhase 3.4 completed successfully!")


if __name__ == "__main__":
    main()

