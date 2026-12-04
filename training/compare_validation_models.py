
"""
SonicPulse - Baseline vs V2 Validation Comparison

Compares the original model and candidate V2 using
their saved predictions on validation fold 4.

Does not retrain either model.
Does not access test fold 5.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)


ROOT = Path(__file__).resolve().parent.parent

BASELINE_PATH = (
    ROOT / "evaluation" / "validation_analysis"
    / "validation_predictions.csv"
)

V2_PATH = (
    ROOT / "training" / "artifacts" / "experiment_v2"
    / "validation_predictions_v2.npz"
)

OUTPUT_DIR = (
    ROOT / "evaluation" / "validation_analysis"
    / "model_comparison"
)


def load_predictions():
    """Load both models' saved validation predictions."""

    if not BASELINE_PATH.is_file():
        raise FileNotFoundError(BASELINE_PATH)

    if not V2_PATH.is_file():
        raise FileNotFoundError(V2_PATH)

    baseline = pd.read_csv(BASELINE_PATH)

    with np.load(V2_PATH, allow_pickle=False) as data:
        y_true = data["y_true"].astype(np.int64)
        y_v2 = data["y_pred"].astype(np.int64)
        class_names = data["class_names"].astype(str)

    if len(y_true) != len(baseline):
        raise ValueError("Prediction lengths do not match.")

    class_to_index = {
        name: index
        for index, name in enumerate(class_names)
    }

    expected_actual = class_names[y_true]

    if not np.array_equal(
        baseline["actual_label"].astype(str).to_numpy(),
        expected_actual
    ):
        raise ValueError(
            "Baseline and V2 validation recordings are not aligned."
        )

    y_baseline = (
        baseline["predicted_label"]
        .astype(str)
        .map(class_to_index)
    )

    if y_baseline.isna().any():
        raise ValueError(
            "Unknown prediction labels found in baseline results."
        )

    y_baseline = y_baseline.to_numpy(dtype=np.int64)

    if len(class_names) != 50:
        raise ValueError("Expected exactly 50 sound classes.")

    return y_true, y_baseline, y_v2, class_names


def calculate_class_metrics(y_true, predictions, class_names):
    """Calculate precision, recall and F1 for every class."""

    labels = np.arange(len(class_names))

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            predictions,
            labels=labels,
            zero_division=0
        )
    )

    return pd.DataFrame({
        "class_name": class_names,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "support": support
    })


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    y_true, y_baseline, y_v2, class_names = (
        load_predictions()
    )

    baseline_metrics = calculate_class_metrics(
        y_true,
        y_baseline,
        class_names
    )

    v2_metrics = calculate_class_metrics(
        y_true,
        y_v2,
        class_names
    )

    comparison = pd.DataFrame({
        "class_name": class_names,
        "baseline_f1": baseline_metrics["f1_score"],
        "v2_f1": v2_metrics["f1_score"],
        "baseline_recall": baseline_metrics["recall"],
        "v2_recall": v2_metrics["recall"],
        "support": baseline_metrics["support"]
    })

    comparison["f1_change"] = (
        comparison["v2_f1"] -
        comparison["baseline_f1"]
    )

    comparison["recall_change"] = (
        comparison["v2_recall"] -
        comparison["baseline_recall"]
    )

    comparison.to_csv(
        OUTPUT_DIR / "class_comparison.csv",
        index=False
    )

    # Overall comparison.
    summary = {}

    for name, predictions in (
        ("baseline", y_baseline),
        ("candidate_v2", y_v2)
    ):
        precision, recall, f1, _ = (
            precision_recall_fscore_support(
                y_true,
                predictions,
                average="macro",
                zero_division=0
            )
        )

        summary[name] = {
            "accuracy": float(
                accuracy_score(y_true, predictions)
            ),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "macro_f1": float(f1)
        }

    summary["improvement"] = {
        metric: (
            summary["candidate_v2"][metric] -
            summary["baseline"][metric]
        )
        for metric in summary["baseline"]
    }

    with (
        OUTPUT_DIR / "comparison_summary.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    # Candidate V2 confusion pairs.
    matrix = confusion_matrix(
        y_true,
        y_v2,
        labels=np.arange(len(class_names))
    )

    rows = []

    for actual_index in range(len(class_names)):
        for predicted_index in range(len(class_names)):
            if actual_index == predicted_index:
                continue

            count = int(
                matrix[actual_index, predicted_index]
            )

            if count > 0:
                rows.append({
                    "actual_sound": class_names[actual_index],
                    "predicted_sound": class_names[predicted_index],
                    "count": count
                })

    pairs = pd.DataFrame(rows)

    if not pairs.empty:
        pairs = pairs.sort_values(
            "count",
            ascending=False
        )

    pairs.to_csv(
        OUTPUT_DIR / "v2_confusion_pairs.csv",
        index=False
    )

    # Print results.
    print("\n========== VALIDATION MODEL COMPARISON ==========")

    for name, metrics in summary.items():
        if name == "improvement":
            continue

        print(f"\n{name.upper()}")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    print("\n========== 10 WEAKEST V2 CLASSES ==========")

    print(
        comparison.nsmallest(
            10,
            "v2_f1"
        ).to_string(index=False)
    )

    print("\n========== 10 BIGGEST F1 IMPROVEMENTS ==========")

    print(
        comparison.nlargest(
            10,
            "f1_change"
        ).to_string(index=False)
    )

    print("\n========== 10 BIGGEST F1 DECLINES ==========")

    print(
        comparison.nsmallest(
            10,
            "f1_change"
        ).to_string(index=False)
    )

    print("\n========== V2 CONFUSION PAIRS ==========")

    if pairs.empty:
        print("No classification errors.")
    else:
        print(pairs.head(15).to_string(index=False))

    print("\nSaved comparison files to:")
    print(OUTPUT_DIR.resolve())

    print("\n[SonicPulse] Comparison completed.")


if __name__ == "__main__":
    main()
