
"""
SonicPulse - Validation Error Analysis

Evaluates the trained classifier on ESC-50 validation fold 4.

This script:
- Loads saved YAMNet embeddings.
- Loads the trained Keras classifier.
- Evaluates only validation fold 4.
- Generates per-class metrics.
- Identifies frequently confused sound categories.
- Saves validation predictions and reports.

It does not train or modify the model.
It does not load or evaluate test fold 5.
"""

import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)


ROOT = Path(__file__).resolve().parent.parent

FEATURE_PATH = (
    ROOT / "training" / "data" / "processed"
    / "yamnet_embeddings.npz"
)

MODEL_PATH = (
    ROOT / "training" / "artifacts"
    / "sonicpulse_esc50_classifier.keras"
)

OUTPUT_DIR = (
    ROOT / "evaluation" / "validation_analysis"
)

VALIDATION_FOLD = 4


def load_data():
    """Load embeddings and metadata."""

    if not FEATURE_PATH.is_file():
        raise FileNotFoundError(
            f"Feature file not found: {FEATURE_PATH}"
        )

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    with np.load(FEATURE_PATH, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int64)
        folds = data["folds"].astype(np.int64)
        filenames = data["filenames"].astype(str)
        class_names = data["class_names"].astype(str)

    if X.ndim != 2 or X.shape[1] != 1024:
        raise ValueError(
            f"Unexpected embedding shape: {X.shape}"
        )

    if not (
        len(X) == len(y) == len(folds) == len(filenames)
    ):
        raise ValueError(
            "Feature and metadata lengths do not match."
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "Feature matrix contains invalid values."
        )

    if not np.isin(y, np.arange(len(class_names))).all():
        raise ValueError(
            "Labels do not match the class mapping."
        )

    validation_mask = folds == VALIDATION_FOLD

    if not validation_mask.any():
        raise ValueError(
            "No validation recordings found for fold 4."
        )

    return {
        "X": X[validation_mask],
        "y": y[validation_mask],
        "filenames": filenames[validation_mask],
        "class_names": class_names
    }


def load_model():
    """Load the saved classifier without recompiling it."""

    print("[SonicPulse] Loading trained classifier...")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print("[SonicPulse] Model loaded.")

    return model


def analyze():
    """Run validation analysis."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    data = load_data()

    X = data["X"]
    y_true = data["y"]
    filenames = data["filenames"]
    class_names = data["class_names"]

    model = load_model()

    print("\n========== VALIDATION DATA ==========")

    print("Validation fold:", VALIDATION_FOLD)
    print("Recordings:", len(X))
    print("Classes:", len(class_names))
    print("Features:", X.shape)

    print("\n[SonicPulse] Predicting validation recordings...")

    probabilities = model.predict(
        X,
        batch_size=32,
        verbose=1
    )

    if probabilities.shape != (len(X), len(class_names)):
        raise ValueError(
            "Model output shape does not match class mapping."
        )

    y_pred = np.argmax(probabilities, axis=1)

    # Overall performance.
    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=np.arange(len(class_names)),
            average="macro",
            zero_division=0
        )
    )

    metrics = {
        "validation_fold": VALIDATION_FOLD,
        "recordings": len(X),
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1)
    }

    # Per-class metrics.
    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names.tolist(),
        output_dict=True,
        zero_division=0
    )

    class_rows = []

    for name in class_names:
        result = report[name]

        class_rows.append({
            "class_name": name,
            "precision": result["precision"],
            "recall": result["recall"],
            "f1_score": result["f1-score"],
            "support": result["support"]
        })

    class_metrics = pd.DataFrame(class_rows)

    class_metrics = class_metrics.sort_values(
        "f1_score"
    ).reset_index(drop=True)

    class_metrics.to_csv(
        OUTPUT_DIR / "validation_class_metrics.csv",
        index=False
    )

    # Confusion matrix.
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(class_names))
    )

    confusion_df = pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names
    )

    confusion_df.to_csv(
        OUTPUT_DIR / "validation_confusion_matrix.csv"
    )

    # Find the most frequent confusion pairs.
    errors = []

    for actual_index in range(len(class_names)):
        for predicted_index in range(len(class_names)):

            if actual_index == predicted_index:
                continue

            count = int(
                matrix[actual_index, predicted_index]
            )

            if count > 0:
                errors.append({
                    "actual_sound": class_names[actual_index],
                    "predicted_sound": class_names[predicted_index],
                    "count": count
                })

    error_df = pd.DataFrame(errors)

    if not error_df.empty:
        error_df = error_df.sort_values(
            "count",
            ascending=False
        )

    error_df.to_csv(
        OUTPUT_DIR / "validation_confusion_pairs.csv",
        index=False
    )

    # Save individual predictions.
    prediction_df = pd.DataFrame({
        "filename": filenames,
        "actual_label": class_names[y_true],
        "predicted_label": class_names[y_pred],
        "correct": y_true == y_pred,
        "top_score": probabilities.max(axis=1)
    })

    prediction_df.to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False
    )

    # Save a consolidated report.
    with (
        OUTPUT_DIR / "validation_metrics.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    report_lines = [
        "# SonicPulse Validation Evaluation",
        "",
        "Validation fold: 4",
        f"Recordings: {len(X)}",
        f"Accuracy: {accuracy:.4f}",
        f"Macro precision: {precision:.4f}",
        f"Macro recall: {recall:.4f}",
        f"Macro F1-score: {f1:.4f}",
        "",
        "## Weakest sound categories",
        ""
    ]

    for row in class_metrics.head(10).itertuples(index=False):
        report_lines.append(
            f"- {row.class_name}: "
            f"F1={row.f1_score:.4f}, "
            f"support={int(row.support)}"
        )

    with (
        OUTPUT_DIR / "validation_report.md"
    ).open("w", encoding="utf-8") as file:
        file.write("\n".join(report_lines))

    # Print results.
    print("\n========== VALIDATION RESULTS ==========")

    for name, value in metrics.items():
        print(f"{name}: {value}")

    print("\n========== 10 WEAKEST CLASSES ==========")

    print(
        class_metrics.head(10).to_string(index=False)
    )

    print("\n========== TOP CONFUSION PAIRS ==========")

    if error_df.empty:
        print("No classification errors found.")
    else:
        print(
            error_df.head(15).to_string(index=False)
        )

    print("\nSaved validation analysis to:")
    print(OUTPUT_DIR.resolve())

    print("\n[SonicPulse] Validation analysis completed.")


if __name__ == "__main__":
    analyze()
