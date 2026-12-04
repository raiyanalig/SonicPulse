
"""
SonicPulse - Model Evaluation and Visualization

Reads the previously generated training artifacts and
creates detailed evaluation reports and visualizations.

Does not retrain the model or modify its weights.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_ARTIFACT_DIR = (
    PROJECT_ROOT / "training" / "artifacts"
)

DEFAULT_RESULTS_DIR = (
    PROJECT_ROOT / "evaluation" / "results"
)

DEFAULT_CONFUSION_DIR = (
    PROJECT_ROOT / "evaluation" / "confusion_matrix"
)


def load_json(path):
    """Read a JSON artifact."""

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_artifacts(artifact_dir):
    """Load all required training and evaluation artifacts."""

    required_files = [
        "test_metrics.json",
        "classification_report.json",
        "confusion_matrix.csv",
        "test_predictions.csv",
        "training_history.csv",
        "model_metadata.json"
    ]

    for filename in required_files:
        path = artifact_dir / filename

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing training artifact: {path}"
            )

    metrics = load_json(
        artifact_dir / "test_metrics.json"
    )

    report = load_json(
        artifact_dir / "classification_report.json"
    )

    metadata = load_json(
        artifact_dir / "model_metadata.json"
    )

    confusion = pd.read_csv(
        artifact_dir / "confusion_matrix.csv",
        index_col=0
    )

    predictions = pd.read_csv(
        artifact_dir / "test_predictions.csv"
    )

    history = pd.read_csv(
        artifact_dir / "training_history.csv"
    )

    return {
        "metrics": metrics,
        "report": report,
        "metadata": metadata,
        "confusion": confusion,
        "predictions": predictions,
        "history": history
    }


def validate_artifacts(data):
    """Check consistency between saved evaluation artifacts."""

    metadata = data["metadata"]
    metrics = data["metrics"]
    predictions = data["predictions"]
    confusion = data["confusion"]

    class_names = metadata["class_names"]

    if len(class_names) != metrics["number_of_classes"]:
        raise ValueError(
            "Class count does not match model metadata."
        )

    if confusion.shape != (
        len(class_names),
        len(class_names)
    ):
        raise ValueError(
            "Confusion matrix dimensions are incorrect."
        )

    if predictions.empty:
        raise ValueError("Test predictions file is empty.")

    required_prediction_columns = {
        "actual_label",
        "predicted_label",
        "correct"
    }

    if not required_prediction_columns.issubset(
        predictions.columns
    ):
        raise ValueError(
            "Test predictions are missing required columns."
        )

    if len(predictions) != metrics["test_recordings"]:
        raise ValueError(
            "Prediction count does not match test metrics."
        )

    if int(confusion.to_numpy().sum()) != len(predictions):
        raise ValueError(
            "Confusion matrix total does not match prediction count."
        )

    predicted_accuracy = (
        predictions["actual_label"] ==
        predictions["predicted_label"]
    ).mean()

    stored_accuracy = metrics["accuracy"]

    if not np.isclose(
        predicted_accuracy,
        stored_accuracy,
        atol=1e-6
    ):
        raise ValueError(
            "Stored accuracy does not match test predictions."
        )

    if not np.isfinite(
        confusion.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Confusion matrix contains invalid values."
        )

    print("[SonicPulse] Evaluation artifacts validated.")


def create_class_metrics(report, class_names):
    """Extract per-class evaluation metrics."""

    rows = []

    for class_name in class_names:

        if class_name not in report:
            raise ValueError(
                f"Missing class report for {class_name}."
            )

        result = report[class_name]

        rows.append({
            "class_name": class_name,
            "precision": result["precision"],
            "recall": result["recall"],
            "f1_score": result["f1-score"],
            "support": result["support"]
        })

    dataframe = pd.DataFrame(rows)

    return dataframe.sort_values(
        "f1_score",
        ascending=False
    ).reset_index(drop=True)


def plot_confusion_matrix(confusion, output_dir):
    """Generate an annotated confusion matrix."""

    matrix = confusion.to_numpy(dtype=int)

    labels = confusion.index.astype(str).tolist()

    figure, axis = plt.subplots(figsize=(20, 18))

    image = axis.imshow(
        matrix,
        interpolation="nearest",
        aspect="auto"
    )

    figure.colorbar(
        image,
        ax=axis,
        label="Number of recordings"
    )

    axis.set_title(
        "SonicPulse - ESC-50 Confusion Matrix",
        fontsize=16
    )

    axis.set_xlabel("Predicted sound category")
    axis.set_ylabel("Actual sound category")

    axis.set_xticks(np.arange(len(labels)))
    axis.set_yticks(np.arange(len(labels)))

    axis.set_xticklabels(
        labels,
        rotation=90,
        fontsize=6
    )

    axis.set_yticklabels(
        labels,
        fontsize=6
    )

    figure.tight_layout()

    output_path = (
        output_dir / "esc50_confusion_matrix.png"
    )

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(figure)

    print("Saved:", output_path)


def plot_class_f1(class_metrics, output_dir):
    """Plot F1-score for all sound categories."""

    dataframe = class_metrics.sort_values(
        "f1_score",
        ascending=True
    )

    figure, axis = plt.subplots(figsize=(12, 16))

    axis.barh(
        dataframe["class_name"],
        dataframe["f1_score"]
    )

    axis.set_title(
        "SonicPulse - F1 Score by Sound Category"
    )

    axis.set_xlabel("F1 Score")
    axis.set_ylabel("Sound Category")

    axis.set_xlim(0, 1)

    axis.grid(
        axis="x",
        linestyle="--",
        alpha=0.3
    )

    figure.tight_layout()

    output_path = (
        output_dir / "class_f1_scores.png"
    )

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(figure)

    print("Saved:", output_path)


def plot_training_loss(history, output_dir):
    """Plot training and validation loss."""

    required = {"loss", "val_loss"}

    if not required.issubset(history.columns):
        print("Skipping loss plot: missing history columns.")
        return

    epochs = (
        history["epoch"]
        if "epoch" in history.columns
        else np.arange(1, len(history) + 1)
    )

    figure, axis = plt.subplots(figsize=(10, 6))

    axis.plot(
        epochs,
        history["loss"],
        label="Training loss"
    )

    axis.plot(
        epochs,
        history["val_loss"],
        label="Validation loss"
    )

    axis.set_title(
        "SonicPulse - Training and Validation Loss"
    )

    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")

    axis.legend()
    axis.grid(alpha=0.3)

    figure.tight_layout()

    output_path = (
        output_dir / "training_loss.png"
    )

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(figure)

    print("Saved:", output_path)


def plot_training_accuracy(history, output_dir):
    """Plot training and validation accuracy."""

    required = {"accuracy", "val_accuracy"}

    if not required.issubset(history.columns):
        print("Skipping accuracy plot: missing history columns.")
        return

    epochs = (
        history["epoch"]
        if "epoch" in history.columns
        else np.arange(1, len(history) + 1)
    )

    figure, axis = plt.subplots(figsize=(10, 6))

    axis.plot(
        epochs,
        history["accuracy"],
        label="Training accuracy"
    )

    axis.plot(
        epochs,
        history["val_accuracy"],
        label="Validation accuracy"
    )

    axis.set_title(
        "SonicPulse - Training and Validation Accuracy"
    )

    axis.set_xlabel("Epoch")
    axis.set_ylabel("Accuracy")

    axis.set_ylim(0, 1)

    axis.legend()
    axis.grid(alpha=0.3)

    figure.tight_layout()

    output_path = (
        output_dir / "training_accuracy.png"
    )

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(figure)

    print("Saved:", output_path)


def generate_summary(data, class_metrics, output_dir):
    """Generate a consolidated evaluation report."""

    metrics = data["metrics"]

    best_classes = (
        class_metrics
        .nlargest(5, "f1_score")
    )

    weakest_classes = (
        class_metrics
        .nsmallest(5, "f1_score")
    )

    summary = {
        "project": "SonicPulse",

        "evaluation_dataset": "ESC-50",

        "test_recordings": metrics["test_recordings"],

        "number_of_classes": metrics["number_of_classes"],

        "accuracy": metrics["accuracy"],

        "macro_precision": metrics["macro_precision"],

        "macro_recall": metrics["macro_recall"],

        "macro_f1": metrics["macro_f1"],

        "weighted_f1": metrics["weighted_f1"],

        "best_performing_classes": (
            best_classes["class_name"].tolist()
        ),

        "classes_requiring_improvement": (
            weakest_classes["class_name"].tolist()
        )
    }

    with (
        output_dir / "evaluation_summary.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # Human-readable Markdown report.
    lines = [
        "# SonicPulse Model Evaluation",
        "",
        "## Overall test performance",
        "",
        f"- Test recordings: {metrics['test_recordings']}",
        f"- Number of classes: {metrics['number_of_classes']}",
        f"- Accuracy: {metrics['accuracy']:.4f}",
        f"- Macro precision: {metrics['macro_precision']:.4f}",
        f"- Macro recall: {metrics['macro_recall']:.4f}",
        f"- Macro F1-score: {metrics['macro_f1']:.4f}",
        f"- Weighted F1-score: {metrics['weighted_f1']:.4f}",
        "",
        "## Best-performing classes",
        ""
    ]

    for row in best_classes.itertuples(index=False):
        lines.append(
            f"- {row.class_name}: F1 = {row.f1_score:.4f}"
        )

    lines.extend([
        "",
        "## Classes requiring improvement",
        ""
    ])

    for row in weakest_classes.itertuples(index=False):
        lines.append(
            f"- {row.class_name}: F1 = {row.f1_score:.4f}"
        )

    lines.extend([
        "",
        "## Evaluation notes",
        "",
        "- Results come from the held-out ESC-50 test fold.",
        "- The test set was not used for gradient updates.",
        "- Per-class results are available in per_class_metrics.csv.",
        "- See the confusion matrix for class-level errors.",
        "",
        "These results measure performance on ESC-50 and do not",
        "establish real-world emergency alarm detection reliability."
    ])

    with (
        output_dir / "evaluation_report.md"
    ).open("w", encoding="utf-8") as file:

        file.write("\n".join(lines))

    print("Saved evaluation summary and Markdown report.")

    return summary


def evaluate(artifact_dir, results_dir, confusion_dir):
    """Run the complete evaluation reporting workflow."""

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    confusion_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n========== SONICPULSE EVALUATION ==========")

    data = load_artifacts(artifact_dir)

    validate_artifacts(data)

    class_names = data["metadata"]["class_names"]

    class_metrics = create_class_metrics(
        data["report"],
        class_names
    )

    class_metrics.to_csv(
        results_dir / "per_class_metrics.csv",
        index=False
    )

    print("\nSaved per-class metrics.")

    plot_confusion_matrix(
        data["confusion"],
        confusion_dir
    )

    plot_class_f1(
        class_metrics,
        results_dir
    )

    plot_training_loss(
        data["history"],
        results_dir
    )

    plot_training_accuracy(
        data["history"],
        results_dir
    )

    summary = generate_summary(
        data,
        class_metrics,
        results_dir
    )

    print("\n========== TEST RESULTS ==========")

    print(f"Accuracy: {summary['accuracy']:.4f}")
    print(f"Macro F1: {summary['macro_f1']:.4f}")

    print("\nLowest F1 categories:")

    for row in class_metrics.nsmallest(
        5,
        "f1_score"
    ).itertuples(index=False):
        print(
            f"{row.class_name}: {row.f1_score:.4f}"
        )

    print("\n[SonicPulse] Evaluation completed.")

    print("Results directory:", results_dir.resolve())
    print("Confusion matrix directory:", confusion_dir.resolve())

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the trained SonicPulse model."
    )

    parser.add_argument(
        "--artifacts",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR
    )

    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS_DIR
    )

    parser.add_argument(
        "--confusion",
        type=Path,
        default=DEFAULT_CONFUSION_DIR
    )

    args = parser.parse_args()

    evaluate(
        artifact_dir=args.artifacts,
        results_dir=args.results,
        confusion_dir=args.confusion
    )


if __name__ == "__main__":
    main()
