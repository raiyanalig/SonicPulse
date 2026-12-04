
"""
SonicPulse - Regularized Model Experiment V2

Trains a smaller neural-network classifier using
the existing YAMNet embeddings.

IMPORTANT:
- Training uses folds 1, 2 and 3.
- Model selection uses validation fold 4.
- Test fold 5 is never accessed by this experiment.
- The original model remains unchanged.
"""

import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)


ROOT = Path(__file__).resolve().parent.parent

FEATURE_PATH = (
    ROOT / "training" / "data" / "processed"
    / "yamnet_embeddings.npz"
)

BASELINE_MODEL_PATH = (
    ROOT / "training" / "artifacts"
    / "sonicpulse_esc50_classifier.keras"
)

OUTPUT_DIR = (
    ROOT / "training" / "artifacts"
    / "experiment_v2"
)


def load_dataset():
    """Load features and create training/validation splits."""

    if not FEATURE_PATH.exists():
        raise FileNotFoundError(
            f"Feature file not found: {FEATURE_PATH}"
        )

    with np.load(FEATURE_PATH, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int64)
        folds = data["folds"].astype(np.int64)
        class_names = data["class_names"].astype(str)

    if X.ndim != 2 or X.shape[1] != 1024:
        raise ValueError(f"Unexpected feature shape: {X.shape}")

    if not (len(X) == len(y) == len(folds)):
        raise ValueError("Feature and label lengths do not match.")

    if not np.isfinite(X).all():
        raise ValueError("Features contain invalid values.")

    if not np.isin(folds, [1, 2, 3, 4, 5]).all():
        raise ValueError("Unexpected fold value.")

    # Only training and validation fold data are selected.
    # Fold 5 is deliberately not selected or evaluated.
    train_mask = np.isin(folds, [1, 2, 3])
    validation_mask = folds == 4

    X_train = X[train_mask]
    y_train = y[train_mask]

    X_validation = X[validation_mask]
    y_validation = y[validation_mask]

    number_of_classes = len(class_names)
    expected = np.arange(number_of_classes)

    for name, labels in (
        ("training", y_train),
        ("validation", y_validation)
    ):
        if not np.array_equal(np.unique(labels), expected):
            raise ValueError(
                f"{name} split does not contain every class."
            )

    print("Training features:", X_train.shape)
    print("Validation features:", X_validation.shape)
    print("Number of classes:", number_of_classes)

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        class_names
    )


def build_candidate_model(X_train, number_of_classes):
    """
    Build a smaller, more strongly regularized classifier.
    """

    normalizer = tf.keras.layers.Normalization(axis=-1)

    # Fit normalization using training embeddings only.
    normalizer.adapt(X_train)

    model = tf.keras.Sequential(
        [
            tf.keras.Input(
                shape=(1024,),
                name="yamnet_embedding"
            ),

            normalizer,

            tf.keras.layers.Dense(
                128,
                activation="relu",
                kernel_regularizer=tf.keras.regularizers.l2(
                    0.001
                ),
                name="dense_128"
            ),

            tf.keras.layers.Dropout(
                0.40,
                name="dropout_1"
            ),

            tf.keras.layers.Dense(
                64,
                activation="relu",
                kernel_regularizer=tf.keras.regularizers.l2(
                    0.001
                ),
                name="dense_64"
            ),

            tf.keras.layers.Dropout(
                0.30,
                name="dropout_2"
            ),

            tf.keras.layers.Dense(
                number_of_classes,
                activation="softmax",
                name="sound_class_output"
            )
        ],
        name="sonicpulse_regularized_v2"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0005
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def calculate_metrics(y_true, probabilities):
    """Calculate validation metrics."""

    predictions = np.argmax(probabilities, axis=1)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1)
    }


def evaluate_model(model, X_validation, y_validation):
    """Generate validation predictions and metrics."""

    probabilities = model.predict(
        X_validation,
        batch_size=32,
        verbose=0
    )

    metrics = calculate_metrics(
        y_validation,
        probabilities
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    return metrics, probabilities, predictions


def main():
    tf.keras.utils.set_random_seed(42)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not BASELINE_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Original model not found: {BASELINE_MODEL_PATH}"
        )

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        class_names
    ) = load_dataset()

    print("\n========== LOAD BASELINE MODEL ==========")

    baseline = tf.keras.models.load_model(
        BASELINE_MODEL_PATH,
        compile=False
    )

    print("[SonicPulse] Original model loaded.")

    baseline_metrics, _, _ = evaluate_model(
        baseline,
        X_validation,
        y_validation
    )

    print("\nOriginal validation metrics:")
    print(json.dumps(baseline_metrics, indent=4))

    print("\n========== BUILD CANDIDATE V2 ==========")

    candidate = build_candidate_model(
        X_train,
        len(class_names)
    )

    candidate.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=0.00001,
            verbose=1
        ),

        tf.keras.callbacks.TerminateOnNaN()
    ]

    print("\n========== TRAIN CANDIDATE V2 ==========")

    history = candidate.fit(
        X_train,
        y_train,
        validation_data=(
            X_validation,
            y_validation
        ),
        epochs=80,
        batch_size=32,
        callbacks=callbacks,
        shuffle=True,
        verbose=1
    )

    best_epoch = int(
        np.argmin(history.history["val_loss"]) + 1
    )

    candidate_path = (
        OUTPUT_DIR / "sonicpulse_classifier_v2.keras"
    )

    candidate.save(candidate_path)

    print("\nCandidate model saved:", candidate_path)

    # Evaluate the candidate only on validation fold 4.
    candidate_metrics, probabilities, predictions = (
        evaluate_model(
            candidate,
            X_validation,
            y_validation
        )
    )

    # Compare both models on precisely the same data.
    comparison = {
        "dataset": "ESC-50 validation fold 4",
        "baseline": baseline_metrics,
        "candidate_v2": candidate_metrics,
        "candidate_best_epoch": best_epoch,
        "improvement": {
            metric: candidate_metrics[metric] - baseline_metrics[metric]
            for metric in baseline_metrics
        }
    }

    with (
        OUTPUT_DIR / "validation_comparison.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            comparison,
            file,
            indent=4
        )

    # Save candidate validation predictions.
    np.savez_compressed(
        OUTPUT_DIR / "validation_predictions_v2.npz",
        y_true=y_validation,
        y_pred=predictions,
        probabilities=probabilities,
        class_names=class_names
    )

    # Save candidate confusion matrix.
    candidate_matrix = confusion_matrix(
        y_validation,
        predictions,
        labels=np.arange(len(class_names))
    )

    import pandas as pd

    pd.DataFrame(
        candidate_matrix,
        index=class_names,
        columns=class_names
    ).to_csv(
        OUTPUT_DIR / "confusion_matrix_v2.csv"
    )

    # Save training history.
    pd.DataFrame(history.history).to_csv(
        OUTPUT_DIR / "training_history_v2.csv",
        index_label="epoch"
    )

    print("\n========== VALIDATION COMPARISON ==========")

    print(
        f"{'Metric':<22}"
        f"{'Baseline':>12}"
        f"{'Candidate':>12}"
        f"{'Difference':>12}"
    )

    for metric in baseline_metrics:
        old = baseline_metrics[metric]
        new = candidate_metrics[metric]
        difference = new - old

        print(
            f"{metric:<22}"
            f"{old:>12.4f}"
            f"{new:>12.4f}"
            f"{difference:>+12.4f}"
        )

    print("\nCandidate best epoch:", best_epoch)

    if (
        candidate_metrics["macro_f1"]
        > baseline_metrics["macro_f1"]
    ):
        print(
            "\nCandidate V2 improved validation macro F1."
        )
    else:
        print(
            "\nCandidate V2 did not improve validation macro F1."
        )

    print("\nOriginal model remains unchanged.")

    print("\nResults saved in:")
    print(OUTPUT_DIR.resolve())

    print("\n[SonicPulse] Experiment completed.")


if __name__ == "__main__":
    main()
