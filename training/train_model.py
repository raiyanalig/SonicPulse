
"""
SonicPulse - Deep Learning Model Training

Trains a custom 50-class environmental sound classifier
using pretrained YAMNet embeddings.

Architecture:
    1024-dimensional YAMNet embeddings
        -> Normalization
        -> Dense(256, ReLU)
        -> Dropout
        -> Dense(128, ReLU)
        -> Dropout
        -> Dense(50, Softmax)

Dataset:
    ESC-50

Split:
    Training:   folds 1, 2, 3
    Validation: fold 4
    Testing:    fold 5

The test set is not used for gradient updates or
hyperparameter selection.
"""

import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import argparse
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


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_FEATURE_PATH = (
    PROJECT_ROOT
    / "training"
    / "data"
    / "processed"
    / "yamnet_embeddings.npz"
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "training"
    / "artifacts"
)

EMBEDDING_DIMENSION = 1024

TRAIN_FOLDS = (1, 2, 3)
VALIDATION_FOLDS = (4,)
TEST_FOLDS = (5,)


def set_random_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""

    tf.keras.utils.set_random_seed(seed)

    np.random.seed(seed)


def load_features(feature_path: Path) -> dict:
    """Load and validate saved YAMNet embeddings."""

    if not feature_path.is_file():
        raise FileNotFoundError(
            f"Feature dataset not found: {feature_path}\n"
            "Run training/feature_extraction.py first."
        )

    print("\n[SonicPulse] Loading extracted features...")

    with np.load(feature_path, allow_pickle=False) as data:

        required = {
            "X",
            "y",
            "folds",
            "filenames",
            "categories",
            "class_names"
        }

        missing = required - set(data.files)

        if missing:
            raise ValueError(
                f"Feature dataset is missing fields: {missing}"
            )

        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.int64)
        folds = np.asarray(data["folds"], dtype=np.int64)

        filenames = data["filenames"].astype(str)
        categories = data["categories"].astype(str)
        class_names = data["class_names"].astype(str)

    if X.ndim != 2:
        raise ValueError("Features must be a two-dimensional matrix.")

    if X.shape[1] != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSION} features, "
            f"received {X.shape[1]}."
        )

    if not (
        len(X) == len(y) == len(folds)
        == len(filenames) == len(categories)
    ):
        raise ValueError(
            "Feature and metadata array lengths do not match."
        )

    if len(class_names) != len(set(class_names.tolist())):
        raise ValueError("Duplicate class names found.")

    if not np.isfinite(X).all():
        raise ValueError("Features contain NaN or infinite values.")

    if len(X) == 0:
        raise ValueError("Feature dataset is empty.")

    number_of_classes = len(class_names)

    if not np.isin(y, np.arange(number_of_classes)).all():
        raise ValueError("Labels are outside the class index range.")

    if not np.isin(folds, [1, 2, 3, 4, 5]).all():
        raise ValueError("Invalid ESC-50 fold values.")

    if len(np.unique(filenames)) != len(filenames):
        raise ValueError("Duplicate filenames found.")

    # Ensure saved category information matches the labels.
    expected_categories = class_names[y]

    if not np.array_equal(categories, expected_categories):
        raise ValueError(
            "Saved categories do not match class-name labels."
        )

    print("Features loaded:", X.shape)
    print("Number of classes:", number_of_classes)

    return {
        "X": X,
        "y": y,
        "folds": folds,
        "filenames": filenames,
        "categories": categories,
        "class_names": class_names
    }


def create_data_splits(dataset: dict) -> dict:
    """
    Split examples using the predefined ESC-50 folds.

    Normalization is deliberately not performed here.
    It will be adapted using training data only.
    """

    X = dataset["X"]
    y = dataset["y"]
    folds = dataset["folds"]

    train_mask = np.isin(folds, TRAIN_FOLDS)
    validation_mask = np.isin(folds, VALIDATION_FOLDS)
    test_mask = np.isin(folds, TEST_FOLDS)

    if (
        np.any(train_mask & validation_mask)
        or np.any(train_mask & test_mask)
        or np.any(validation_mask & test_mask)
    ):
        raise ValueError("Dataset splits overlap.")

    if not np.all(
        train_mask | validation_mask | test_mask
    ):
        raise ValueError(
            "Some recordings are not included in the splits."
        )

    number_of_classes = len(dataset["class_names"])
    expected_labels = np.arange(number_of_classes)

    for split_name, mask in (
        ("training", train_mask),
        ("validation", validation_mask),
        ("testing", test_mask)
    ):
        observed = np.unique(y[mask])

        if not np.array_equal(observed, expected_labels):
            raise ValueError(
                f"The {split_name} split does not contain all classes."
            )

    X_train = X[train_mask]
    y_train = y[train_mask]

    X_validation = X[validation_mask]
    y_validation = y[validation_mask]

    X_test = X[test_mask]
    y_test = y[test_mask]

    print("\n========== DATASET SPLITS ==========")

    print("Training recordings:", len(X_train))
    print("Validation recordings:", len(X_validation))
    print("Testing recordings:", len(X_test))

    print("Training folds:", TRAIN_FOLDS)
    print("Validation folds:", VALIDATION_FOLDS)
    print("Testing folds:", TEST_FOLDS)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_validation": X_validation,
        "y_validation": y_validation,
        "X_test": X_test,
        "y_test": y_test
    }


def build_model(
    X_train: np.ndarray,
    number_of_classes: int,
    learning_rate: float
):
    """
    Build the custom neural-network classification head.

    The normalization layer is adapted only on training
    embeddings and saved inside the resulting model.
    """

    normalizer = tf.keras.layers.Normalization(
        axis=-1,
        name="embedding_normalization"
    )

    normalizer.adapt(X_train)

    model = tf.keras.Sequential(
        [
            tf.keras.Input(
                shape=(EMBEDDING_DIMENSION,),
                name="yamnet_embedding"
            ),

            normalizer,

            tf.keras.layers.Dense(
                256,
                activation="relu",
                kernel_regularizer=tf.keras.regularizers.l2(
                    0.0001
                ),
                name="dense_256"
            ),

            tf.keras.layers.Dropout(
                0.35,
                name="dropout_1"
            ),

            tf.keras.layers.Dense(
                128,
                activation="relu",
                kernel_regularizer=tf.keras.regularizers.l2(
                    0.0001
                ),
                name="dense_128"
            ),

            tf.keras.layers.Dropout(
                0.25,
                name="dropout_2"
            ),

            tf.keras.layers.Dense(
                number_of_classes,
                activation="softmax",
                name="sound_class_output"
            )
        ],
        name="sonicpulse_sound_classifier"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]
    )

    return model


def save_json(path: Path, data: dict) -> None:
    """Save JSON with support for NumPy values."""

    def convert(value):
        if isinstance(value, np.generic):
            return value.item()

        if isinstance(value, np.ndarray):
            return value.tolist()

        if isinstance(value, Path):
            return str(value)

        raise TypeError(
            f"Cannot serialize {type(value).__name__}"
        )

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            default=convert
        )


def train(
    feature_path: Path,
    output_dir: Path,
    epochs: int = 80,
    batch_size: int = 32,
    patience: int = 12,
    learning_rate: float = 0.001,
    seed: int = 42
) -> dict:
    """Train, validate and evaluate SonicPulse's classifier."""

    if epochs < 1 or batch_size < 1 or patience < 1:
        raise ValueError(
            "Epochs, batch size and patience must be positive."
        )

    if learning_rate <= 0:
        raise ValueError(
            "Learning rate must be positive."
        )

    set_random_seed(seed)

    dataset = load_features(feature_path)

    splits = create_data_splits(dataset)

    class_names = dataset["class_names"]
    number_of_classes = len(class_names)

    X_train = splits["X_train"]
    y_train = splits["y_train"]

    X_validation = splits["X_validation"]
    y_validation = splits["y_validation"]

    X_test = splits["X_test"]
    y_test = splits["y_test"]

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = output_dir / "sonicpulse_esc50_classifier.keras"

    # Create model.
    print("\n[SonicPulse] Building neural network...")

    model = build_model(
        X_train,
        number_of_classes,
        learning_rate
    )

    model.summary()

    # Stop training when validation loss stops improving.
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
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

    print("\n========== MODEL TRAINING ==========")

    history = model.fit(
        X_train,
        y_train,

        validation_data=(
            X_validation,
            y_validation
        ),

        epochs=epochs,

        batch_size=batch_size,

        callbacks=callbacks,

        verbose=1,

        shuffle=True
    )

    # Save the restored best validation model.
    model.save(model_path)

    history_path = output_dir / "training_history.csv"

    pd.DataFrame(history.history).to_csv(
        history_path,
        index_label="epoch"
    )

    print("\n[SonicPulse] Model saved:", model_path)

    # Evaluate once on the untouched test fold.
    print("\n========== HELD-OUT TEST EVALUATION ==========")

    probabilities = model.predict(
        X_test,
        batch_size=batch_size,
        verbose=1
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    test_loss = float(
        np.mean(
            tf.keras.losses.sparse_categorical_crossentropy(
                y_test,
                probabilities
            ).numpy()
        )
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            labels=np.arange(number_of_classes),
            average="macro",
            zero_division=0
        )
    )

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )
    )

    metrics = {
        "test_loss": float(test_loss),
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "test_recordings": int(len(y_test)),
        "number_of_classes": int(number_of_classes)
    }

    # Per-class precision, recall and F1.
    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(number_of_classes),
        target_names=class_names.tolist(),
        output_dict=True,
        zero_division=0
    )

    # Confusion matrix with all 50 classes.
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(number_of_classes)
    )

    # Save metrics and evaluation files.
    save_json(
        output_dir / "test_metrics.json",
        metrics
    )

    save_json(
        output_dir / "classification_report.json",
        report
    )

    pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names
    ).to_csv(
        output_dir / "confusion_matrix.csv"
    )

    predictions_df = pd.DataFrame(
        {
            "filename": dataset["filenames"][
                np.isin(dataset["folds"], TEST_FOLDS)
            ],

            "actual_label": class_names[y_test],

            "predicted_label": class_names[predictions],

            "correct": y_test == predictions
        }
    )

    predictions_df.to_csv(
        output_dir / "test_predictions.csv",
        index=False
    )

    # Store model configuration.
    metadata = {
        "project": "SonicPulse",

        "model_name": "YAMNet ESC-50 Transfer Learning Classifier",

        "architecture": [
            "Input(1024)",
            "Normalization",
            "Dense(256, relu)",
            "Dropout(0.35)",
            "Dense(128, relu)",
            "Dropout(0.25)",
            f"Dense({number_of_classes}, softmax)"
        ],

        "embedding_dimension": EMBEDDING_DIMENSION,

        "number_of_classes": number_of_classes,

        "class_names": class_names.tolist(),

        "training_folds": list(TRAIN_FOLDS),

        "validation_folds": list(VALIDATION_FOLDS),

        "testing_folds": list(TEST_FOLDS),

        "training_recordings": int(len(y_train)),

        "validation_recordings": int(len(y_validation)),

        "testing_recordings": int(len(y_test)),

        "random_seed": seed,

        "normalization_included_in_model": True
    }

    save_json(
        output_dir / "model_metadata.json",
        metadata
    )

    # Print summary.
    print("\n========== SONICPULSE TEST RESULTS ==========")

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    print("\nModel and reports saved in:")
    print(output_dir.resolve())

    print("\n[SonicPulse] Training and evaluation completed.")

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Train SonicPulse's ESC-50 classifier."
    )

    parser.add_argument(
        "--features",
        type=Path,
        default=DEFAULT_FEATURE_PATH,
        help="Path to the complete YAMNet embedding dataset."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the trained model and reports."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=80
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=12
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    train(
        feature_path=args.features,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        learning_rate=args.learning_rate,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
