
"""
SonicPulse - Model Export Utility

Exports the selected V2 Keras classifier to TensorFlow Lite.

Responsibilities:
- Load the selected V2 classifier.
- Convert it to a float32 TFLite model.
- Preserve the 1,024-dimensional input representation.
- Export the 50-class label mapping.
- Verify predictions against the original Keras model.
- Save deployment metadata.

The original baseline and V2 Keras models are not modified.
"""

import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import json
from pathlib import Path

import numpy as np
import tensorflow as tf


ROOT = Path(__file__).resolve().parent.parent

SOURCE_MODEL = (
    ROOT / "training" / "artifacts"
    / "experiment_v2"
    / "sonicpulse_classifier_v2.keras"
)

FEATURE_FILE = (
    ROOT / "training" / "data" / "processed"
    / "yamnet_embeddings.npz"
)

OUTPUT_DIR = ROOT / "public" / "models"

OUTPUT_MODEL = (
    OUTPUT_DIR / "sonicpulse_classifier_v2.tflite"
)

OUTPUT_LABELS = (
    OUTPUT_DIR / "sonicpulse_classifier_v2_labels.json"
)

OUTPUT_METADATA = (
    OUTPUT_DIR / "sonicpulse_classifier_v2_metadata.json"
)

EMBEDDING_DIMENSION = 1024
SAMPLE_COUNT = 32

RTOL = 1e-4
ATOL = 1e-5


def load_source_model():
    """Load the trained V2 Keras classifier."""

    if not SOURCE_MODEL.is_file():
        raise FileNotFoundError(
            f"V2 model not found: {SOURCE_MODEL}"
        )

    print("[SonicPulse] Loading V2 Keras model...")

    model = tf.keras.models.load_model(
        SOURCE_MODEL,
        compile=False
    )

    input_shape = model.input_shape
    output_shape = model.output_shape

    if input_shape[-1] != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Unexpected model input shape: {input_shape}"
        )

    if output_shape[-1] != 50:
        raise ValueError(
            f"Expected 50 output classes, got {output_shape}"
        )

    print("[SonicPulse] Model loaded successfully.")

    return model


def convert_model(model):
    """Convert the Keras model to a fixed-batch float32 TFLite model."""

    print("\n[SonicPulse] Converting model to fixed-batch TFLite...")

    # Explicitly define a fixed batch size of 1.
    @tf.function(
        input_signature=[
            tf.TensorSpec(
                shape=(1, EMBEDDING_DIMENSION),
                dtype=tf.float32,
                name="yamnet_embedding"
            )
        ]
    )
    def fixed_batch_classifier(embedding):
        return model(embedding, training=False)

    concrete_function = fixed_batch_classifier.get_concrete_function()

    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [concrete_function],
        model
    )

    # Keep the model in float32.
    converter.optimizations = []

    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS
    ]

    tflite_bytes = converter.convert()

    if not tflite_bytes:
        raise RuntimeError(
            "TFLite conversion produced an empty model."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_MODEL.write_bytes(tflite_bytes)

    print("[SonicPulse] Fixed-batch TFLite model exported.")
    print("Expected input shape: [1, 1024]")
    print("Expected output shape: [1, 50]")
    print("Model size:", round(len(tflite_bytes) / 1024, 2), "KB")
    print("Saved:", OUTPUT_MODEL)

    return OUTPUT_MODEL


def verify_conversion(keras_model, tflite_path):
    """
    Compare Keras and TFLite predictions using
    validation embeddings from fold 4.

    This checks conversion consistency, not model accuracy.
    """

    if not FEATURE_FILE.is_file():
        raise FileNotFoundError(
            f"Feature dataset not found: {FEATURE_FILE}"
        )

    with np.load(
        FEATURE_FILE,
        allow_pickle=False
    ) as data:
        X = data["X"].astype(np.float32)
        folds = data["folds"].astype(np.int64)

    validation_samples = X[folds == 4][:SAMPLE_COUNT]

    if len(validation_samples) == 0:
        raise ValueError(
            "No validation embeddings available."
        )

    print("\n[SonicPulse] Checking Keras/TFLite parity...")

    keras_predictions = keras_model(
        validation_samples,
        training=False
    ).numpy()

    interpreter = tf.lite.Interpreter(
        model_path=str(tflite_path),
        num_threads=2
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    if len(input_details) != 1 or len(output_details) != 1:
        raise RuntimeError(
            "Expected exactly one model input and one output."
        )

    input_info = input_details[0]
    output_info = output_details[0]

    if input_info["dtype"] != np.float32:
        raise TypeError(
            f"Expected float32 input, got {input_info['dtype']}."
        )

    if output_info["dtype"] != np.float32:
        raise TypeError(
            f"Expected float32 output, got {output_info['dtype']}."
        )

    input_shape = input_info["shape"]

    if tuple(input_shape) != (1, EMBEDDING_DIMENSION):
        raise ValueError(
            f"Unexpected TFLite input shape: {input_shape}"
        )

    if tuple(output_info["shape"]) != (1, 50):
        raise ValueError(
            f"Unexpected TFLite output shape: {output_info['shape']}"
        )

    tflite_predictions = []

    for sample in validation_samples:

        input_tensor = sample.reshape(
            1,
            EMBEDDING_DIMENSION
        ).astype(np.float32)

        interpreter.set_tensor(
            input_info["index"],
            input_tensor
        )

        interpreter.invoke()

        prediction = interpreter.get_tensor(
            output_info["index"]
        )

        tflite_predictions.append(prediction[0])

    tflite_predictions = np.asarray(
        tflite_predictions,
        dtype=np.float32
    )

    maximum_error = float(
        np.max(
            np.abs(
                keras_predictions - tflite_predictions
            )
        )
    )

    is_equivalent = np.allclose(
        keras_predictions,
        tflite_predictions,
        rtol=RTOL,
        atol=ATOL
    )

    print("Validation samples checked:", len(validation_samples))
    print("Keras output shape:", keras_predictions.shape)
    print("TFLite output shape:", tflite_predictions.shape)
    print("Maximum absolute error:", maximum_error)

    if not is_equivalent:
        raise RuntimeError(
            "Keras and TFLite outputs do not match "
            "within the configured tolerance."
        )

    print("[SonicPulse] Conversion parity check passed.")

    return {
        "validation_samples_checked": len(validation_samples),
        "keras_output_shape": list(keras_predictions.shape),
        "tflite_output_shape": list(tflite_predictions.shape),
        "maximum_absolute_error": maximum_error,
        "conversion_parity_passed": True
    }


def export_labels():
    """Export class names in the trained model's original order."""

    if not FEATURE_FILE.is_file():
        raise FileNotFoundError(FEATURE_FILE)

    with np.load(
        FEATURE_FILE,
        allow_pickle=False
    ) as data:
        class_names = data["class_names"].astype(str).tolist()

    if len(class_names) != 50:
        raise ValueError(
            "Expected exactly 50 class labels."
        )

    if len(set(class_names)) != 50:
        raise ValueError("Duplicate class labels found.")

    label_data = {
        "model": "SonicPulse V2",
        "number_of_classes": 50,
        "class_names": class_names
    }

    with OUTPUT_LABELS.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            label_data,
            file,
            indent=4
        )

    print("[SonicPulse] Class labels exported.")
    print("Saved:", OUTPUT_LABELS)

    return class_names


def save_metadata(class_names, verification):
    """Save model input and output information."""

    metadata = {
        "project": "SonicPulse",

        "model_name": "SonicPulse ESC-50 Classifier V2",

        "format": "TensorFlow Lite",

        "model_file": OUTPUT_MODEL.name,

        "labels_file": OUTPUT_LABELS.name,

        "input": {
            "name": "yamnet_mean_embedding",
            "shape": [1, EMBEDDING_DIMENSION],
            "dtype": "float32"
        },

        "output": {
            "shape": [1, 50],
            "dtype": "float32",
            "activation": "softmax",
            "classes": 50
        },

        "feature_extraction": {
            "backbone": "Google YAMNet",
            "embedding_dimension": EMBEDDING_DIMENSION,
            "sample_rate": 16000,
            "recording_duration": 5.0,
            "aggregation": "Mean of frame-level embeddings"
        },

        "class_names": class_names,

        "conversion_verification": verification
    }

    with OUTPUT_METADATA.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4
        )

    print("[SonicPulse] Deployment metadata saved.")


def main():
    print("\n========== SONICPULSE MODEL EXPORT ==========")

    model = load_source_model()

    tflite_path = convert_model(model)

    verification = verify_conversion(
        model,
        tflite_path
    )

    class_names = export_labels()

    save_metadata(
        class_names,
        verification
    )

    print("\n========== EXPORT COMPLETE ==========")

    print("TFLite model:", OUTPUT_MODEL)
    print("Labels:", OUTPUT_LABELS)
    print("Metadata:", OUTPUT_METADATA)

    print("\n[SonicPulse] V2 is ready for browser compatibility testing.")


if __name__ == "__main__":
    main()
