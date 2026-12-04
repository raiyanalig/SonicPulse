
"""
SonicPulse - YAMNet Embedding Model Export

Exports the TensorFlow Hub YAMNet feature extractor
as a fixed-shape TensorFlow Lite model for browser inference.

Input:
    80,000 mono float32 samples
    16,000 Hz
    5 seconds
    Audio range [-1, 1]

Output:
    One mean-pooled 1,024-dimensional embedding.

The pooling operation matches the Python feature extraction
pipeline used to train SonicPulse V2.
"""

from importlib import metadata
from importlib import metadata
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_hub as hub

from dataset_loader import ESC50Dataset
from audio_preprocessing import AudioPreprocessor


ROOT = Path(__file__).resolve().parent.parent

MODEL_HANDLE = "https://tfhub.dev/google/yamnet/1"

OUTPUT_DIR = ROOT / "public" / "models"

OUTPUT_MODEL = (
    OUTPUT_DIR / "yamnet_embedding_extractor.tflite"
)

OUTPUT_METADATA = (
    OUTPUT_DIR / "yamnet_embedding_metadata.json"
)

SAMPLE_RATE = 16000
AUDIO_DURATION = 5.0
INPUT_SAMPLES = 80000
EMBEDDING_DIMENSION = 1024

RTOL = 1e-4
ATOL = 1e-5


class YAMNetEmbeddingModule(tf.Module):
    """
    TensorFlow wrapper exposing only the mean-pooled
    YAMNet embedding output.
    """

    def __init__(self, yamnet_model):
        super().__init__()

        self.yamnet_model = yamnet_model

    @tf.function(
        input_signature=[
            tf.TensorSpec(
                shape=[INPUT_SAMPLES],
                dtype=tf.float32,
                name="waveform"
            )
        ]
    )
    def extract_embedding(self, waveform):
        """
        Process one five-second waveform.

        YAMNet internally generates multiple overlapping
        audio frames and their 1,024-dimensional embeddings.

        We average those embeddings, matching the Python
        training feature extraction implementation.
        """

        _, embeddings, _ = self.yamnet_model(waveform)

        pooled_embedding = tf.reduce_mean(
            embeddings,
            axis=0
        )

        # Add a batch dimension so the output matches
        # the custom classifier's expected input shape.
        pooled_embedding = tf.expand_dims(
            pooled_embedding,
            axis=0
        )

        return {
            "embedding": pooled_embedding
        }


def load_yamnet():
    """Download or load the official TensorFlow Hub model."""

    print("\n[SonicPulse] Loading TensorFlow Hub YAMNet...")

    try:
        model = hub.load(MODEL_HANDLE)

    except Exception as exc:
        raise RuntimeError(
            "Unable to load YAMNet from TensorFlow Hub. "
            "Check your internet connection."
        ) from exc

    print("[SonicPulse] YAMNet loaded successfully.")

    return model


def create_test_audio():
    """
    Load a real ESC-50 recording and preprocess it
    using exactly the same pipeline as training.
    """

    print("\n[SonicPulse] Preparing verification audio...")

    dataset = ESC50Dataset(
        sample_rate=SAMPLE_RATE
    )

    preprocessor = AudioPreprocessor(
        target_sample_rate=SAMPLE_RATE,
        duration=AUDIO_DURATION
    )

    recording = dataset.metadata.iloc[0]

    audio, actual_sample_rate = dataset.load_audio(
        recording["filename"],
        sample_rate=SAMPLE_RATE
    )

    prepared_audio = preprocessor.preprocess(
        audio,
        actual_sample_rate
    )

    if prepared_audio.shape != (INPUT_SAMPLES,):
        raise ValueError(
            f"Unexpected audio shape: {prepared_audio.shape}"
        )

    if prepared_audio.dtype != np.float32:
        raise TypeError("Expected float32 audio.")

    if not np.isfinite(prepared_audio).all():
        raise ValueError("Audio contains invalid values.")

    print("Verification recording:", recording["filename"])
    print("Category:", recording["category"])
    print("Audio shape:", prepared_audio.shape)
    print("Sample rate:", SAMPLE_RATE)

    return prepared_audio


def convert_model(feature_module):
    """Convert the wrapped YAMNet model to float32 TFLite."""

    print("\n[SonicPulse] Converting YAMNet feature extractor...")

    concrete_function = (
        feature_module.extract_embedding.get_concrete_function()
    )

    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [concrete_function],
        feature_module
    )

    converter.optimizations = []

    # Keep the model compatible with standard LiteRT operations.
    # Do not include Select TF Ops or custom Flex operations.
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS
    ]

    try:
        tflite_bytes = converter.convert()

    except Exception as exc:
        raise RuntimeError(
            "YAMNet could not be converted using standard "
            "TensorFlow Lite operations. No browser model was "
            "exported. Review the converter error before choosing "
            "another deployment approach."
        ) from exc

    if not tflite_bytes:
        raise RuntimeError(
            "TFLite conversion produced an empty model."
        )

    print("[SonicPulse] TFLite conversion completed.")

    return tflite_bytes


def verify_model(
    tflite_bytes,
    yamnet_model,
    audio
):
    """
    Compare original TensorFlow Hub embedding output
    against the converted TFLite model.
    """

    print("\n[SonicPulse] Verifying exported feature model...")

    # Reference embedding from original YAMNet.
    waveform = tf.convert_to_tensor(
        audio,
        dtype=tf.float32
    )

    _, original_embeddings, _ = yamnet_model(
        waveform
    )

    reference_embedding = tf.reduce_mean(
        original_embeddings,
        axis=0
    ).numpy()

    reference_embedding = reference_embedding.reshape(
        1,
        EMBEDDING_DIMENSION
    )

    # Load converted model from memory.
    interpreter = tf.lite.Interpreter(
        model_content=tflite_bytes,
        num_threads=2
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    if len(input_details) != 1:
        raise RuntimeError(
            "Feature model should have exactly one input."
        )

    if len(output_details) != 1:
        raise RuntimeError(
            "Feature model should have exactly one output."
        )

    input_info = input_details[0]
    output_info = output_details[0]

    input_shape = tuple(input_info["shape"])
    output_shape = tuple(output_info["shape"])

    if input_info["dtype"] != np.float32:
        raise TypeError(
            f"Expected float32 input, got {input_info['dtype']}."
        )

    if output_info["dtype"] != np.float32:
        raise TypeError(
            f"Expected float32 output, got {output_info['dtype']}."
        )

    if np.prod(input_shape) != INPUT_SAMPLES:
        raise RuntimeError(
            f"Unexpected TFLite input shape: {input_shape}"
        )

    if output_shape != (1, EMBEDDING_DIMENSION):
        raise RuntimeError(
            f"Unexpected TFLite output shape: {output_shape}"
        )

    interpreter.set_tensor(
        input_info["index"],
        audio.reshape(input_shape)
    )

    interpreter.invoke()

    converted_embedding = interpreter.get_tensor(
        output_info["index"]
    )

    maximum_error = float(
        np.max(
            np.abs(
                reference_embedding - converted_embedding
            )
        )
    )

    equivalent = np.allclose(
        reference_embedding,
        converted_embedding,
        rtol=RTOL,
        atol=ATOL
    )

    print("TFLite input shape:", input_shape)
    print("TFLite output shape:", output_shape)
    print("Reference embedding:", reference_embedding.shape)
    print("Converted embedding:", converted_embedding.shape)
    print("Maximum absolute difference:", maximum_error)

    if not equivalent:
        raise RuntimeError(
            "The TFLite embedding does not match the "
            "original YAMNet output within tolerance."
        )

    print(
        "[SonicPulse] YAMNet embedding parity check passed."
    )

    return {
        "input_shape": list(input_shape),
        "output_shape": list(output_shape),
        "reference_shape": list(reference_embedding.shape),
        "maximum_absolute_error": maximum_error,
        "parity_check_passed": True
    }



def save_outputs(tflite_bytes, verification):
    """Save the verified feature model and metadata."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the verified feature extractor.
    OUTPUT_MODEL.write_bytes(tflite_bytes)

    metadata = {
        "project": "SonicPulse",

        "model_name": "YAMNet Embedding Extractor",

        "model_source": MODEL_HANDLE,

        "format": "TensorFlow Lite",

        "model_file": OUTPUT_MODEL.name,

        "input": {
            "shape": [INPUT_SAMPLES],
            "sample_rate": SAMPLE_RATE,
            "duration_seconds": AUDIO_DURATION,
            "channels": 1,
            "dtype": "float32",
            "amplitude_range": [-1.0, 1.0]
        },

        "output": {
            "shape": [1, EMBEDDING_DIMENSION],
            "dtype": "float32",
            "embedding_dimension": EMBEDDING_DIMENSION,
            "aggregation": "Mean across YAMNet frame embeddings"
        },

        "verification": verification
    }

    # Save metadata inside this function.
    with OUTPUT_METADATA.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
            default=lambda value: (
                value.item()
                if isinstance(value, np.generic)
                else str(value)
            )
        )

    print("\n[SonicPulse] Feature model saved:")
    print(OUTPUT_MODEL.resolve())

    print("[SonicPulse] Metadata saved:")
    print(OUTPUT_METADATA.resolve())
    

 
with OUTPUT_METADATA.open(
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        metadata,
        file,
        indent=4,
        default=lambda value: (
            value.item()
            if isinstance(value, np.generic)
            else str(value)
        )
    )


    print("\n[SonicPulse] Feature model saved:")
    print(OUTPUT_MODEL.resolve())

    print("[SonicPulse] Metadata saved:")
    print(OUTPUT_METADATA.resolve())


def main():
    print("\n========== SONICPULSE YAMNET EXPORT ==========")

    # Step 1: Load pretrained YAMNet.
    yamnet_model = load_yamnet()

    # Step 2: Wrap the embedding output.
    feature_module = YAMNetEmbeddingModule(
        yamnet_model
    )

    # Step 3: Convert to standard TFLite.
    tflite_bytes = convert_model(
        feature_module
    )

    # Step 4: Create a real processed audio sample.
    audio = create_test_audio()

    # Step 5: Compare original and exported outputs.
    verification = verify_model(
        tflite_bytes,
        yamnet_model,
        audio
    )

    # Step 6: Save verified model.
    save_outputs(
        tflite_bytes,
        verification
    )

    print("\n========== EXPORT COMPLETE ==========")

    print(
        "[SonicPulse] Browser feature extractor "
        "passed Python parity verification."
    )


if __name__ == "__main__":
    main()
