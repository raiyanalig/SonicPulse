
"""
SonicPulse - YAMNet Feature Extraction

Extracts 1,024-dimensional embeddings from ESC-50
environmental sound recordings using pretrained YAMNet.

Workflow:
1. Load ESC-50 metadata.
2. Load the pretrained YAMNet model.
3. Prepare audio as mono 16 kHz float32.
4. Extract frame-level YAMNet embeddings.
5. Average embeddings to create one vector per recording.
6. Save features, labels and fold information.

The pretrained YAMNet weights are not trained here.
Our own neural-network classifier will be trained later.
"""

# Must be set before importing TensorFlow.
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from tqdm import tqdm

from dataset_loader import ESC50Dataset
from audio_preprocessing import AudioPreprocessor


YAMNET_MODEL_HANDLE = "https://tfhub.dev/google/yamnet/1"

TARGET_SAMPLE_RATE = 16000
AUDIO_DURATION = 5.0
EMBEDDING_DIMENSION = 1024


class YAMNetFeatureExtractor:
    """Extract recording-level features using YAMNet."""

    def __init__(
        self,
        dataset=None,
        model_handle=YAMNET_MODEL_HANDLE,
        sample_rate=TARGET_SAMPLE_RATE
    ):
        self.dataset = dataset or ESC50Dataset(
            sample_rate=sample_rate
        )

        self.model_handle = model_handle
        self.sample_rate = sample_rate

        self.preprocessor = AudioPreprocessor(
            target_sample_rate=sample_rate,
            duration=AUDIO_DURATION
        )

        self.model = None

    def load_model(self):
        """Load the pretrained YAMNet TensorFlow Hub model."""

        if self.model is not None:
            return self.model

        print("\n[SonicPulse] Loading pretrained YAMNet...")

        try:
            self.model = hub.load(self.model_handle)

        except Exception as exc:
            raise RuntimeError(
                "Unable to load YAMNet from TensorFlow Hub. "
                "Check your internet connection and TensorFlow Hub installation."
            ) from exc

        print("[SonicPulse] YAMNet loaded successfully.")

        return self.model

    def extract_embedding(self, audio):
        """
        Extract a single 1,024-dimensional embedding
        from one five-second audio recording.

        YAMNet internally creates overlapping audio frames.
        We use mean pooling across their embeddings.
        """

        if self.model is None:
            raise RuntimeError(
                "Load the YAMNet model before extracting features."
            )

        if not isinstance(audio, np.ndarray):
            raise TypeError("Audio must be a NumPy array.")

        if audio.ndim != 1:
            raise ValueError("Audio must be mono.")

        if audio.size != 80000:
            raise ValueError(
                "Expected exactly 80,000 samples at 16 kHz."
            )

        if not np.isfinite(audio).all():
            raise ValueError("Audio contains invalid values.")

        if np.max(np.abs(audio)) > 1.0:
            raise ValueError(
                "Audio must be normalized to the range [-1, 1]."
            )

        waveform = tf.convert_to_tensor(
            audio,
            dtype=tf.float32
        )

        # Run the pretrained neural network.
        scores, embeddings, spectrogram = self.model(waveform)

        # Convert tensors to NumPy arrays.
        embedding_array = embeddings.numpy()

        if embedding_array.ndim != 2:
            raise RuntimeError(
                f"Unexpected embedding shape: {embedding_array.shape}"
            )

        if embedding_array.shape[1] != EMBEDDING_DIMENSION:
            raise RuntimeError(
                "Unexpected YAMNet embedding dimension: "
                f"{embedding_array.shape[1]}"
            )

        if embedding_array.shape[0] == 0:
            raise RuntimeError(
                "YAMNet returned no audio embeddings."
            )

        if not np.isfinite(embedding_array).all():
            raise RuntimeError(
                "YAMNet produced invalid embedding values."
            )

        # Convert multiple frame embeddings into one
        # recording-level feature vector.
        recording_embedding = np.mean(
            embedding_array,
            axis=0
        )

        return (
            recording_embedding.astype(np.float32),
            embedding_array.shape[0]
        )

    def get_class_names(self):
        """Return class names ordered by ESC-50 target IDs."""

        mapping = (
            self.dataset.metadata[
                ["target", "category"]
            ]
            .drop_duplicates()
            .sort_values("target")
        )

        if mapping["target"].duplicated().any():
            raise ValueError(
                "Target IDs must map to unique sound categories."
            )

        targets = mapping["target"].to_numpy()

        expected_targets = np.arange(len(mapping))

        if not np.array_equal(targets, expected_targets):
            raise ValueError(
                "ESC-50 target IDs must be consecutive starting at zero."
            )

        return mapping["category"].to_numpy(dtype=str)

    def extract_dataset(
        self,
        output_path=None,
        limit=None
    ):
        """
        Extract embeddings from the dataset.

        Args:
            output_path: Destination NPZ file.
            limit: Optional number of recordings for testing.

        Returns:
            Dictionary containing extracted features and labels.
        """

        self.load_model()

        metadata = self.dataset.metadata.copy()

        if limit is not None:
            if not isinstance(limit, int) or limit <= 0:
                raise ValueError(
                    "Limit must be a positive integer."
                )

            metadata = metadata.head(limit).copy()

        if metadata.empty:
            raise ValueError("No recordings available.")

        class_names = self.get_class_names()

        features = []
        labels = []
        folds = []
        filenames = []
        categories = []
        frame_counts = []

        print(
            f"\n[SonicPulse] Extracting features "
            f"from {len(metadata)} recordings..."
        )

        progress = tqdm(
            metadata.itertuples(index=False),
            total=len(metadata),
            desc="YAMNet extraction"
        )

        for row in progress:

            try:
                # Load audio at 16 kHz.
                audio, sample_rate = self.dataset.load_audio(
                    row.filename,
                    sample_rate=self.sample_rate
                )

                # Apply consistent preprocessing.
                prepared_audio = self.preprocessor.preprocess(
                    audio,
                    sample_rate
                )

                # Extract the recording-level embedding.
                embedding, number_of_frames = (
                    self.extract_embedding(prepared_audio)
                )

                features.append(embedding)

                labels.append(int(row.target))
                folds.append(int(row.fold))
                filenames.append(row.filename)
                categories.append(row.category)
                frame_counts.append(number_of_frames)

            except Exception as exc:
                raise RuntimeError(
                    f"Feature extraction failed for "
                    f"{row.filename}: {exc}"
                ) from exc

        # Convert accumulated features into arrays.
        X = np.asarray(features, dtype=np.float32)

        y = np.asarray(labels, dtype=np.int64)

        fold_array = np.asarray(
            folds,
            dtype=np.int64
        )

        filename_array = np.asarray(
            filenames,
            dtype=str
        )

        category_array = np.asarray(
            categories,
            dtype=str
        )

        frame_array = np.asarray(
            frame_counts,
            dtype=np.int32
        )

        if X.shape != (len(metadata), EMBEDDING_DIMENSION):
            raise RuntimeError(
                f"Unexpected final feature shape: {X.shape}"
            )

        if not np.isfinite(X).all():
            raise RuntimeError(
                "Extracted dataset contains invalid features."
            )

        results = {
            "X": X,
            "y": y,
            "folds": fold_array,
            "filenames": filename_array,
            "categories": category_array,
            "frame_counts": frame_array,
            "class_names": class_names
        }

        # Save features and metadata.
        if output_path is None:
            output_path = (
                Path(__file__).resolve().parent
                / "data"
                / "processed"
                / (
                    "yamnet_embeddings_test.npz"
                    if limit is not None
                    else "yamnet_embeddings.npz"
                )
            )
        else:
            output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        np.savez_compressed(
            output_path,
            X=X,
            y=y,
            folds=fold_array,
            filenames=filename_array,
            categories=category_array,
            frame_counts=frame_array,
            class_names=class_names,
            model_handle=np.asarray(self.model_handle),
            sample_rate=np.asarray(self.sample_rate),
            embedding_dimension=np.asarray(
                EMBEDDING_DIMENSION
            ),
            aggregation_method=np.asarray("mean")
        )

        print("\n========== EXTRACTION COMPLETE ==========")

        print("Recordings processed:", len(X))
        print("Feature shape:", X.shape)
        print("Label shape:", y.shape)
        print("Embedding dimension:", X.shape[1])
        print(
            "Average YAMNet frames per recording:",
            round(float(frame_array.mean()), 2)
        )

        print("Output file:", output_path.resolve())

        print("\n[SonicPulse] Features saved successfully.")

        return results


def main():
    parser = argparse.ArgumentParser(
        description="Extract ESC-50 YAMNet embeddings."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of recordings for a small test."
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output NPZ file path."
    )

    args = parser.parse_args()

    extractor = YAMNetFeatureExtractor()

    results = extractor.extract_dataset(
        output_path=args.output,
        limit=args.limit
    )

    print("\nFinal feature matrix:", results["X"].shape)
    print("Final label vector:", results["y"].shape)


if __name__ == "__main__":
    main()
