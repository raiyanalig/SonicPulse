
"""
SonicPulse - ESC-50 Dataset Loader

Responsibilities:
- Read ESC-50 metadata.
- Validate dataset files and labels.
- Create training, validation and testing splits.
- Load and resample audio recordings.
- Provide class distribution summaries.

Default split:
    Training:   Folds 1, 2, 3
    Validation: Fold 4
    Testing:    Fold 5

Audio is loaded when requested rather than loading the
entire dataset into memory.
"""

from pathlib import Path
from typing import Iterator, Optional, Sequence
import warnings

import librosa
import numpy as np
import pandas as pd


class DatasetIntegrityError(Exception):
    """Raised when the ESC-50 dataset is incomplete or invalid."""


class ESC50Dataset:

    REQUIRED_COLUMNS = {
        "filename",
        "fold",
        "target",
        "category"
    }

    VALID_FOLDS = {1, 2, 3, 4, 5}
    EXPECTED_RECORDINGS = 2000
    EXPECTED_CLASSES = 50

    def __init__(
        self,
        dataset_dir: Optional[Path] = None,
        sample_rate: int = 16000,
        validate_files: bool = True
    ):
        if sample_rate <= 0:
            raise ValueError("Sample rate must be positive.")

        # Default dataset location:
        # SonicPulse/training/data/ESC-50/
        self.dataset_dir = (
            Path(dataset_dir)
            if dataset_dir
            else Path(__file__).resolve().parent
            / "data"
            / "ESC-50"
        )

        self.audio_dir = self.dataset_dir / "audio"
        self.metadata_path = (
            self.dataset_dir / "meta" / "esc50.csv"
        )

        self.sample_rate = sample_rate

        self._validate_dataset_structure()

        self.metadata = self._load_metadata(
            validate_files=validate_files
        )

        self.class_names = sorted(
            self.metadata["category"].unique().tolist()
        )

        self.num_classes = len(self.class_names)

        self.class_to_index = {
            category: index
            for index, category in enumerate(self.class_names)
        }

        print(
            f"[SonicPulse] ESC-50 loaded: "
            f"{len(self.metadata)} recordings, "
            f"{self.num_classes} classes."
        )

    def _validate_dataset_structure(self) -> None:
        """Check that required dataset folders exist."""

        if not self.dataset_dir.is_dir():
            raise DatasetIntegrityError(
                f"Dataset folder not found: {self.dataset_dir}"
            )

        if not self.audio_dir.is_dir():
            raise DatasetIntegrityError(
                f"Audio folder not found: {self.audio_dir}"
            )

        if not self.metadata_path.is_file():
            raise DatasetIntegrityError(
                f"Metadata CSV not found: {self.metadata_path}"
            )

    def _load_metadata(
        self,
        validate_files: bool = True
    ) -> pd.DataFrame:
        """Read and validate the ESC-50 metadata."""

        try:
            df = pd.read_csv(self.metadata_path)
        except Exception as exc:
            raise DatasetIntegrityError(
                f"Unable to read metadata CSV: {exc}"
            ) from exc

        missing_columns = self.REQUIRED_COLUMNS - set(df.columns)

        if missing_columns:
            raise DatasetIntegrityError(
                f"Missing metadata columns: {missing_columns}"
            )

        if df.empty:
            raise DatasetIntegrityError(
                "Dataset metadata is empty."
            )

        df = df.copy()

        # Convert and validate numerical columns.
        try:
            df["fold"] = pd.to_numeric(
                df["fold"], errors="raise"
            ).astype(int)

            df["target"] = pd.to_numeric(
                df["target"], errors="raise"
            ).astype(int)

        except (ValueError, TypeError) as exc:
            raise DatasetIntegrityError(
                "Fold and target columns must contain integers."
            ) from exc

        # Validate fold numbers.
        actual_folds = set(df["fold"].unique())

        if not actual_folds.issubset(self.VALID_FOLDS):
            raise DatasetIntegrityError(
                f"Invalid fold values: {actual_folds}"
            )

        # Validate filenames.
        if df["filename"].duplicated().any():
            raise DatasetIntegrityError(
                "Duplicate audio filenames found in metadata."
            )

        if df["filename"].isna().any():
            raise DatasetIntegrityError(
                "Missing filenames found in metadata."
            )

        df["filename"] = df["filename"].astype(str)

        # Make audio paths available in the dataframe.
        df["filepath"] = df["filename"].apply(
            lambda filename: str(self.audio_dir / filename)
        )

        if validate_files:
            missing_files = [
                filename
                for filename in df["filename"]
                if not (self.audio_dir / filename).is_file()
            ]

            if missing_files:
                examples = missing_files[:10]

                raise DatasetIntegrityError(
                    f"{len(missing_files)} audio files are missing. "
                    f"Examples: {examples}"
                )

        if len(df) != self.EXPECTED_RECORDINGS:
            warnings.warn(
                f"Expected {self.EXPECTED_RECORDINGS} recordings, "
                f"found {len(df)}.",
                stacklevel=2
            )

        class_count = df["category"].nunique()

        if class_count != self.EXPECTED_CLASSES:
            warnings.warn(
                f"Expected {self.EXPECTED_CLASSES} classes, "
                f"found {class_count}.",
                stacklevel=2
            )

        # Each class should correspond to one target number.
        mappings = df.groupby("target")["category"].nunique()

        if (mappings > 1).any():
            raise DatasetIntegrityError(
                "A target ID is associated with multiple categories."
            )

        # Each fold should contain balanced data in the full dataset.
        fold_counts = df["fold"].value_counts()

        if len(df) == self.EXPECTED_RECORDINGS:
            if not all(fold_counts.get(fold, 0) == 400
                       for fold in self.VALID_FOLDS):
                warnings.warn(
                    "The fold distribution differs from the "
                    "standard ESC-50 distribution.",
                    stacklevel=2
                )

        return df.reset_index(drop=True)

    def get_splits(
        self,
        train_folds: Sequence[int] = (1, 2, 3),
        validation_folds: Sequence[int] = (4,),
        test_folds: Sequence[int] = (5,)
    ):
        """
        Return training, validation and test dataframes.

        Folds must be disjoint and collectively cover 1 through 5.
        """

        train_set = set(train_folds)
        validation_set = set(validation_folds)
        test_set = set(test_folds)

        if (
            train_set & validation_set
            or train_set & test_set
            or validation_set & test_set
        ):
            raise ValueError(
                "Training, validation and test folds "
                "must not overlap."
            )

        combined = train_set | validation_set | test_set

        if combined != self.VALID_FOLDS:
            raise ValueError(
                "Splits must collectively use ESC-50 folds 1 through 5."
            )

        if (
            not train_set
            or not validation_set
            or not test_set
        ):
            raise ValueError(
                "Training, validation and test sets cannot be empty."
            )

        train_df = self.metadata[
            self.metadata["fold"].isin(train_set)
        ].copy()

        validation_df = self.metadata[
            self.metadata["fold"].isin(validation_set)
        ].copy()

        test_df = self.metadata[
            self.metadata["fold"].isin(test_set)
        ].copy()

        return (
            train_df.reset_index(drop=True),
            validation_df.reset_index(drop=True),
            test_df.reset_index(drop=True)
        )

    def load_audio(
        self,
        filename: str,
        sample_rate: Optional[int] = None
    ):
        """
        Load one audio recording.

        Returns:
            samples: Mono Float32Array-compatible NumPy array.
            sample_rate: Actual output sample rate.
        """

        if not filename or Path(filename).name != filename:
            raise ValueError("Invalid audio filename.")

        audio_path = self.audio_dir / filename

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Audio recording not found: {audio_path}"
            )

        target_rate = sample_rate or self.sample_rate

        if target_rate <= 0:
            raise ValueError("Sample rate must be positive.")

        samples, actual_rate = librosa.load(
            audio_path,
            sr=target_rate,
            mono=True,
            dtype=np.float32
        )

        if samples.size == 0:
            raise DatasetIntegrityError(
                f"Empty audio recording: {filename}"
            )

        if not np.isfinite(samples).all():
            raise DatasetIntegrityError(
                f"Invalid numerical audio values: {filename}"
            )

        return samples, actual_rate

    def iter_audio(
        self,
        dataframe: pd.DataFrame,
        sample_rate: Optional[int] = None
    ) -> Iterator[dict]:
        """
        Load recordings one at a time.

        This prevents the complete audio dataset from
        being stored in RAM.
        """

        required = {
            "filename",
            "target",
            "category",
            "fold"
        }

        if not required.issubset(dataframe.columns):
            raise ValueError(
                "Provided dataframe has missing metadata columns."
            )

        for row in dataframe.itertuples(index=False):

            samples, actual_rate = self.load_audio(
                row.filename,
                sample_rate
            )

            yield {
                "audio": samples,
                "sample_rate": actual_rate,
                "filename": row.filename,
                "target": int(row.target),
                "category": row.category,
                "fold": int(row.fold)
            }

    def get_summary(self) -> pd.DataFrame:
        """Return recordings per sound category."""

        summary = (
            self.metadata
            .groupby("category")
            .agg(
                recordings=("filename", "count"),
                target=("target", "first")
            )
            .reset_index()
            .sort_values("category")
            .reset_index(drop=True)
        )

        return summary

    def print_summary(self) -> None:
        """Print a readable dataset summary."""

        print("\n========== ESC-50 DATASET ==========")

        print("Dataset location:", self.dataset_dir)
        print("Total recordings:", len(self.metadata))
        print("Number of classes:", self.num_classes)
        print("Sample rate:", self.sample_rate)

        print("\nClass distribution:")

        print(
            self.get_summary().to_string(index=False)
        )

        train, validation, test = self.get_splits()

        print("\n========== DATA SPLITS ==========")

        print("Training recordings:", len(train))
        print("Validation recordings:", len(validation))
        print("Testing recordings:", len(test))

        print("Training folds: 1, 2, 3")
        print("Validation fold: 4")
        print("Testing fold: 5")

        print("\nDataset verification completed.")


if __name__ == "__main__":

    dataset = ESC50Dataset()

    dataset.print_summary()

    # Test loading one recording.
    first_recording = dataset.metadata.iloc[0]

    samples, sample_rate = dataset.load_audio(
        first_recording["filename"]
    )

    print("\n========== AUDIO LOAD TEST ==========")
    print("Filename:", first_recording["filename"])
    print("Category:", first_recording["category"])
    print("Target:", first_recording["target"])
    print("Fold:", first_recording["fold"])
    print("Sample rate:", sample_rate)
    print("Audio samples:", len(samples))
    print("Duration:", round(len(samples) / sample_rate, 2), "seconds")
    print("Audio shape:", samples.shape)
    print("Audio dtype:", samples.dtype)
