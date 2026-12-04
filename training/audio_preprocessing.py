
"""
SonicPulse - Audio Preprocessing

Prepares environmental audio recordings for
YAMNet feature extraction and deep-learning training.

Processing:
1. Validate incoming audio.
2. Convert multichannel audio into mono.
3. Resample to 16 kHz.
4. Replace invalid numerical values.
5. Crop or pad recordings to five seconds.
6. Return consistent float32 NumPy arrays.

Important:
Audio amplitude is not automatically peak-normalized.
This preserves the original relative recording levels.
"""

from typing import Sequence

import librosa
import numpy as np


class AudioPreprocessor:
    """Prepare audio recordings for YAMNet."""

    def __init__(
        self,
        target_sample_rate: int = 16000,
        duration: float = 5.0,
        crop_position: str = "center"
    ):
        if target_sample_rate <= 0:
            raise ValueError(
                "Target sample rate must be positive."
            )

        if duration <= 0:
            raise ValueError(
                "Audio duration must be positive."
            )

        if crop_position not in {"center", "start"}:
            raise ValueError(
                "crop_position must be 'center' or 'start'."
            )

        self.target_sample_rate = target_sample_rate
        self.duration = duration
        self.crop_position = crop_position

        self.target_samples = round(
            target_sample_rate * duration
        )

    def to_mono(self, audio: np.ndarray) -> np.ndarray:
        """
        Convert mono or multichannel audio to mono.

        Supports:
        - Shape (samples,)
        - Shape (channels, samples)
        - Shape (samples, channels)
        """

        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim == 1:
            mono = audio

        elif audio.ndim == 2:
            # Detect common channel-first and channel-last formats.
            if audio.shape[0] <= 8 and audio.shape[1] > 8:
                channels_first = audio
            elif audio.shape[1] <= 8 and audio.shape[0] > 8:
                channels_first = audio.T
            else:
                raise ValueError(
                    "Unable to determine audio channel layout."
                )

            if channels_first.shape[0] == 1:
                mono = channels_first[0]
            else:
                mono = librosa.to_mono(channels_first)

        else:
            raise ValueError(
                "Audio must be a one-dimensional or two-dimensional array."
            )

        if mono.size == 0:
            raise ValueError("Audio recording is empty.")

        return np.asarray(mono, dtype=np.float32)

    def clean_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Remove NaN and infinite values and clip
        samples to the expected audio range.
        """

        audio = np.nan_to_num(
            audio,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        audio = np.clip(audio, -1.0, 1.0)

        return audio.astype(np.float32)

    def resample(
        self,
        audio: np.ndarray,
        source_sample_rate: int
    ) -> np.ndarray:
        """Resample audio to the target sample rate."""

        if source_sample_rate <= 0:
            raise ValueError(
                "Source sample rate must be positive."
            )

        if source_sample_rate == self.target_sample_rate:
            return audio.astype(np.float32, copy=True)

        resampled = librosa.resample(
            y=audio,
            orig_sr=source_sample_rate,
            target_sr=self.target_sample_rate
        )

        return np.asarray(resampled, dtype=np.float32)

    def fix_duration(self, audio: np.ndarray) -> np.ndarray:
        """
        Make every recording exactly five seconds.

        Short recordings receive zero padding.
        Long recordings are cropped using the configured position.
        """

        current_samples = len(audio)

        if current_samples == self.target_samples:
            return audio.astype(np.float32, copy=True)

        if current_samples < self.target_samples:
            padding_length = (
                self.target_samples - current_samples
            )

            return np.pad(
                audio,
                (0, padding_length),
                mode="constant",
                constant_values=0
            ).astype(np.float32)

        if self.crop_position == "start":
            start = 0
        else:
            start = (
                current_samples - self.target_samples
            ) // 2

        end = start + self.target_samples

        return audio[start:end].astype(np.float32)

    def preprocess(
        self,
        audio: np.ndarray,
        source_sample_rate: int
    ) -> np.ndarray:
        """
        Complete audio preprocessing pipeline.

        Returns:
            Float32 NumPy array with exactly
            target_sample_rate * duration samples.
        """

        if not isinstance(source_sample_rate, (int, np.integer)):
            raise TypeError(
                "Source sample rate must be an integer."
            )

        if not isinstance(audio, np.ndarray):
            raise TypeError(
                "Audio input must be a NumPy array."
            )

        if audio.size == 0:
            raise ValueError("Audio input is empty.")

        # Step 1: Convert channels into mono.
        audio = self.to_mono(audio)

        # Step 2: Clean invalid values.
        audio = self.clean_audio(audio)

        # Step 3: Resample to 16 kHz.
        audio = self.resample(
            audio,
            int(source_sample_rate)
        )

        # Step 4: Clean values after resampling.
        audio = self.clean_audio(audio)

        # Step 5: Crop or pad to five seconds.
        audio = self.fix_duration(audio)

        # Final safety checks.
        if len(audio) != self.target_samples:
            raise RuntimeError(
                "Preprocessing produced an incorrect audio length."
            )

        if not np.isfinite(audio).all():
            raise RuntimeError(
                "Processed audio contains invalid values."
            )

        return np.asarray(audio, dtype=np.float32)

    def preprocess_batch(
        self,
        recordings: Sequence[tuple],
    ) -> np.ndarray:
        """
        Process multiple recordings.

        Each recording must be:
            (audio_array, source_sample_rate)

        Returns:
            Shape: (number_of_recordings, target_samples)
        """

        if len(recordings) == 0:
            raise ValueError(
                "The audio batch cannot be empty."
            )

        processed = []

        for audio, sample_rate in recordings:
            processed.append(
                self.preprocess(audio, sample_rate)
            )

        return np.stack(
            processed,
            axis=0
        ).astype(np.float32)

    def get_configuration(self) -> dict:
        """Return preprocessing configuration."""

        return {
            "sample_rate": self.target_sample_rate,
            "duration": self.duration,
            "target_samples": self.target_samples,
            "crop_position": self.crop_position,
            "dtype": "float32",
            "channels": 1
        }


if __name__ == "__main__":

    print("\n========== SONICPULSE AUDIO PREPROCESSING ==========")

    processor = AudioPreprocessor(
        target_sample_rate=16000,
        duration=5.0
    )

    # Create a test signal at 44.1 kHz.
    test_sample_rate = 44100

    time = np.arange(
        test_sample_rate * 5,
        dtype=np.float32
    ) / test_sample_rate

    test_audio = (
        0.5 * np.sin(2 * np.pi * 440 * time)
    ).astype(np.float32)

    # Process the test signal.
    processed_audio = processor.preprocess(
        test_audio,
        test_sample_rate
    )

    print("\nPreprocessing configuration:")

    for key, value in processor.get_configuration().items():
        print(f"{key}: {value}")

    print("\nTest audio results:")
    print("Original sample rate:", test_sample_rate)
    print("Original samples:", len(test_audio))
    print("Processed samples:", len(processed_audio))
    print("Processed shape:", processed_audio.shape)
    print("Processed dtype:", processed_audio.dtype)
    print("Minimum amplitude:", float(processed_audio.min()))
    print("Maximum amplitude:", float(processed_audio.max()))

    assert processed_audio.shape == (80000,)
    assert processed_audio.dtype == np.float32
    assert np.isfinite(processed_audio).all()

    print("\nSUCCESS: Audio preprocessing test passed.")
