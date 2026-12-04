
/**
 * SonicPulse - Audio Processor
 *
 * Prepares microphone audio for the MediaPipe YAMNet model.
 *
 * Model input:
 * - Mono audio
 * - 16,000 Hz sample rate
 * - 15,600 samples per frame
 * - 0.975-second frame duration
 */

export class AudioProcessor {
  constructor({
    targetSampleRate = 16000,
    frameDuration = 0.975,
    hopDuration = 0.4875
  } = {}) {
    if (!Number.isFinite(targetSampleRate) || targetSampleRate <= 0) {
      throw new Error('Target sample rate must be positive.');
    }

    if (!Number.isFinite(frameDuration) || frameDuration <= 0) {
      throw new Error('Frame duration must be positive.');
    }

    if (!Number.isFinite(hopDuration) || hopDuration <= 0) {
      throw new Error('Hop duration must be positive.');
    }

    if (hopDuration > frameDuration) {
      throw new Error('Hop duration cannot exceed frame duration.');
    }

    this.targetSampleRate = targetSampleRate;
    this.frameDuration = frameDuration;
    this.hopDuration = hopDuration;

    this.frameLength = Math.round(
      targetSampleRate * frameDuration
    );

    this.hopLength = Math.round(
      targetSampleRate * hopDuration
    );
  }

  /**
   * Convert multiple audio channels into mono.
   */
  downmixToMono(channels) {
    if (!Array.isArray(channels) || channels.length === 0) {
      throw new Error('At least one audio channel is required.');
    }

    for (const channel of channels) {
      if (!(channel instanceof Float32Array)) {
        throw new TypeError(
          'Each audio channel must be a Float32Array.'
        );
      }
    }

    const channelLength = channels[0].length;

    if (channelLength === 0) {
      throw new Error('Audio channels cannot be empty.');
    }

    for (const channel of channels) {
      if (channel.length !== channelLength) {
        throw new Error('Audio channels must have equal lengths.');
      }
    }

    if (channels.length === 1) {
      return new Float32Array(channels[0]);
    }

    const mono = new Float32Array(channelLength);

    for (let i = 0; i < channelLength; i++) {
      let total = 0;

      for (const channel of channels) {
        total += channel[i];
      }

      mono[i] = total / channels.length;
    }

    return mono;
  }

  /**
   * Resample audio using windowed-sinc interpolation.
   */
  resample(input, sourceSampleRate) {
    if (!(input instanceof Float32Array)) {
      throw new TypeError(
        'Input audio must be a Float32Array.'
      );
    }

    if (!Number.isFinite(sourceSampleRate) || sourceSampleRate <= 0) {
      throw new Error('Source sample rate must be positive.');
    }

    if (input.length === 0) {
      return new Float32Array(0);
    }

    if (sourceSampleRate === this.targetSampleRate) {
      return new Float32Array(input);
    }

    const ratio = sourceSampleRate / this.targetSampleRate;

    const outputLength = Math.ceil(input.length / ratio);

    const output = new Float32Array(outputLength);

    const radius = 16;

    const cutoff = Math.min(
      1,
      this.targetSampleRate / sourceSampleRate
    ) * 0.94;

    for (let i = 0; i < outputLength; i++) {
      const center = i * ratio;

      const firstSample = Math.max(
        0,
        Math.floor(center) - radius + 1
      );

      const lastSample = Math.min(
        input.length - 1,
        Math.floor(center) + radius
      );

      let weightedTotal = 0;
      let weightTotal = 0;

      for (
        let j = firstSample;
        j <= lastSample;
        j++
      ) {
        const distance = center - j;

        if (Math.abs(distance) >= radius) {
          continue;
        }

        const scaledDistance = distance * cutoff;

        const sinc = scaledDistance === 0
          ? 1
          : Math.sin(Math.PI * scaledDistance) /
            (Math.PI * scaledDistance);

        const window = 0.5 + 0.5 * Math.cos(
          Math.PI * distance / radius
        );

        const weight = cutoff * sinc * window;

        weightedTotal += input[j] * weight;
        weightTotal += weight;
      }

      output[i] = weightTotal !== 0
        ? weightedTotal / weightTotal
        : 0;
    }

    return output;
  }

  /**
   * Convert channel audio into model-ready mono audio.
   */
  prepareAudio(channels, sourceSampleRate) {
    const monoAudio = this.downmixToMono(channels);

    return this.resample(monoAudio, sourceSampleRate);
  }

  /**
   * Divide audio into overlapping YAMNet frames.
   */
  createFrames(samples, { padFinalFrame = false } = {}) {
    if (!(samples instanceof Float32Array)) {
      throw new TypeError(
        'Audio samples must be a Float32Array.'
      );
    }

    if (samples.length === 0) {
      return [];
    }

    const frames = [];

    let start = 0;

    while (start + this.frameLength <= samples.length) {
      frames.push(
        samples.slice(start, start + this.frameLength)
      );

      start += this.hopLength;
    }

    if (padFinalFrame && start < samples.length) {
      const remaining = samples.subarray(start);

      const paddedFrame = new Float32Array(
        this.frameLength
      );

      paddedFrame.set(
        remaining.subarray(0, this.frameLength)
      );

      frames.push(paddedFrame);
    }

    return frames;
  }

  /**
   * Get the audio-processing configuration.
   */
  getConfiguration() {
    return {
      targetSampleRate: this.targetSampleRate,
      frameDuration: this.frameDuration,
      hopDuration: this.hopDuration,
      frameLength: this.frameLength,
      hopLength: this.hopLength
    };
  }
}
