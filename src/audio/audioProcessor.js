
/**
 * SonicPulse - Audio Processor
 *
 * Responsibilities:
 * - Convert multichannel audio into mono.
 * - Resample audio to the target sample rate.
 * - Divide audio into frames for YAMNet processing.
 *
 * This module prepares audio data. It does not perform
 * AI predictions or record audio by itself.
 */

export class AudioProcessor {
  constructor({
    targetSampleRate = 16000,
    frameDuration = 0.96,
    hopDuration = 0.48
  } = {}) {
    if (!Number.isFinite(targetSampleRate) || targetSampleRate <= 0) {
      throw new Error('Target sample rate must be a positive number.');
    }

    if (!Number.isFinite(frameDuration) || frameDuration <= 0) {
      throw new Error('Frame duration must be a positive number.');
    }

    if (!Number.isFinite(hopDuration) || hopDuration <= 0) {
      throw new Error('Hop duration must be a positive number.');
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
   * Convert multiple audio channels into one mono channel.
   *
   * @param {Float32Array[]} channels
   * @returns {Float32Array}
   */
  downmixToMono(channels) {
    if (!Array.isArray(channels) || channels.length === 0) {
      throw new Error('At least one audio channel is required.');
    }

    const channelLength = channels[0]?.length;

    if (!Number.isInteger(channelLength) || channelLength === 0) {
      throw new Error('Audio channels must contain audio samples.');
    }

    for (const channel of channels) {
      if (!(channel instanceof Float32Array)) {
        throw new TypeError('Each audio channel must be a Float32Array.');
      }

      if (channel.length !== channelLength) {
        throw new Error('All audio channels must have equal lengths.');
      }
    }

    if (channels.length === 1) {
      return new Float32Array(channels[0]);
    }

    const mono = new Float32Array(channelLength);
    const channelCount = channels.length;

    for (let sample = 0; sample < channelLength; sample++) {
      let total = 0;

      for (const channel of channels) {
        total += channel[sample];
      }

      mono[sample] = total / channelCount;
    }

    return mono;
  }

  /**
   * Resample audio using windowed-sinc interpolation.
   *
   * This applies low-pass filtering when downsampling
   * to help reduce aliasing.
   *
   * @param {Float32Array} input
   * @param {number} sourceSampleRate
   * @returns {Float32Array}
   */
  resample(input, sourceSampleRate) {
    if (!(input instanceof Float32Array)) {
      throw new TypeError('Input audio must be a Float32Array.');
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

    const outputLength = Math.ceil(
      input.length / ratio
    );

    const output = new Float32Array(outputLength);

    const radius = 16;

    // Reduce the cutoff frequency when downsampling.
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
        let sampleIndex = firstSample;
        sampleIndex <= lastSample;
        sampleIndex++
      ) {
        const distance = center - sampleIndex;
        const absoluteDistance = Math.abs(distance);

        if (absoluteDistance >= radius) {
          continue;
        }

        // Low-pass sinc filter.
        const scaledDistance = distance * cutoff;

        const sinc = scaledDistance === 0
          ? 1
          : Math.sin(Math.PI * scaledDistance) /
            (Math.PI * scaledDistance);

        // Hann-style window.
        const window = 0.5 + 0.5 * Math.cos(
          Math.PI * distance / radius
        );

        const weight = cutoff * sinc * window;

        weightedTotal += input[sampleIndex] * weight;
        weightTotal += weight;
      }

      output[i] = weightTotal !== 0
        ? weightedTotal / weightTotal
        : 0;
    }

    return output;
  }

  /**
   * Prepare channel data for the AI model.
   *
   * @param {Float32Array[]} channels
   * @param {number} sourceSampleRate
   * @returns {Float32Array}
   */
  prepareAudio(channels, sourceSampleRate) {
    const monoAudio = this.downmixToMono(channels);

    return this.resample(
      monoAudio,
      sourceSampleRate
    );
  }

  /**
   * Divide prepared audio into overlapping frames.
   *
   * Default frame duration: 0.96 seconds.
   * Default hop duration: 0.48 seconds.
   *
   * @param {Float32Array} samples
   * @param {{padFinalFrame?: boolean}} options
   * @returns {Float32Array[]}
   */
  createFrames(samples, { padFinalFrame = false } = {}) {
    if (!(samples instanceof Float32Array)) {
      throw new TypeError('Audio samples must be a Float32Array.');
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

    // Optionally pad the remaining audio with silence.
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
   * Return the current processing configuration.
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
