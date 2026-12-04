
/**
 * SonicPulse - Audio Session
 *
 * Coordinates:
 * - Microphone capture
 * - AudioWorklet streaming
 * - Audio visualization
 * - Audio preprocessing
 * - YAMNet-compatible audio frame generation
 *
 * Audio remains inside the browser.
 */

import { AudioCapture } from './audioCapture.js';
import { AudioVisualizer } from './audioVisualizer.js';
import { AudioProcessor } from './audioProcessor.js';
import { AudioWorkletManager } from './audioWorkletManager.js';

export class AudioSession {
  constructor({
    onStateChange = () => {},
    onAudioFrame = () => {},
    onAudioLevel = () => {},
    onError = () => {},
    chunkSize = 4096
  } = {}) {
    this.onStateChange = onStateChange;
    this.onAudioFrame = onAudioFrame;
    this.onAudioLevel = onAudioLevel;
    this.onError = onError;

    this.chunkSize = chunkSize;

    this.audioCapture = new AudioCapture({
      onStateChange: (details) => {
        this.onStateChange(details);
      }
    });

    // Correct YAMNet input configuration.
    this.audioProcessor = new AudioProcessor({
      targetSampleRate: 16000,
      frameDuration: 0.975,
      hopDuration: 0.4875
    });

    this.audioVisualizer = null;
    this.workletManager = null;

    this.rawBuffer = new Float32Array(0);

    this.sourceSampleRate = null;
    this.frameStartSample = 0;
    this.frameSequence = 0;

    this.isStarting = false;
    this.isStopping = false;
    this.isRunning = false;
  }

  /**
   * Start microphone capture and audio streaming.
   */
  async start() {
    if (this.isRunning) {
      return;
    }

    if (this.isStarting || this.isStopping) {
      throw new Error(
        'An audio session operation is already in progress.'
      );
    }

    this.isStarting = true;

    try {
      const audioNodes = await this.audioCapture.start();

      this.audioVisualizer = new AudioVisualizer(
        audioNodes.analyser
      );

      this.workletManager = new AudioWorkletManager({
        audioContext: audioNodes.audioContext,
        source: audioNodes.source,
        chunkSize: this.chunkSize,

        onAudioData: (audioData) => {
          this.handleAudioData(audioData);
        },

        onError: (error) => {
          this.handleError(error);
        }
      });

      await this.workletManager.start();

      this.isRunning = true;

      this.onStateChange({
        state: 'streaming',
        sampleRate: audioNodes.sampleRate,
        targetSampleRate: this.audioProcessor.targetSampleRate,
        frameLength: this.audioProcessor.frameLength,
        frameDuration: this.audioProcessor.frameDuration
      });

      return {
        sampleRate: audioNodes.sampleRate,
        targetSampleRate: this.audioProcessor.targetSampleRate,
        frameDuration: this.audioProcessor.frameDuration,
        hopDuration: this.audioProcessor.hopDuration,
        frameLength: this.audioProcessor.frameLength
      };

    } catch (error) {
      await this.cleanup();

      this.onStateChange({
        state: 'error',
        message: error.message
      });

      throw error;

    } finally {
      this.isStarting = false;
    }
  }

  /**
   * Receive audio chunks from the AudioWorklet.
   */
  handleAudioData({ channels, sampleRate }) {
    if (!this.isRunning && !this.workletManager?.isRunning) {
      return;
    }

    if (this.sourceSampleRate !== sampleRate) {
      this.sourceSampleRate = sampleRate;
      this.rawBuffer = new Float32Array(0);
      this.frameStartSample = 0;
    }

    const monoSamples =
      this.audioProcessor.downmixToMono(channels);

    const combined = new Float32Array(
      this.rawBuffer.length + monoSamples.length
    );

    combined.set(this.rawBuffer);
    combined.set(monoSamples, this.rawBuffer.length);

    this.rawBuffer = combined;

    if (this.audioVisualizer) {
      try {
        this.onAudioLevel({
          soundLevel: this.audioVisualizer.getSoundLevel(),
          peakLevel: this.audioVisualizer.getPeakLevel()
        });
      } catch (error) {
        this.onError(error);
      }
    }

    this.processAvailableFrames();
  }

  /**
   * Prepare complete overlapping audio frames.
   */
  processAvailableFrames() {
    if (!this.sourceSampleRate) {
      return;
    }

    const frameLength = Math.round(
      this.sourceSampleRate *
      this.audioProcessor.frameDuration
    );

    const hopLength = Math.round(
      this.sourceSampleRate *
      this.audioProcessor.hopDuration
    );

    while (this.rawBuffer.length >= frameLength) {
      const rawFrame = this.rawBuffer.slice(
        0,
        frameLength
      );

      const resampledAudio =
        this.audioProcessor.resample(
          rawFrame,
          this.sourceSampleRate
        );

      const modelFrame = new Float32Array(
        this.audioProcessor.frameLength
      );

      modelFrame.set(
        resampledAudio.subarray(
          0,
          this.audioProcessor.frameLength
        )
      );

      const frameInformation = {
        samples: modelFrame,
        sampleRate: this.audioProcessor.targetSampleRate,
        sourceSampleRate: this.sourceSampleRate,
        frameDuration: this.audioProcessor.frameDuration,
        sequence: this.frameSequence,
        startTime:
          this.frameStartSample / this.sourceSampleRate
      };

      this.frameSequence++;

      try {
        this.onAudioFrame(frameInformation);
      } catch (error) {
        this.onError(error);
      }

      this.rawBuffer = this.rawBuffer.slice(hopLength);

      this.frameStartSample += hopLength;
    }
  }

  /**
   * Handle AudioWorklet errors.
   */
  handleError(error) {
    const message =
      error?.message || 'An audio processing error occurred.';

    this.onError(error);

    void this.cleanup().finally(() => {
      this.onStateChange({
        state: 'error',
        message
      });
    });
  }

  /**
   * Release all audio resources.
   */
  async cleanup() {
    this.isRunning = false;

    if (this.workletManager) {
      try {
        this.workletManager.stop();
      } catch (error) {
        this.onError(error);
      }

      this.workletManager = null;
    }

    this.audioVisualizer = null;

    this.rawBuffer = new Float32Array(0);
    this.sourceSampleRate = null;
    this.frameStartSample = 0;
    this.frameSequence = 0;

    if (this.audioCapture.stream) {
      await this.audioCapture.stop();
    }
  }

  /**
   * Stop the audio session.
   */
  async stop() {
    if (this.isStopping) {
      return;
    }

    this.isStopping = true;

    try {
      await this.cleanup();

      this.onStateChange({
        state: 'idle'
      });
    } finally {
      this.isStopping = false;
    }
  }

  /**
   * Get current session status.
   */
  getStatus() {
    return {
      isRunning: this.isRunning,
      isStarting: this.isStarting,
      isStopping: this.isStopping,
      sampleRate: this.sourceSampleRate,
      frameSequence: this.frameSequence
    };
  }
}
