
/**
 * SonicPulse - Sound Recognition Engine
 *
 * Connects:
 * - Pretrained YAMNet neural network
 * - Sound classification logic
 * - Environmental sound event generation
 *
 * This module performs actual neural-network inference.
 * Audio processing stays in the browser.
 */

import { YamnetLoader } from './yamnetLoader.js';
import { SoundClassifier } from './soundClassifier.js';

export class SoundRecognitionEngine {
  constructor({
    onStateChange = () => {},
    onResult = () => {},
    onError = () => {},
    maxResults = 5,
    scoreThreshold = 0
  } = {}) {
    this.onStateChange = onStateChange;
    this.onResult = onResult;
    this.onError = onError;

    this.yamnet = new YamnetLoader({
      maxResults,
      scoreThreshold
    });

    this.soundClassifier = new SoundClassifier({
      minScore: 0.10,
      maxResults
    });

    this.isLoading = false;
    this.isReady = false;
    this.isProcessing = false;

    this.totalFramesProcessed = 0;
  }

  /**
   * Load the pretrained YAMNet model.
   */
  async load() {
    if (this.isReady) {
      return true;
    }

    if (this.isLoading) {
      throw new Error(
        'YAMNet model loading is already in progress.'
      );
    }

    this.isLoading = true;

    this.onStateChange({
      state: 'loading',
      message: 'Loading YAMNet neural network...'
    });

    try {
      await this.yamnet.load();

      this.isReady = true;

      this.onStateChange({
        state: 'ready',
        message: 'YAMNet model is ready.'
      });

      console.info(
        '[SonicPulse AI] YAMNet inference engine ready.'
      );

      return true;

    } catch (error) {
      this.isReady = false;

      this.onStateChange({
        state: 'error',
        message: error.message
      });

      this.onError(error);

      throw error;

    } finally {
      this.isLoading = false;
    }
  }

  /**
   * Run YAMNet inference on one prepared audio frame.
   *
   * Expected frame:
   * - Float32Array
   * - 16,000 Hz
   * - 15,600 samples
   */
  recognize(audioFrame) {
    if (!this.isReady) {
      throw new Error(
        'YAMNet is not ready. Call load() first.'
      );
    }

    if (this.isProcessing) {
      throw new Error(
        'Another recognition request is in progress.'
      );
    }

    if (!audioFrame || !(audioFrame.samples instanceof Float32Array)) {
      throw new TypeError(
        'A valid audio frame with Float32Array samples is required.'
      );
    }

    if (audioFrame.sampleRate !== 16000) {
      throw new Error(
        'YAMNet audio input must use a 16,000 Hz sample rate.'
      );
    }

    if (audioFrame.samples.length !== 15600) {
      throw new Error(
        'YAMNet audio frames must contain exactly 15,600 samples.'
      );
    }

    this.isProcessing = true;

    try {
      // Step 1: Run neural-network inference.
      const rawResults = this.yamnet.classify(
        audioFrame.samples,
        audioFrame.sampleRate
      );

      // Step 2: Extract ranked model predictions.
      const predictions =
        this.yamnet.getTopPredictions(rawResults);

      // Step 3: Convert predictions into SonicPulse events.
      const events =
        this.soundClassifier.processPredictions(predictions);

      // Step 4: Identify the most important event.
      const primaryEvent =
        this.soundClassifier.getHighestPriorityEvent(events);

      this.totalFramesProcessed++;

      const result = {
        frameSequence: audioFrame.sequence ?? null,

        audioTimestamp: audioFrame.startTime ?? null,

        processedAt: Date.now(),

        predictions,

        events,

        primaryEvent,

        totalFramesProcessed: this.totalFramesProcessed
      };

      this.onResult(result);

      return result;

    } catch (error) {
      this.onError(error);
      throw error;

    } finally {
      this.isProcessing = false;
    }
  }

  /**
   * Update application-level alert thresholds.
   */
  setAlertThreshold(priority, threshold) {
    this.soundClassifier.setAlertThreshold(
      priority,
      threshold
    );
  }

  /**
   * Return engine status.
   */
  getStatus() {
    return {
      isReady: this.isReady,
      isLoading: this.isLoading,
      isProcessing: this.isProcessing,
      totalFramesProcessed: this.totalFramesProcessed
    };
  }

  /**
   * Release YAMNet model resources.
   */
  close() {
    this.yamnet.close();

    this.isReady = false;
    this.isLoading = false;
    this.isProcessing = false;

    this.totalFramesProcessed = 0;

    this.onStateChange({
      state: 'closed',
      message: 'YAMNet resources released.'
    });
  }
}
