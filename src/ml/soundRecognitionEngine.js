
/**
 * SonicPulse - Sound Recognition Engine
 *
 * Connects:
 * - Pretrained YAMNet neural network
 * - Temporal sound detection
 * - Application-level sound classification
 *
 * Processing pipeline:
 * Audio frame -> YAMNet -> Temporal detection -> Sound event
 */

import { YamnetLoader } from './yamnetLoader.js';
import { SoundClassifier } from './soundClassifier.js';
import { TemporalSoundDetector } from './temporalSoundDetector.js';

export class SoundRecognitionEngine {
  constructor({
    onStateChange = () => {},
    onResult = () => {},
    onError = () => {},
    maxResults = 5,
    scoreThreshold = 0,
    temporalWindowSize = 5,
    minOccurrences = 3,
    minAverageScore = 0.35
  } = {}) {
    this.onStateChange = onStateChange;
    this.onResult = onResult;
    this.onError = onError;

    // Pretrained neural network.
    this.yamnet = new YamnetLoader({
      maxResults,
      scoreThreshold
    });

    // Application-level sound classification.
    this.soundClassifier = new SoundClassifier({
      minScore: 0.10,
      maxResults
    });

    // Temporal prediction smoothing.
    this.temporalDetector = new TemporalSoundDetector({
      windowSize: temporalWindowSize,
      minOccurrences,
      minAverageScore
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
        '[SonicPulse AI] Recognition engine ready.'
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
   * Recognize sounds from one prepared audio frame.
   *
   * Expected model input:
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

    if (
      !audioFrame ||
      !(audioFrame.samples instanceof Float32Array)
    ) {
      throw new TypeError(
        'A valid audio frame with Float32Array samples is required.'
      );
    }

    if (audioFrame.sampleRate !== 16000) {
      throw new Error(
        'YAMNet requires a 16,000 Hz sample rate.'
      );
    }

    if (audioFrame.samples.length !== 15600) {
      throw new Error(
        'YAMNet requires exactly 15,600 samples per frame.'
      );
    }

    this.isProcessing = true;

    try {
      // STEP 1: Run pretrained YAMNet inference.
      const rawResults = this.yamnet.classify(
        audioFrame.samples,
        audioFrame.sampleRate
      );

      // STEP 2: Extract the model predictions.
      const predictions =
        this.yamnet.getTopPredictions(rawResults);

      // STEP 3: Smooth predictions across multiple frames.
      const temporalResult =
        this.temporalDetector.process(predictions);

      // STEP 4: Keep only temporally confirmed predictions.
      const confirmedPredictions =
        temporalResult.confirmed.map((item) => ({
          name: item.name,
          score: item.weightedScore
        }));

      // STEP 5: Convert confirmed predictions into events.
      const events =
        this.soundClassifier.processPredictions(
          confirmedPredictions
        );

      // STEP 6: Find the highest-priority event.
      const primaryEvent =
        this.soundClassifier.getHighestPriorityEvent(
          events
        );

      this.totalFramesProcessed++;

      const result = {
        frameSequence: audioFrame.sequence ?? null,

        audioTimestamp: audioFrame.startTime ?? null,

        processedAt: Date.now(),

        // Original YAMNet predictions.
        predictions,

        // Predictions after temporal analysis.
        temporalCandidates: temporalResult.candidates,

        confirmedSounds: temporalResult.confirmed,

        // Classified SonicPulse events.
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
   * Reset temporal history.
   *
   * Call when a new monitoring session begins.
   */
  resetHistory() {
    this.temporalDetector.reset();
  }

  /**
   * Update application alert thresholds.
   */
  setAlertThreshold(priority, threshold) {
    this.soundClassifier.setAlertThreshold(
      priority,
      threshold
    );
  }

  /**
   * Return recognition engine status.
   */
  getStatus() {
    return {
      isReady: this.isReady,
      isLoading: this.isLoading,
      isProcessing: this.isProcessing,
      totalFramesProcessed: this.totalFramesProcessed,
      temporalStatus: this.temporalDetector.getStatus()
    };
  }

  /**
   * Release all model resources.
   */
  close() {
    this.yamnet.close();

    this.temporalDetector.reset();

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
