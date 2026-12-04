
/**
 * SonicPulse - YAMNet Model Loader
 *
 * Loads Google's pretrained YAMNet audio classifier
 * using MediaPipe Tasks Audio.
 *
 * Responsibilities:
 * - Initialize MediaPipe WebAssembly.
 * - Download and load the YAMNet model.
 * - Classify audio clips.
 * - Return ranked environmental sound predictions.
 * - Release model resources safely.
 *
 * Audio inference runs locally in the browser.
 */

import {
  AudioClassifier,
  FilesetResolver
} from '@mediapipe/tasks-audio';

// Official MediaPipe YAMNet model.
const YAMNET_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/latest/yamnet.tflite';

// MediaPipe WebAssembly files.
const MEDIAPIPE_WASM_URL =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-audio@latest/wasm';

export class YamnetLoader {
  constructor({
    modelUrl = YAMNET_MODEL_URL,
    wasmUrl = MEDIAPIPE_WASM_URL,
    maxResults = 5,
    scoreThreshold = 0
  } = {}) {
    if (!modelUrl || !wasmUrl) {
      throw new Error('Model and WASM URLs are required.');
    }

    if (!Number.isInteger(maxResults) || maxResults < 1) {
      throw new Error('maxResults must be a positive integer.');
    }

    if (
      !Number.isFinite(scoreThreshold) ||
      scoreThreshold < 0 ||
      scoreThreshold > 1
    ) {
      throw new Error(
        'Score threshold must be between 0 and 1.'
      );
    }

    this.modelUrl = modelUrl;
    this.wasmUrl = wasmUrl;
    this.maxResults = maxResults;
    this.scoreThreshold = scoreThreshold;

    this.classifier = null;
    this.loadingPromise = null;
  }

  /**
   * Check whether the YAMNet model is loaded.
   */
  get isLoaded() {
    return this.classifier !== null;
  }

  /**
   * Initialize MediaPipe and load YAMNet.
   *
   * Repeated calls reuse the same classifier.
   */
  async load() {
    if (this.classifier) {
      return this;
    }

    if (this.loadingPromise) {
      return this.loadingPromise;
    }

    this.loadingPromise = this.initializeModel();

    try {
      await this.loadingPromise;
      return this;
    } catch (error) {
      this.loadingPromise = null;

      throw new Error(
        `Unable to load YAMNet: ${error.message}`,
        { cause: error }
      );
    }
  }

  /**
   * Internal model initialization.
   */
  async initializeModel() {
    try {
      // Initialize MediaPipe's WebAssembly runtime.
      const audioFileset =
        await FilesetResolver.forAudioTasks(this.wasmUrl);

      // Create the YAMNet audio classifier.
      const classifier =
        await AudioClassifier.createFromOptions(
          audioFileset,
          {
            baseOptions: {
              modelAssetPath: this.modelUrl
            },

            maxResults: this.maxResults,

            scoreThreshold: this.scoreThreshold,

            displayNamesLocale: 'en'
          }
        );

      this.classifier = classifier;

      console.info(
        '[SonicPulse] YAMNet model loaded successfully.'
      );

    } catch (error) {
      this.classifier = null;
      throw error;
    }
  }

  /**
   * Classify a mono audio clip.
   *
   * @param {Float32Array} audioSamples
   * @param {number} sampleRate
   * @returns {Array}
   */
  classify(audioSamples, sampleRate = 16000) {
    if (!this.classifier) {
      throw new Error(
        'YAMNet has not been loaded. Call load() first.'
      );
    }

    if (!(audioSamples instanceof Float32Array)) {
      throw new TypeError(
        'Audio input must be a Float32Array.'
      );
    }

    if (audioSamples.length === 0) {
      throw new Error('Audio input is empty.');
    }

    if (!Number.isFinite(sampleRate) || sampleRate <= 0) {
      throw new Error('Invalid audio sample rate.');
    }

    // Run audio classification.
    const results = this.classifier.classify(
      audioSamples,
      sampleRate
    );

    return results;
  }

  /**
   * Return simplified top predictions.
   */
  getTopPredictions(results) {
    if (!Array.isArray(results) || results.length === 0) {
      return [];
    }

    const predictions = [];

    for (const result of results) {
      const classifications = result.classifications || [];

      for (const classification of classifications) {
        const categories = classification.categories || [];

        for (const category of categories) {
          predictions.push({
            name:
              category.displayName ||
              category.categoryName ||
              'Unknown sound',

            categoryName:
              category.categoryName || 'unknown',

            score: category.score ?? 0,

            index: category.index ?? -1
          });
        }
      }
    }

    predictions.sort((a, b) => b.score - a.score);

    return predictions.slice(0, this.maxResults);
  }

  /**
   * Release MediaPipe and model resources.
   */
  close() {
    if (this.classifier) {
      this.classifier.close();
      this.classifier = null;
    }

    this.loadingPromise = null;

    console.info(
      '[SonicPulse] YAMNet resources released.'
    );
  }
}
