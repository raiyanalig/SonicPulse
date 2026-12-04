
/**
 * SonicPulse - Temporal Sound Detector
 *
 * Smooths YAMNet predictions over consecutive audio frames.
 *
 * Responsibilities:
 * - Maintain a sliding prediction window.
 * - Track repeated sound predictions.
 * - Calculate temporally smoothed confidence.
 * - Confirm persistent sound predictions.
 * - Reduce unstable, one-frame detections.
 *
 * This module does not perform neural-network inference.
 */

export class TemporalSoundDetector {
  constructor({
    windowSize = 5,
    minOccurrences = 3,
    minAverageScore = 0.35
  } = {}) {
    if (!Number.isInteger(windowSize) || windowSize < 1) {
      throw new Error('Window size must be a positive integer.');
    }

    if (
      !Number.isInteger(minOccurrences) ||
      minOccurrences < 1 ||
      minOccurrences > windowSize
    ) {
      throw new Error(
        'Minimum occurrences must be between 1 and window size.'
      );
    }

    if (
      !Number.isFinite(minAverageScore) ||
      minAverageScore < 0 ||
      minAverageScore > 1
    ) {
      throw new Error(
        'Minimum average score must be between 0 and 1.'
      );
    }

    this.windowSize = windowSize;
    this.minOccurrences = minOccurrences;
    this.minAverageScore = minAverageScore;

    this.history = [];
    this.totalFramesProcessed = 0;
  }

  /**
   * Normalize a sound label for consistent comparison.
   */
  normalizeLabel(label) {
    return String(label || 'unknown')
      .toLowerCase()
      .trim()
      .replace(/\s+/g, ' ');
  }

  /**
   * Validate and clean predictions from YAMNet.
   */
  preparePredictions(predictions) {
    if (!Array.isArray(predictions)) {
      throw new TypeError(
        'Predictions must be provided as an array.'
      );
    }

    const framePredictions = new Map();

    for (const prediction of predictions) {
      const label =
        prediction.name ||
        prediction.categoryName ||
        'Unknown sound';

      const score = Number(prediction.score);

      if (
        !Number.isFinite(score) ||
        score < 0 ||
        score > 1
      ) {
        continue;
      }

      const key = this.normalizeLabel(label);

      const existing = framePredictions.get(key);

      // Keep the highest score if a label occurs more than once.
      if (!existing || score > existing.score) {
        framePredictions.set(key, {
          key,
          name: label,
          score
        });
      }
    }

    return framePredictions;
  }

  /**
   * Process predictions from one audio frame.
   *
   * Returns candidates, confirmed sounds and the
   * highest-confidence confirmed prediction.
   */
  process(predictions) {
    const framePredictions =
      this.preparePredictions(predictions);

    this.history.push(framePredictions);

    if (this.history.length > this.windowSize) {
      this.history.shift();
    }

    this.totalFramesProcessed++;

    const aggregates = new Map();

    // Combine matching predictions across recent frames.
    this.history.forEach((frame, frameIndex) => {
      for (const [key, prediction] of frame.entries()) {
        if (!aggregates.has(key)) {
          aggregates.set(key, {
            key,
            name: prediction.name,
            scores: [],
            occurrences: 0,
            weightedTotal: 0,
            weightTotal: 0
          });
        }

        const aggregate = aggregates.get(key);

        // More recent predictions receive slightly more weight.
        const weight = frameIndex + 1;

        aggregate.scores.push(prediction.score);
        aggregate.occurrences++;

        aggregate.weightedTotal +=
          prediction.score * weight;

        aggregate.weightTotal += weight;
      }
    });

    const candidates = Array.from(
      aggregates.values()
    ).map((item) => {
      const averageScore =
        item.scores.reduce((total, score) => {
          return total + score;
        }, 0) / item.occurrences;

      const weightedScore =
        item.weightedTotal / item.weightTotal;

      const isConfirmed =
        item.occurrences >= this.minOccurrences &&
        averageScore >= this.minAverageScore;

      return {
        name: item.name,

        score: averageScore,

        weightedScore,

        occurrences: item.occurrences,

        windowSize: this.history.length,

        isConfirmed
      };
    });

    candidates.sort(
      (a, b) => b.weightedScore - a.weightedScore
    );

    const confirmed = candidates.filter(
      (item) => item.isConfirmed
    );

    return {
      candidates,

      confirmed,

      primary: confirmed.length > 0
        ? confirmed[0]
        : null,

      frameNumber: this.totalFramesProcessed,

      historySize: this.history.length
    };
  }

  /**
   * Clear previous prediction history.
   */
  reset() {
    this.history = [];
    this.totalFramesProcessed = 0;
  }

  /**
   * Return current detector configuration and status.
   */
  getStatus() {
    return {
      windowSize: this.windowSize,
      minOccurrences: this.minOccurrences,
      minAverageScore: this.minAverageScore,
      historySize: this.history.length,
      totalFramesProcessed: this.totalFramesProcessed
    };
  }
}

