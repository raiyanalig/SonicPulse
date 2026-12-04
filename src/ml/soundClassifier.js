
/**
 * SonicPulse - Sound Classification Engine
 *
 * Converts YAMNet predictions into meaningful
 * environmental sound events.
 *
 * Responsibilities:
 * - Identify important sound categories.
 * - Assign priority levels.
 * - Calculate confidence percentages.
 * - Determine whether an event meets alert thresholds.
 *
 * This module does not perform AI inference.
 */

const SOUND_RULES = [
  {
    type: 'alarm',
    name: 'Alarm',
    priority: 'high',
    keywords: [
      'smoke detector',
      'smoke alarm',
      'fire alarm',
      'alarm'
    ]
  },
  {
    type: 'siren',
    name: 'Siren',
    priority: 'high',
    keywords: [
      'civil defense siren',
      'emergency vehicle',
      'siren'
    ]
  },
  {
    type: 'doorbell',
    name: 'Doorbell',
    priority: 'medium',
    keywords: [
      'doorbell',
      'door bell',
      'ding dong',
      'knock',
      'knocking'
    ]
  },
  {
    type: 'phone',
    name: 'Phone',
    priority: 'medium',
    keywords: [
      'telephone bell ringing',
      'telephone',
      'ringtone',
      'mobile phone',
      'phone'
    ]
  },
  {
    type: 'household',
    name: 'Household sound',
    priority: 'normal',
    keywords: [
      'microwave',
      'washing machine',
      'vacuum cleaner',
      'blender',
      'refrigerator',
      'dishwasher',
      'electric shaver',
      'water tap',
      'faucet',
      'toilet flush'
    ]
  }
];

const PRIORITY_ORDER = {
  high: 3,
  medium: 2,
  normal: 1
};

export class SoundClassifier {
  constructor({
    minScore = 0.10,
    maxResults = 5,
    alertThresholds = {
      high: 0.35,
      medium: 0.40,
      normal: 0.60
    }
  } = {}) {
    if (
      !Number.isFinite(minScore) ||
      minScore < 0 ||
      minScore > 1
    ) {
      throw new Error(
        'Minimum score must be between 0 and 1.'
      );
    }

    if (!Number.isInteger(maxResults) || maxResults < 1) {
      throw new Error(
        'Maximum results must be a positive integer.'
      );
    }

    for (const priority of Object.keys(PRIORITY_ORDER)) {
      const threshold = alertThresholds[priority];

      if (
        !Number.isFinite(threshold) ||
        threshold < 0 ||
        threshold > 1
      ) {
        throw new Error(
          `Invalid alert threshold for ${priority}.`
        );
      }
    }

    this.minScore = minScore;
    this.maxResults = maxResults;
    this.alertThresholds = { ...alertThresholds };
  }

  /**
   * Find the application category for a sound label.
   */
  identifySound(label) {
    const normalizedLabel = String(label || '')
      .toLowerCase()
      .trim();

    for (const rule of SOUND_RULES) {
      const matched = rule.keywords.some((keyword) =>
        normalizedLabel.includes(keyword)
      );

      if (matched) {
        return rule;
      }
    }

    return {
      type: 'other',
      name: label || 'Unknown sound',
      priority: 'normal',
      keywords: []
    };
  }

  /**
   * Convert one YAMNet prediction into a SonicPulse event.
   */
  createEvent(prediction) {
    const label =
      prediction.name ||
      prediction.categoryName ||
      'Unknown sound';

    const score = Number(prediction.score);

    if (!Number.isFinite(score)) {
      return null;
    }

    const category = this.identifySound(label);

    const confidence = Math.round(
      Math.min(1, Math.max(0, score)) * 100
    );

    const normalizedScore = Math.min(
      1,
      Math.max(0, score)
    );

    const alertThreshold =
      this.alertThresholds[category.priority];

    return {
      id: `${category.type}-${label
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-')}`,

      type: category.type,

      name: category.name,

      sourceLabel: label,

      confidence,

      score: normalizedScore,

      priority: category.priority,

      shouldAlert:
        normalizedScore >= alertThreshold,

      timestamp: Date.now()
    };
  }

  /**
   * Process the simplified predictions returned
   * by YamnetLoader.getTopPredictions().
   *
   * @param {Array} predictions
   * @returns {Array}
   */
  processPredictions(predictions) {
    if (!Array.isArray(predictions)) {
      throw new TypeError(
        'Predictions must be provided as an array.'
      );
    }

    const events = predictions
      .map((prediction) => {
        return this.createEvent(prediction);
      })
      .filter((event) => {
        return event !== null &&
          event.score >= this.minScore;
      });

    // Sort by priority first, then confidence.
    events.sort((a, b) => {
      const priorityDifference =
        PRIORITY_ORDER[b.priority] -
        PRIORITY_ORDER[a.priority];

      if (priorityDifference !== 0) {
        return priorityDifference;
      }

      return b.score - a.score;
    });

    return events.slice(0, this.maxResults);
  }

  /**
   * Get the most important event from a result list.
   */
  getHighestPriorityEvent(events) {
    if (!Array.isArray(events) || events.length === 0) {
      return null;
    }

    return [...events].sort((a, b) => {
      const priorityDifference =
        PRIORITY_ORDER[b.priority] -
        PRIORITY_ORDER[a.priority];

      if (priorityDifference !== 0) {
        return priorityDifference;
      }

      return b.score - a.score;
    })[0];
  }

  /**
   * Update the confidence threshold for a priority.
   */
  setAlertThreshold(priority, threshold) {
    if (!Object.hasOwn(PRIORITY_ORDER, priority)) {
      throw new Error('Unknown priority level.');
    }

    if (
      !Number.isFinite(threshold) ||
      threshold < 0 ||
      threshold > 1
    ) {
      throw new Error(
        'Threshold must be between 0 and 1.'
      );
    }

    this.alertThresholds[priority] = threshold;
  }
}

