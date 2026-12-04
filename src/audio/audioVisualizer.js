
/**
 * SonicPulse - Audio Visualizer
 *
 * Reads microphone data from the Web Audio API
 * and calculates useful visualization values.
 *
 * This module does not record or upload audio.
 */

export class AudioVisualizer {
  constructor(analyser) {
    if (!analyser) {
      throw new Error('An audio analyser is required.');
    }

    this.analyser = analyser;
    this.frequencyData = new Uint8Array(
      analyser.frequencyBinCount
    );
    this.waveformData = new Uint8Array(
      analyser.fftSize
    );
  }

  /**
   * Read frequency information.
   */
  getFrequencyData() {
    this.analyser.getByteFrequencyData(this.frequencyData);

    return this.frequencyData;
  }

  /**
   * Read waveform information.
   */
  getWaveformData() {
    this.analyser.getByteTimeDomainData(this.waveformData);

    return this.waveformData;
  }

  /**
   * Calculate the average sound level.
   *
   * Returns a value between 0 and 100.
   * This is a relative visualization level,
   * not a calibrated decibel measurement.
   */
  getSoundLevel() {
    const data = this.getWaveformData();

    let sum = 0;

    for (let i = 0; i < data.length; i++) {
      const normalized = (data[i] - 128) / 128;
      sum += normalized * normalized;
    }

    const rms = Math.sqrt(sum / data.length);

    return Math.min(100, Math.round(rms * 100));
  }

  /**
   * Calculate waveform peak.
   */
  getPeakLevel() {
    const data = this.getWaveformData();

    let peak = 0;

    for (let i = 0; i < data.length; i++) {
      const normalized = Math.abs((data[i] - 128) / 128);

      if (normalized > peak) {
        peak = normalized;
      }
    }

    return Math.round(peak * 100);
  }

  /**
   * Get a compact snapshot for UI components.
   */
  getSnapshot() {
    return {
      soundLevel: this.getSoundLevel(),
      peakLevel: this.getPeakLevel(),
      frequencyData: this.getFrequencyData(),
      waveformData: this.getWaveformData()
    };
  }
}

    