
/**
 * SonicPulse - AudioWorklet Manager
 *
 * Responsibilities:
 * - Load the PCM AudioWorklet processor.
 * - Connect microphone audio to the processor.
 * - Receive audio chunks from the worklet.
 * - Handle processor errors and resource cleanup.
 *
 * Audio is processed locally in the browser.
 */

export class AudioWorkletManager {
  constructor({
    audioContext,
    source,
    onAudioData = () => {},
    onError = () => {},
    chunkSize = 4096
  } = {}) {
    if (!audioContext) {
      throw new Error('An AudioContext is required.');
    }

    if (!source) {
      throw new Error('An audio source is required.');
    }

    if (typeof onAudioData !== 'function') {
      throw new TypeError('onAudioData must be a function.');
    }

    if (typeof onError !== 'function') {
      throw new TypeError('onError must be a function.');
    }

    if (!Number.isInteger(chunkSize) || chunkSize <= 0) {
      throw new Error('Chunk size must be a positive integer.');
    }

    this.audioContext = audioContext;
    this.source = source;
    this.onAudioData = onAudioData;
    this.onError = onError;
    this.chunkSize = chunkSize;

    this.workletNode = null;
    this.moduleLoaded = false;
    this.isRunning = false;
  }

  /**
   * Load the processor and start capturing audio chunks.
   */
  async start() {
    if (this.isRunning) {
      return;
    }

    if (!this.audioContext.audioWorklet) {
      throw new Error(
        'AudioWorklet is not supported by this browser.'
      );
    }

    try {
      // Load the worklet module only once per manager instance.
      if (!this.moduleLoaded) {
        const workletUrl =
          `${import.meta.env.BASE_URL}worklets/pcm-capture-processor.js`;

        await this.audioContext.audioWorklet.addModule(
          workletUrl
        );

        this.moduleLoaded = true;
      }

      this.workletNode = new AudioWorkletNode(
        this.audioContext,
        'sonicpulse-pcm-capture',
        {
          numberOfInputs: 1,
          numberOfOutputs: 1,
          outputChannelCount: [1],
          processorOptions: {
            chunkSize: this.chunkSize
          }
        }
      );

      // Receive audio chunks from the worklet.
      this.workletNode.port.onmessage = (event) => {
        const message = event.data;

        if (message?.type !== 'audio-data') {
          return;
        }

        try {
          this.onAudioData({
            channels: message.channels,
            sampleRate: message.sampleRate
          });
        } catch (error) {
          this.onError(error);
        }
      };

      this.workletNode.onprocessorerror = () => {
        this.onError(
          new Error('The audio processing worklet encountered an error.')
        );
      };

      // Connect the microphone source to the worklet.
      this.source.connect(this.workletNode);

      // The worklet outputs silence, so this connection
      // keeps audio processing active without microphone playback.
      this.workletNode.connect(this.audioContext.destination);

      this.isRunning = true;
    } catch (error) {
      this.stop();

      const message =
        error?.message || 'Unable to start audio processing.';

      throw new Error(message, { cause: error });
    }
  }

  /**
   * Stop processing and release worklet resources.
   */
  stop() {
    if (this.workletNode) {
      this.source.disconnect(this.workletNode);

      this.workletNode.port.onmessage = null;
      this.workletNode.port.close();

      this.workletNode.disconnect();

      this.workletNode = null;
    }

    this.isRunning = false;
  }

  /**
   * Return current manager status.
   */
  getStatus() {
    return {
      isRunning: this.isRunning,
      moduleLoaded: this.moduleLoaded,
      chunkSize: this.chunkSize
    };
  }
}
