
/**
 * SonicPulse - PCM Capture AudioWorklet
 *
 * Captures raw microphone samples in chunks
 * and sends them to the main JavaScript thread.
 *
 * Audio is not saved or uploaded.
 */

class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();

    this.chunkSize =
      options.processorOptions?.chunkSize ?? 4096;

    this.channelBuffers = [];
    this.bufferOffset = 0;
  }

  process(inputs, outputs) {
    const input = inputs[0];
    const output = outputs[0];

    // Keep output silent.
    if (output) {
      for (const channel of output) {
        channel.fill(0);
      }
    }

    if (!input || input.length === 0) {
      return true;
    }

    const channelCount = input.length;
    const frameCount = input[0].length;

    // Initialize buffers if channel count changes.
    if (this.channelBuffers.length !== channelCount) {
      this.channelBuffers = Array.from(
        { length: channelCount },
        () => new Float32Array(this.chunkSize)
      );

      this.bufferOffset = 0;
    }

    let inputOffset = 0;

    while (inputOffset < frameCount) {
      const availableSpace =
        this.chunkSize - this.bufferOffset;

      const samplesToCopy = Math.min(
        availableSpace,
        frameCount - inputOffset
      );

      for (let channel = 0; channel < channelCount; channel++) {
        this.channelBuffers[channel].set(
          input[channel].subarray(
            inputOffset,
            inputOffset + samplesToCopy
          ),
          this.bufferOffset
        );
      }

      this.bufferOffset += samplesToCopy;
      inputOffset += samplesToCopy;

      // Send a complete audio chunk to the main thread.
      if (this.bufferOffset === this.chunkSize) {
        const channels = this.channelBuffers.map(
          (buffer) => new Float32Array(buffer)
        );

        const transferables = channels.map(
          (channel) => channel.buffer
        );

        this.port.postMessage(
          {
            type: 'audio-data',
            channels,
            sampleRate
          },
          transferables
        );

        this.bufferOffset = 0;
      }
    }

    return true;
  }
}

registerProcessor(
  'sonicpulse-pcm-capture',
  PcmCaptureProcessor
);
