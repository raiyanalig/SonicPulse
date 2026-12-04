

export class AudioCapture {
  constructor({ onStateChange = () => {} } = {}) {
    this.onStateChange = onStateChange;

    this.stream = null;
    this.audioContext = null;
    this.source = null;
    this.analyser = null;

    this.state = "idle";
  }

  setState(state, details = {}) {
    this.state = state;

    this.onStateChange({
      state,
      ...details
    });
  }

  get isActive() {
    return this.state === "active";
  }


  async start() {
    if (this.stream) {
      return this.getAudioNodes();
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error(
        "Microphone access is unavailable. Open SonicPulse using HTTPS or localhost."
      );
    }

    const AudioContextClass =
      window.AudioContext || window.webkitAudioContext;

    if (!AudioContextClass) {
      throw new Error(
        "Your browser does not support the Web Audio API."
      );
    }

    this.setState("requesting");

    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: { ideal: 1 },
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false
        },
        video: false
      });

      this.audioContext = new AudioContextClass();

      if (this.audioContext.state === "suspended") {
        await this.audioContext.resume();
      }

      this.source =
        this.audioContext.createMediaStreamSource(this.stream);

      this.analyser = this.audioContext.createAnalyser();

      this.analyser.fftSize = 2048;
      this.analyser.smoothingTimeConstant = 0.8;


      this.source.connect(this.analyser);

      this.setState("active");

      return this.getAudioNodes();
    } catch (error) {
      const message = this.getErrorMessage(error);

      await this.cleanupResources();

      this.setState("error", { message });

      throw new Error(message, { cause: error });
    }
  }

 
  getAudioNodes() {
    if (!this.stream || !this.audioContext || !this.analyser) {
      throw new Error("Audio capture has not started.");
    }

    return {
      stream: this.stream,
      audioContext: this.audioContext,
      source: this.source,
      analyser: this.analyser,
      sampleRate: this.audioContext.sampleRate
    };
  }

x
  getFrequencyData() {
    if (!this.analyser) {
      throw new Error("Audio analyser is not available.");
    }

    const data = new Uint8Array(
      this.analyser.frequencyBinCount
    );

    this.analyser.getByteFrequencyData(data);

    return data;
  }

  
  getWaveformData() {
    if (!this.analyser) {
      throw new Error("Audio analyser is not available.");
    }

    const data = new Uint8Array(
      this.analyser.fftSize
    );

    this.analyser.getByteTimeDomainData(data);

    return data;
  }

 
  async stop() {
    this.setState("stopping");

    await this.cleanupResources();

    this.setState("idle");
  }

 
  async cleanupResources() {
    if (this.source) {
      this.source.disconnect();
      this.source = null;
    }

    if (this.analyser) {
      this.analyser.disconnect();
      this.analyser = null;
    }

    if (this.stream) {
      this.stream.getTracks().forEach((track) => {
        track.stop();
      });

      this.stream = null;
    }

    if (this.audioContext) {
      if (this.audioContext.state !== "closed") {
        await this.audioContext.close();
      }

      this.audioContext = null;
    }
  }

  /**
   * Convert browser errors into readable messages.
   */
  getErrorMessage(error) {
    switch (error?.name) {
      case "NotAllowedError":
      case "PermissionDeniedError":
        return "Microphone permission was denied. Allow microphone access in your browser settings.";

      case "NotFoundError":
      case "DevicesNotFoundError":
        return "No microphone was found on this device.";

      case "NotReadableError":
      case "TrackStartError":
        return "The microphone is unavailable or is being used by another application.";

      case "SecurityError":
        return "Microphone access requires a secure connection, such as HTTPS or localhost.";

      default:
        return error?.message || "Unable to start microphone capture.";
    }
  }
}
