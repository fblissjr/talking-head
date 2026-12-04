/**
 * AudioWorkletProcessor that downsamples browser microphone audio to 16 kHz mono PCM16
 * off the main thread and posts zero-copy 64 ms (1024-sample) Int16Array buffers.
 */
class Pcm16DownsamplerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._targetRate = 16000;
    this._ratio = sampleRate / this._targetRate;
    this._acc = 0.0;
    this._sum = 0.0;
    this._count = 0;
    this._out = new Int16Array(1024);
    this._outIdx = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const channel = input[0];
    if (!channel || channel.length === 0) return true;

    for (let i = 0; i < channel.length; i++) {
      this._sum += channel[i];
      this._count += 1;
      this._acc += 1.0;

      if (this._acc >= this._ratio) {
        const avg = this._sum / Math.max(1, this._count);
        const clamped = Math.max(-1, Math.min(1, avg));
        this._out[this._outIdx++] = clamped < 0 ? clamped * 32768 : clamped * 32767;
        this._acc -= this._ratio;
        this._sum = 0.0;
        this._count = 0;

        if (this._outIdx >= this._out.length) {
          const chunk = this._out;
          this.port.postMessage(chunk.buffer, [chunk.buffer]);
          this._out = new Int16Array(1024);
          this._outIdx = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor("pcm16-downsampler", Pcm16DownsamplerProcessor);
