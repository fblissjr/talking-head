/**
 * Continuous AudioWorkletProcessor ring-buffer player for WS-PTS fallback audio.
 *
 * Eliminates the 25 Hz buzz/chop caused by scheduling 25 separate 40 ms 24 kHz
 * AudioBufferSourceNodes per second into a 48 kHz AudioContext by maintaining
 * continuous cross-chunk interpolation phase across every 40 ms boundary.
 */
class PcmStreamPlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._chunks = [];
    this._headOffset = 0;
    this._srcRate = 24000;
    this._s0 = 0.0;
    this._s1 = 0.0;
    this._hasS1 = false;
    this._phase = 0.0;
    this._lastOut = 0.0;
    this._playing = false;

    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg) return;
      if (msg.type === "clear") {
        this._chunks.length = 0;
        this._headOffset = 0;
        this._hasS1 = false;
        this._phase = 0.0;
        if (this._playing) {
          this._playing = false;
          this.port.postMessage({ type: "state", playing: false });
        }
        return;
      }
      if (msg.type === "push" && msg.samples && msg.samples.length > 0) {
        if (msg.sampleRate && msg.sampleRate > 0) {
          this._srcRate = msg.sampleRate;
        }
        this._chunks.push(msg.samples);
        if (!this._playing) {
          this._playing = true;
          this.port.postMessage({ type: "state", playing: true });
        }
      }
    };
  }

  _popSample() {
    while (this._chunks.length > 0) {
      const head = this._chunks[0];
      if (this._headOffset < head.length) {
        return head[this._headOffset++];
      }
      this._chunks.shift();
      this._headOffset = 0;
    }
    return null;
  }

  process(_inputs, outputs) {
    const outBus = outputs[0];
    if (!outBus || outBus.length === 0) return true;
    const out = outBus[0];
    const step = this._srcRate / sampleRate;

    for (let i = 0; i < out.length; i++) {
      if (!this._hasS1) {
        const first = this._popSample();
        if (first === null) {
          // Smooth exponential decay to zero on underrun/clear (avoids clicks)
          this._lastOut *= 0.92;
          if (Math.abs(this._lastOut) < 1e-5) this._lastOut = 0.0;
          out[i] = this._lastOut;
          continue;
        }
        this._s0 = this._lastOut;
        this._s1 = first;
        this._hasS1 = true;
        this._phase = 0.0;
      }

      while (this._phase >= 1.0) {
        const next = this._popSample();
        if (next === null) {
          this._hasS1 = false;
          this._phase = 0.0;
          break;
        }
        this._s0 = this._s1;
        this._s1 = next;
        this._phase -= 1.0;
      }

      if (!this._hasS1) {
        this._lastOut *= 0.92;
        if (Math.abs(this._lastOut) < 1e-5) this._lastOut = 0.0;
        out[i] = this._lastOut;
        continue;
      }

      const val = this._s0 + (this._s1 - this._s0) * this._phase;
      this._lastOut = val;
      out[i] = val;
      this._phase += step;
    }

    // Mirror mono into any additional output channels
    for (let ch = 1; ch < outBus.length; ch++) {
      outBus[ch].set(out);
    }

    const nowPlaying = this._hasS1 || this._chunks.length > 0;
    if (nowPlaying !== this._playing) {
      this._playing = nowPlaying;
      this.port.postMessage({ type: "state", playing: nowPlaying });
    }
    return true;
  }
}

registerProcessor("pcm-stream-player", PcmStreamPlayerProcessor);
