// マイク入力（AudioContext のサンプルレート、通常 48kHz）を 16kHz モノラルに変換し、
// 100ms（1600 サンプル）ごとに Float32Array としてメインスレッドへ送る。
// 折り返し雑音を防ぐローパスは、このノードの前段の BiquadFilterNode で掛ける。

const TARGET_RATE = 16000;
const CHUNK = 1600;

class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / TARGET_RATE;
    this.pos = 0; // [prev, ...input] 上の小数位置
    this.prev = 0;
    this.buf = new Float32Array(CHUNK);
    this.n = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;

    while (this.pos < ch.length) {
      const i = Math.floor(this.pos);
      const f = this.pos - i;
      const a = i === 0 ? this.prev : ch[i - 1];
      const b = ch[i];
      this.buf[this.n++] = a + (b - a) * f;
      if (this.n === CHUNK) {
        this.port.postMessage(this.buf, [this.buf.buffer]);
        this.buf = new Float32Array(CHUNK);
        this.n = 0;
      }
      this.pos += this.ratio;
    }
    this.pos -= ch.length;
    this.prev = ch[ch.length - 1];
    return true;
  }
}

registerProcessor("audio-capture", CaptureProcessor);
