"use strict";

class CompanionAudio extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.inputRate = options.processorOptions.inputRate;
    this.outputRate = options.processorOptions.outputRate;
    this.micStep = sampleRate / this.inputRate;
    this.micPosition = 0; this.previousMic = 0;
    this.micPacket = new Int16Array(this.inputRate / 50); this.micCount = 0;
    this.output = new Float32Array(this.outputRate * 2);
    this.read = 0; this.write = 0; this.phase = 0; this.epoch = 0; this.report = 0;
    this.failed = false;
    this.port.onmessage = event => {
      const data = event.data;
      if (data.type === "clear") {
        this.read = this.write = 0; this.phase = 0; this.epoch = data.epoch;
      } else if (data.type === "audio") {
        const view = new DataView(data.data);
        if (view.getUint32(1, true) !== this.epoch) return;
        const count = (view.byteLength - 5) / 2;
        if (count !== Math.floor(count) || this.write - this.read + count >= this.output.length) {
          this.failed = true;
          this.port.postMessage({type: "error", message: "Headphone playback could not keep up"});
          return;
        }
        for (let index = 0; index < count; index++) this.output[this.write++ % this.output.length] = view.getInt16(5 + index * 2, true) / 32768;
      }
    };
  }
  process(inputs, outputs) {
    if (this.failed) return false;
    const microphone = inputs[0]?.[0];
    if (microphone) {
      while (this.micPosition < microphone.length) {
        const left = Math.floor(this.micPosition);
        const fraction = this.micPosition - left;
        const a = left === 0 ? this.previousMic : microphone[left - 1];
        const b = microphone[left];
        const value = Math.max(-1, Math.min(1, a + (b - a) * fraction));
        this.micPacket[this.micCount++] = Math.round(value * (value < 0 ? 32768 : 32767));
        if (this.micCount === this.micPacket.length) {
          const packet = new ArrayBuffer(1 + this.micPacket.length * 2);
          const view = new DataView(packet); view.setUint8(0, 1);
          for (let i = 0; i < this.micPacket.length; i++) view.setInt16(1 + i * 2, this.micPacket[i], true);
          this.port.postMessage(packet, [packet]); this.micCount = 0;
        }
        this.micPosition += this.micStep;
      }
      this.micPosition -= microphone.length;
      this.previousMic = microphone[microphone.length - 1];
    }
    const output = outputs[0][0];
    const step = this.outputRate / sampleRate;
    for (let index = 0; index < output.length; index++) {
      if (this.write - this.read < 2) { output[index] = 0; continue; }
      const a = this.output[this.read % this.output.length];
      const b = this.output[(this.read + 1) % this.output.length];
      output[index] = a + (b - a) * this.phase;
      this.phase += step;
      const consumed = Math.floor(this.phase);
      this.read += consumed; this.phase -= consumed;
    }
    this.report += output.length;
    if (this.report >= sampleRate / 10) {
      this.report = 0;
      // write counts every sample of this epoch received so far: the server knows what is still in transit.
      this.port.postMessage({
        type: "playback", epoch: this.epoch,
        queued_ms: (this.write - this.read) / this.outputRate * 1000, received_ms: this.write / this.outputRate * 1000,
      });
    }
    return true;
  }
}
registerProcessor("companion-audio", CompanionAudio);
