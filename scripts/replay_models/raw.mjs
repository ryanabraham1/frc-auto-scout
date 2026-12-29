// Reads a robot as robots-page.ts posts it: u32 length, JSON head, padding to 4, then the float and index arrays.
import fs from "node:fs";
export function readRaw(file) {
  const b = fs.readFileSync(file), n = b.readUInt32LE(0), head = JSON.parse(b.subarray(4, 4 + n).toString()), o = 4 + n + ((4 - (n % 4)) % 4);
  const all = b.buffer.slice(b.byteOffset + o, b.byteOffset + b.length);
  head.f32 = (at, count) => new Float32Array(all, at, count);
  head.u32 = (at, count) => new Uint32Array(all, at, count);
  return head;
}
