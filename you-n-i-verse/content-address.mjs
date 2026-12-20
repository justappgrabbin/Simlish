// content-address.mjs — a file's own 13-place address, read from the file by the mask math (not typed in, not hashed).
// Uses the swarm's own code unchanged (vendor/swarm/kingwen.mjs and address.mjs, copied from experiential-swarm/site), so a file
// lands at the same address here and in the swarm.
//
// MY CLOSEST UNDERSTANDING (labelled so a correction touches only this piece; not from the books):
//  - every character (or byte, for binary files) is a 6-bit mask: code & 63 (mask_reader.js letterMask)
//  - the whole file's mask is the XOR of all of them -> its hexagram -> its gate (King Wen), as a word's mask is read
//  - where it sits INSIDE that gate (which sets line, color, tone, base, and degree/minute/second/arc through the wheel) comes from
//    the masks of the file's four quarters, each one a finer step: f = M1/64 + M2/64^2 + M3/64^3 + M4/64^4
//  - planetary: Sun (a thing that enters is read as its own centre); house: the world's origin is the ascendant (0°), so the house
//    is counted from Aries. Both are stand-ins until a person or situation supplies them; a supplied address always wins.
//  - dimension is not guessed: it follows from the base (Base 1..5 -> Movement..Space, address.js / Colors p.40). A Space-led file
//    is still held by placeFile, because Space is emergent.
import { kingWenFromMask } from "./vendor/swarm/kingwen.mjs";
import { addressOf, WHEEL, WHEEL_START } from "./vendor/swarm/address.mjs";

const te = new TextEncoder();
// the swarm writes NorthNode/SouthNode; the Simlish kernel spells them with a space
const KERNEL_NAME = { NorthNode: "North Node", SouthNode: "South Node" };

function masksOf(bytes) {
  let text = null;
  try { text = new TextDecoder("utf-8", { fatal: true }).decode(bytes); } catch { text = null; }
  return text !== null ? [...text].map(ch => ch.codePointAt(0) & 63) : [...bytes].map(b => b & 63);
}
const xor = ms => ms.reduce((m, x) => m ^ x, 0);

export function contentAddress(bytes) {
  const b = bytes instanceof Uint8Array ? bytes : typeof bytes === "string" ? te.encode(bytes) : new Uint8Array(bytes ?? []);
  const masks = masksOf(b);
  if (!masks.length) return null;                                   // nothing to read: no address (stays investigating)
  const whole = xor(masks), gate = kingWenFromMask(whole);
  const q = Math.ceil(masks.length / 4), parts = [0, 1, 2, 3].map(i => xor(masks.slice(i * q, (i + 1) * q)));
  const f = parts.reduce((s, m, i) => s + m / 64 ** (i + 1), 0);    // < 1
  const lon = WHEEL_START + (WHEEL.indexOf(gate) + f) * 5.625;
  const a = addressOf(0, lon, 0);
  const address = { planetary: KERNEL_NAME[a.planetary] ?? a.planetary, dimension: a.dimension, gate: a.gate, line: a.line, color: a.color,
    tone: a.tone, base: a.base, degree: a.degree, minute: a.minute, second: a.second, arcSecond: a.arc, zodiac: a.zodiac, house: a.house };
  return { address, derivation: { from: "content masks", wholeMask: whole, quarterMasks: parts, longitude: +a.longitude.toFixed(6),
    note: "closest understanding: see content-address.mjs header" } };
}
