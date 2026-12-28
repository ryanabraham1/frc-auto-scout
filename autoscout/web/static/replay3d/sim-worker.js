// Runs the ball simulation of one match away from the page (a module worker, started by replay.js), so that the page can
// show the field and the robots at once and stays smooth. Everything it does is in sim.js, which touches neither the page
// nor three.js; without this worker the replay runs the same code on the page.
//
// From FRC Vision Scout, Copyright (c) 2026 Jonathan Norris, MIT (LICENSE-frc-vision-scout.txt).
//
// In:   { replay: the Replay JSON, start: the frame the view starts at }
// Out:  { part } a few times (sim.js, simulateInParts; part.last is set in the last one), or { error: text }
import { makeGeo, decode, simulateInParts } from "./sim.js";
import { toMatch } from "./replay-data.js";
import { FIELD_2026 } from "./field2026-data.js";

self.onmessage = ({ data: { replay, start } }) => {
  try {
    simulateInParts(decode(toMatch(replay), makeGeo(FIELD_2026)), start, (part) => self.postMessage({ part }, [part.kf.buffer]));
  } catch (e) {
    self.postMessage({ error: String((e && e.stack) || e) });
  }
};
