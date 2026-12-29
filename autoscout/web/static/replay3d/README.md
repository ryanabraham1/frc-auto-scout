# replay3d

The 3D match replay, as plain ES modules with no build step. Pages import `viewer.js` only. The format it
reads, its options and what is measured or simulated: `docs/REPLAY_FORMAT.md` in frc-auto-scout, whose
`autoscout/web/static/replay3d/` is the original of every copy.

| File | |
|---|---|
| `viewer.js` | the API: `toReplay`, `mountReplay`, `followVideo`, `videoControls` |
| `viewer.d.ts` | its types, for an app in TypeScript |
| `replay-data.js` | result to Replay JSON to the engine's match |
| `replay.js`, `replay-css.js`, `controls.js` | the view: scene, cameras, scoreboard, robot card, controls |
| `sim.js`, `physics.js`, `sim-worker.js` | poses, headings and the 2026 fuel simulation |
| `guide.js` | rolls the simulated fuel on the carpet to where the camera saw fuel |
| `field.js`, `field2026-data.js`, `field2025.js`, `look.js`, `people.js` | the fields |
| `models.js`, `models/` | the field of each season from CAD. Sources and terms: `models/CREDITS.md` |
| `pieces2025.js` | coral and algae |
| `robots.js`, `robots2025.js`, `ourlooks.js`, `teamlooks.js` | the robots, and what each team's looks like |
| `flat.js` | the flat map without WebGL |
| `three.js`, `vendor/` | three.js 0.170 (MIT). An app with its own three replaces `three.js` by `export * from "three";` |

From [FRC Vision Scout](https://github.com/jonathannorris/frc-vision-scout) by Jonathan Norris (MIT,
`LICENSE-frc-vision-scout.txt`): `replay.js`, `sim.js`, `physics.js`, `field.js`, `look.js`, `people.js`,
`robots.js`, `teamlooks.js`, `controls.js`, `replay-css.js`, `sim-worker.js`, `field2026-data.js`.
