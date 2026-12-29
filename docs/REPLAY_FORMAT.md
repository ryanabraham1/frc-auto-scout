# The 3D replay

A processed match drawn in 3D: the robots where the cameras saw them, the pieces they were credited
with, the score and the clock. It is one folder of plain ES modules,
`autoscout/web/static/replay3d/`, used by two pages: this dashboard's match page and Team 3256's
scouting app (`scouting/src/replay3d/` in the 3256-apps repository, a copy; this folder is the
original). Nothing in it knows about either page. 2025 REEFSCAPE and 2026 REBUILT are supported.

The viewer is a port of the replay in [FRC Vision Scout](https://github.com/jonathannorris/frc-vision-scout)
by Jonathan Norris (MIT, `LICENSE-frc-vision-scout.txt`); our changes in the copied files are marked
`autoscout:`. The field and some teams' robots are CAD models (below); no logos are used.

## From a result to a picture

```
export_result(result)["match"]  --toReplay()-->  Replay JSON  --mountReplay()-->  picture
      (integration.py)            (viewer.js)      (below)        (viewer.js)
```

Both apps already hold the first of these: the dashboard asks `GET /api/match/<key>/replay`, the
scouting app has it stored as the result's envelope. `toReplay` returns null when a result has no paths.

```js
import { toReplay, mountReplay, followVideo, videoControls } from "/replay3d/viewer.js";
const replay = toReplay(match);
const handle = await mountReplay(element, { replay, time: 0, autoplay: false });
handle.seek(42); handle.play(); handle.select("R1"); handle.destroy();
```

`viewer.js` is small; three.js and the 3D code (about 300 KB compressed) are fetched by the first
`mountReplay`, with the models of the field and of the robots that play (1 to 3 MB). Without WebGL it mounts a flat map (`flat.js`) with the same basic handle, or gives
null with `fallback: false` so that a page can show its own. To follow a video, mount with
`clock: "host"` and `...videoControls(video, toVideoSeconds)`, then
`followVideo(handle, video, toMatchSeconds)`; a page with another kind of player calls
`handle.seek/play/pause/setRate` itself. All options are listed at `mount()` in `replay.js`.

## Replay JSON, version 1

7 to 28 KB compressed. Times are seconds from the start of AUTO; positions are centimeters in the
WPILib blue frame (x from the blue wall, y from blue's right). A slot is `R1`-`R3` or `B1`-`B3`.

| Key | |
|---|---|
| `v`, `game` | `1`; `2025` or `2026` |
| `match_key`, `event_key`, `label` | |
| `clock` | `{auto_s, teleop_s, end_s}`: AUTO ends, TELEOP starts, the match ends |
| `video` | `{id, start_s}`: the match video, and where in it AUTO starts. `id` is null when a clip of the stream was analyzed instead of TBA's video: `start_s` is then a time in that clip |
| `red_on_right` | the broadcast camera has red on its right; null when not known (blue left is assumed) |
| `field` | `[length, width]` in meters |
| `final`, `score` | `{red, blue}`; `[[t, red, blue], ...]` at each change, on the video frame the broadcast showed it |
| `ticks` | `[[t, seconds shown], ...]`: every tick of the broadcast's match clock. Its clock runs up to two seconds uneven against the video, so the viewer takes the clock, the period and the shift from these. Empty when not read: they are then worked out from `clock` |
| `camera` | the event's solved wide camera (below), or null: the "Broadcast" view is then a made-up one |
| `headings` | `{hz, robots: {slot: {k0, deg, sure}}}`, only when measured. Entry i is at `(k0 + i) / hz` s. `deg`: 0 along +x, 90 along +y, null where not measured. `sure`, a letter each: `f` angle and front, `a` the angle, the front is a guess, `u` a guess, `-` none |
| `robots` | `[{slot, team, alliance, sure, numbers, endgame?, seen, tall?}]`. `sure`: the identity's confidence is 0.8 or more. `numbers`: `[[label, value], ...]` for the robot's card. `seen`: share of the match a camera saw it. `tall`: the video measured it well above the TRENCH arms and it never drove under one; nearly every robot is not |
| `paths` | `{hz, robots: {slot: {seen, est}}}`, both `[[first sample, [x, y, x, y, ...]], ...]`. `seen`: a camera saw it. `est`: a link of up to 8 s between two sightings (`paths.py`) |

2026 only:

| Key | |
|---|---|
| `auto_winner` | `red`, `blue` or null: decides which HUB is active in which shift |
| `launches` | `[[t, who, "h" or "p", how many, x, y], ...]`: seen on the video, at the HUB or a pass. `who`: a slot, `HP_red`, `HP_blue` |
| `counted` | `[[t, alliance, slot or null, how many], ...]`: the official count as shared out between robots |
| `fuel` | only when the wide shot was read for it: `{hz, balls, open}`. `balls`: one list a ball, `[look, x cm, y cm, look, x, y, ...]`, look 0 at AUTO's start, `hz` a second; it lies or rolls between two entries. `open`: `{cell, nx, rows}`, a grid from the field's corner, `1` where the camera sees the carpet (`vision/floor_fuel.py`) |

2025 only:

| Key | |
|---|---|
| `pieces` | `[[t, kind, alliance, slot or null, branch or null, seen], ...]`. `kind`: `L1`-`L4`, `net`, `processor`. `branch`: `A`-`L` from the official field map. `seen`: 1 when a camera saw it land at that moment, 0 when the time comes from the score |

### Where these come from

`autoscout/replay.py` writes them into the envelope as `match.replay`: `score`, `clock` (here `ticks`), `camera`,
`headings` (by team, `frc254`), `red_on_right`, `own_clip`. The clock and score are read on every frame of the match
(`boardsteps.py`, kept in a result as `scoreboard_steps`); for results from before that they come from the readings twice
a second and are right to about a quarter of a second for the clock and half a second for the score.

### The camera

| Key | |
|---|---|
| `at` | where it is, in meters (x, y, z up) |
| `right`, `down`, `forward` | its axes in the field's |
| `tan` | `[left, up, right, down]`: how far the wide shot reaches from the line of sight, as tangents, once its lens is straightened. Down is positive, so `up` is negative. This is all the viewer needs |
| `lens`, `view`, `frame` | the real lens (`f`, `cx`, `cy`, `aspect` and `fish`, `div` or `k1`, as in `vision/camera3d.py`), the wide shot's rectangle and the frame's size, in pixels |

The match's own framing shift (`cam3d_shift`) is in it. The "Broadcast" view (`broadcastView()` in `replay-data.js`) is at
the same place with the same line of sight and roll, and shows all of the wide shot. The lens is not centred on the picture,
so the projection is off-axis (`OrbitCam.shift`).

### Checking it against the video

```
python scripts/replay_video.py <match> --video match.mp4 -o out.mp4              # broadcast above, replay below, with sound
python scripts/replay_video.py <match> --video match.mp4 --overlay 12 40 90 -o overlays/
```

An overlay shows the robots and the field of the replay drawn over the straightened broadcast frame. It is the way to judge
a camera, the field drawing and the tracking: a robot that is right covers the real one.

## What is measured, inferred and simulated

The replay's own "About this view" panel says the same in fewer words.

- **Measured.** Robot positions (solid), 2026 launches, 2025 branches (official) and landing moments,
  the score, the clock, headings where the result has them.
- **Not seen.** While no camera sees a robot it is grey and see-through in a dashed outline. If it was seen
  again within 8 s it moves along the estimated link (`est`), else it stays at its last sighting and fades out
  and in instead of travelling. A link of half a second or less is drawn as seen: it would only flicker.
  Before its first sighting a robot is not drawn.
- **Inferred.** Headings that were not measured: along the way a robot drives, or toward what it scores on. Which 2026 shots
  missed. 2025 landing times without a sighting (dashed label). A coral whose branch is not known is
  counted and labelled "branch ?", not placed.
- **2026 fuel on the carpet.** With `fuel`: where the wide camera saw each ball, five times a second. A ball
  that vanishes beside a robot went into it. Out of the camera's sight, and in results without `fuel`, it is simulated.
- **Simulated.** Fuel in the air (to fit the launches and counts), in the HUBS and robots, and the rest above. With no
  `fuel` there are always 504 pieces; with it they are not matched up between what is seen and what is not.
- **Drawn only.** The robots themselves (below), elevators rising before a score, pieces flying from a
  robot to where they were credited, the people.
- **Not shown.** 2025 pieces on the carpet, algae still on the REEF, what a robot carries, climbs.

## The robots

Each team's robot is assembled from a kit of parts by one short row that says what kind of robot it is
and which panels, rollers and colours it has. The rows are written once, by looking at pictures; nothing
is modelled or worked out per match. `ourlooks.js` has ours for both seasons (from The Blue Alliance's
team photos and our match video), `teamlooks.js` those of FRC Vision Scout for 2026. `robots.js` draws
2026 (turrets, wide rollers, single hoods), `robots2025.js` 2025 (elevators, arms, towers, trays, ramps).
A team without a row gets the season's plain robot.

A team with a CAD model for that season is drawn with it instead: see the next section. Everyone else keeps
the kit.

Before an event, `python scripts/robot_pictures.py <event>` makes contact sheets of the teams that have
no row yet. Look at them and add a row for each, copying the nearest one. It is optional.

## The CAD models

`models/` holds each season's field (FIRST's CAD, as published for AdvantageScope) and the robots of some teams,
reduced to 0.1 to 0.7 MB each. `models/index.js` lists them, `models/CREDITS.md` says where each comes from and
on what terms, `scripts/replay_models/` makes them and describes the file. Robots in the list that
no team CAD was at hand for were modelled from pictures.

- The field's model lies in the same frame as everything else, so it covers the real field in the overlay. Our code
  still draws what the CAD lacks or what changes: carpet, tape, tags, panels, nets, lamps, team signs, people.
- Only the field and the robots that play are fetched. The first picture waits for them up to 1.5 s; one that
  comes later replaces the built shapes, and one that fails leaves them. `models: false` turns them off.
- 2025 lifts move through the poses the model was made in, 2026 turrets turn, bumpers take the alliance's
  colour and the match's team number, and a robot no camera sees is grey in its dashed outline as before.
- To take a robot out, delete its file and its entries in `index.js` and `CREDITS.md`.

## Changing it

Edit the files here, run `python -m pytest tests/test_replay.py` (with Node.js installed it also runs
`tests/replay3d.test.mjs`), then copy the folder to the scouting app, which says how in its
`docs/autoscout.md`.
