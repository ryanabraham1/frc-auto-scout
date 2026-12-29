# The replay's CAD models

These tools make the files in `autoscout/web/static/replay3d/models/` from the season's field CAD and from the robots of
the match simulator (frc-3d-sim). They are only needed for a new season or a new robot. Each model's source is in
`models/CREDITS.md`: add a line there for every file you add.

They use the simulator's own packages (three, three-mesh-bvh, meshoptimizer, @gltf-transform, esbuild), so copy this
folder into a **copy** of that project with its `node_modules`, and run from there.

```
# the field: model.glb from AdvantageScope's asset library
node replay_models/field.mjs 2026 <model.glb> field-2026.bin            # one to two minutes

# the robots: Chrome builds and poses them, then they are reduced (up to a few minutes each)
node replay_models/bake.mjs raw 2026-4414,2025-581
node --max-old-space-size=6000 replay_models/robots.mjs raw out 2026-4414
```

Then copy the file to `models/`, enter it in `models/index.js` and `models/CREDITS.md`, and look at it from all sides:
the front must point the way the robot does. A new season's field needs its own entry in `field.mjs`: size, where the
origin is, what to leave out and what gets which colour.

What happens to a model: screws, bearings, prints and what the replay draws itself are left out by name; faces nobody
can see from outside go; the rest is joined by colour and reduced until it is small enough; light and shade in corners
is worked out once and kept per point.

## The file

gzip of: `u32` length of the head, the head as JSON, then the meshes' bytes.

| Head | |
|---|---|
| `v`, `year`, `team`, `name` | version 1 |
| `lo`, `hi`, `bumper` | the robot's box and its bumpers' (metres; x to the front, y left, z up, from the middle of its footprint) |
| `nums` | where the team number goes on the bumpers: middle, direction, size |
| `bins` | 2026: the hopper's boxes, for the FUEL in it |
| `pivot`, `exit` | 2026: the turret's axis; where FUEL leaves |
| `at`, `moves` | 2025: heights of the scoring head, and where each moving part is at each of them |
| `meshes` | `name` ("solid", "clear", or a lit part such as "hubRim.red"), `V` points, `I` index counts: all, coarse, shadow |

A mesh's bytes start at `at`: positions (16 bits, differences, in the box from `lo` with side `span`), normals
(octahedral, 2 bytes), palette entry, openness, moving part (if `parts`), index (differences, 3 bytes). `pal` is
`[colour, surface]`: 0 rubber to 1 metal, or how dense a clear sheet is. `a11a11` is the bumper cover, which gets the
alliance's colour. `models.js` in the viewer reads it.
