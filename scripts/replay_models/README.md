# The replay's CAD fields

These tools make the files in `autoscout/web/static/replay3d/models/` from the season's field CAD. They are
only needed for a new season. Each model's source is in `models/CREDITS.md`: add a line there for every file you add.
Robots never come from CAD, because at an event nobody has it: `ourlooks.js` has a row of parts and colours per team.

They use packages of frc-3d-sim (three, three-mesh-bvh, meshoptimizer, @gltf-transform), so copy this folder into a
**copy** of that project with its `node_modules`, and run from there.

```
# the field: model.glb from AdvantageScope's asset library
node replay_models/field.mjs 2026 <model.glb> field-2026.bin            # one to two minutes
```

Then copy the file to `models/`, enter it in `models/index.js` and `models/CREDITS.md`, and look at it from all sides. A new season's field needs its own entry in `field.mjs`: size, where the
origin is, what to leave out and what gets which colour.

What happens to a model: screws, bearings, prints and what the replay draws itself are left out by name; faces nobody
can see from outside go; the rest is joined by colour and reduced until it is small enough; light and shade in corners
is worked out once and kept per point.

## The file

gzip of: `u32` length of the head, the head as JSON, then the meshes' bytes.

| Head | |
|---|---|
| `v`, `year` | version 1 |
| `L`, `W` | the field's size in metres |
| `meshes` | `name` ("solid", "clear", or a lit part such as "hubRim.red"), `V` points, `I` index counts: all, coarse, shadow |

A mesh's bytes start at `at`: positions (16 bits, differences, in the box from `lo` with side `span`), normals
(octahedral, 2 bytes), palette entry, openness, a part number (if `parts`, unused), index (differences, 3 bytes). `pal` is
`[colour, surface]`: 0 rubber to 1 metal, or how dense a clear sheet is. `models.js` in the viewer reads it.
