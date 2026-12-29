# 2026: where every FUEL was launched, how it flew and who gets the points

`autoscout/vision/air_fuel.py` marks balls near moving yellow in 30 pictures a second while the video is processed
(saved as `<match>_air.npz`). `autoscout/vision/fuel_flights.py` turns the marks into flights in metres.
`autoscout/games/rebuilt2026.py` shares the official FUEL out among the balls that fell in. Needs the event's solved
wide camera (`<event>_cam3d.json`); without it the launches found by colour are used as before.

## The steps
1. Marks of balls that lie still are dropped, the others are linked into short pieces.
2. One camera gives depth because gravity is known: each piece is solved as an arc from each robot near it, with drag,
   and refined in the picture. Pieces are joined and arcs grow while marks fit.
3. A mark belongs to one ball. The arcs that explain the most marks are taken first, the rest must do with what is left.
4. Robots fire 1 to 4 balls side by side, 16 to 20 a second: copies of a robot's arcs are tried in time and sideways.
5. The robot is decided again from where each robot's balls usually leave it, whether they go to its HUB, and who was firing.
6. Human players throw from the OUTPOSTs; they are launchers of their own and take no points from robots.
7. The delay between a ball falling in and its point on the display is fitted per match. Each step of the score is shared
   among the balls that fell in about then, then scaled to the official count of each period.

## Measuring
`scripts/flight_truth.py` scores flights against the simulated matches (exact truth). Work on the six training sims; the
three held-out ones are for the final number only.

## Lessons
- "Yellow and changed" also fires on the flicker of the video on balls lying still: three times too many tiles. Yellow
  that was *not there* a picture ago is the test to use.
- The start position is good without any learning (median 0.12 m). What was wrong before was that streams of several robots at
  once were not separated, and that the moving yellow above a robot was counted as its own.
- Two robots close together, one hidden, are still the hard case.
- Not worth it: weighting balls by how long they were in view, and correcting each robot's count by a fitted factor.
- Streams repeat pictures (30 fps shown as 60, or a picture held for a moment) and some are interlaced. Each picture is
  given the moment it was really taken, pure repeats are skipped, and one field is used where lines are combed. On
  2026cur_qm8 that took the FUEL seen going in from 47 to 251 for red.
- Score graphics, glass and people hide balls at fixed places. The places are learned from the match's own long arcs, so
  a mark missing there does not count against a flight.
- A ball that comes down at a HUB is not the defender's who stands beside the shooter: it needs much better evidence to
  be given to a robot of the other alliance (`NOT_THEIRS`).

## Numbers (28 December 2026)
Simulated matches, exact truth; goals error is the mean per robot, "moved" the share of goals given to the wrong robot.

| match | before | now |
|---|---|---|
| 2026cmptx_sf5m1 (training) | 29.8 / 7.3 % | 7.2 / 1.7 % |
| 2026dal_qm45 (training) | 22.5 / 10.6 % | 2.7 / 1.3 % |
| 2026onbar_qm46 (training) | 18.0 / 10.4 % | 4.3 / 2.5 % |
| 2026onnob_qm2 (training) | 16.3 / 11.6 % | 3.5 / 2.5 % |
| 2026ontor_qm48 (training) | 19.0 / 10.7 % | 1.3 / 0.7 % |
| 2026onwin_qm61 (training) | 6.8 / 3.7 % | 1.3 / 0.7 % |
| 2026onham_qm59 (held out) | 23.0 / 9.1 % | 3.5 / 1.4 % |
| 2026oncmp1_sf1m1 (held out) | 14.3 / 5.3 % | 5.0 / 1.8 % |
| 2026onwel_sf11m1 (held out) | 17.5 / 7.0 % | 10.8 / 4.3 % |

The held-out matches were scored more than once: after the first look the stream faults, the hidden places and the
defender rule were added, for reasons seen on real footage. The training matches used the marks of simulated videos and
the true robot positions; the held-out ones went through the whole pipeline.

## Known and open
- `official_fuel` in the alliance summary leaves out points in a shift in which `hub_active` says that HUB was off (it
  shows 434 of 472 for red in 2026onwel_sf11m1). All points are still shared among the robots; only the shown total is low.
- 2026onwel_sf11m1 is the weakest: 2056 gets 296 of its 326, the rest goes to 919 (12 for 0), 1114 and the human player.
- Balls seen only briefly or behind something, and robots that shoot from outside the picture, are still missed.
