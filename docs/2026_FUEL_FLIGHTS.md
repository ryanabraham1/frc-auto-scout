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
