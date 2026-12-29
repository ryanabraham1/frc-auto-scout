// Which CAD models there are: the season's field, and a team's robot of that season. To drop one, delete its entry here
// and its file; the replay then draws its own shapes. Where each comes from: CREDITS.md.
export const FIELDS = { 2025: "field-2025", 2026: "field-2026" };
const robots = (year, teams) => Object.fromEntries(teams.map((t) => [t, `${year}-${t}`]));
export const ROBOTS = {
  2025: robots(2025, []),
  2026: robots(2026, []),
};
