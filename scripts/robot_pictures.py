"""Contact sheets of the robots at an event, to describe them for the 3D replay.

    python scripts/robot_pictures.py 2026casj                # every team of the event without a row yet
    python scripts/robot_pictures.py 2026 254 1678 --out x    # just these

Fetches each team's own robot photos from The Blue Alliance and lays them out with the team numbers on them. Look at the
sheets, then add a row per team to autoscout/web/static/replay3d/ourlooks.js (its header says how; copy the nearest one).
Once per event at most: a team without a row is still drawn, as the season's plain robot.
"""
from __future__ import annotations

import argparse
import io
import re
import sys
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoscout.tba import TBA  # noqa: E402

LOOKS = Path(__file__).resolve().parents[1] / "autoscout/web/static/replay3d/ourlooks.js"
CELL, COLS, ROWS = 330, 6, 3
BROWSER = {"User-Agent": "Mozilla/5.0"}  # imgur turns the default client away


def described(year: int) -> set[int]:
    text = LOOKS.read_text(encoding="utf-8")
    block = re.search(rf"LOOKS_{year} = \{{(.*?)\n\}};", text, re.S)
    return {int(n) for n in re.findall(r"^\s*(\d+): \{", block.group(1), re.M)} if block else set()


def pictures(tba: TBA, team: int, year: int, most: int = 2) -> list[Image.Image]:
    found = []
    for item in tba.get(f"/team/frc{team}/media/{year}"):
        if item["type"] != "imgur" or not item.get("direct_url") or len(found) >= most:
            continue
        try:
            image = Image.open(io.BytesIO(requests.get(item["direct_url"], timeout=20, headers=BROWSER).content)).convert("RGB")
        except (requests.RequestException, OSError):
            continue
        if min(image.size) > 200:  # imgur answers a deleted picture with a small notice
            image.thumbnail((CELL - 4, CELL - 4))
            found.append(image)
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("event", help="event key, or a year followed by team numbers")
    ap.add_argument("teams", nargs="*", type=int)
    ap.add_argument("--out", type=Path, default=Path("data/robot_pictures"))
    args = ap.parse_args()
    tba, year = TBA(), int(args.event[:4])
    teams = args.teams or sorted(int(k[3:]) for k in tba.get(f"/event/{args.event}/teams/keys") if k[3:].isdigit())
    if not args.teams:
        teams = [t for t in teams if t not in described(year)]
    cells, without = [], []
    for team in teams:
        got = pictures(tba, team, year)
        cells += [(team, image) for image in got]
        if not got:
            without.append(team)
    args.out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(22)
    for page in range(0, len(cells), COLS * ROWS):
        sheet = Image.new("RGB", (COLS * CELL, ROWS * CELL), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (team, image) in enumerate(cells[page : page + COLS * ROWS]):
            x, y = i % COLS * CELL, i // COLS * CELL
            sheet.paste(image, (x, y))
            draw.rectangle([x, y, x + 76, y + 28], fill="yellow")
            draw.text((x + 4, y + 2), str(team), fill="black", font=font)
        path = args.out / f"{args.event}_{page // (COLS * ROWS)}.jpg"
        sheet.save(path, quality=88)
        print(path)
    print(f"{len(teams)} teams to describe, {len(without)} without a photo: {without}")


if __name__ == "__main__":
    main()
