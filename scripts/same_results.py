"""Does a code change leave a match's results exactly as they were?

    python scripts/same_results.py run OUT_A 2026casnd_qm14 2025casj_qm1     (in the old checkout)
    python scripts/same_results.py run OUT_B 2026casnd_qm14 2025casj_qm1     (in the new checkout)
    python scripts/same_results.py compare OUT_A OUT_B 2026casnd_qm14 2025casj_qm1

`run` processes the matches with the code it is started from and writes results, progress and the
appearance bank under OUT, so the real results stay as they are (per-video caches in the data folder
are still filled). Each run starts from a copy of the appearance bank as it stands, so two runs see the
same bank. A clip the bridge cut for the match (data/integration/clips/<match>_*.mp4) is used when there
is one, as the bridge does.

`compare` checks the result JSON (all but the timings and the folder the weights were loaded from), the
tracklets, the saved blobs and the robot thumbnails. Identical code and weights give identical files, so
any difference comes from the change. It also prints both runs' seconds per match: time the runs back to
back with nothing else on the GPU, or the times say more about the other job than about the change.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TIMINGS = {"processing_s", "processing_stages_s"}


def run(out: Path, matches: list[str]) -> None:
    from autoscout import config, pipeline, progress
    from autoscout.vision import appearance

    out.mkdir(parents=True, exist_ok=True)
    if (out / "appearance").exists():
        shutil.rmtree(out / "appearance")
    if appearance.BANK_DIR.exists():
        shutil.copytree(appearance.BANK_DIR, out / "appearance")
    appearance.BANK_DIR = out / "appearance"
    pipeline.RESULTS_DIR = out / "results"
    progress.DIR = out / "progress"
    for key in matches:
        clips = sorted((config.DATA_DIR / "integration" / "clips").glob(f"{key}_*.mp4"), key=lambda p: p.stat().st_mtime)
        res = pipeline.process_match(key, pipeline.Options(), video_path=str(clips[-1]) if clips else None)
        print(f"DONE {key} {res.get('processing_s', 0):.0f}s", flush=True)


def differences(x, y, path: str = "", out: list | None = None) -> list[str]:
    out = [] if out is None else out
    if len(out) > 40:
        return out
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted(set(x) | set(y), key=str):
            if not path and k in TIMINGS:
                continue
            if k not in x or k not in y:
                out.append(f"{path}/{k}: only in {'A' if k in x else 'B'}")
            else:
                differences(x[k], y[k], f"{path}/{k}", out)
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            out.append(f"{path}: {len(x)} items vs {len(y)}")
        else:
            for i, (p, q) in enumerate(zip(x, y)):
                differences(p, q, f"{path}[{i}]", out)
    elif x != y:
        if path == "/detector_settings/weights" and Path(str(x)).name == Path(str(y)).name:
            return out  # the same weights file, in two checkouts
        out.append(f"{path}: {x!r} vs {y!r}")
    return out


def compare(a: Path, b: Path, matches: list[str]) -> bool:
    import numpy as np

    a, b = a / "results", b / "results"
    same = True
    for key in matches:
        for suffix in ("", "_tracklets"):
            pa, pb = a / f"{key}{suffix}.json", b / f"{key}{suffix}.json"
            if not pa.exists() or not pb.exists():
                print(f"{key}{suffix}.json: missing in {'A' if not pa.exists() else 'B'}")
                same = False
                continue
            ja, jb = json.loads(pa.read_text()), json.loads(pb.read_text())
            found = differences(ja, jb)
            print(f"{key}{suffix}.json:", "identical" if not found else f"{len(found)}{'+' if len(found) > 40 else ''} differences")
            for line in found[:12]:
                print("   ", line)
            same &= not found
            if not suffix:
                print(f"    seconds: {ja.get('processing_s', 0):.0f} vs {jb.get('processing_s', 0):.0f}")
        if not (a / f"{key}_blobs.npz").exists() or not (b / f"{key}_blobs.npz").exists():
            print(f"{key}_blobs.npz: missing")
            same = False
            continue
        za, zb = np.load(a / f"{key}_blobs.npz"), np.load(b / f"{key}_blobs.npz")
        blobs = set(za.files) == set(zb.files) and all(np.array_equal(za[f], zb[f]) for f in za.files)
        print(f"{key}_blobs.npz:", "identical" if blobs else "different")
        thumbs = [{p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in (d / f"{key}_robots").glob("*.jpg")} for d in (a, b)]
        print(f"{key}_robots:", "identical" if thumbs[0] == thumbs[1] else "different")
        same &= blobs and thumbs[0] == thumbs[1]
    print("ALL IDENTICAL" if same else "DIFFERENCES FOUND")
    return same


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "run":
        run(Path(sys.argv[2]), sys.argv[3:])
    elif len(sys.argv) >= 5 and sys.argv[1] == "compare":
        sys.exit(0 if compare(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]) else 1)
    else:
        sys.exit(__doc__)
