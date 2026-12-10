"""Fine-tune the bumper reader (PARSeq) on our own bumper crops; see autoscout/train/bumper_digits.py.

    python scripts/train_bumper_reader.py harvest "2025*"                  # crops from processed matches (GPU, videos)
    python scripts/train_bumper_reader.py synth --n 40 --out data/datasets/bumpers/synth_preview   # look at fakes
    python scripts/train_bumper_reader.py train --val-events 2025casj      # never trains on 2025casj
    python scripts/train_bumper_reader.py evaluate --val-events 2025casj --weights data/models/experiments/bumper_parseq.pt
    python scripts/train_bumper_reader.py promote --val-events 2025casj --weights data/models/experiments/bumper_parseq.pt

Keep the events you benchmark identity and credit on (2025casj) as --val-events, so the end-to-end checks
(scripts/identity_holdout.py, scripts/bench2025.py) also stay on matches the reader never trained on.
"""
import argparse
import glob
import json
import random
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoscout import config  # noqa: E402
from autoscout.train import bumper_digits as B  # noqa: E402

DEFAULT_OUT = config.DATA_DIR / "models" / "experiments" / "bumper_parseq.pt"
DEPLOYED = config.DATA_DIR / "models" / "bumper_parseq.pt"


def _show(name: str, r: dict) -> None:
    for g, c in r.items():
        n = max(1, sum(c.values()))
        print(f"  {name:10s} {g:6s} right {c['right'] / n:6.1%}  wrong {c['wrong'] / n:6.2%}  "
              f"declined {c['declined'] / n:6.1%}  ({n})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("harvest")
    h.add_argument("glob", help='match keys, e.g. "2025*"')
    s = sub.add_parser("synth")
    s.add_argument("--n", type=int, default=40)
    s.add_argument("--out", type=Path, default=B.OUT_DIR / "synth_preview")
    for name in ("train", "evaluate", "promote"):
        p = sub.add_parser(name)
        p.add_argument("--val-events", default="2025casj", help="comma-separated events never trained on")
        p.add_argument("--weights", type=Path, default=DEFAULT_OUT)
        if name == "train":
            p.add_argument("--epochs", type=int, default=8)
            p.add_argument("--batch", type=int, default=192)
            p.add_argument("--lr", type=float, default=1e-4)
            p.add_argument("--synth-frac", type=float, default=0.3)
    a = ap.parse_args()

    if a.cmd == "harvest":
        from autoscout.pipeline import RESULTS_DIR
        done = {r["match"] for r in B.load_strips()}  # not the manifest: older harvests kept no strips
        for f in sorted(glob.glob(str(RESULTS_DIR / f"{a.glob}_tracklets.json"))):
            key = Path(f).name[: -len("_tracklets.json")]
            if key in done:
                continue
            print(key, B.harvest_match(key), "crops", flush=True)
        rows = B.load_manifest()
        print(f"manifest: {len(rows)} crops, {sum(not r['easy'] for r in rows)} hard, "
              f"{sum(r['source'] == 'manual' for r in rows)} from dashboard labels")
    elif a.cmd == "synth":
        a.out.mkdir(parents=True, exist_ok=True)
        rng = random.Random(0)
        for i in range(a.n):
            t = B.synth_text(rng)
            cv2.imwrite(str(a.out / f"{i:03d}_{t}.png"), B.synth_bumper(t, rng))
        print("wrote", a.n, "to", a.out)
    else:
        rows = B.load_manifest()
        val_events = set(a.val_events.split(","))
        tr, va = B.split_rows(rows, val_events)
        print(f"{len(tr)} training crops, {len(va)} validation crops ({', '.join(sorted(val_events))})")
        if a.cmd == "train":
            print("saved", B.train(rows, val_events, a.weights, a.epochs, a.batch, a.lr, a.synth_frac))
        else:
            if not va:
                sys.exit("no validation crops: harvest the validation events too")
            base, tuned = B.evaluate(va), B.evaluate(va, a.weights)
            _show("pretrained", base)
            _show("fine-tuned", tuned)
            # every sampled box, read as the pipeline reads it: what shows a new misread
            vs = B.split_rows(B.load_strips(), val_events)[1]
            if not vs:
                sys.exit("no whole-strip validation data: run harvest again (older harvests did not keep it)")
            base["strips"], tuned["strips"] = B.evaluate_boxes(vs), B.evaluate_boxes(vs, a.weights)
            _show("pretrained", {"strips": base["strips"]})
            _show("fine-tuned", {"strips": tuned["strips"]})
            report = {"pretrained": base, "fine_tuned": tuned, "weights": str(a.weights),
                      "val_events": sorted(val_events)}
            a.weights.with_suffix(".eval.json").write_text(json.dumps(report, indent=2))
            if a.cmd == "promote":
                if B.gains(base["all"], tuned["all"], 0.005) and B.gains(base["strips"], tuned["strips"]):
                    DEPLOYED.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(a.weights, DEPLOYED)
                    print("promoted to", DEPLOYED, "(delete it to go back to the pretrained reader)")
                else:
                    print("not promoted: no gain in right reads without more wrong ones")
