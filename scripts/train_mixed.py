"""Train the robot detector on hand labels (data/datasets/hand, repeated) plus pseudo labels.

usage: python scripts/train_mixed.py NAME [--base models/autoscout-robots.pt] [--repeat 6] [--epochs 40]
Saves candidate weights and an evaluation report under data/models/experiments/NAME/.
Deploys only if held-out precision and recall do not regress and F1 improves.
"""
import argparse

from autoscout import config
from autoscout.train.train_robots import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--base", default=str(config.ROOT / "models" / "autoscout-robots.pt"))
    ap.add_argument("--repeat", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr0", type=float, default=0.0003)
    ap.add_argument("--freeze", type=int, default=0, help="leave the first n layers as they are")
    ap.add_argument("--rect", action="store_true", help="train on the strips at their own shape (less memory)")
    ap.add_argument("--dataset", nargs="+", help="label folders: real footage, sim frames (default data/datasets/robots)")
    ap.add_argument("--warmup", type=float, help="epochs of warm-up from zero learning rate: for a base that is already\n"
                    "good, the default warm-up moves its biases far too fast under AdamW")
    ap.add_argument("--nbs", type=int, help="images per optimizer step (64 by default: few steps on a small set)")
    ap.add_argument("--no-deploy", action="store_true", help="save the candidate only, whatever it scores")
    a = ap.parse_args()

    out = train(base=a.base, epochs=a.epochs, imgsz=a.imgsz, name=a.name, repeat=a.repeat, batch=a.batch,
                lr0=a.lr0, freeze=a.freeze, rect=a.rect, dataset=a.dataset, deploy=not a.no_deploy,
                warmup=a.warmup, nbs=a.nbs)
    print("weights:", out)


if __name__ == "__main__":  # dataloader workers re-import this file on Windows
    main()
