"""Train / fine-tune the robot detector (YOLO) on data/datasets/robots."""
from __future__ import annotations

import json
import random
import re
import shutil
from datetime import datetime
from pathlib import Path

import yaml

from .. import config
from .sam_label import CLASSES, DATASET


def held_out() -> set[str]:
    """Matches used by scripts/det_eval.py: never train on them, or the evaluation flatters."""
    p = config.DATA_DIR / "det_eval" / "points.json"
    if not p.exists():
        return set()
    return {k.rsplit("_", 1)[0] for k in json.loads(p.read_text())}


def source_group(path: Path) -> str:
    """All clips and hand labels from a match belong in the same partition."""
    match = re.match(r"(20\d{2}[a-z0-9]+_(?:qm\d+|[qs]f\d+m\d+|f\d+m\d+))(?:_|$)", path.stem)
    if match:
        return match[1]
    # Dashboard labels use the video id; keep all timestamps from it together.
    dashboard = re.match(r"^(.*)_u\d+(?:_\d+)?$", path.stem)
    if dashboard:
        return dashboard[1]
    return path.stem.rsplit("_", 1)[0]


def source_aliases() -> dict[str, str]:
    """Map dashboard video IDs to matches using local API cache, without network access."""
    by_video: dict[str, set[str]] = {}
    for path in (config.DATA_DIR / "tba_cache").glob("*.json"):
        if not (path.name.startswith("match__") or path.name.endswith("__matches.json")):
            continue
        try:
            raw = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        for match in raw if isinstance(raw, list) else [raw]:
            if not isinstance(match, dict) or "key" not in match:
                continue
            for video in match.get("videos") or []:
                if video.get("type") == "youtube":
                    by_video.setdefault(video["key"], set()).add(match["key"])
    aliases = {}
    for video, matches in by_video.items():
        canonical = next(iter(matches)) if len(matches) == 1 else video
        aliases[video] = canonical
        aliases.update({m: canonical for m in matches})
    return aliases


def aug_source(path: Path) -> Path:
    """The frame an augmented copy (train/augment.py, <stem>_aug<k>) was made from."""
    return path.with_name(re.sub(r"_aug\d+$", "", path.stem) + path.suffix)


def split(val_frac: float = 0.15, seed: int = 0, repeat: int = 6, hand_only: bool = False,
          augmented: bool = False, dataset=None) -> Path:
    """dataset: one or more pseudo-label folders (real footage, sim frames); default data/datasets/robots."""
    datasets = [Path(d) for d in ([dataset] if isinstance(dataset, (str, Path)) else dataset or [DATASET])]
    if not 0 < val_frac < 1 or repeat < 1:
        raise ValueError("validation fraction must be between 0 and 1; repeat must be positive")
    hold = held_out()
    aliases = source_aliases()
    held_groups = {aliases.get(m, m) for m in hold}
    hand_dir = config.DATA_DIR / "datasets" / "hand"
    imgs = []
    for directory in ((hand_dir,) if hand_only else (*datasets, hand_dir)):
        for p in sorted((directory / "images").glob("*.jpg")):
            if aliases.get(source_group(p), source_group(p)) in held_groups:
                continue
            if not (directory / "labels" / f"{p.stem}.txt").exists():
                raise ValueError(f"Missing label file for {p.name}")
            imgs.append(p.resolve())
    if not imgs:
        raise ValueError("No training frames. Save hand labels in the dashboard first.")
    groups: dict[str, list[Path]] = {}
    for p in imgs:
        group = aliases.get(source_group(p), source_group(p))
        groups.setdefault(group, []).append(p)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    if len(keys) < 2:
        raise ValueError("Label at least two different matches/videos for independent validation.")
    # Prefer independently corrected frames for validation where available.
    hand_groups = [k for k in keys if any(p.parent.parent == hand_dir.resolve() for p in groups[k])]
    keys = hand_groups + [k for k in keys if k not in hand_groups]
    n_val = min(len(keys) - 1, max(1, round(len(keys) * val_frac)))
    if hand_groups:
        n_val = min(n_val, max(1, len(hand_groups) // 3))
    val = {p for k in keys[:n_val] for p in groups[k]}
    # A validation match's pseudo labels must also stay out of training.
    train_imgs = [p for p in imgs if p not in val]
    train = [p for p in train_imgs for _ in range(repeat if p.parent.parent == hand_dir.resolve() else 1)]
    n_aug = 0
    if augmented:
        from .augment import AUG_DIR
        # copies (train/augment.py) train with their source match, and only when it is a training match
        train_groups = set(groups) - set(keys[:n_val])
        train_stems = {p.stem for p in train_imgs}  # with hand_only, no copies of pseudo-labelled frames
        for p in sorted((AUG_DIR / "images").glob("*.jpg")):
            g = source_group(aug_source(p))
            g = aliases.get(g, g)
            if aug_source(p).stem in train_stems and g in train_groups and g not in held_groups and (AUG_DIR / "labels" / f"{p.stem}.txt").exists():
                train.append(p.resolve())
                n_aug += 1
    val_hand = [p for p in val if p.parent.parent == hand_dir.resolve()]
    work = config.DATA_DIR / "datasets" / "mixed"
    work.mkdir(parents=True, exist_ok=True)
    (work / "train.txt").write_text("\n".join(p.as_posix() for p in train))
    (work / "val.txt").write_text("\n".join(p.as_posix() for p in sorted(val_hand or val)))
    (work / "split.json").write_text(json.dumps(dict(train_groups=sorted(set(groups) - set(keys[:n_val])),
        val_groups=keys[:n_val], held_out=sorted(hold), unique_train_frames=len(train_imgs),
        train_examples=len(train), validation_frames=len(val_hand or val), hand_repeat=repeat,
        augmented_copies=n_aug), indent=2))
    y = work / "data.yaml"
    y.write_text(yaml.safe_dump(dict(path=work.resolve().as_posix(), train="train.txt", val="val.txt",
                                    names=dict(enumerate(CLASSES)))))
    return y


def pack(weights: Path, out: Path, imgsz: int | None = None, multiscale: bool | None = None) -> Path:
    """A training checkpoint -> weights to deploy or commit: no optimizer, half precision (a fifth of the
    size), nothing about the machine it was trained on, and how the model is meant to be run."""
    import torch
    from ultralytics.utils.torch_utils import strip_optimizer

    out.parent.mkdir(parents=True, exist_ok=True)
    strip_optimizer(str(weights), str(out))
    ckpt = torch.load(out, map_location="cpu", weights_only=False)
    ckpt["git"] = None

    def bare(args):  # file names without the folders they were in
        return {k: re.split(r"[\\/]", v)[-1] if isinstance(v, str) else v for k, v in dict(args or {}).items()}

    ckpt["train_args"] = bare(ckpt.get("train_args"))
    for model in (ckpt.get("model"), ckpt.get("ema")):  # the model object keeps its own copy
        if model is not None:
            if isinstance(getattr(model, "args", None), dict):
                model.args = bare(model.args)
            for attr in ("pt_path", "yaml_file"):
                if isinstance(getattr(model, attr, None), str):
                    setattr(model, attr, re.split(r"[\\/]", getattr(model, attr))[-1])
    ckpt["autoscout"] = {k: v for k, v in (("imgsz", imgsz), ("multiscale", multiscale)) if v is not None}
    torch.save(ckpt, out)
    return out


def promote(candidate: Path) -> dict:
    """Benchmark a candidate against the deployed weights before replacing them."""
    from ..vision.benchmark import evaluate_model, improves
    from ..vision.detect import default_detector, PersonVeto, find_weights

    directory = config.DATA_DIR / "det_eval"
    report = {"candidate": str(candidate), "promoted": False}
    if not (directory / "points.json").exists():
        report["reason"] = "No held-out benchmark; candidate saved for evaluation."
        return report
    # Compare portable weights, even if deployment currently uses TensorRT.
    baseline = find_weights()
    if baseline and baseline.suffix == ".engine":
        baseline = baseline.with_suffix(".pt")
    veto = PersonVeto()
    report["candidate_score"] = evaluate_model(default_detector(candidate, conf=0.3), directory, veto)
    if baseline and baseline.exists():
        report["baseline"] = str(baseline)
        report["baseline_score"] = evaluate_model(default_detector(baseline, conf=0.3), directory, veto)
        if not improves(report["candidate_score"], report["baseline_score"]):
            report["reason"] = "No gain without precision/recall regression; deployed weights retained."
            return report
    else:
        report["reason"] = "No portable baseline to compare; candidate saved for evaluation."
        return report
    out = config.DATA_DIR / "models" / "autoscout-robots.pt"
    if out.exists():
        shutil.copy2(out, candidate.parent / "previous-deployed.pt")
    temp = out.with_suffix(".tmp")
    shutil.copy2(candidate, temp)
    temp.replace(out)
    # An old engine otherwise takes priority over the newly deployed model.
    engine = out.with_suffix(".engine")
    if engine.exists():
        engine.replace(candidate.parent / "previous-deployed.engine")
    report.update(promoted=True, reason="Improved held-out F1 with no precision/recall regression.")
    return report


def alliance_head(base: str | Path, out: Path) -> Path:
    """A copy of a detector that has one plain `robot` class (Team 2102's), as a red_robot / blue_robot
    model. Both new classes start as its robot class, so it finds the same robots from the first step and
    training only has to teach it the two colours."""
    import torch
    from torch import nn

    ck = torch.load(str(base), map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"]).float()
    names = {int(k): str(v).lower() for k, v in model.names.items()}
    if "robot" not in names.values():
        raise ValueError(f"{base} has no plain robot class: {names}")
    robot = next(k for k, v in names.items() if v == "robot")
    head = model.model[-1]
    for branch in ("cv3", "one2one_cv3"):
        for seq in getattr(head, branch, None) or []:
            old = seq[-1]
            new = nn.Conv2d(old.in_channels, len(CLASSES), 1)
            new.weight.data = old.weight.data[[robot] * len(CLASSES)].clone()
            new.bias.data = old.bias.data[[robot] * len(CLASSES)].clone()
            seq[-1] = new
    head.nc = len(CLASSES)
    head.no = head.nc + head.reg_max * 4
    model.nc = head.nc
    model.yaml["nc"] = head.nc
    model.names = dict(enumerate(CLASSES))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model, "ema": None, "train_args": ck.get("train_args", {}), "epoch": -1,
                "license": ck.get("license"), "version": ck.get("version"),
                "from": f"{Path(base).name}: its robot class copied to {CLASSES}"}, str(out))
    return out


def train(base: str | None = None, epochs: int = 60, imgsz: int = 1280, batch: int = 8,
          device: str | None = None, name: str | None = None, repeat: int = 6,
          hand_only: bool = False, freeze: int = 0, lr0: float = 0.0003, augmented: bool = False,
          arch: str = "yolo", dataset=None, rect: bool = False, deploy: bool = True,
          warmup: float | None = None, nbs: int | None = None) -> Path:
    """Serialize GPU training across dashboard and CLI processes, including Windows."""
    from filelock import FileLock, Timeout

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(config.DATA_DIR / "detector-training.lock", timeout=0):
            return _train(base, epochs, imgsz, batch, device, name, repeat, hand_only, freeze, lr0, augmented, arch,
                          dataset, rect, deploy, warmup, nbs)
    except Timeout as e:
        raise RuntimeError("Detector training is already running in another process.") from e


def _train(base, epochs, imgsz, batch, device, name, repeat, hand_only, freeze, lr0, augmented=False, arch="yolo",
           dataset=None, rect=False, deploy=True, warmup=None, nbs=None):
    """Fine-tune deployed weights with corrected frames and independent match validation.

    arch="rtdetr" trains an RT-DETR on the same split instead: a second teacher for pseudo labels
    (train/agreement.py, build_robot_dataset.py --second). It is saved under data/models/teachers and is
    never deployed as the robot detector."""
    from ultralytics import RTDETR, YOLO

    data = split(repeat=repeat, hand_only=hand_only, augmented=augmented, dataset=dataset)
    split_manifest = data.with_name("split.json").read_text()
    from ..vision.detect import DEFAULT_WEIGHTS
    if arch == "rtdetr":
        model = RTDETR(base or "rtdetr-l.pt")
        name = name or "rtdetr_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    else:
        base = base or next((str(p) for p in DEFAULT_WEIGHTS[1:3] if p.exists()), "yolo11s.pt")
        model = YOLO(base)
        if "robot" in {str(v).lower() for v in model.names.values()}:
            # someone else's robot + bumper model: start from it with our two classes
            base = str(alliance_head(base, config.DATA_DIR / "models" / "bases" / f"{Path(base).stem}-alliance.pt"))
            model = YOLO(base)
    dev = device or {"cuda": "0", "mps": "mps"}.get(config.device(), "cpu")
    res = model.train(data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, device=dev,
                      project=str(config.DATA_DIR / "runs"), name=name or "robots_" + datetime.now().strftime("%Y%m%d_%H%M%S"),
                      exist_ok=False,
                      optimizer="AdamW", lr0=lr0, freeze=freeze,
                      mosaic=0.5, fliplr=0.5, hsv_h=0.0,  # keep hue: red vs blue matters
                      scale=0.4, close_mosaic=10, cos_lr=True,
                      **({} if warmup is None else {"warmup_epochs": warmup, "warmup_bias_lr": 0.0}),
                      **({} if nbs is None else {"nbs": nbs}),  # images per optimizer step (64 unless given)
                      rect=rect,  # wide-shot strips at their own shape: a quarter of the memory, no mosaic
                      patience=20, workers=4, plots=False, verbose=False)
    best = Path(res.save_dir) / "weights" / "best.pt"
    if arch == "rtdetr":
        stem = Path(res.save_dir).name
        # RobotDetector loads it as RT-DETR by its name
        out = config.DATA_DIR / "models" / "teachers" / f"{stem if 'rtdetr' in stem.lower() else 'rtdetr_' + stem}.pt"
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, out)
        (out.with_suffix(".split.json")).write_text(split_manifest)
        print(f"second teacher saved: {out} (use with build_robot_dataset.py --second)")
        return out
    out = config.DATA_DIR / "models" / "experiments" / Path(res.save_dir).name / "best.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, out)
    (out.parent / "split.json").write_text(split_manifest)
    # deploy=False: benchmark and keep the candidate, for a model that still needs whole-match checks
    report = promote(out) if deploy else {"candidate": str(out), "promoted": False, "reason": "Saved without deploying."}
    (out.parent / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(report["reason"])
    return out
