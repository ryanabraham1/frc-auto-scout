import json
import random
from pathlib import Path

import cv2
import numpy as np

from autoscout.train import agreement, augment, train_robots
from autoscout.vision.detect import Det


def _frame(v=60):
    return np.full((200, 300, 3), v, np.uint8)


def test_a_box_either_model_is_sure_of_is_kept():
    out = agreement.combine([Det(10, 10, 50, 50, 0.8, "red")], [], None, _frame())
    assert len(out) == 1 and out[0].conf == 0.8
    out = agreement.combine([], [Det(100, 10, 140, 50, 0.6, "blue")], None, _frame())
    assert len(out) == 1 and out[0].alliance == "blue"


def test_two_weak_boxes_that_agree_are_kept_as_one():
    out = agreement.combine([Det(10, 10, 50, 50, 0.2, "red")], [Det(12, 11, 52, 49, 0.3, "")], None, _frame())
    assert len(out) == 1 and out[0].conf == 0.3 and out[0].alliance == "red"
    assert abs(out[0].x0 - 11) < 1e-6


def test_a_lone_weak_box_needs_motion():
    prev, cur = _frame(), _frame()
    weak = Det(10, 10, 50, 50, 0.3, "red")
    assert agreement.combine([weak], [], prev, cur) == []  # nothing moved: a still red blob
    cur[20:40, 15:45] = 200  # a robot drove in
    assert len(agreement.combine([weak], [], prev, cur)) == 1
    assert agreement.combine([Det(10, 10, 50, 50, 0.1, "red")], [], prev, cur) == []  # below LOW


def test_the_teacher_remembers_the_previous_frame_until_reset():
    first = lambda f, conf=None: [Det(10, 10, 50, 50, 0.3, "red")]  # noqa: E731
    second = lambda f, conf=None: []  # noqa: E731
    t = agreement.AgreementTeacher(first, second)
    a, b = _frame(), _frame()
    b[20:40, 15:45] = 200
    assert t(a) == [] and len(t(b)) == 1
    t.reset()
    assert t(b) == []


def test_occlusion_covers_one_side_of_the_robot_only():
    img = np.zeros((200, 300, 3), np.uint8)
    img[:, :] = (np.arange(300) % 251)[None, :, None]  # texture to copy from
    img[50:100, 100:160] = 255
    augment.occlude(img, (100, 50, 160, 100), random.Random(1))
    covered = (img[50:100, 100:160] != 255).any(axis=(0, 2))
    n = int(covered.sum())
    assert 0.2 * 60 <= n <= 0.5 * 60
    assert covered[0] or covered[-1]  # a band at one side, not the middle


def test_augmented_copies_keep_the_labels(tmp_path):
    src = tmp_path / "robots"
    (src / "images").mkdir(parents=True)
    (src / "labels").mkdir()
    img = np.random.default_rng(0).integers(0, 255, (120, 200, 3), np.uint8)
    for i in range(6):
        cv2.imwrite(str(src / "images" / f"2025casj_qm1_{i}.jpg"), img)
        (src / "labels" / f"2025casj_qm1_{i}.txt").write_text("0 0.5 0.5 0.3 0.4")
    out = tmp_path / "aug"
    n = augment.build([src], out, frac=1.0)
    assert n >= 1
    (src / "labels" / "2025casj_qm1_0.txt").write_text("")  # a correction: nothing in this frame
    augment.build([src], out, frac=1.0)
    assert not (out / "images" / "2025casj_qm1_0_aug0.jpg").exists()  # its old copy is gone too
    for p in (out / "labels").glob("*.txt"):
        assert p.stem.endswith("_aug0") and p.read_text() == "0 0.5 0.5 0.3 0.4"


def test_augmented_copies_train_only_with_their_training_match(tmp_path, monkeypatch):
    data = tmp_path / "data"
    robots, hand, aug = data / "datasets" / "robots", data / "datasets" / "hand", data / "datasets" / "robots_aug"
    img = np.zeros((20, 20, 3), np.uint8)
    for d, stems in ((robots, [f"2025casj_qm{m}_{k}" for m in (1, 2, 3, 4) for k in (10, 20)]),
                     (aug, [f"2025casj_qm{m}_10_aug0" for m in (1, 2, 3, 4)] + ["2025casj_qm9_10_aug0", "2025casj_qm1_99_aug0", "2025casj_qm2_99_aug0",
                             "2025casj_qm3_99_aug0", "2025casj_qm4_99_aug0"])):
        (d / "images").mkdir(parents=True)
        (d / "labels").mkdir(parents=True)
        for s in stems:
            cv2.imwrite(str(d / "images" / f"{s}.jpg"), img)
            (d / "labels" / f"{s}.txt").write_text("0 0.5 0.5 0.2 0.2")
    (data / "det_eval").mkdir(parents=True)
    (data / "det_eval" / "points.json").write_text(json.dumps({"2025casj_qm9_45": []}))  # held out
    hand.mkdir(parents=True)
    monkeypatch.setattr(train_robots.config, "DATA_DIR", data)
    monkeypatch.setattr(train_robots, "DATASET", robots)
    monkeypatch.setattr(augment, "AUG_DIR", aug)
    y = train_robots.split(val_frac=0.25, augmented=True)
    work = Path(y).parent
    train = [Path(p) for p in (work / "train.txt").read_text().splitlines()]
    val = [Path(p) for p in (work / "val.txt").read_text().splitlines()]
    val_matches = {p.stem.rsplit("_", 1)[0] for p in val}
    copies = [p for p in train if p.stem.endswith("_aug0")]
    assert copies and all(not p.stem.endswith("_aug0") for p in val)
    assert all(p.stem.split("_")[1] not in {m.split("_")[1] for m in val_matches} for p in copies)
    assert not any("_99_" in p.stem for p in copies)  # nor one whose source frame is not trained on
    assert not any("qm9" in p.stem for p in copies)  # the held-out match's copy is never trained on
    assert json.loads((work / "split.json").read_text())["augmented_copies"] == len(copies)
