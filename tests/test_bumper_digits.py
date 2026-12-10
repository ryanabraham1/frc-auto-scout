import json
import random

import numpy as np

from autoscout.train import bumper_digits as B

TEAMS = [254, 1678, 971, 604, 5940, 649]


def test_anchors_prefer_a_persons_label_then_a_clear_read():
    trk = {"tracklets": [
        {"id": 1, "reads": {"254": 3.0, "1678": 0.5}},   # clear read
        {"id": 2, "reads": {"254": 1.0}},                 # too little evidence
        {"id": 3, "reads": {"971": 2.0, "604": 1.0}},     # contradicted
        {"id": 4, "reads": {"971": 3.0}},                 # read, but a person said otherwise
        {"id": 5, "reads": {}},                           # labelled only
        {"id": 6, "reads": {"9999": 5.0}},                # not in this match
        {"id": 7, "reads": {"649": 5.0}},                 # labelled "not a robot"
    ]}
    out = B.anchors(trk, {4: 604, 5: 5940, 7: 0}, TEAMS)
    assert out == {1: (254, "read"), 4: (604, "manual"), 5: (5940, "manual")}


def test_crops_are_sampled_once_a_second_from_readable_boxes():
    obs = [[t, 0, 0, [0, 0, w, 40], True] for t, w in [(1.0, 30), (1.5, 30), (2.0, 10), (2.1, 30), (3.2, 30)]]
    assert [t for t, _ in B.sample_obs(obs)] == [1.0, 2.1, 3.2]


def test_a_window_is_kept_only_where_the_known_team_wins():
    S = np.array([[-9.0, -3.0, -12.0], [-2.0, -8.0, -10.0], [-5.0, -4.5, -9.0]])
    G = np.array([-3.0, -2.5, -4.0])
    assert B.pick_window(S, G, 0) == (1, True)        # team 0 best in window 1, clear margin
    assert B.pick_window(S, G, 2) is None             # team 2 never wins a window
    S2 = np.array([[-5.0, -5.5, -9.0]])
    assert B.pick_window(S2, np.array([-5.0]), 0) == (0, False)  # wins, but the reader would decline


def test_decide_follows_the_readers_thresholds():
    c = ["254", "1678"]
    assert B.decide(np.array([-1.0, -6.0]), -1.0, c) == 0
    assert B.decide(np.array([-1.0, -2.0]), -1.0, c) is None     # margin under 2
    assert B.decide(np.array([-1.0, -6.0]), 4.0, c) is None      # far below its own free read
    assert B.decide(np.array([-6.0, -12.0]), -6.0, c) is None    # per-character confidence too low


def test_synthetic_bumpers_look_like_broadcast_crops():
    rng = random.Random(0)
    for _ in range(20):
        t = B.synth_text(rng)
        img = B.synth_bumper(t, rng)
        assert t.isdigit() and 1 <= len(t) <= 5
        assert img.ndim == 3 and img.shape[2] == 3 and 10 <= img.shape[0] <= 30 and img.shape[1] >= 8


def test_augment_keeps_a_usable_crop():
    rng = random.Random(1)
    img = np.random.default_rng(0).integers(0, 255, (20, 70, 3), np.uint8)
    for _ in range(20):
        out = B.augment(img, rng)
        assert out.ndim == 3 and out.shape[0] >= 4 and out.shape[1] >= 4


def test_validation_events_never_train_and_duplicates_are_dropped(tmp_path):
    rows = [{"crop": "crops/a.png", "event": "2025casj"}, {"crop": "crops/b.png", "event": "2025cc"},
            {"crop": "crops/b.png", "event": "2025cc"}]
    (tmp_path / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    got = B.load_manifest(tmp_path)
    assert len(got) == 2
    tr, va = B.split_rows(got, {"2025casj"})
    assert [r["crop"] for r in tr] == ["crops/b.png"] and [r["crop"] for r in va] == ["crops/a.png"]


def test_a_saved_strip_gives_the_same_windows_as_the_frame():
    from autoscout.vision.bumper_ocr import bumper_windows

    frame = np.random.default_rng(0).integers(0, 255, (400, 600, 3), np.uint8)
    for box in [(100.4, 50.6, 220.2, 160.7), (-5, 100, 60, 150), (500, 330, 640, 420), (200, -20, 300, 90)]:
        strip, b = B.strip_of(frame, box)
        want, got = bumper_windows(frame, box), bumper_windows(strip, b)
        assert len(want) == len(got) > 0
        assert all(np.array_equal(x, y) for x, y in zip(want, got))


def test_promotion_needs_more_right_and_no_more_wrong():
    base = {"right": 50, "wrong": 2, "declined": 48}
    assert B.gains(base, {"right": 60, "wrong": 2, "declined": 38})
    assert not B.gains(base, {"right": 60, "wrong": 3, "declined": 37})  # new misreads
    assert not B.gains(base, {"right": 50, "wrong": 0, "declined": 50})


def test_strips_count_a_read_of_a_non_robot_as_wrong(tmp_path, monkeypatch):
    import contextlib

    import cv2

    (tmp_path / "strips").mkdir()
    cv2.imwrite(str(tmp_path / "strips" / "a.png"), np.zeros((20, 60, 3), np.uint8))
    rows = [{"strip": "strips/a.png", "box": [0, 0, 60, 30], "teams": TEAMS, "text": t} for t in ("254", "", "971")]

    class Reader:
        def read_many(self, items, teams):
            return [{254: 1.0}, {254: 0.4}, {}]

    monkeypatch.setattr(B, "_reader_with", lambda w: contextlib.nullcontext(Reader()))
    assert B.evaluate_boxes(rows, out_dir=tmp_path) == {"right": 1, "wrong": 1, "declined": 1}


def test_crops_scored_together_are_judged_one_by_one(tmp_path, monkeypatch):
    import contextlib

    import cv2

    for n in ("a", "b", "c"):
        cv2.imwrite(str(tmp_path / f"{n}.png"), np.zeros((20, 60, 3), np.uint8))
    rows = [{"crop": f"{n}.png", "teams": [254, 1678], "text": "254", "easy": n == "a"} for n in ("a", "b", "c", "gone")]

    class Reader:
        def score(self, crops, cands):
            return np.array([[-1.0, -6.0], [-6.0, -1.0], [-1.0, -2.0]]), np.array([-1.0, -1.0, -1.0])

    monkeypatch.setattr(B, "_reader_with", lambda w: contextlib.nullcontext(Reader()))
    out = B.evaluate(rows, out_dir=tmp_path)
    assert out["all"] == {"right": 1, "wrong": 1, "declined": 1}
    assert out["easy"]["right"] == 1 and out["hard"]["wrong"] == 1


def test_a_match_with_tracklets_but_no_result_is_skipped(tmp_path, monkeypatch):
    from autoscout import pipeline

    monkeypatch.setattr(pipeline, "RESULTS_DIR", tmp_path)
    (tmp_path / "2025casj_qm64_tracklets.json").write_text('{"tracklets": []}')
    assert B.harvest_match("2025casj_qm64", tmp_path / "out") == 0
