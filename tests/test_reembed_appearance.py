import importlib.util
from pathlib import Path

import numpy as np

from autoscout.vision import appearance

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("reembed_appearance", ROOT / "scripts" / "reembed_appearance.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_crops_are_planned_like_the_tracker_cuts_them():
    s = _script()
    obs = [[t, 0.0, 0.0, [100, 100, 100 + w, 160], True] for t, w in
           [(10.0, 40), (10.1, 40), (10.5, 40), (10.6, 10), (11.2, 10), (11.3, 50)]]
    plan = s.crop_plan([{"obs": obs}, {"obs": [[5.0, 0, 0, [0, 0, 5, 5], True]]}])
    assert [t for t, _ in plan[0]] == [10.0, 10.5, 11.3]  # every READ_EVERY s, wide enough to read
    assert 1 not in plan


class _FakeVideo:
    fps = 10.0

    def iter_frames(self, t0, t1, step=1):
        for k in range(int(t0 * 10) - 1, int(t1 * 10) + 2):
            f = np.full((200, 300, 3), k % 255, np.uint8)
            yield k / 10.0, f


def test_crops_come_from_the_frame_at_each_planned_time():
    s = _script()
    plan = {0: [(1.0, (10, 10, 50, 60)), (1.5, (10, 10, 50, 60))], 3: [(1.5, (0, 0, 20, 20))]}
    crops = s.cut_crops(_FakeVideo(), plan)
    assert [int(c[0, 0, 0]) for c in crops[0]] == [10, 15]
    assert [int(c[0, 0, 0]) for c in crops[3]] == [15]
    assert crops[0][0].shape[:2] == (96, 96)


def test_each_backbone_has_its_own_bank(monkeypatch, tmp_path):
    monkeypatch.setattr(appearance, "BANK_DIR", tmp_path)
    monkeypatch.setattr(appearance, "BACKBONE", "detector")
    assert appearance._path("2025casj").name == "2025casj.npz"
    monkeypatch.setattr(appearance, "BACKBONE", "dinov2")
    assert appearance._path("2025casj").name == "2025casj_dinov2.npz"
    appearance._add_to_bank("2025casj", {254: [("qm1:3", np.ones(4, np.float32))]})
    assert set(appearance.load_bank("2025casj")) == {254}
    monkeypatch.setattr(appearance, "BACKBONE", "detector")
    assert appearance.load_bank("2025casj") == {}
