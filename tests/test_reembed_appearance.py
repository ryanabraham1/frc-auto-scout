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
    def iter_at(self, times):
        for t in sorted(times):
            yield t, np.full((200, 300, 3), round(t * 10) % 255, np.uint8)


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


def test_a_new_detectors_features_get_their_own_bank_file(monkeypatch, tmp_path):
    """Features of another length (a different detector) can not be compared with the event's saved ones:
    they are kept beside them, and neither is lost."""
    monkeypatch.setattr(appearance, "BANK_DIR", tmp_path)
    monkeypatch.setattr(appearance, "BACKBONE", "detector")
    appearance._add_to_bank("2026mttd", {1323: [("qm1:3", np.ones(4, np.float32))]})
    appearance._add_to_bank("2026mttd", {1323: [("qm10:7", np.ones(6, np.float32))], 2813: [("qm10:9", np.ones(6, np.float32))]})
    assert appearance.load_bank("2026mttd", 4)[1323].shape == (1, 4)
    assert {t: f.shape for t, f in appearance.load_bank("2026mttd", 6).items()} == {1323: (1, 6), 2813: (1, 6)}
    appearance._add_to_bank("2026mttd", {1323: [("qm11:2", np.ones(6, np.float32))]})
    assert appearance.load_bank("2026mttd", 6)[1323].shape == (2, 6)
    assert sorted(p.name for p in tmp_path.glob("*.npz")) == ["2026mttd.npz", "2026mttd_6.npz"]
