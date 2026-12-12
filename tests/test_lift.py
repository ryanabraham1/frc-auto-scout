import numpy as np

from autoscout.vision.lift import lift_score, reach_above


def test_packed_masks_preserve_every_reach_sample():
    from autoscout.vision.lift import collect, prepare

    class Video:
        fps = 30
        closed = False

        def frame_at(self, stamp):
            return None

        def iter_frames(self, start, stop, step):
            for index in range(18):
                frame = np.zeros((180, 249, 3), np.uint8)
                frame[5:70, 50 + index:55 + index] = 255
                frame[96:156, 34 + index:40 + index] = 255
                yield index * step / self.fps, frame

        def close(self):
            self.closed = True

    clock = {"auto_end_vt": 18, "auto_len": 15, "teleop_end_vt": 160, "teleop_len": 135}
    video = Video()
    view, panels = (0, 0, 246, 90), {"side": (0, 90, 234, 90)}
    result = {"clock": clock, "aux_boxes": [[index / 6, "side", 20, 138, 80, 167] for index in range(18)],
              "raw_tracks": {"blue0": [(index / 6, 0, 0, True, (30, 55, 90, 85)) for index in range(18)]}}
    expected = collect(video, result, view, panels, normalize_aux=True)
    packed = prepare(video, clock, view, panels)
    assert video.closed and len(packed) == 18
    assert expected[0]["blue0"] and any(value is not None for value in expected[1])
    assert collect(None, result, view, panels, prepared=packed) == expected


def test_lift_requires_nearby_distinct_frames_and_rejects_a_spike():
    assert lift_score([(1, 1), (3, 1)], 0, 4, 0) is None
    assert lift_score([(1, 1), (1, 1)], 0, 4, 0) is None
    assert lift_score([(1, 0), (1.2, 1), (1.4, 0)], 0, 4, 0) == 0
    assert lift_score([(1, .8), (1.5, 1)], 0, 4, .3) == .5


def test_thin_mast_counts_but_another_robot_is_masked():
    mask = np.zeros((140, 120), np.uint8)
    mask[30:87, 58:63] = 255
    box = (30, 80, 90, 120)
    assert reach_above(mask, box, (0, 0), scale=1) > 1
    assert reach_above(mask, box, (0, 0), scale=1, others=[(55, 20, 65, 90)]) == 0


def test_persistent_motion_is_not_a_new_lift():
    from autoscout import games
    from autoscout.games.base import MatchContext

    ctx = MatchContext(match=None, field=games.get(2025).field, cal=None, clock=None,
                       timeline=None, tracks={}, identity={'blue0': 1, 'blue1': 2},
                       identity_conf={}, launches={})
    early = [(i * .1, 0.) for i in range(80)]
    ctx.lift_obs = {
        'blue0': early + [(9 + i * .2, 1.) for i in range(30)],
        'blue1': early + [(9 + i * .2, 0. if i < 15 else 1.) for i in range(30)],
    }
    assert games.get(2025)._reach(ctx, 1, 12, 15) == 0
    assert games.get(2025)._reach(ctx, 2, 12, 15) == 1
