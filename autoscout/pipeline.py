"""End-to-end processing of one match video into per-team stats."""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import yaml

from . import config, games, interlace, ocr, overlay
from .boardsteps import BoardSteps
from .games.base import add_calibrated_closeup_evidence, add_closeup_evidence
from .field import Calibration, MoveWatch, align_to_reference, view_similarity
from .tba import TBA, MatchInfo
from .video import VIDEO_DIR, Video, download
from .vision.detect import PersonVeto, RobotDetector, StaticSuppressor, alliance_from_pixels, default_detector
from .vision.identity import IdentityEvidence, drivable_timeline, identity_timeline
from .vision.appearance import add_to_bank, load_bank
from .paths import POST_S, PRE_S
from .vision import air_fuel, floor_fuel, headings, ridge
from .vision.fused_reads import ViewReader, add_fused_reads, wanted_views
from .vision.bumper_ocr import reader
from .vision.tracker import FAINT_CONF, WEAK_CONF, RobotTracker, saved_read_spans, whole_feet
from .vision.element_changes import HZ as HZ_ELEMENTS, ElementWatcher, element_region
from .vision.launch_process import LaunchProcess
from .vision.launches import LaunchExtractor
from .vision.trajectories import Launch, LaunchDetector, ParallelSteps
from .workers import InBatches, InOrder

RESULTS_DIR = config.DATA_DIR / "results"
AUX_CONF = 0.15  # robot detection threshold in close-up views
FUSE_CLOSEUPS = True
FUSED_READ_YEARS = {2026}  # measured on 2026cc only
CALIBRATED_IDENTITY = True  # close-up bumper reads name the wide-shot robot at the read's field position  # fill wide-shot tracks with robots seen in calibrated close-up cameras
CLOSEUP_3D = True  # place close-up robots through the solved cameras (fusion.SolvedView) where an event has them, not its fitted homography
TALL_CLOSEUPS = True  # look for robots down to where a close-up's picture ends, below the panel the REEF is read from
MULTICAM = True  # track robots through the close-up cameras too (vision/multicam.py)
PRE_MATCH_S = 4.0  # s tracked before AUTO starts
TRACKER_EVIDENCE = 8.0  # the tracker labels robots by team, so its station slots are the identity
SLOT_CLOSEUP_EVIDENCE = True  # also re-weigh close-up bumper reads per slot after the tracker has used them
SPOTS_NAME = "spots"  # per-spot fill states read from RESULTS_DIR/<match>_<SPOTS_NAME>.json (scripts/spot_states.py scan)


def load_labels(match_key: str) -> dict[int, int]:
    """Robots a person labelled on the dashboard: {tracklet id: team, or 0 for 'not a robot'}."""
    p = RESULTS_DIR / f"{match_key}_labels.json"
    return {int(k): int(v) for k, v in json.loads(p.read_text()).items()} if p.exists() else {}


def _remember_appearance(event_key: str, match_key: str, tracker) -> None:
    """Add this match's surely-identified robots to the event's appearance bank: tracklets a person
    labelled, and tracklets whose bumper was read as the team they were assigned to."""
    ex: dict[int, list] = {}
    for t in tracker.done + tracker.active:
        if t.emb is None or t.team is None:
            continue
        if t.manual == t.team or (t.reads.get(t.team, 0.0) >= 1.0 and max(t.reads, key=t.reads.get) == t.team):
            ex.setdefault(t.team, []).append((f"{match_key}:{t.id}", t.emb))
    add_to_bank(event_key, ex)


def _finish_identity(event_key, match_key, tracker, labels):
    if tracker.ridge_identity:
        ridge.save(RESULTS_DIR / "ridge", match_key, ridge.references(tracker.done, tracker.all_teams))
    else:
        _remember_appearance(event_key, match_key, tracker)
        tracker.relabel(load_bank(event_key, tracker.emb_size()), labels)


def _to_h264(path: Path):
    """OpenCV writes mp4v, which browsers won't play; re-encode in place so the dashboard can show it."""
    tmp = path.with_suffix(".h264.mp4")
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)])
    if r.returncode == 0:
        tmp.replace(path)


class NeedsCalibration(RuntimeError):
    pass


@dataclass
class Options:
    robot_hz: float = 0.0  # 0 = auto (10 Hz on GPU, 5 Hz on CPU)
    launch_fps: float = 60.0  # airborne-piece frame rate (capped at the video's); dense volleys need 60
    debug_video: bool = False
    weights: str | None = None
    video_height: int = 1080
    log: bool = True


def launch_view(cal: Calibration) -> tuple:
    """Region searched for airborne pieces: the wide shot extended up to the top of the frame.

    High arcs leave the wide shot's top edge; the broadcast graphics above it are static, so
    they never produce *moving* piece-colored blobs and are safe to include.
    """
    x, y, w, h = cal.view
    return (x, 0, w, y + h)


def collect_blobs(match_key: str, video_path: str, fps: float = 60.0) -> None:
    """Re-run only the airborne-piece blob collection for a processed match (fast; no robots)."""
    old = json.loads((RESULTS_DIR / f"{match_key}.json").read_text())
    plugin = games.get(old["year"])
    c = old["calibration"]
    cal = Calibration(event_key=old["event_key"], year=old["year"], view=tuple(c["view"]),
                      points={k: tuple(v) for k, v in c["points"].items()})
    clock = old["clock"]
    video = Video(video_path)
    lview = launch_view(cal)
    step = max(1, int(round(video.fps / fps)))
    lag = max(1, int(round(video.fps / step / 30.0)))
    dets = {n: LaunchDetector(lo, hi, lview, lag=lag) for n, (lo, hi) in plugin.launch_pieces.items()}
    for detector in dets.values():
        detector.online = False  # this pass saves blobs only; live tracks are discarded
    t0 = clock["auto_end_vt"] - clock["auto_len"] - 0.5
    t1 = clock["teleop_end_vt"] + 3.5
    X, Y, W, H = lview
    for t, frame in video.iter_frames(t0, t1, step=step):
        for d in dets.values():
            d.step(t, frame[Y: Y + H, X: X + W])
    np.savez_compressed(RESULTS_DIR / f"{match_key}_blobs.npz",
                        **{k: np.array(d.blobs, dtype=np.float32).reshape(-1, 6) for k, d in dets.items()},
                        view=np.array(lview))


def launch_targets(cal: Calibration, fm) -> dict:
    """Image locations of scoring openings, from optional '<element>_top' calibration points
    (e.g. blue_hub_top). Radius ~ half the opening width at that depth."""
    out = {}
    for name, p in cal.points.items():
        if not name.endswith("_top"):
            continue
        elem = name[:-4]
        e = fm.elements.get(elem)
        if e is None:
            continue
        ppm = cal.px_per_meter_x(e["center"])
        width = max(e.get("size", [1.0])[0], 2 * e.get("radius", 0.5))
        out[elem] = (float(p[0]), float(p[1]), 0.6 * width * ppm)
    return out


def overrides_for(match_key: str) -> dict[str, int]:
    p = config.EVENTS_DIR / f"{match_key.split('_')[0]}_overrides.yaml"
    if not p.exists():
        return {}
    d = yaml.safe_load(p.read_text()) or {}
    return {k: int(v) for k, v in (d.get(match_key) or {}).items()}


def reference_frame(cal: Calibration) -> np.ndarray | None:
    if cal.reference:
        p = Path(cal.reference)
        if not p.is_absolute():
            p = config.ROOT / p
        if p.exists():
            return cv2.imread(str(p))
    return None


# Matches whose official totals may inform a team's prior (2025 event_prior); None = all the event's
# qualification matches. Evaluation pins it so the reference matches never leak into what it checks.
PRIOR_MATCH_KEYS: set | None = None


def _event_matches(tba: TBA, m: MatchInfo) -> list[MatchInfo]:
    """The event's qualification matches (official results), for priors over a team's other matches."""
    try:
        ms = [MatchInfo.from_tba(x) for x in tba.event_matches(m.event_key) if x["comp_level"] == "qm"]
    except Exception:  # offline without a cached schedule: no prior
        return []
    return [x for x in ms if PRIOR_MATCH_KEYS is None or x.key in PRIOR_MATCH_KEYS or x.key == m.key]



BATCH = max(1, int(os.environ.get("AUTOSCOUT_BATCH", 8)))  # frames a GPU model looks at together


class _FrameLine:
    """The threads a tracked frame passes through (see the frame loop in _process).

    The wide detector, the people detector and the close-up cameras each look at frames on a thread of
    their own, `BATCH` frames at a time; `tracked` then gives each frame to the tracker, one at a time in
    frame order; bumper reads follow on `reads`. `pieces` works out the airborne pieces of every frame.
    Each step holds back the ones before it once a few batches wait, so memory stays at a few dozen frames.

    The models share one GPU and gain little from running side by side (measured: under a tenth), but a lot
    from looking at eight frames at once (23.5 to 13.9 ms a frame for the wide shot on an RTX 3060, the same
    robots found). Batches are always the same frames, so two runs of a match agree."""

    def __init__(self, det, veto, look, own_closeups: bool, batch: int = 1, air=None):
        from .vision.detect import find_many, in_full_batches

        # a close-up detector that could not be copied shares the wide shot's model, and so its thread
        shared = look is not None and not own_closeups

        def wide(items):
            found = in_full_batches(batch, lambda views: find_many(det, views, FAINT_CONF), [view for view, _ in items])
            return list(zip(found, look([seen for _, seen in items]))) if shared else [(f, None) for f in found]

        self.wide = InBatches("wide-detector", wide, batch)
        self.people = InBatches("people-detector", lambda views: in_full_batches(batch, veto.people_many, views), batch)
        self.closeups = InBatches("closeup-detector", look, batch) if look is not None and own_closeups else None
        self.air = InBatches("air-fuel", air.look, batch) if air is not None else None  # balls in the air (2026)
        # more room than a batch: a frame here waits for its batch, and a batch fills from the frames after it
        self.tracked = InOrder("tracker", 3 * batch + 3)
        self.reads = InOrder("bumper-reader", 24)
        self.launches = InOrder("launch-linker", 512)  # a frame's few blobs each: cheap to let wait
        self.pieces = ThreadPoolExecutor(max(2, min(6, (os.cpu_count() or 4) // 3)), thread_name_prefix="pieces")

    def robot_frame(self, t, frame, aux_frame, view, cal_now, wide_boxes, track) -> None:
        found = self.wide((view, (frame, aux_frame, t)))
        people = self.people(view)
        looked = self.closeups((frame, aux_frame, t)) if self.closeups is not None else None

        def job():
            dets, seen_here = found.result()
            af, seen = (looked.result() if looked is not None else seen_here) or (aux_frame, None)
            track(t, frame, af, wide_boxes(frame, dets, people.result()), seen, cal_now, people.result())

        self.tracked(job)

    def flush(self) -> None:
        """No more frames are coming: look at the ones still waiting for a full batch."""
        for step in (self.wide, self.people, self.closeups, self.air):
            if step is not None:
                step.flush()

    def close(self) -> None:
        # the models first: closing them releases a tracker job that waits for a batch that will never fill
        for step in (self.wide, self.people, self.closeups, self.air, self.tracked, self.reads, self.launches):
            if step is not None:
                step.close()
        self.pieces.shutdown(wait=True, cancel_futures=True)


def _load_models(detector, weights, ensemble: bool, view: tuple, closeups: bool):
    """(robot detector, people detector), and the bumper reader and close-up detector everybody shares, loaded once.
    The people detector looks at an empty view: its first look also sets the model up."""
    det = detector or default_detector(weights, ensemble=ensemble)
    veto = PersonVeto()
    reader()
    if closeups:
        _aux_detector()
    veto.people_many([np.zeros((*view, 3), np.uint8)])
    return det, veto


def process_match(match_key: str, opts: Options | None = None, tba: TBA | None = None,
                  video_path: str | None = None, detector: RobotDetector | None = None) -> dict:
    opts = opts or Options()
    tba = tba or TBA()
    log = (lambda *a: print(f"[{match_key}]", *a, flush=True)) if opts.log else (lambda *a: None)
    t_start = time.time()
    m = MatchInfo.from_tba(tba.match(match_key))
    plugin = games.get(m.year)
    fm = plugin.field
    from .progress import Progress

    prog = Progress(match_key)
    try:
        with ExitStack() as cleanup:
            return _process(match_key, opts, tba, video_path, detector, log, t_start, m, plugin, fm, prog, cleanup)
    except Exception as e:
        prog.done(error=str(e)[:300])
        raise


def _process(match_key, opts, tba, video_path, detector, log, t_start, m, plugin, fm, prog, cleanup):
    stage_timings = {}
    stage_started = time.perf_counter()

    def finish_stage(name):
        nonlocal stage_started
        now = time.perf_counter()
        stage_timings[name] = round(now - stage_started, 3)
        stage_started = now

    # ---- video ------------------------------------------------------------------------
    if video_path is None:
        if not m.videos and not m.local_video:
            raise RuntimeError(f"{match_key}: no video on TBA")
        prog.update("download", 0.1, "downloading video")
        from .video import match_video
        video_path = str(match_video(m, height=opts.video_height))
    video = Video(video_path)
    log(f"video {Path(video_path).name} {video.width}x{video.height} {video.fps:.0f}fps {video.duration:.0f}s")

    # ---- calibration ------------------------------------------------------------------
    base_cal = Calibration.load(m.event_key)
    if base_cal is None:
        raise NeedsCalibration(f"event {m.event_key} is not calibrated: run `autoscout calibrate {match_key}` "
                               "or use the dashboard's Calibrate page")
    cal = base_cal.scaled((video.width, video.height))
    ref = reference_frame(base_cal)
    if ref is not None and ref.shape[1] != video.width:
        ref = cv2.resize(ref, (video.width, video.height))

    # a picture woven from two instants is taken apart in every frame read from here on (interlace.py)
    x, y, w, h = cal.view
    weave = {"wide": (int(y), int(y + h)), **{n: (int(r[1]), int(r[1] + r[3])) for n, r in (_scaled_views(base_cal, video) or {}).items()}}
    combs = interlace.find(video, weave, 0.15 * video.duration, 0.85 * video.duration)
    if interlace.rows_of(video.path):
        log(f"interlaced picture, undone where robots are read: {combs}")
    # the models load while the scoreboard is read
    loading = cleanup.enter_context(ThreadPoolExecutor(1, thread_name_prefix="models")).submit(
        _load_models, detector, opts.weights, plugin.detector_ensemble, (int(h), int(w)), bool(base_cal.aux_views))
    finish_stage("video_and_calibration")
    # ---- overlay: score timeline + match clock ----------------------------------------
    layout = None
    if base_cal.overlay and tuple(base_cal.overlay.get("frame_size", ())) == (video.width, video.height):
        layout = overlay.OverlayLayout.from_dict(base_cal.overlay)
    if layout is None:
        layout = overlay.detect_layout(video)
        if tuple(base_cal.frame_size) == (video.width, video.height):
            base_cal.overlay = layout.to_dict()
            base_cal.save()
    prog.update("scoreboard", 0.1, "reading match clock and score", force=True)
    tl = overlay.read_timeline(video, layout, fm.auto_len, fm.teleop_len, counters=_counters(base_cal, video))
    clock = tl.clock
    if clock is None:
        raise RuntimeError("could not read the match clock from the overlay")
    # Clips cut by time can hold the wrong match, and every number would then land on the wrong
    # teams. Offseason timestamps and stream archives have both done this.
    if m.comp_level == "qm":
        shown = overlay.shown_qual(video.frame_at(clock.teleop_start_vt + 20))
        if shown is not None and shown != m.match_number:
            raise RuntimeError(f"WRONG_MATCH: this footage shows Qualification {shown}, not {m.match_number}")
    log(f"match clock: auto {clock.start_vt:.1f}-{clock.auto_end_vt:.1f}s, teleop ends {clock.teleop_end_vt:.1f}s; "
        f"overlay final blue {int(tl.blue[-1])} red {int(tl.red[-1])}")

    finish_stage("scoreboard")
    # ---- per-video alignment ----------------------------------------------------------
    mid = video.frame_at(clock.teleop_start_vt + 20)
    if ref is not None and mid is not None:
        cal = align_to_reference(cal, mid, ref)
    # camera-cut detection compares against this video's own wide shot (framing varies per match)
    own_ref = mid if mid is not None else ref

    # ---- frame loop ---------------------------------------------------------------------
    det, veto = loading.result()
    gpu = config.has_gpu()
    robot_hz = opts.robot_hz or (10.0 if gpu else 4.0)
    static = StaticSuppressor(frac=plugin.static_frac, expected_frames=int(
        (clock.teleop_end_vt + 3.5 - max(0.0, clock.start_vt - PRE_MATCH_S)) * robot_hz))
    x, y, w, h = cal.view
    fps = video.fps
    launch_step = max(1, int(round(fps / opts.launch_fps)))
    robot_every = max(1, int(round(fps / robot_hz)))
    ppm_fn = lambda X, Y: np.pi * (0.5 * 0.15 * cal.px_per_meter((X, Y + 30)) / 2) ** 2  # noqa: E731
    lview = launch_view(cal)
    lag = max(1, int(round(fps / launch_step / 30.0)))
    launchers = {name: LaunchDetector(lo, hi, lview, piece_area_fn=ppm_fn, cal=cal, field_model=fm, lag=lag)
                 for name, (lo, hi) in plugin.launch_pieces.items()}
    for L in launchers.values():
        L.online = opts.debug_video
    from .vision.held_pieces import BallFinder

    # round pieces in view, sampled with the robots: who holds one is worked out after tracking
    finders = {name: BallFinder(lo, hi, robot_hz) for name, (lo, hi, _) in plugin.hold_pieces.items()}
    tracker = RobotTracker(cal, fm, {"red": m.red, "blue": m.blue})
    evidence = IdentityEvidence()
    # from a few seconds before AUTO: robots sit still in their start positions, the easiest moment to
    # read every bumper, so each robot starts the match with an identity
    t0, t1 = max(0.0, clock.start_vt - PRE_MATCH_S), clock.teleop_end_vt + 3.5
    writer = None
    if opts.debug_video:
        out = RESULTS_DIR / f"{match_key}_debug.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps / launch_step, (w, h))
    aux_boxes: list = []
    watcher = element_watcher(cal, fm, plugin, (video.width, video.height), _aux_watch(base_cal, video))
    from .vision.aux_views import AuxViewNormalizer
    robot_views = closeup_rects(base_cal, video)
    normalize_aux = AuxViewNormalizer(mid, _scaled_views(base_cal, video), {n: r[3] for n, r in (robot_views or {}).items()})
    # robots the wide shot has no box for, seen by the close-up cameras (events with those cameras solved)
    from .vision.multicam import AIM_FRAMES, GHOST_CONF, is_ghost, match_closeups, still_boxes
    grab = lambda s: normalize_aux(f) if (f := video.frame_at(float(s))) is not None else None  # noqa: E731
    samples = [(float(s), f) for s in np.linspace(clock.start_vt + 2, clock.teleop_end_vt - 5, AIM_FRAMES) if (f := grab(s)) is not None]
    # what the detector makes of the field itself in the wide shot: no faint box there is a robot
    wide_ghosts = still_boxes(lambda im: det(im, conf=GHOST_CONF / 2), [f[y: y + h, x: x + w] for _, f in samples])
    closeups = None
    if MULTICAM and base_cal.aux_views:
        closeups = match_closeups(
            m.event_key, robot_views, (video.width, video.height), samples, det, m.year,
            expected_frames=static.expected_frames, cache=config.DATA_DIR / "cam3d_shift" / f"{match_key}_aims.json", grab=grab,
            maps=closeup_maps(m.event_key, cal))
        for name, aims in (closeups.aims if closeups is not None else {}).items():
            if len(aims) > 1:
                log(f"close-up camera {name} was moved during the match: at " + ", ".join(f"{a['t']:.0f}s" for a in aims[1:]))
    del samples  # whole frames, 6 MB each: not needed again
    # the panels are looked at while the wide shot is: with their own copy of the model, in their own thread
    own_closeups = closeups is not None and closeups.own_detector()
    batch = 1 if opts.debug_video else BATCH if gpu else 1
    early_passes = m.year == 2025 and config.device() == "cuda" and not opts.debug_video
    if early_passes and mid is not None and os.getenv("AUTOSCOUT_CUDA_REPLAY", "1") == "1":
        sample = mid[y: y + h, x: x + w]
        if isinstance(det, RobotDetector) and det.device == "cuda":
            det([sample] * batch, conf=FAINT_CONF)
            det.replay.prepare(det.model, [sample] * batch)
        veto.people_many([sample] * batch)
        veto.replay.prepare(veto.model, [sample] * batch)
        auxiliary = _aux_detector() if robot_views else None
        if isinstance(auxiliary, RobotDetector):
            left, top, width, height = next(iter(robot_views.values()))
            pane = np.ascontiguousarray(mid[top:top + height, left:left + width])
            if pane.size:
                auxiliary(pane, conf=AUX_CONF)
                auxiliary.replay.prepare(auxiliary.model, pane)
    aux = None  # the close-ups' bumper numbers: read from the frame loop's frames where it decodes the ones asked for
    aux_line = InOrder("closeup-reader", 16)
    cleanup.callback(aux_line.close)
    aux_args = base_cal, tl, {"red": m.red, "blue": m.blue}, plugin.aux_every, aux_boxes, early_passes
    first = int(round(t0 * fps))
    if base_cal.aux_views and tl.samples:
        aux = cleanup.enter_context(AuxReads(video, *aux_args))
        if aux.first < first or (aux.first - first) % launch_step or aux.step % launch_step:
            aux = None
    aux_job = aux_line(collect_aux_reads, Video(video_path), *aux_args) if aux is None else None
    masks_job = None
    camera_job = None
    extra3d = {"video": Path(video_path).stem}
    if config.device() == "cuda" and not opts.debug_video:  # where the wide camera pointed, measured beside the tracking
        work = cleanup.enter_context(ThreadPoolExecutor(2, thread_name_prefix="video-pass"))

        def align_camera():
            source = Video(video_path)
            try:
                return _position_camera(m.event_key, clock, match_key, extra3d, source)
            finally:
                source.close()

        camera_job = work.submit(align_camera)
        if early_passes and plugin.measure_reach:
            from .vision.lift import prepare

            masks_job = work.submit(prepare, Video(video_path), clock.to_dict(), cal.view, _scaled_views(base_cal, video))
    wide_watch = MoveWatch(cal, own_ref)
    looks = heading_looks(m)
    look_every = max(1, round(robot_hz / headings.HZ))
    fuel_looks = carpet_fuel(m)
    # balls in the air, marked in about 30 pictures a second: their flights are worked out in metres after the tracking
    air = air_fuel.AirFuel(fuel_looks.finder) if fuel_looks is not None else None
    air_every, air_marks = max(1, int(round(fps / launch_step / air_fuel.HZ))), []
    faint_static = StaticSuppressor(frac=plugin.static_frac, expected_frames=static.expected_frames)  # faint furniture

    n_tracked = 0

    def wide_boxes(frame, found, people):
        """The wide shot's robot boxes in frame pixels, from what the detector found in the view: people
        and the field's own furniture taken out, each box given its alliance."""
        dets = PersonVeto.drop(found, people)
        dets = [d for d in dets if d.conf >= WEAK_CONF or not is_ghost(d, wide_ghosts)]
        for d in dets:
            d.x0 += x; d.x1 += x; d.y0 += y; d.y1 += y
            if not d.alliance:
                d.alliance, _ = alliance_from_pixels(frame, d)
        return dets

    def look(items):
        """For each (frame, its close-up panels if already put in place, t): (the panels put where the event's
        layout has them, what the close-up cameras saw)."""
        panels = [normalize_aux(frame) if aux_frame is None else aux_frame for frame, aux_frame, _ in items]
        return list(zip(panels, closeups.detect_many([(af, t) for af, (_, _, t) in zip(panels, items)])))

    def track(t, frame, aux_frame, dets, seen, cal_now, people):
        """One tracked frame. Called in frame order: the tracker and the suppressors count frames."""
        nonlocal n_tracked
        tracker.cal = cal_now
        if looks is not None and n_tracked % look_every == 0:
            looks.add(t, frame, dets, cal_now.view, aux_frame, seen)
        if fuel_looks is not None and n_tracked % look_every == 0:
            vx, vy = cal_now.view[:2]
            fuel_looks.add(t, frame, cal_now.view, [(d.x0, d.y0, d.x1, d.y1) for d in dets],
                           [(p.x0 + vx, p.y0 + vy, p.x1 + vx, p.y1 + vy) for p in people])
        n_tracked += 1
        # weak ones only extend tracked robots; faint ones only join two sightings of one robot
        firm = [d for d in dets if d.alliance and d.conf >= WEAK_CONF]
        tracker.update(t, frame if aux_frame is None else aux_frame, static(firm),
                       closeups=(lambda wide, xy: closeups.sightings(wide, xy, seen)) if closeups is not None else None,
                       faint=faint_static([d for d in dets if not (d.alliance and d.conf >= WEAK_CONF)]))

    # Decoding, the pieces in the air, the robot detector, the people detector, the close-up cameras, the
    # tracker and the bumper reader each wait on something else (a CPU core, the GPU, Python), so each
    # gets a thread and a frame moves down the line: the same work on the same frames in the same order,
    # without every frame waiting for all of it. The debug video draws the tracker's state on each frame
    # as it is decoded, so it keeps to one frame at a time.
    line = None if opts.debug_video else _FrameLine(det, veto, look if closeups is not None else None, own_closeups, batch, air)
    if line is not None:
        cleanup.callback(line.close)  # its threads end with the match, however the match ends
        tracker.reads_later = line.reads
        steps = {name: ParallelSteps(L, line.pieces) for name, L in launchers.items()}
    # pieces in the air are linked into flights as their frames come in, where the frames are not held up
    extractor = LaunchExtractor(lview, cal, fm, targets=launch_targets(cal, fm))
    linking = {}
    if line is not None and air is None:
        for name, st in steps.items():
            linking[name] = LaunchProcess(copy.copy(extractor), fps / launch_step)
            cleanup.callback(linking[name].close)
            st.each = lambda rows, feed=linking[name].feed: line.launches(feed, rows)
    cal_now = cal
    cut = False
    n_frames = n_cut = 0
    finish_stage("model_and_tracking_setup")
    robots_at = lambda k: k % robot_every < launch_step  # noqa: E731  frame numbers since t0
    board = BoardSteps(layout)
    aux_at = lambda k: aux is not None and aux.wants(first + k)  # noqa: E731
    # Robots and their numbers are read from the unwoven picture. FUEL is followed from frame to frame in the
    # picture as it is: a few unwoven frames among the others would look like movement.
    with video.prefetched_frames(t0, t1, step=launch_step, clean=lambda k: robots_at(k) or aux_at(k)) as frames:
        for i, (t, raw, frame) in enumerate(frames):
            n_frames += 1
            board.see(t, raw)
            prog.update("frames", (t - t0) / max(t1 - t0, 1), f"tracking robots and game pieces ({t - t0:.0f}/{t1 - t0:.0f} s of match)")
            if aux_at(i * launch_step):  # bumper numbers in the close-ups, on a thread of their own
                aux_line(aux.look, t, frame)
            if i % max(1, int(round(0.5 * fps / launch_step))) == 0:
                cut = view_similarity(frame, own_ref, cal.view) < 0.45
            if cut:
                n_cut += 1
                for name, L in launchers.items():
                    L.prev = None
                    if line is not None:
                        steps[name].reset()
                continue
            if (moved := wide_watch.check(t, frame)) is not None:
                # robots are placed with the calibration that fits from here on (their boxes stay frame pixels)
                cal_now = moved
                log(f"wide camera moved {wide_watch.moves[-1][1]:.0f} px during the match, at {t:.0f}s: robot positions follow it")
            aux_frame = None  # the close-up panels put where the event's layout has them: only when used
            if watcher is not None:
                aux_frame = normalize_aux(frame)
                watcher.step(t, aux_frame)
            view = frame[y: y + h, x: x + w]
            lv = raw[lview[1]: lview[1] + lview[3], lview[0]: lview[0] + lview[2]]
            for name, L in launchers.items():
                (L if line is None else steps[name]).step(t, lv)
            if air is not None:
                age = air.see(t, lv)
                if i % air_every == 0 and line is not None:
                    air_marks.append(line.air((t, age, lv)))
                elif i % air_every == 0:
                    air.look([(t, age, lv)])
            if robots_at(i * launch_step):
                for finder in finders.values():
                    finder.step(t, frame)
                if line is None:
                    seen = None
                    if closeups is not None:
                        aux_frame, seen = look([(frame, aux_frame, t)])[0]
                    found = det(view, conf=FAINT_CONF)
                    people = veto.people(view) if found else []
                    track(t, frame, aux_frame, wide_boxes(frame, found, people), seen, cal_now, people)
                else:
                    line.robot_frame(t, frame, aux_frame, view, cal_now, wide_boxes, track)
            if writer is not None:
                vis = view.copy()
                for tid, al, b in tracker.live_boxes(t):
                    col = (0, 0, 255) if al == "red" else (255, 0, 0) if al == "blue" else (200, 200, 200)
                    cv2.rectangle(vis, (int(b[0] - x), int(b[1] - y)), (int(b[2] - x), int(b[3] - y)), col, 2)
                    cv2.putText(vis, f"#{tid}", (int(b[0] - x), int(b[1] - y) - 4), 0, 0.6, col, 2)
                for L in launchers.values():
                    for tr in L.tracks:
                        if len(tr.pts) > 1:
                            p = np.array([(q[1], q[2]) for q in tr.pts[-20:]], np.int32)
                            cv2.polylines(vis, [p], False, (0, 255, 0), 2)
                ph, rem = clock.phase(t)
                cv2.putText(vis, f"{ph} {rem:5.1f}", (10, 30), 0, 1.0, (255, 255, 255), 2)
                writer.write(vis)
    if line is not None:
        line.flush()
        for st in steps.values():
            st.finish()
        line.tracked.wait()  # every frame is in the tracker; bumper reads may still be running
        for f in air_marks:
            f.result()
    finish_stage("frames")
    if writer is not None:
        writer.release()
        _to_h264(out)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    blobs = {k: np.array(L.blobs, dtype=np.float32).reshape(-1, 6) for k, L in launchers.items()}
    np.savez_compressed(RESULTS_DIR / f"{match_key}_blobs.npz", **blobs, view=np.array(lview))
    balls = {k: f.array() for k, f in finders.items()}
    if balls:
        np.savez_compressed(RESULTS_DIR / f"{match_key}_balls.npz", **balls)
    log(f"frames {n_frames} (camera cuts skipped {n_cut})")

    def link_launches():
        launches = {}
        if line is not None:
            line.launches.wait()
        for name, B in ({} if air is not None else blobs).items():  # measured flights take their place (below)
            ex = linking[name].real if name in linking else extractor
            launches[name] = linking[name].finish(B) if name in linking else ex.extract(B)
            launchers[name].rejected_ground = ex.stats.get("not_ballistic", 0)
        log("launches " + ", ".join(f"{k}={len(v)} ({sum(l.n_pieces for l in v):.0f} pieces)" for k, v in launches.items()) +
            "; rejected ground-rolling " + ", ".join(f"{k}={L.rejected_ground}" for k, L in launchers.items()))
        return launches

    # flights are only looked at once the robots have names: until then their process has time to finish
    launches_job = cleanup.enter_context(ThreadPoolExecutor(1, thread_name_prefix="launches")).submit(link_launches)
    finish_stage("debug_video_and_blobs")
    coral_job = branch_job = None
    if early_passes:
        coral_job = work.submit(_coral_changes, match_key, m.event_key, plugin.year, video, clock, normalize_aux)
        branch_job = work.submit(_scan_branches, match_key, m, clock, video, normalize_aux, coral_job, camera_job)
    # ---- identity ------------------------------------------------------------------------
    # The tracker read bumpers while tracking; close-up reads join them, then every tracklet is
    # labelled with a team and slot "red0" is red's first team (bumper reads decide, not order).
    prog.update("close-ups", 0.0, "reading close-up camera views", force=True)
    aux_line.wait()
    aux_reads = aux.finish() if aux is not None else aux_job.result()
    finish_stage("closeup_wait")
    if aux_reads:
        log(f"close-up views: {len(aux_reads)} team reads")
    prog.update("identity", 0.5, "labelling robots with teams", force=True)
    if line is not None:
        tracker.wait_reads()  # they ran on behind the tracker
        tracker.reads_later = None
    views = views_job = None
    if m.year in FUSED_READ_YEARS:  # nearly all of these are known before the robots have names: read them meanwhile
        views = ViewReader(cleanup.enter_context(closing(Video(video_path))))
        views_job = cleanup.enter_context(ThreadPoolExecutor(1, thread_name_prefix="views")).submit(views.read, wanted_views(tracker))
    tracker.ridge_identity = m.year == 2025 and os.getenv("AUTOSCOUT_RIDGE_IDENTITY") == "1"
    labels = load_labels(match_key)
    if tracker.ridge_identity:
        bank = ridge.load(RESULTS_DIR / "ridge", match_key, tracker.all_teams)
    else:
        tracker.embed()
        bank = load_bank(m.event_key, tracker.emb_size())
    tracker.finalize(aux_reads, lambda p, view: fm.dist_to_element(p, view) if view in fm.elements else None,
                     aux_boxes=aux_boxes, cams=closeup_maps(m.event_key, cal, closeups is not None) if CALIBRATED_IDENTITY else None,
                     bank=bank, manual=labels)
    _finish_identity(m.event_key, match_key, tracker, labels)
    if m.year in FUSED_READ_YEARS:  # after labelling: these reads repair it, they do not re-solve it
        prog.update("identity", 0.8, "reading bumpers across views", force=True)
        views_job.result()
        tracker.stats["fused_reads"] = add_fused_reads(tracker, video.frame_at, views=views)
        tracker.repair_saved()
    tracker.save_thumbs(RESULTS_DIR / f"{match_key}_robots")
    (RESULTS_DIR / f"{match_key}_tracklets.json").write_text(json.dumps(tracker.to_dict()))
    if closeups is not None:
        tracker.stats["closeup_sightings"] = closeups.used
        tracker.stats["closeup_aims"] = {n: len(v) for n, v in closeups.aims.items()}
    if wide_watch.moves:
        tracker.stats["wide_moves"] = wide_watch.moves
    log(f"tracker: {tracker.stats}")
    tracks = {s.key: s.track for s in tracker.all_slots()}
    for s in tracker.all_slots():
        team = m.teams(s.alliance)[s.index]
        evidence.add(s.key, team, TRACKER_EVIDENCE, f"tracker ({tracker.confidence(team):.0%} read)")
    finish_stage("identity")
    launches = launches_job.result()
    if line is not None:
        line.close()
    finish_stage("launch_wait")
    ctx = games.MatchContext(match=m, field=fm, cal=cal, clock=clock, timeline=tl, tracks=tracks,
                             identity={}, identity_conf={}, launches=launches)
    ctx.aux_reads = aux_reads
    ctx.aux_boxes = aux_boxes
    ctx.closeup_tracked = closeups is not None
    ctx.blobs, ctx.blob_view = blobs, tuple(lview)
    ctx.balls = balls
    ctx.element_changes = watcher.changes() if watcher is not None else []
    ctx.coral_changes = (coral_job.result() if coral_job else
                         _coral_changes(match_key, m.event_key, plugin.year, video, clock, normalize_aux))
    if ctx.element_changes:
        log(f"pieces placed on elements: {len(ctx.element_changes)}")
    if hasattr(plugin, "identity_evidence"):
        plugin.identity_evidence(ctx, evidence)
    ov = overrides_for(match_key)
    ov.update(_db_overrides(match_key))
    solved = _solve_identity(ctx, evidence, m, clock, ov, tracker.read_spans)
    log("identity " + ", ".join(f"{k}={v}" for k, v in ctx.identity.items()) + f" conf {ctx.identity_conf}")

    # ---- game analysis -------------------------------------------------------------------
    prog.update("analysis", 0.5, "attributing scoring to robots", force=True)
    if plugin.measure_reach:
        # how high each robot reaches above its chassis (elevator / arm), from a quick second read of the video
        prog.update("analysis", 0.3, "measuring robots' reach", force=True)
        from .vision.lift import collect as collect_reach

        ctx.lift_obs, ctx.aux_reach = collect_reach(
            None if masks_job else Video(video_path), {"clock": clock.to_dict(), "aux_boxes": aux_boxes,
                                                       **_track_fields(tracks)}, cal.view, _scaled_views(base_cal, video),
            normalize_aux=True, prepared=masks_job.result() if masks_job else None)
    fused = fuse_closeups(ctx, m.event_key)
    faced = None
    if looks is not None and (seen_looks := looks.table()):
        np.savez_compressed(RESULTS_DIR / f"{match_key}_looks.npz", **seen_looks)
        faced = match_headings(match_key, m.event_key, ctx.tracks, ctx.identity, clock)
    if fuel_looks is not None and fuel_looks.t:
        np.savez_compressed(RESULTS_DIR / f"{match_key}_fuel.npz", **fuel_looks.table())
    ctx.event_matches = _event_matches(tba, m)
    if air is not None and air.t:
        np.savez_compressed(RESULTS_DIR / f"{match_key}_air.npz", size=np.array([video.width, video.height]), area=np.array(lview),
                            **air.table(lview[:2]))
    _attach_3d(ctx, match_key, extra3d, video, camera_job)
    if air is not None:
        prog.update("analysis", 0.4, "working out every ball's flight", force=True)
        launches = measured_flights(match_key, ctx, launches, log)
        if not launches:  # no solved camera after all, or no marks
            launches = {name: extractor.extract(B) for name, B in blobs.items()}
        ctx.launches = launches
    on_carpet = match_fuel(match_key, m.event_key, clock, cal, extra3d.get("cam3d_shift")) if fuel_looks is not None else None
    if (m.year == 2025 and getattr(ctx, "coral_obs", None)
            and not getattr(ctx, "spot_states", None) and SPOTS_NAME == "spots" and (model := _branch_model(m.event_key))):
        from .vision import branch_scan

        states = (branch_scan.finish(branch_job.result(), ctx.tracks, ctx.aux_boxes) if branch_job is not None else
                  branch_scan.scan_match(ctx, video, normalize_aux, model))
        if states:
            ctx.spot_states = states
            (RESULTS_DIR / f"{match_key}_spots.json").write_text(json.dumps(states))
    extra3d.pop("video")
    res = plugin.analyze(ctx)
    finish_stage("analysis")
    result = {
        "match_key": match_key, "event_key": m.event_key, "year": m.year, "label": m.label,
        "comp_level": m.comp_level, "match_number": m.match_number, "set_number": m.set_number,
        "red": m.red, "blue": m.blue, "red_score": m.red_score, "blue_score": m.blue_score,
        "video": m.videos[0] if m.videos else Path(video_path).stem,
        "video_source": m.video_source,
        # A clip of the stream was analyzed although TBA has a video: the clock is the clip's, not that video's.
        **({"own_clip": True} if m.videos and not Path(video_path).name.startswith(m.videos[0].split("?")[0]) else {}),
        "video_offset": round(clock.start_vt, 2), "clock": clock.to_dict(),
        "timeline": tl.to_dict(), "scoreboard_steps": board.finish(tl), "identity": {k: v for k, v in ctx.identity.items()},
        "identity_conf": ctx.identity_conf, "identity_notes": solved.notes[-30:],
        **_track_fields(tracks),
        "launches": {k: [dict(l.to_dict(), pts=[[round(a, 3), round(b, 1), round(c, 1)] for a, b, c in l.pts])
                         for l in v] for k, v in launches.items()},
        "tracker": tracker.stats, "read_spans": tracker.read_spans,
        "identity_scores": {f"{k[0]}:{k[1]}": round(v, 3) for k, v in evidence.score.items()},
        "identity_timed": evidence.timed,
        "aux_reads": ctx.aux_reads,
        "aux_boxes": ctx.aux_boxes,
        "aux_coordinates": "canonical",
        "fused_sightings": fused,
        "closeup_tracked": ctx.closeup_tracked,
        "lift_obs": ctx.lift_obs,
        "aux_reach": getattr(ctx, "aux_reach", []),
        "fused_rows": getattr(ctx, "fused_rows", []),
        "element_changes": ctx.element_changes,
        "coral_changes": ctx.coral_changes,
        "identity_timeline": ctx.identity_tl,
        "calibration": _cal_dict(cal, base_cal.scaled((video.width, video.height))),
        "detector": str(det.weights.name),
        "detector_settings": {"weights": str(det.weights), "imgsz": getattr(det, "imgsz", None),
                              "scales": list(getattr(det, "sizes", [])), "device": config.device(),
                              "weak_conf": WEAK_CONF, "robot_hz": robot_hz},
        **({"headings": faced} if faced else {}),
        **({"floor_fuel": on_carpet} if on_carpet else {}),
        "processing_s": round(time.time() - t_start, 1),
        "processing_stages_s": stage_timings,
        **extra3d,
        **res,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{match_key}.json").write_text(json.dumps(result, default=_json_default))
    prog.done()
    log(f"done in {result['processing_s']}s")
    log("stage seconds: " + ", ".join(f"{k}={v:.1f}" for k, v in stage_timings.items()))
    return result


def _position_camera(event_key, clock, match_key, saved, video):
    """Measure and cache the camera shift without waiting for any robot or coral detections."""
    from .vision import camera3d

    cam = camera3d.load_event_camera(event_key)
    if cam is None:
        return
    shift = saved.get("cam3d_shift")
    cache = config.DATA_DIR / "cam3d_shift" / f"{match_key}.json"  # measured once per video, reused by reanalysis
    if shift is None and cache.exists():
        shift = json.loads(cache.read_text())
        saved["cam3d_shift"] = shift
    if shift is None:
        try:
            if video is None:
                p = VIDEO_DIR / f"{saved.get('video')}.mp4"
                video = Video(str(p)) if p.exists() else None
            if video is not None and clock is not None:
                ts = np.linspace(clock.auto_end_vt, clock.teleop_end_vt - 10, 8)
                region = json.loads(camera3d.event_camera_path(event_key).read_text())["wide"]["region"]
                frames = [f for f in (video.frame_at(float(t)) for t in ts) if f is not None]
                shift = list(camera3d.frame_shift(event_key, frames, region))
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps([float(shift[0]), float(shift[1]), int(shift[2])]))
        except Exception:  # a missing or unreadable video must not stop an analysis that worked without it
            shift = None
        if shift is not None:
            saved["cam3d_shift"] = [round(float(shift[0]), 2), round(float(shift[1]), 2), int(shift[2])]
    return cam.shifted(shift[0], shift[1]) if shift and shift[2] else cam


def _attach_3d(ctx, match_key: str, saved: dict, video=None, camera_job=None) -> None:
    """Join the calibrated wide camera and the completed coral pass for game analysis."""
    camera = (camera_job.result() if camera_job is not None else
              _position_camera(ctx.match.event_key, ctx.clock, match_key, saved, video))
    if camera is None:
        return
    ctx.cam3d = camera
    side = RESULTS_DIR / f"{match_key}_coral.json"
    if side.exists():
        ctx.coral_obs = json.loads(side.read_text())
    spots = RESULTS_DIR / f"{match_key}_{SPOTS_NAME}.json"
    if spots.exists():
        ctx.spot_states = json.loads(spots.read_text())


def heading_looks(m: MatchInfo) -> headings.Looks | None:
    """What collects pictures of the robots to measure which way they face, for a game its network was taught on
    at an event whose wide camera is solved."""
    from .vision import camera3d

    if m.year not in headings.YEARS or not headings.WEIGHTS.exists():
        return None
    cam = camera3d.load_event_camera(m.event_key)
    return None if cam is None else headings.Looks(cam)


def match_headings(match_key: str, event_key: str, tracks: dict, identity: dict, clock) -> dict | None:
    """Which way each robot faced over the match, from the looks saved when its video was processed."""
    path = RESULTS_DIR / f"{match_key}_looks.npz"
    if not path.exists():
        return None
    with np.load(path) as z:
        looks = {k: z[k] for k in z.files}
    return headings.track(looks, tracks, identity, event_key, clock.start_vt - PRE_S, clock.teleop_end_vt + POST_S)


def carpet_fuel(m: MatchInfo) -> floor_fuel.FloorFuel | None:
    """What marks the FUEL on the carpet, for its game at an event whose wide camera is solved."""
    from .vision import camera3d

    if m.year not in floor_fuel.YEARS or not floor_fuel.WEIGHTS.exists():
        return None
    cam = camera3d.load_event_camera(m.event_key)
    return None if cam is None else floor_fuel.FloorFuel(cam)


def match_fuel(match_key: str, event_key: str, clock, cal: Calibration, shift=None) -> dict | None:
    """Where the FUEL lay and rolled on the carpet, from the marks saved when the video was processed."""
    from .vision import camera3d

    path, cam = RESULTS_DIR / f"{match_key}_fuel.npz", camera3d.load_event_camera(event_key)
    if not path.exists() or cam is None:
        return None
    dx, dy, tags = (*(shift or ()), 0, 0, 0)[:3]
    if tags:
        cam = cam.shifted(dx, dy)
    with np.load(path) as z:
        table = {k: z[k] for k in z.files}
    x, y, w, h = (v * cam.size[0] / cal.frame_size[0] for v in cal.view)
    return floor_fuel.track(table, cam, clock.auto_end_vt - clock.auto_len, (x, y, x + w, y + h))


def measured_flights(match_key: str, ctx, launches: dict, log=None) -> dict:
    """The match's FUEL launches measured in metres (vision/fuel_flights.py) from the marks saved when its video was
    processed, in place of the ones found by colour; those stay when there are no marks or no solved camera."""
    from .vision import fuel_flights

    path = RESULTS_DIR / f"{match_key}_air.npz"
    if ctx.match.year not in floor_fuel.YEARS or not path.exists() or getattr(ctx, "cam3d", None) is None:
        return launches
    with np.load(path) as z:
        table = {k: z[k] for k in z.files}
    t0 = time.time()
    found = fuel_flights.launches(table, ctx.cam3d, ctx.tracks, tuple(int(v) for v in table["size"]),
                                  tuple(int(v) for v in table["area"]), ctx.blobs.get("fuel"))
    if not found:
        return launches
    if log:
        log(f"FUEL flights: {len(found)} ({sum(L.n_pieces for L in found):.0f} balls), {time.time() - t0:.1f}s")
    ctx.launches = {**launches, "fuel": found}
    return ctx.launches


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _db_overrides(match_key: str) -> dict[str, int]:
    from . import db

    try:
        return db.get_overrides(db.connect(), match_key)
    except Exception:
        return {}


def reanalyze(match_key: str, tba: TBA | None = None, save: bool = True) -> dict:
    """Re-run identity + game analysis from stored observations (no video work). save=False
    returns the result without writing it (for comparing analysis variants)."""
    from .field import Calibration as Cal
    from .overlay import MatchClock, ScoreSample, ScoreTimeline
    path = RESULTS_DIR / f"{match_key}.json"
    old = json.loads(path.read_text())
    tba = tba or TBA()
    m = MatchInfo.from_tba(tba.match(match_key))
    plugin = games.get(m.year)
    c = old["calibration"]
    cal = Cal(event_key=m.event_key, year=m.year, view=tuple(c["view"]),
              points={k: tuple(v) for k, v in c["points"].items()})
    clock = MatchClock(**old["clock"])
    tl_d = old["timeline"]
    samples = [ScoreSample(t, tm, b, r) for t, tm, b, r in zip(tl_d["t"], tl_d["timer"], tl_d["blue"], tl_d["red"])]
    tl = ScoreTimeline(samples=samples, clock=clock, blue=np.array(tl_d["blue"], float), red=np.array(tl_d["red"], float),
                       counters={k: np.array(v, float) for k, v in tl_d.get("counters", {}).items()})
    tracks = {k: [tuple(r) for r in v] for k, v in old["raw_tracks"].items()}
    base = Cal.load(m.event_key)
    if _stale_calibration(c, base):
        # the event was re-calibrated since this match was processed: re-map its positions from the boxes
        now = _as_framed(base, match_key, old)
        tracks = remap_tracks(tracks, now, cal)
        cal = now
        old["calibration"] = _cal_dict(cal, base)
        old.update(_track_fields(tracks))  # saved with the calibration they now match
        if isinstance(old.get("tracker"), dict):
            old["tracker"]["foot_depth"] = 0.0  # re-mapped from the boxes' bottom edges
        old["remapped"] = True
    # positions saved under another FOOT_DEPTH (vision/tracker.py), or re-mapped from boxes above (depth 0)
    from .vision import tracker as _trk
    tracks = _trk.at_event_depth(tracks, m.event_key, float((old.get("tracker") or {}).get("foot_depth", 0.0)))
    if base is not None and tuple(base.view) == tuple(cal.view):
        cal.aux_watch = base.aux_watch
    launches = {}
    for k, v in old["launches"].items():
        launches[k] = [Launch(t0=d["t0"], t1=d["t1"], start=tuple(d["start"]), end=tuple(d["end"]),
                              apex=tuple(d["apex"]), n_pieces=d["n"], rises=0.0,
                              pts=[tuple(p) for p in d["pts"]], target=d.get("target"),
                              rising=d.get("rising", True), entry_t=d.get("entry_t"),
                              release_t=d.get("release_t"), arc=d.get("arc")) for d in v]
    ctx = games.MatchContext(match=m, field=plugin.field, cal=cal, clock=clock, timeline=tl, tracks=tracks,
                             identity={}, identity_conf={}, launches=launches)
    ctx.aux_reads = [tuple(x) for x in old.get("aux_reads", [])]
    ctx.aux_boxes = old.get("aux_boxes", [])
    ctx.closeup_tracked = old.get("closeup_tracked", False)
    ctx.element_changes = old.get("element_changes", [])
    ctx.coral_changes = old.get("coral_changes", [])
    ctx.lift_obs = old.get("lift_obs", {})
    ctx.aux_reach = old.get("aux_reach", [])
    bp = RESULTS_DIR / f"{match_key}_blobs.npz"
    if bp.exists():
        z = np.load(bp)
        ctx.blobs = {k: z[k] for k in z.files if k != "view"}
        ctx.blob_view = tuple(int(v) for v in z["view"]) if "view" in z.files else tuple(cal.view)
    hp = RESULTS_DIR / f"{match_key}_balls.npz"
    if hp.exists():
        z = np.load(hp)
        ctx.balls = {k: z[k] for k in z.files}
    evidence = IdentityEvidence()
    for key, val in old.get("identity_scores", {}).items():
        slot, team = key.split(":")
        evidence.score[(slot, int(team))] = val
    evidence.timed = [tuple(x) for x in old.get("identity_timed", [])]
    ov = overrides_for(match_key)
    ov.update(_db_overrides(match_key))
    read_spans = old.get("read_spans")
    tp = RESULTS_DIR / f"{match_key}_tracklets.json"
    if read_spans is None and tp.exists():  # saved before read spans were kept: rebuild them from the tracklets
        read_spans = saved_read_spans(json.loads(tp.read_text()))
    if old.get("remapped") and old.get("identity_timeline") and not _renamed(old, ov):
        # A new floor map moves the robots; it does not change who they are. The tracker labelled these
        # tracks under the old map, and re-timing its name swaps on moved positions only made new ones.
        solved = evidence
        solved.notes = list(old.get("identity_notes", []))
        ctx.identity.update(old["identity"])
        ctx.identity_conf.update(old["identity_conf"])
        ctx.identity_tl.update({k: [tuple(x) for x in v] for k, v in old["identity_timeline"].items()})
    else:
        solved = _solve_identity(ctx, evidence, m, clock, ov, read_spans)
    old["fused_sightings"] = fuse_closeups(ctx, m.event_key)
    old["fused_rows"] = getattr(ctx, "fused_rows", [])
    if faced := match_headings(match_key, m.event_key, tracks, ctx.identity, clock):
        old["headings"] = faced
    ctx.event_matches = _event_matches(tba, m)
    _attach_3d(ctx, match_key, old)
    if not any(L.arc for L in launches.get("fuel", [])):
        launches = measured_flights(match_key, ctx, launches)
    if on_carpet := match_fuel(match_key, m.event_key, clock, cal, old.get("cam3d_shift")):
        old["floor_fuel"] = on_carpet
    res = plugin.analyze(ctx)
    old["identity_timeline"] = ctx.identity_tl
    old["launches"] = {name: [dict(L.to_dict(), pts=[[round(t, 3), round(x, 1), round(y, 1)]
                                                   for t, x, y in L.pts]) for L in flights]
                       for name, flights in launches.items()}
    old.update(res)
    old.update(identity=ctx.identity, identity_conf=ctx.identity_conf, identity_notes=solved.notes[-30:],
               red_score=m.red_score, blue_score=m.blue_score)
    if save:
        path.write_text(json.dumps(old, default=_json_default))
    return old


def _renamed(old: dict, ov: dict) -> bool:
    """Does a manual name disagree with the names this result was saved with?"""
    return any(old["identity"].get(k) != v for k, v in ov.items())


def relabel(match_key: str, tba: TBA | None = None) -> dict:
    """Re-label the saved tracklets (after robots were labelled on the dashboard, or the event's
    appearance bank grew), rewrite the per-team tracks, then reanalyze. No video needed."""
    path = RESULTS_DIR / f"{match_key}.json"
    old = json.loads(path.read_text())
    tp = RESULTS_DIR / f"{match_key}_tracklets.json"
    if not tp.exists():
        raise FileNotFoundError(f"{match_key} was processed before tracklets were saved: run it again")
    from .field import Calibration as Cal
    c = old["calibration"]  # the match's own floor map: gap recovery sizes boxes in metres with it
    cal = Cal(event_key=old["event_key"], year=old["year"], view=tuple(c["view"]),
              points={k: tuple(v) for k, v in c["points"].items()})
    tracker = RobotTracker.from_dict(json.loads(tp.read_text()), cal=cal, field_model=games.get(old["year"]).field)
    labels = load_labels(match_key)
    cams = closeup_maps(old["event_key"], cal, old.get("closeup_tracked", False)) if CALIBRATED_IDENTITY else {}
    if cams and old.get("aux_boxes") and tracker.calibrated_reads and not tracker.partners_apart:
        tracker.rejoin(old["aux_boxes"], cams)
    if cams and old.get("aux_boxes") and tracker.add_calibrated_reads(old["aux_boxes"], cams):
        tracker.split_conflicts()
    bank = ridge.load(RESULTS_DIR / "ridge", match_key, tracker.all_teams) if tracker.ridge_identity else None
    tracker.relabel(bank, labels)
    _finish_identity(old["event_key"], match_key, tracker, labels)
    tracks = {s.key: s.track for s in tracker.all_slots()}
    old.update(_track_fields(tracks))
    old["identity_scores"] = {f"{s.key}:{old[s.alliance][s.index]}": TRACKER_EVIDENCE for s in tracker.all_slots()}
    old["identity_timed"] = []
    old["tracker"], old["read_spans"] = tracker.stats, tracker.read_spans
    old.pop("identity_timeline", None)  # named afresh: reanalyze solves it again, re-mapped or not
    path.write_text(json.dumps(old, default=_json_default))
    tp.write_text(json.dumps(tracker.to_dict()))
    return reanalyze(match_key, tba)


def repair_identity(match_key: str) -> list:
    """Apply the anchor repair to a processed match's saved labels (no video, no re-solve): rewrites
    its tracks and tracklets if any label changed, and returns the changed tracklet ids."""
    path = RESULTS_DIR / f"{match_key}.json"
    old = json.loads(path.read_text())
    tp = RESULTS_DIR / f"{match_key}_tracklets.json"
    saved = json.loads(tp.read_text())
    tracker = RobotTracker.from_dict(saved, field_model=games.get(old["year"]).field)
    before = {t.id: t.team for t in tracker.done}
    tracker.repair_saved()
    changed = [t.id for t in tracker.done if t.team != before[t.id]]
    if changed:
        old.update(_track_fields({s.key: s.track for s in tracker.all_slots()}))
        old.setdefault("tracker", {})["anchor_repairs"] = tracker.stats.get("anchor_repairs", 0)
        old["read_spans"] = tracker.read_spans
        old.pop("identity_timeline", None)  # solved again by reanalyze
        path.write_text(json.dumps(old, default=_json_default))
        tp.write_text(json.dumps(tracker.to_dict()))
    return changed


def save_labels(match_key: str, labels: dict[int, int | None]) -> dict:
    """Merge robot labels from the dashboard ({tracklet id: team, 0 = not a robot, None = clear})."""
    cur = load_labels(match_key)
    for k, v in labels.items():
        if v is None:
            cur.pop(int(k), None)
        else:
            cur[int(k)] = int(v)
    (RESULTS_DIR / f"{match_key}_labels.json").write_text(json.dumps({str(k): v for k, v in cur.items()}))
    return relabel(match_key)


def _cal_dict(cal: Calibration, base: Calibration | None) -> dict:
    """A result's saved calibration; aligned_from records the event calibration a per-video alignment
    moved (align_to_reference), so reanalysis keeps the alignment until the event is re-calibrated."""
    out = {"view": list(cal.view), "points": {k: list(map(float, v)) for k, v in cal.points.items()}}
    if base is not None and cal.points != base.points:
        out["aligned_from"] = {k: list(map(float, v)) for k, v in base.points.items()}
    return out


def _stale_calibration(saved: dict, base: Calibration | None) -> bool:
    """Was this result mapped with an event calibration that has since changed (its positions need
    re-mapping from the boxes)? A per-video alignment of the current calibration is not stale."""
    if base is None or tuple(saved.get("view", ())) != tuple(base.view):
        return False
    pts = {k: tuple(v) for k, v in saved.get("points", {}).items()}
    src = saved.get("aligned_from")
    return pts != base.points and (src is None or {k: tuple(v) for k, v in src.items()} != base.points)


def _as_framed(base: Calibration, match_key: str, saved: dict) -> Calibration:
    """The event's calibration moved to where this video's picture sits, as measured by its AprilTags
    (`_position_camera`): one event's framing can differ by 90 px (over 1 m) between matches."""
    shift, cache = saved.get("cam3d_shift"), config.DATA_DIR / "cam3d_shift" / f"{match_key}.json"
    if shift is None and cache.exists():
        shift = json.loads(cache.read_text())
    return base.shifted(*shift[:2]) if shift and shift[2] else base


def remap_tracks(tracks: dict, cal: Calibration, old: Calibration | None = None) -> dict:
    """Field positions of saved tracks under another calibration: observed rows from their boxes' ground
    points. A row between sightings has no box. With the map the tracks were made with (`old`) it goes back
    to its pixel through that map and out through the new one, corrected by what the sightings on either
    side still differ by; without it, it moves as the sighting before it did (or the one after, at the
    start). Two maps can differ by metres at one end of a gap and not at the other: moved that way, a robot
    out of sight at its REEF branch once landed 2 m from it."""
    out = {}
    for k, tr in tracks.items():
        obs = [i for i, r in enumerate(tr) if r[3] and r[4] is not None]
        if not obs:
            out[k] = list(tr)
            continue
        was = np.array([r[1:3] for r in tr], float)
        seen = np.asarray(cal.to_field(whole_feet([tr[i][4] for i in obs], cal)), float)
        base = was if old is None else np.asarray(cal.to_field(old.to_image(was)), float)
        far = ~np.isfinite(base).all(axis=1) | (np.hypot(*(base - was).T) > 5.0)  # a map says nothing out there
        base[far] = was[far]
        off = seen - base[obs]
        n = np.arange(len(tr))
        if old is None:
            shift = off[np.maximum(np.searchsorted(obs, n, side="right") - 1, 0)]
        else:
            shift = np.stack([np.interp(n, obs, off[:, d]) for d in (0, 1)], axis=1)
        new = base + shift
        new[obs] = seen
        out[k] = [(r[0], float(p[0]), float(p[1]), r[3], r[4]) for r, p in zip(tr, new)]
    return out


def _track_fields(tracks: dict) -> dict:
    return {
        "tracks": {k: [(round(r[0], 2), round(r[1], 2), round(r[2], 2), bool(r[3])) for r in tr[::2]]
                   for k, tr in tracks.items()},
        "raw_tracks": {k: [(round(r[0], 3), round(r[1], 3), round(r[2], 3), bool(r[3]), r[4]) for r in tr]
                       for k, tr in tracks.items()},
    }


def _counters(base_cal: Calibration, video: Video) -> dict | None:
    """Extra overlay counters configured for the event (overlay.counters in its YAML), if the video
    has the calibrated frame size."""
    ov = base_cal.overlay or {}
    if ov.get("counters") and tuple(ov.get("frame_size", ())) == (video.width, video.height):
        return ov["counters"]
    return None


def rescore(match_key: str, tba: TBA | None = None) -> dict:
    """Re-read the broadcast score timeline (e.g. after a fix to score reading), then reanalyze."""
    path = RESULTS_DIR / f"{match_key}.json"
    old = json.loads(path.read_text())
    video_path = download(old["video"])
    video = Video(video_path)
    base_cal = Calibration.load(old["event_key"])
    layout = None
    if base_cal.overlay and tuple(base_cal.overlay.get("frame_size", ())) == (video.width, video.height):
        layout = overlay.OverlayLayout.from_dict(base_cal.overlay)
    if layout is None:
        layout = overlay.detect_layout(video)
    fm = games.get(old["year"]).field
    tl = overlay.read_timeline(video, layout, fm.auto_len, fm.teleop_len, counters=_counters(base_cal, video))
    old["timeline"] = tl.to_dict()
    path.write_text(json.dumps(old, default=_json_default))
    return reanalyze(match_key, tba)


def relaunch(match_key: str, tba: TBA | None = None) -> dict:
    """Re-extract launches from the saved per-frame blobs (no video decode), then reanalyze."""
    from .field import Calibration as Cal

    path = RESULTS_DIR / f"{match_key}.json"
    old = json.loads(path.read_text())
    blobs = np.load(RESULTS_DIR / f"{match_key}_blobs.npz")
    m_year = old["year"]
    fm = games.get(m_year).field
    base = Cal.load(old["event_key"])
    c = old["calibration"]
    cal = Cal(event_key=old["event_key"], year=m_year, view=tuple(c["view"]),
              points={**{k: tuple(v) for k, v in c["points"].items()},
                      **{k: tuple(v) for k, v in (base.points if base else {}).items() if k.endswith("_top")}})
    lview = tuple(int(v) for v in blobs["view"]) if "view" in blobs.files else cal.view
    ex = LaunchExtractor(lview, cal, fm, targets=launch_targets(cal, fm))
    out = {}
    for name in blobs.files:
        if name == "view":
            continue
        L = ex.extract(blobs[name])
        out[name] = [dict(l.to_dict(), pts=[[round(a, 3), round(b, 1), round(c, 1)] for a, b, c in l.pts]) for l in L]
    old["launches"] = out
    old["launch_stats"] = ex.stats
    path.write_text(json.dumps(old, default=_json_default))
    return reanalyze(match_key, tba)


def _solve_identity(ctx, evidence: IdentityEvidence, m: MatchInfo, clock, ov: dict,
                    read_spans: dict | None = None) -> IdentityEvidence:
    """Best slot->team mapping per alliance into ctx. Close-up reads are added to a copy, so the stored
    identity scores stay the re-derivable OCR + station evidence; returns that copy (for its notes).
    read_spans: the tracker's {slot: [[from, to], ...]} when its robot's own number was read."""
    ev = copy.deepcopy(evidence)
    ev.t = None
    cams = closeup_maps(m.event_key, ctx.cal, getattr(ctx, "closeup_tracked", False))
    calibrated = {b[1] for b in ctx.aux_boxes} & set(cams)
    if not SLOT_CLOSEUP_EVIDENCE:
        pass
    elif calibrated and CALIBRATED_IDENTITY:
        # reads in calibrated close-ups name the exact robot; other close-ups keep the nearest-element rule
        add_calibrated_closeup_evidence(ctx, ev, cams)
        keep = ctx.aux_reads
        ctx.aux_reads = [x for x in keep if x[1] not in calibrated]
        add_closeup_evidence(ctx, ev)
        ctx.aux_reads = keep
    else:
        add_closeup_evidence(ctx, ev)
    for a in ("red", "blue"):
        keys = [f"{a}{i}" for i in range(3)]
        mapping, conf = ev.solve(keys, m.teams(a), ov)
        if read_spans is not None:
            # The tracker's labels already used these close-up reads, one track piece at a time and only
            # where one robot was clearly the one read. Here they are matched per slot to whichever robot
            # is nearest the element, so a robot hidden behind it hands its reads to a teammate. That may
            # time a swap (identity_timeline) but must not overturn the tracker's slots for the whole match:
            # on a 2025 sim that flipped two robots' labels for a whole match, with 0.4 m moved positions.
            kept, kept_conf = evidence.solve(keys, m.teams(a), ov)
            if kept != mapping:
                ev.notes.append(f"{a}: close-up reads per slot disagree with the tracker's labels; kept the tracker's")
                mapping, conf = kept, kept_conf
        ctx.identity.update(mapping)
        ctx.identity_conf.update(conf)
        # the tracker's slot i is the alliance's i-th team: its read stretches hold while the slot keeps that team
        read = {k: (read_spans or {}).get(k, []) for i, k in enumerate(keys) if mapping.get(k) == m.teams(a)[i]}
        ctx.identity_tl.update(drivable_timeline(identity_timeline(
            ev.timed, keys, m.teams(a), mapping, clock.start_vt, clock.teleop_end_vt + 4, ov, read=read), ctx.tracks))
    return ev


def collect_identity(video: Video, tracks: dict, teams: dict, evidence: IdentityEvidence,
                     every: float = 1.5, budget: int = 400) -> None:
    """Bumper-number OCR on robot boxes sampled across the whole match (time-stamped evidence)."""
    if ocr.has_vision():
        return _collect_identity_dense(video, tracks, teams, evidence)
    jobs = []
    for slot, tr in tracks.items():
        last = -9.0
        for row in tr:
            t, obs, box = row[0], row[3], row[4]
            if obs and box and t - last >= every and (box[2] - box[0]) > 35:
                jobs.append((t, slot, box))
                last = t
    jobs.sort()
    step = max(1, len(jobs) // max(budget, 1))
    all_teams = teams["red"] + teams["blue"]
    for t, slot, box in jobs[::step]:
        frame = video.frame_at(t)
        if frame is not None:
            evidence.t = t
            evidence.ocr_bumper(frame, slot, box, teams[slot[:-1]], all_teams)
    evidence.t = None


def _collect_identity_dense(video: Video, tracks: dict, teams: dict, evidence: IdentityEvidence,
                            every: float = 0.5, min_w: int = 24) -> None:
    """Apple Vision bumper reads of every slot every `every` s, decoding the video once in order."""
    arr = {k: np.array([r[0] for r in v]) for k, v in tracks.items() if v}
    if not arr:
        return
    t0 = min(a[0] for a in arr.values())
    t1 = max(a[-1] for a in arr.values())
    all_teams = teams["red"] + teams["blue"]
    for t, frame in video.iter_frames(t0, t1, step=max(1, int(round(video.fps * every)))):
        for slot, a in arr.items():
            i = int(np.argmin(np.abs(a - t)))
            row = tracks[slot][i]
            if abs(row[0] - t) > 0.25 or not row[3] or not row[4] or row[4][2] - row[4][0] < min_w:
                continue
            evidence.t = t
            evidence.vision_bumper(frame, slot, row[4], teams[slot[:-1]], all_teams)
    evidence.t = None


def identity_pass(match_key: str, video_path: str, every: float = 1.5, budget: int = 400) -> dict:
    """Re-run the bumper-OCR identity pass for a processed match using its stored robot boxes."""
    old = json.loads((RESULTS_DIR / f"{match_key}.json").read_text())
    ev = IdentityEvidence()
    collect_identity(Video(video_path), old["raw_tracks"], {"red": old["red"], "blue": old["blue"]}, ev,
                     every, budget)
    old["identity_scores"] = {f"{k[0]}:{k[1]}": round(v, 3) for k, v in ev.score.items()}
    old["identity_timed"] = ev.timed
    old["identity_notes"] = ev.notes[-40:]
    (RESULTS_DIR / f"{match_key}.json").write_text(json.dumps(old, default=_json_default))
    return reanalyze(match_key)


def collect_aux_reads(video: Video, base_cal: Calibration, timeline, teams: dict, every: float = 1.0,
                      boxes_out: list | None = None, parallel: bool = False) -> list:
    """Read bumper numbers in the close-up views (e.g. reef/hub cams) every `every` s of the match.

    Returns [(t, view_name, team, conf)] for reads matching a team in the match. Close-ups show
    bumpers several times larger than the wide shot, so they identify robots near that element
    (including defenders) even when the wide-shot bumper is unreadable.
    """
    if not base_cal.aux_views or timeline is None or not timeline.samples:
        return []
    with AuxReads(video, base_cal, timeline, teams, every, boxes_out, parallel) as aux:
        for stamp, frame in video.iter_frames(aux.t0, aux.t1, step=aux.step):
            aux.look(stamp, frame)
        return aux.finish()


class AuxReads:
    """collect_aux_reads one frame at a time: `look` at the frames `wants` says yes to, in order, then `finish`. While
    a match is tracked its frames are decoded once, for everybody: the frame loop hands these over as they come."""

    def __init__(self, video: Video, base_cal: Calibration, timeline, teams: dict, every: float, boxes_out: list | None,
                 parallel: bool):
        from .vision.aux_views import AuxViewNormalizer

        self.views = base_cal.aux_views
        self.teams, self.boxes_out = teams, boxes_out
        clock = getattr(timeline, "clock", None)
        self.t0 = clock.start_vt if clock else timeline.samples[0].t
        self.t1 = clock.teleop_end_vt + 2 if clock else timeline.samples[-1].t
        self.fps, self.step = video.fps, max(1, int(round(video.fps * every)))
        self.first, self.video = int(round(self.t0 * self.fps)), video
        self.scale = video.width / base_cal.frame_size[0], video.height / base_cal.frame_size[1]
        self.all_teams = {str(t): t for a in ("red", "blue") for t in teams[a]}
        self.out: list = []
        reference_t = clock.teleop_start_vt + 20 if clock and hasattr(clock, "teleop_start_vt") else self.t0 + 30
        self.robot_views = closeup_rects(base_cal, video)
        self.normalize = AuxViewNormalizer(video.frame_at(reference_t) if len(self.views) == 2 else None,
                                           _scaled_views(base_cal, video), {n: r[3] for n, r in self.robot_views.items()})
        self.pending = InOrder("aux-ocr", 6) if parallel and boxes_out is not None else None

    def wants(self, idx: int) -> bool:
        """Is this frame of the video (by its number) one of those collect_aux_reads would read?"""
        return idx >= self.first and (idx - self.first) % self.step == 0 and idx / self.fps <= min(self.t1, self.video.duration)

    def look(self, t: float, frame: np.ndarray) -> None:
        frame = self.normalize(frame)
        sx, sy = self.scale
        for name, rect in self.views.items():
            x, y, w, h = [int(v) for v in (rect[0] * sx, rect[1] * sy, rect[2] * sx, rect[3] * sy)]
            full = self.robot_views[name][3]  # robots are looked for down to where the picture ends
            if self.boxes_out is not None or not ocr.has_vision():
                # robots in the close-up are found with the robot detector and each bumper is scored
                # against the match's teams (EasyOCR's text finder misses most bumper numbers here).
                # Asking for boxes takes this path on every platform: Apple Vision reads text, not robots,
                # and without boxes the close-up lift, tracks and placement credit all go quiet.
                pane = np.ascontiguousarray(frame[y: y + full, x: x + w])
                if not pane.size:
                    continue
                # close-ups show robots big and from low down, unlike the wide shot the model learned from:
                # a lower threshold finds them; banners and the far crowd sit in the top of the view
                dets = [d for d in _aux_detector()(pane, conf=AUX_CONF) if d.w >= 40 and d.y1 > 0.25 * h]
                for d in dets:
                    col, frac = alliance_from_pixels(pane, d)
                    if col and frac >= 0.7:
                        d.alliance = col  # the bumper colour over the model's guess
                if self.pending:
                    self.pending(self._read_pane, pane, dets, t, name, x, y)
                else:
                    self._read_pane(pane, dets, t, name, x, y)
                continue
            pane = cv2.resize(frame[y: y + h, x: x + w], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            for txt, conf in ocr.read_lines(pane, list(self.all_teams)):
                for d in set(re.findall(r"\d{3,5}", txt)):
                    if d in self.all_teams and conf > 0.3:
                        self.out.append((round(t, 2), name, self.all_teams[d], round(float(conf), 2)))

    def _read_pane(self, pane, detections, stamp, name, left, top):
        reads = reader().read_many([(pane, (det.x0, det.y0, det.x1, det.y1)) for det in detections],
                                   list(self.all_teams.values()))
        for det, got in zip(detections, reads):
            if self.boxes_out is not None:
                colour = det.alliance or alliance_from_pixels(pane, det)[0]
                valid = {team: value for team, value in got.items()
                         if not colour or colour == ("red" if team in self.teams["red"] else "blue")}
                winner = max(valid, key=valid.get) if valid else None
                self.boxes_out.append([round(stamp, 2), name, round(det.x0 + left), round(det.y0 + top),
                                       round(det.x1 + left), round(det.y1 + top), colour, winner,
                                       round(valid[winner], 2) if winner else 0.0])
            for team, confidence in got.items():
                colour = "red" if team in self.teams["red"] else "blue"
                if not det.alliance or det.alliance == colour:
                    self.out.append((round(stamp, 2), name, team, round(confidence, 2)))

    def finish(self) -> list:
        if self.pending:
            self.pending.wait()
        return self.out

    def __enter__(self) -> "AuxReads":
        return self

    def __exit__(self, *_) -> None:
        if self.pending:
            self.pending.close()


_AUX_DET = None


def _aux_detector():
    global _AUX_DET
    if _AUX_DET is None:
        _AUX_DET = default_detector()
    return _AUX_DET


CAMS_DIR = Path(config.ROOT) / "configs" / "events"


def closeup_calibration(event_key: str) -> dict:
    """The event's close-up camera homographies (see vision/fusion.py), if calibrated."""
    p = CAMS_DIR / f"{event_key}_cams.json"
    return json.loads(p.read_text()) if p.exists() else {}


def closeup_maps(event_key: str, cal: Calibration, tracked: bool = True) -> dict:
    """{view: what places a robot seen in that close-up on the map of a match calibrated by `cal`}: the
    solved camera (fusion.SolvedView) where the event has one, else the fitted homography.
    tracked: were this match's robots tracked through the close-ups (its result's "closeup_tracked")? Matches
    processed before that keep the homography. Their close-ups stop at the panel, so many boxes end above the
    robot's feet, and they lean on those sightings to fill in robots the wide shot lost: on 62 saved 2025casj
    matches the solved cameras kept under half of them, and coral credit fell from 95.2% to 94.8%."""
    from .vision.fusion import solved_views

    return {**closeup_calibration(event_key), **(solved_views(event_key, cal) if CLOSEUP_3D and tracked else {})}


def fuse_closeups(ctx, event_key: str) -> int:
    from .vision.fusion import fuse_tracks

    return fuse_tracks(ctx, closeup_maps(event_key, ctx.cal, getattr(ctx, "closeup_tracked", False))) if FUSE_CLOSEUPS else 0


def calibrate_closeups(event_key: str) -> dict:
    """Fit every close-up camera of an event from its processed matches and save it."""
    from .vision.fusion import calibrate_views
    from .vision.tracker import at_event_depth

    results = [json.loads(p.read_text()) for p in sorted(RESULTS_DIR.glob(f"{event_key}_*.json"))
               if p.stem.count("_") == 1]
    base = Calibration.load(event_key)
    for result in results:
        saved = result.get("calibration", {})
        had = float((result.get("tracker") or {}).get("foot_depth", 0.0))
        if _stale_calibration(saved, base):
            result["raw_tracks"] = remap_tracks(result["raw_tracks"], _as_framed(base, result.get("match_key", ""), result))
            had = 0.0  # re-mapped from the boxes' bottom edges
        # fitted to wide-shot positions at the depth the tracker uses now (fit_foot_depth.py runs first)
        result["raw_tracks"] = at_event_depth(result["raw_tracks"], event_key, had)
    views = calibrate_views(results)
    (CAMS_DIR / f"{event_key}_cams.json").write_text(json.dumps(views, indent=1))
    return views


def _scaled_views(base_cal: Calibration, video: Video) -> dict | None:
    """The event's close-up views ({name: [x, y, w, h]}), in this video's pixels."""
    if not base_cal.aux_views:
        return None
    sx, sy = video.width / base_cal.frame_size[0], video.height / base_cal.frame_size[1]
    return {k: [int(r[0] * sx), int(r[1] * sy), int(r[2] * sx), int(r[3] * sy)] for k, r in base_cal.aux_views.items()}


def closeup_rects(base_cal: Calibration, video: Video) -> dict | None:
    """_scaled_views, each made as tall as the camera's picture (its "region" in <event>_cam3d.json) where
    that runs on below the panel. The panels stay as they are for everything read off the REEF; robots
    close to the camera, and the bumpers under them, are in those last rows."""
    from .vision.camera3d import view_spec

    views = _scaled_views(base_cal, video)
    if not views or not TALL_CLOSEUPS or (video.width, video.height) != tuple(base_cal.frame_size):
        return views
    out = {}
    for name, (x, y, w, h) in views.items():
        region = view_spec(base_cal.event_key, name).get("region")
        fits = region and region[0] <= x and region[1] <= y and region[2] >= x + w
        out[name] = [x, y, w, max(h, min(int(region[3]), video.height) - y) if fits else h]
    return out


def _aux_watch(base_cal: Calibration, video: Video) -> dict | None:
    """The event's close-up element regions, in this video's pixels."""
    if not base_cal.aux_watch:
        return None
    sx, sy = video.width / base_cal.frame_size[0], video.height / base_cal.frame_size[1]
    return {k: (r[0] * sx, r[1] * sy, r[2] * sx, r[3] * sy) for k, r in base_cal.aux_watch.items()}


def element_watcher(cal: Calibration, fm, plugin, frame_size, aux_watch: dict | None = None) -> ElementWatcher | None:
    """Watch the scoring elements in the wide shot and, where the event marks one in a close-up view
    (`aux_watch`), in that close-up too (elements named "<view>@cam", e.g. "blue_reef@cam")."""
    regions = {k: r for k in plugin.watch_elements if (r := element_region(cal, fm, k))}
    for view, (x0, y0, x1, y1) in (aux_watch or {}).items():
        if view in plugin.watch_elements:
            regions[f"{view}@cam"] = (int(x0), int(y0), int(x1), int(y1))
    return ElementWatcher(regions, frame_size) if regions else None


def _branch_model(event_key: str) -> Path | None:
    """The 2025 branch reader: the event's own when there is one, otherwise the cross-event REEF model."""
    return next((p for p in (config.DATA_DIR / "spot_states" / event_key / "all.pt",
                             config.ROOT / "models" / "reef-branches-2025.pt") if p.exists()), None)


def _scan_branches(match_key, m, clock, video, normalize, coral_job, camera_job):
    """The part of the branch scan that needs no robots (branch_scan.scan), while they are being labelled.
    It waits for the coral pass and goes on with that pass's decoder: no second one is held in memory."""
    from .vision import branch_scan

    coral_job.result()
    side, model = RESULTS_DIR / f"{match_key}_coral.json", _branch_model(m.event_key)
    if (model is None or SPOTS_NAME != "spots" or (RESULTS_DIR / f"{match_key}_spots.json").exists()
            or (camera := camera_job.result()) is None or not side.exists() or not json.loads(side.read_text())):
        return None
    return branch_scan.scan(clock.to_dict(), m.event_key, match_key, camera, video, normalize, model)


def _coral_changes(match_key: str, event_key: str, year: int, video: Video, clock, normalize) -> list:
    """Coral detected resting on the REEF in the close-ups (vision/coral_track.py); needs the detector
    weights and the event's solved close-up cameras. The detections are kept beside the result."""
    from .vision import coral_track

    cams = coral_track.load_cameras(config.CONFIG_DIR / "events" / f"{event_key}_reef_cams.json")
    if year != 2025 or not cams or clock is None:
        return []
    if coral_track.weights() is None:  # it is not in the repo: a fresh checkout once credited coral without it unnoticed
        print(f"[{match_key}] WARNING: no CORAL detector (models/autoscout-coral-r2.pt): coral credit will be much worse", flush=True)
        return []
    side = RESULTS_DIR / f"{match_key}_coral.json"
    if side.exists():
        obs = json.loads(side.read_text())
    else:
        obs = coral_track.scan(video, clock.auto_end_vt - clock.auto_len - 1, clock.teleop_end_vt + 3, normalize)
        side.write_text(json.dumps(obs))
    return [p for a, (cam, origin) in cams.items() for p in coral_track.placements(obs, cam, a, origin)]


def coral_pass(match_key: str, video_path: str | None = None) -> dict:
    """Find coral placements in a saved match, then recompute its stats."""
    from .vision.aux_views import AuxViewNormalizer

    path = RESULTS_DIR / f"{match_key}.json"
    old = json.loads(path.read_text())
    video = Video(video_path or str(download(old["video"])))
    base = Calibration.load(old["event_key"])
    clk = old["clock"]
    clock = SimpleNamespace(**clk)
    normalize = AuxViewNormalizer(video.frame_at(clk["teleop_end_vt"] - clk["teleop_len"] + 20),
                                  _scaled_views(base, video) if base else None)
    old["coral_changes"] = _coral_changes(match_key, old["event_key"], old["year"], video, clock, normalize)
    path.write_text(json.dumps(old, default=_json_default))
    return reanalyze(match_key)


def element_pass(match_key: str, video_path: str | None = None, save: bool = True) -> dict:
    """Watch the scoring elements of an already processed match for placed pieces, then reanalyze."""
    path = RESULTS_DIR / f"{match_key}.json"
    old = json.loads(path.read_text())
    plugin = games.get(old["year"])
    if video_path is None:
        video_path = str(next(Path(VIDEO_DIR).glob(f"{old['video']}.*")))
    video = Video(video_path)
    c = old["calibration"]
    cal = Calibration(event_key=old["event_key"], year=old["year"], view=tuple(c["view"]),
                      points={k: tuple(v) for k, v in c["points"].items()})
    base = Calibration.load(old["event_key"])
    watcher = element_watcher(cal, plugin.field, plugin, (video.width, video.height), _aux_watch(base, video) if base else None)
    if watcher is None:
        return old
    own_ref = video.frame_at(old["clock"]["teleop_end_vt"] - old["clock"]["teleop_len"] + 20)
    from .vision.aux_views import AuxViewNormalizer
    normalize_aux = AuxViewNormalizer(own_ref, _scaled_views(base, video) if base else None)
    clk = old["clock"]
    step = max(1, int(round(video.fps / HZ_ELEMENTS)))
    cut = False
    for i, (t, frame) in enumerate(video.iter_frames(clk["auto_end_vt"] - clk["auto_len"] - PRE_MATCH_S,
                                                    clk["teleop_end_vt"] + 3.5, step=step)):
        if i % 2 == 0 and own_ref is not None:
            cut = view_similarity(frame, own_ref, cal.view) < 0.45
        if not cut:
            watcher.step(t, normalize_aux(frame) if old.get("aux_coordinates") == "canonical" else frame)
    old["element_changes"] = watcher.changes()
    path.write_text(json.dumps(old, default=_json_default))
    return reanalyze(match_key, save=save)


def lift_pass(match_key: str, video_path: str | None = None) -> dict:
    """Measure how high each tracked robot reaches above its chassis (vision/lift.py), then reanalyze."""
    from .vision.lift import collect

    path = RESULTS_DIR / f"{match_key}.json"
    old = json.loads(path.read_text())
    if video_path is None:
        video_path = str(next(Path(VIDEO_DIR).glob(f"{old['video']}.*")))
    video = Video(video_path)
    base = Calibration.load(old["event_key"])
    old["lift_obs"], old["aux_reach"] = collect(video, old, old["calibration"]["view"],
                                                _scaled_views(base, video) if base else None,
                                                normalize_aux=old.get("aux_coordinates") == "canonical")
    path.write_text(json.dumps(old, default=_json_default))
    return reanalyze(match_key)


def hold_pass(match_key: str, video_path: str | None = None) -> dict:
    """Find the round pieces in view (vision/held_pieces.py) for a match processed before that pass, then
    reanalyze: who held which piece is worked out from them and the saved tracks."""
    from . import games
    from .vision.held_pieces import collect

    path = RESULTS_DIR / f"{match_key}.json"
    old = json.loads(path.read_text())
    plugin = games.get(old["year"])
    if not plugin.hold_pieces:
        return reanalyze(match_key)
    if video_path is None:
        video_path = str(next(Path(VIDEO_DIR).glob(f"{old['video']}.*")))
    video = Video(video_path)
    clock = old["clock"]
    t0 = max(0.0, clock["auto_end_vt"] - clock.get("auto_len", 15) - PRE_MATCH_S)
    balls = {name: collect(video, t0, clock["teleop_end_vt"] + 3.5, lo, hi)
             for name, (lo, hi, _) in plugin.hold_pieces.items()}
    np.savez_compressed(RESULTS_DIR / f"{match_key}_balls.npz", **balls)
    return reanalyze(match_key)


def aux_pass(match_key: str, video_path: str | None = None) -> dict:
    """Collect close-up-view reads (and the robots seen there) for an already processed match, then reanalyze."""
    from .overlay import MatchClock, ScoreSample, ScoreTimeline

    old = json.loads((RESULTS_DIR / f"{match_key}.json").read_text())
    if video_path is None:
        video_path = str(next(Path(VIDEO_DIR).glob(f"{old['video']}.*")))
    base = Calibration.load(old["event_key"])
    tl_d = old["timeline"]
    samples = [ScoreSample(t, tm, b, r) for t, tm, b, r in zip(tl_d["t"], tl_d["timer"], tl_d["blue"], tl_d["red"])]
    # with the match clock, only the match itself is read (not the broadcast before and after it)
    clock = MatchClock(**old["clock"]) if old.get("clock") else None
    tl = ScoreTimeline(samples=samples, clock=clock, blue=np.array(tl_d["blue"], float), red=np.array(tl_d["red"], float))
    boxes: list = []
    old["aux_reads"] = collect_aux_reads(Video(video_path), base, tl, {"red": old["red"], "blue": old["blue"]},
                                         games.get(old["year"]).aux_every, boxes)
    old["aux_boxes"] = boxes
    old["aux_coordinates"] = "canonical"
    old["aux_reach"] = []  # samples belonged to the previous boxes; measure again with lift_pass
    (RESULTS_DIR / f"{match_key}.json").write_text(json.dumps(old, default=_json_default))
    return reanalyze(match_key)
