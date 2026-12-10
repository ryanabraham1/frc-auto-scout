"""End-to-end processing of one match video into per-team stats."""
from __future__ import annotations

import copy
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import yaml

from . import config, games, ocr, overlay
from .games.base import add_calibrated_closeup_evidence, add_closeup_evidence
from .field import Calibration, align_to_reference, view_similarity
from .tba import TBA, MatchInfo
from .video import VIDEO_DIR, Video, download
from .vision.detect import PersonVeto, RobotDetector, StaticSuppressor, alliance_from_pixels, default_detector
from .vision.identity import IdentityEvidence, identity_timeline
from .vision.appearance import add_to_bank, load_bank
from .vision.fused_reads import add_fused_reads
from .vision.bumper_ocr import reader
from .vision.tracker import WEAK_CONF, RobotTracker
from .vision.element_changes import HZ as HZ_ELEMENTS, ElementWatcher, element_region
from .vision.launches import LaunchExtractor
from .vision.trajectories import Launch, LaunchDetector

RESULTS_DIR = config.DATA_DIR / "results"
AUX_CONF = 0.15  # robot detection threshold in close-up views
FUSE_CLOSEUPS = True
FUSED_READ_YEARS = {2026}  # measured on 2026cc only
# Seasons whose robots are mapped to the floor through the event's 3D AprilTag camera, where one is solved
# (configs/events/<event>_cam3d.json), instead of the clicked 4-landmark homography. At 2025casj the two
# disagree by 0.3-0.6 m (median). Off: on 43 matches it credited no better and placed robots at the BARGE
# no better (docs/2025_BENCHMARK.md).
CAM3D_FLOOR: set[int] = set()
CALIBRATED_IDENTITY = True  # close-up bumper reads name the wide-shot robot at the read's field position  # fill wide-shot tracks with robots seen in calibrated close-up cameras
PRE_MATCH_S = 4.0  # s tracked before AUTO starts
TRACKER_EVIDENCE = 8.0  # the tracker labels robots by team, so its station slots are the identity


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
        return _process(match_key, opts, tba, video_path, detector, log, t_start, m, plugin, fm, prog)
    except Exception as e:
        prog.done(error=str(e)[:300])
        raise


def _process(match_key, opts, tba, video_path, detector, log, t_start, m, plugin, fm, prog):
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
    floor_saved = {"video": Path(video_path).stem}
    floor_cam = None
    if m.year in CAM3D_FLOOR:
        floor_cam = _floor_camera(m.event_key, m.year, _cam3d_shift(match_key, m.event_key, floor_saved, video, clock),
                                  (video.width, video.height))
        cal = _with_floor(cal, floor_cam)
        log("robots mapped to the floor through the event's 3D camera" if floor_cam is not None else
            "robots mapped to the floor through the clicked calibration (no 3D camera confirmed for this video)")
    # camera-cut detection compares against this video's own wide shot (framing varies per match)
    own_ref = mid if mid is not None else ref

    # ---- frame loop ---------------------------------------------------------------------
    det = detector or default_detector(opts.weights, ensemble=plugin.detector_ensemble)
    veto = PersonVeto()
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
    # the close-up pass only needs the score timeline, so it reads its own copy of the video in a
    # thread while the frame loop runs (decoding and OCR overlap instead of running back to back)
    reader()  # load the shared bumper reader once, before two threads ask for it
    aux_pool = ThreadPoolExecutor(1)
    aux_boxes: list = []
    aux_job = aux_pool.submit(collect_aux_reads, Video(video_path), base_cal, tl, {"red": m.red, "blue": m.blue},
                              plugin.aux_every, aux_boxes)
    watcher = element_watcher(cal, fm, plugin, (video.width, video.height), _aux_watch(base_cal, video))
    from .vision.aux_views import AuxViewNormalizer
    normalize_aux = AuxViewNormalizer(mid, _scaled_views(base_cal, video))
    cut = False
    n_frames = n_cut = 0
    finish_stage("model_and_tracking_setup")
    with video.prefetched_frames(t0, t1, step=launch_step) as frames:
        for i, (t, frame) in enumerate(frames):
            n_frames += 1
            prog.update("frames", (t - t0) / max(t1 - t0, 1), f"tracking robots and game pieces ({t - t0:.0f}/{t1 - t0:.0f} s of match)")
            if i % max(1, int(round(0.5 * fps / launch_step))) == 0:
                cut = view_similarity(frame, own_ref, cal.view) < 0.45
            if cut:
                n_cut += 1
                for L in launchers.values():
                    L.prev = None
                continue
            if watcher is not None:
                watcher.step(t, normalize_aux(frame))
            view = frame[y: y + h, x: x + w]
            lv = frame[lview[1]: lview[1] + lview[3], lview[0]: lview[0] + lview[2]]
            for L in launchers.values():
                L.step(t, lv)
            if (i * launch_step) % robot_every < launch_step:
                dets = veto(view, det(view, conf=WEAK_CONF))  # weak ones only extend tracked robots
                for d in dets:
                    d.x0 += x; d.x1 += x; d.y0 += y; d.y1 += y
                    if not d.alliance:
                        d.alliance, _ = alliance_from_pixels(frame, d)
                tracker.update(t, frame, static([d for d in dets if d.alliance]))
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
    finish_stage("frames")
    if writer is not None:
        writer.release()
        _to_h264(out)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    blobs = {k: np.array(L.blobs, dtype=np.float32).reshape(-1, 6) for k, L in launchers.items()}
    np.savez_compressed(RESULTS_DIR / f"{match_key}_blobs.npz", **blobs, view=np.array(lview))
    extractor = LaunchExtractor(lview, cal, fm, targets=launch_targets(cal, fm))
    launches = {}
    for name, B in blobs.items():
        launches[name] = extractor.extract(B)
        launchers[name].rejected_ground = extractor.stats.get("not_ballistic", 0)
    log(f"frames {n_frames} (camera cuts skipped {n_cut}); launches " +
        ", ".join(f"{k}={len(v)} ({sum(l.n_pieces for l in v):.0f} pieces)" for k, v in launches.items()) +
        "; rejected ground-rolling " + ", ".join(f"{k}={L.rejected_ground}" for k, L in launchers.items()))

    finish_stage("launch_extraction_and_debug_video")
    # ---- identity ------------------------------------------------------------------------
    # The tracker read bumpers while tracking; close-up reads join them, then every tracklet is
    # labelled with a team and slot "red0" is red's first team (bumper reads decide, not order).
    prog.update("close-ups", 0.0, "reading close-up camera views", force=True)
    aux_reads = aux_job.result()
    aux_pool.shutdown()
    finish_stage("closeup_wait")
    if aux_reads:
        log(f"close-up views: {len(aux_reads)} team reads")
    prog.update("identity", 0.5, "labelling robots with teams", force=True)
    tracker.embed()
    tracker.finalize(aux_reads, lambda p, view: fm.dist_to_element(p, view) if view in fm.elements else None,
                     aux_boxes=aux_boxes, cams=closeup_calibration(m.event_key) if CALIBRATED_IDENTITY else None,
                     bank=load_bank(m.event_key), manual=load_labels(match_key))
    # robots identified for sure (bumper read / labelled) teach the bank; label again with it
    _remember_appearance(m.event_key, match_key, tracker)
    tracker.relabel(load_bank(m.event_key), load_labels(match_key))
    if m.year in FUSED_READ_YEARS:  # after labelling: these reads repair it, they do not re-solve it
        prog.update("identity", 0.8, "reading bumpers across views", force=True)
        tracker.stats["fused_reads"] = add_fused_reads(tracker, video.frame_at)
        tracker.repair_saved()
    tracker.save_thumbs(RESULTS_DIR / f"{match_key}_robots")
    (RESULTS_DIR / f"{match_key}_tracklets.json").write_text(json.dumps(tracker.to_dict()))
    log(f"tracker: {tracker.stats}")
    tracks = {s.key: s.track for s in tracker.all_slots()}
    for s in tracker.all_slots():
        team = m.teams(s.alliance)[s.index]
        evidence.add(s.key, team, TRACKER_EVIDENCE, f"tracker ({tracker.confidence(team):.0%} read)")
    ctx = games.MatchContext(match=m, field=fm, cal=cal, clock=clock, timeline=tl, tracks=tracks,
                             identity={}, identity_conf={}, launches=launches)
    ctx.aux_reads = aux_reads
    ctx.aux_boxes = aux_boxes
    ctx.blobs, ctx.blob_view = blobs, tuple(lview)
    ctx.element_changes = watcher.changes() if watcher is not None else []
    ctx.coral_changes = _coral_changes(match_key, m.event_key, plugin.year, video,
                                       clock, normalize_aux)
    if ctx.element_changes:
        log(f"pieces placed on elements: {len(ctx.element_changes)}")
    if hasattr(plugin, "identity_evidence"):
        plugin.identity_evidence(ctx, evidence)
    ov = overrides_for(match_key)
    ov.update(_db_overrides(match_key))
    solved = _solve_identity(ctx, evidence, m, clock, ov)
    log("identity " + ", ".join(f"{k}={v}" for k, v in ctx.identity.items()) + f" conf {ctx.identity_conf}")

    finish_stage("identity")
    # ---- game analysis -------------------------------------------------------------------
    prog.update("analysis", 0.5, "attributing scoring to robots", force=True)
    if plugin.measure_reach:
        # how high each robot reaches above its chassis (elevator / arm), from a quick second read of the video
        from .vision.lift import collect as collect_reach

        prog.update("analysis", 0.3, "measuring robots' reach", force=True)
        ctx.lift_obs, ctx.aux_reach = collect_reach(
            Video(video_path), {"clock": clock.to_dict(), "aux_boxes": aux_boxes, **_track_fields(tracks)}, cal.view,
            _scaled_views(base_cal, video), normalize_aux=True)
    fused = fuse_closeups(ctx, m.event_key)
    ctx.event_matches = _event_matches(tba, m)
    extra3d = {"video": Path(video_path).stem}
    _attach_3d(ctx, match_key, extra3d, video)
    extra3d.pop("video")
    res = plugin.analyze(ctx)
    finish_stage("analysis")
    result = {
        "match_key": match_key, "event_key": m.event_key, "year": m.year, "label": m.label,
        "comp_level": m.comp_level, "match_number": m.match_number, "set_number": m.set_number,
        "red": m.red, "blue": m.blue, "red_score": m.red_score, "blue_score": m.blue_score,
        "video": m.videos[0] if m.videos else Path(video_path).stem,
        "video_source": m.video_source,
        "video_offset": round(clock.start_vt, 2), "clock": clock.to_dict(),
        "timeline": tl.to_dict(), "identity": {k: v for k, v in ctx.identity.items()},
        "identity_conf": ctx.identity_conf, "identity_notes": solved.notes[-30:],
        **_track_fields(tracks),
        "launches": {k: [dict(l.to_dict(), pts=[[round(a, 3), round(b, 1), round(c, 1)] for a, b, c in l.pts])
                         for l in v] for k, v in launches.items()},
        "tracker": tracker.stats,
        "identity_scores": {f"{k[0]}:{k[1]}": round(v, 3) for k, v in evidence.score.items()},
        "identity_timed": evidence.timed,
        "aux_reads": ctx.aux_reads,
        "aux_boxes": ctx.aux_boxes,
        "aux_coordinates": "canonical",
        "fused_sightings": fused,
        "lift_obs": ctx.lift_obs,
        "aux_reach": getattr(ctx, "aux_reach", []),
        "fused_rows": getattr(ctx, "fused_rows", []),
        "element_changes": ctx.element_changes,
        "coral_changes": ctx.coral_changes,
        "identity_timeline": ctx.identity_tl,
        "calibration": {**_cal_dict(cal, base_cal.scaled((video.width, video.height))),
                        **_floor_tag(cal, floor_saved.get("cam3d_shift")), "frame_size": [video.width, video.height],
                        "tracked_floor": _floor_tag(cal, floor_saved.get("cam3d_shift"))},
        "detector": str(det.weights.name),
        "detector_settings": {"weights": str(det.weights), "imgsz": getattr(det, "imgsz", None),
                              "scales": list(getattr(det, "sizes", [])), "device": config.device(),
                              "weak_conf": WEAK_CONF, "robot_hz": robot_hz},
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


def _attach_3d(ctx, match_key: str, saved: dict, video=None) -> None:
    """Give the analysis the event's 3D wide camera, moved to where this match's picture sits, and the
    CORAL detector's boxes for the match when they were collected. `saved` (the result dict) keeps the
    measured shift under "cam3d_shift"; without one the video is opened once to measure it from the tags."""
    from .vision import camera3d

    cam = camera3d.load_event_camera(ctx.match.event_key)
    if cam is None:
        return
    shift = _cam3d_shift(match_key, ctx.match.event_key, saved, video, ctx.clock)
    ctx.cam3d = cam.shifted(shift[0], shift[1]) if shift and shift[2] else cam
    side = RESULTS_DIR / f"{match_key}_coral.json"
    if side.exists():
        ctx.coral_obs = json.loads(side.read_text())
    ctx.closeup_moved = _moved_closeups(match_key)


def _cam3d_shift(match_key: str, event_key: str, saved: dict, video=None, clock=None) -> list | None:
    """[dx, dy, tags used]: where this video's picture sits against the one the event's 3D wide camera
    was solved on, from the tags both show. Measured once per video (data/cam3d_shift), kept in `saved`
    under "cam3d_shift"; None when it cannot be measured (no video on disk)."""
    from .vision import camera3d

    shift = saved.get("cam3d_shift")
    cache = config.DATA_DIR / "cam3d_shift" / f"{match_key}.json"  # measured once per video, reused by reanalysis
    if shift is None and cache.exists():
        shift = json.loads(cache.read_text())
        shift = saved["cam3d_shift"] = [round(float(shift[0]), 2), round(float(shift[1]), 2), int(shift[2])]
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
    return saved.get("cam3d_shift")


def _floor_camera(event_key: str, year: int, shift, frame_size) -> object | None:
    """The event's 3D wide camera placed on this video's picture, for mapping robots to the floor
    (Calibration.cam), or None: CAM3D_FLOOR off, no solved camera, or no tag in this video saying where
    its picture sits (an unconfirmed camera could be a whole re-framing off)."""
    if year not in CAM3D_FLOOR or not shift or not shift[2]:
        return None
    from .vision import camera3d

    cam = camera3d.load_event_camera(event_key)
    if cam is None:
        return None
    cam = cam.shifted(shift[0], shift[1])
    s = frame_size[0] / cam.size[0]
    if abs(frame_size[1] / cam.size[1] - s) > 1e-3:
        return None
    return cam.scaled(s) if abs(s - 1) > 1e-6 else cam


def _with_floor(cal: Calibration, cam) -> Calibration:
    """cal with the floor mapped by cam (or by its homography alone when cam is None)."""
    return Calibration(event_key=cal.event_key, year=cal.year, view=cal.view, points=cal.points,
                       frame_size=cal.frame_size, reference=cal.reference, overlay=cal.overlay,
                       aux_views=cal.aux_views, aux_watch=cal.aux_watch, H=cal.H, cam=cam)


def _frame_size(saved_cal: dict, base: Calibration | None) -> tuple[int, int]:
    """The video size a result was mapped in: recorded since CAM3D_FLOOR, else from its view against the
    event calibration's."""
    if saved_cal.get("frame_size"):
        return tuple(saved_cal["frame_size"])
    if base is not None and base.view[2]:
        s = saved_cal["view"][2] / base.view[2]
        return int(round(base.frame_size[0] * s)), int(round(base.frame_size[1] * s))
    return 1920, 1080


def _refloor(match_key: str, event_key: str, year: int, old: dict, cal: Calibration, tracks: dict,
             base: Calibration | None, clock=None) -> tuple[Calibration, dict]:
    """(cal, tracks) mapped to the floor the way CAM3D_FLOOR now says. Positions saved with the other
    mapping are re-mapped from their boxes, and the saved calibration records which mapping they use."""
    c = old["calibration"]
    shift = _cam3d_shift(match_key, event_key, old, None, clock) if year in CAM3D_FLOOR else None
    cal = _with_floor(cal, _floor_camera(event_key, year, shift, _frame_size(c, base)))
    want = _floor_tag(cal, shift)
    have = {k: c[k] for k in ("floor", "cam3d_shift") if k in c} or {"floor": "homography"}
    if want != have:
        tracks = remap_tracks(tracks, cal)
        c = {k: v for k, v in c.items() if k not in ("floor", "cam3d_shift")}
        old["calibration"] = {**c, **want}
        old.update(_track_fields(tracks))
    return cal, tracks


def _floor_tag(cal: Calibration, shift) -> dict:
    """What a result's calibration records about how its positions were mapped to the floor."""
    return {"floor": "cam3d", "cam3d_shift": [float(v) for v in shift]} if cal.cam is not None else {"floor": "homography"}


def _tag_tracked_floor(old: dict) -> None:
    """After rebuilding a result's tracks from its tracklets: they keep the floor mapping they were
    tracked with, so say so, and reanalyze re-maps them if CAM3D_FLOOR changed since."""
    c = {k: v for k, v in old.get("calibration", {}).items() if k not in ("floor", "cam3d_shift")}
    old["calibration"] = {**c, **c.get("tracked_floor", {"floor": "homography"})}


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
        tracks = remap_tracks(tracks, base)
        cal = base
        old["calibration"] = {"view": list(cal.view), "points": {k: list(map(float, v)) for k, v in cal.points.items()}}
        old.update(_track_fields(tracks))  # saved with the calibration they now match
    cal, tracks = _refloor(match_key, m.event_key, m.year, old, cal, tracks, base, clock)
    if base is not None and tuple(base.view) == tuple(cal.view):
        cal.aux_watch = base.aux_watch
    launches = {}
    for k, v in old["launches"].items():
        launches[k] = [Launch(t0=d["t0"], t1=d["t1"], start=tuple(d["start"]), end=tuple(d["end"]),
                              apex=tuple(d["apex"]), n_pieces=d["n"], rises=0.0,
                              pts=[tuple(p) for p in d["pts"]], target=d.get("target"),
                              rising=d.get("rising", True), entry_t=d.get("entry_t"),
                              release_t=d.get("release_t")) for d in v]
    ctx = games.MatchContext(match=m, field=plugin.field, cal=cal, clock=clock, timeline=tl, tracks=tracks,
                             identity={}, identity_conf={}, launches=launches)
    ctx.aux_reads = [tuple(x) for x in old.get("aux_reads", [])]
    ctx.aux_boxes = old.get("aux_boxes", [])
    ctx.element_changes = old.get("element_changes", [])
    ctx.coral_changes = old.get("coral_changes", [])
    ctx.lift_obs = old.get("lift_obs", {})
    ctx.aux_reach = old.get("aux_reach", [])
    bp = RESULTS_DIR / f"{match_key}_blobs.npz"
    if bp.exists():
        z = np.load(bp)
        ctx.blobs = {k: z[k] for k in z.files if k != "view"}
        ctx.blob_view = tuple(int(v) for v in z["view"]) if "view" in z.files else tuple(cal.view)
    evidence = IdentityEvidence()
    for key, val in old.get("identity_scores", {}).items():
        slot, team = key.split(":")
        evidence.score[(slot, int(team))] = val
    evidence.timed = [tuple(x) for x in old.get("identity_timed", [])]
    ov = overrides_for(match_key)
    ov.update(_db_overrides(match_key))
    solved = _solve_identity(ctx, evidence, m, clock, ov)
    old["fused_sightings"] = fuse_closeups(ctx, m.event_key)
    old["fused_rows"] = getattr(ctx, "fused_rows", [])
    ctx.event_matches = _event_matches(tba, m)
    _attach_3d(ctx, match_key, old)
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


def relabel(match_key: str, tba: TBA | None = None) -> dict:
    """Re-label the saved tracklets (after robots were labelled on the dashboard, or the event's
    appearance bank grew), rewrite the per-team tracks, then reanalyze. No video needed."""
    path = RESULTS_DIR / f"{match_key}.json"
    old = json.loads(path.read_text())
    tp = RESULTS_DIR / f"{match_key}_tracklets.json"
    if not tp.exists():
        raise FileNotFoundError(f"{match_key} was processed before tracklets were saved: run it again")
    tracker = RobotTracker.from_dict(json.loads(tp.read_text()), field_model=games.get(old["year"]).field)
    labels = load_labels(match_key)
    cams = closeup_calibration(old["event_key"]) if CALIBRATED_IDENTITY else {}
    if cams and old.get("aux_boxes") and tracker.add_calibrated_reads(old["aux_boxes"], cams):
        tracker.split_conflicts()
    tracker.relabel(None, labels)
    _remember_appearance(old["event_key"], match_key, tracker)
    tracker.relabel(load_bank(old["event_key"]), labels)
    tracks = {s.key: s.track for s in tracker.all_slots()}
    old.update(_track_fields(tracks))
    _tag_tracked_floor(old)
    old["identity_scores"] = {f"{s.key}:{old[s.alliance][s.index]}": TRACKER_EVIDENCE for s in tracker.all_slots()}
    old["identity_timed"] = []
    old["tracker"] = tracker.stats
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
        _tag_tracked_floor(old)
        old.setdefault("tracker", {})["anchor_repairs"] = tracker.stats.get("anchor_repairs", 0)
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


def remap_tracks(tracks: dict, cal: Calibration) -> dict:
    """Field positions of saved tracks under another calibration: observed rows from their boxes' ground
    points; coasting rows move with the observed row before them (or after, at the start)."""
    out = {}
    for k, tr in tracks.items():
        rows, shift = [], None
        obs = [i for i, r in enumerate(tr) if r[3] and r[4] is not None]
        new = {}
        if obs:
            feet = [((tr[i][4][0] + tr[i][4][2]) / 2, tr[i][4][3]) for i in obs]
            for i, p in zip(obs, cal.to_field(feet)):
                new[i] = (float(p[0]), float(p[1]))
        first = obs[0] if obs else None
        for i, r in enumerate(tr):
            if i in new:
                shift = (new[i][0] - r[1], new[i][1] - r[2])
                rows.append((r[0], new[i][0], new[i][1], r[3], r[4]))
            else:
                d = shift if shift is not None else ((new[first][0] - tr[first][1], new[first][1] - tr[first][2])
                                                    if first is not None else (0.0, 0.0))
                rows.append((r[0], r[1] + d[0], r[2] + d[1], r[3], r[4]))
        out[k] = rows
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


def _solve_identity(ctx, evidence: IdentityEvidence, m: MatchInfo, clock, ov: dict) -> IdentityEvidence:
    """Best slot->team mapping per alliance into ctx. Close-up reads are added to a copy, so the stored
    identity scores stay the re-derivable OCR + station evidence; returns that copy (for its notes)."""
    ev = copy.deepcopy(evidence)
    ev.t = None
    cams = closeup_calibration(m.event_key)
    calibrated = {b[1] for b in ctx.aux_boxes} & set(cams)
    if calibrated and CALIBRATED_IDENTITY:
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
        ctx.identity.update(mapping)
        ctx.identity_conf.update(conf)
        ctx.identity_tl.update(identity_timeline(ev.timed, keys, m.teams(a), mapping,
                                                 clock.start_vt, clock.teleop_end_vt + 4, ov))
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
                      boxes_out: list | None = None) -> list:
    """Read bumper numbers in the close-up views (e.g. reef/hub cams) every `every` s of the match.

    Returns [(t, view_name, team, conf)] for reads matching a team in the match. Close-ups show
    bumpers several times larger than the wide shot, so they identify robots near that element
    (including defenders) even when the wide-shot bumper is unreadable.
    """
    views = base_cal.aux_views or {}
    if not views or timeline is None or not timeline.samples:
        return []
    clock = getattr(timeline, "clock", None)
    t0 = clock.start_vt if clock else timeline.samples[0].t
    t1 = clock.teleop_end_vt + 2 if clock else timeline.samples[-1].t
    sx = video.width / base_cal.frame_size[0]
    sy = video.height / base_cal.frame_size[1]
    all_teams = {str(t): t for a in ("red", "blue") for t in teams[a]}
    words = list(all_teams)
    out = []
    from .vision.aux_views import AuxViewNormalizer
    reference_t = clock.teleop_start_vt + 20 if clock and hasattr(clock, "teleop_start_vt") else t0 + 30
    normalize_aux = AuxViewNormalizer(video.frame_at(reference_t) if len(views) == 2 else None,
                                      _scaled_views(base_cal, video))
    for t, frame in video.iter_frames(t0, t1, step=max(1, int(round(video.fps * every)))):
        frame = normalize_aux(frame)
        for name, rect in views.items():
            x, y, w, h = [int(v) for v in (rect[0] * sx, rect[1] * sy, rect[2] * sx, rect[3] * sy)]
            if boxes_out is not None or not ocr.has_vision():
                # robots in the close-up are found with the robot detector and each bumper is scored
                # against the match's teams (EasyOCR's text finder misses most bumper numbers here).
                # Asking for boxes takes this path on every platform: Apple Vision reads text, not robots,
                # and without boxes the close-up lift, tracks and placement credit all go quiet.
                pane = np.ascontiguousarray(frame[y: y + h, x: x + w])
                if not pane.size:
                    continue
                # close-ups show robots big and from low down, unlike the wide shot the model learned from:
                # a lower threshold finds them; banners and the far crowd sit in the top of the view
                dets = [d for d in _aux_detector()(pane, conf=AUX_CONF) if d.w >= 40 and d.y1 > 0.25 * h]
                for d in dets:
                    col, frac = alliance_from_pixels(pane, d)
                    if col and frac >= 0.7:
                        d.alliance = col  # the bumper colour over the model's guess
                tl_all = list(all_teams.values())
                reads = reader().read_many([(pane, (d.x0, d.y0, d.x1, d.y1)) for d in dets], tl_all)
                if boxes_out is not None:
                    # every robot seen in the close-up (full-frame pixels), with its team when the bumper read
                    for d, got in zip(dets, reads):
                        col = d.alliance or alliance_from_pixels(pane, d)[0]
                        ok = {tm: c for tm, c in got.items() if not col or col == ("red" if tm in teams["red"] else "blue")}
                        tm = max(ok, key=ok.get) if ok else None
                        boxes_out.append([round(t, 2), name, round(d.x0 + x), round(d.y0 + y), round(d.x1 + x),
                                          round(d.y1 + y), col, tm, round(ok[tm], 2) if tm else 0.0])
                for d, got in zip(dets, reads):
                    for team, conf in got.items():
                        col = "red" if team in teams["red"] else "blue"
                        if d.alliance and d.alliance != col:
                            continue  # bumper colour disagrees with the number: a misread
                        out.append((round(t, 2), name, team, round(conf, 2)))
                continue
            pane = cv2.resize(frame[y: y + h, x: x + w], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            for txt, conf in ocr.read_lines(pane, words):
                for d in set(re.findall(r"\d{3,5}", txt)):
                    if d in all_teams and conf > 0.3:
                        out.append((round(t, 2), name, all_teams[d], round(float(conf), 2)))
    return out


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


def fuse_closeups(ctx, event_key: str) -> int:
    from .vision.fusion import fuse_tracks

    return fuse_tracks(ctx, closeup_calibration(event_key)) if FUSE_CLOSEUPS else 0


def calibrate_closeups(event_key: str) -> dict:
    """Fit every close-up camera of an event from its processed matches and save it."""
    from .vision.fusion import calibrate_views

    results = [dict(json.loads(p.read_text()), match_key=p.stem) for p in sorted(RESULTS_DIR.glob(f"{event_key}_*.json"))
               if p.stem.count("_") == 1]
    base = Calibration.load(event_key)
    for result in results:
        saved = result.get("calibration", {})
        year = result.get("year") or (base.year if base else int(event_key[:4]))
        cal = Calibration(event_key=event_key, year=year, view=tuple(saved["view"]),
                          points={k: tuple(v) for k, v in saved["points"].items()})
        if _stale_calibration(saved, base):
            result["raw_tracks"] = remap_tracks(result["raw_tracks"], base)
            result["calibration"] = {"view": list(base.view), "points": {k: list(v) for k, v in base.points.items()}}
            cal = base
        # the close-ups are fitted to the wide-shot positions the analysis will use (CAM3D_FLOOR)
        _, result["raw_tracks"] = _refloor(result["match_key"], event_key, year, result, cal,
                                           result["raw_tracks"], base)
    views = calibrate_views(results)
    (CAMS_DIR / f"{event_key}_cams.json").write_text(json.dumps(views, indent=1))
    return views


def _scaled_views(base_cal: Calibration, video: Video) -> dict | None:
    """The event's close-up views ({name: [x, y, w, h]}), in this video's pixels."""
    if not base_cal.aux_views:
        return None
    sx, sy = video.width / base_cal.frame_size[0], video.height / base_cal.frame_size[1]
    return {k: [int(r[0] * sx), int(r[1] * sy), int(r[2] * sx), int(r[3] * sy)] for k, r in base_cal.aux_views.items()}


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


def _coral_changes(match_key: str, event_key: str, year: int, video: Video, clock, normalize) -> list:
    """Coral detected resting on the REEF in the close-ups (vision/coral_track.py); needs the detector
    weights and the event's solved close-up cameras. The detections are kept beside the result."""
    from .vision import coral_track

    cams = coral_track.load_cameras(config.CONFIG_DIR / "events" / f"{event_key}_reef_cams.json")
    if year != 2025 or not cams or coral_track.weights() is None or clock is None:
        return []
    side = RESULTS_DIR / f"{match_key}_coral.json"
    if side.exists():
        obs = json.loads(side.read_text())
    else:
        obs = coral_track.scan(video, clock.auto_end_vt - clock.auto_len - 1, clock.teleop_end_vt + 3, normalize)
        side.write_text(json.dumps(obs))
    _closeup_check(match_key, video, clock, normalize, cams, year)  # analysis drops a moved close-up
    return [p for a, (cam, origin) in cams.items() for p in coral_track.placements(obs, cam, a, origin)]


def _closeup_check(match_key: str, video: Video, clock, normalize, cams: dict, year: int) -> None:
    """Where the REEF close-ups' tags sit in this match, measured once from a few frames and kept beside
    the result (<match>_closeup.json). Analysis compares every match with the rest of its event
    (_moved_closeups), so a check made before most of the event was processed is never final."""
    from .vision import coral_track

    side = RESULTS_DIR / f"{match_key}_closeup.json"
    if not side.exists():
        # TELEOP only: the last ~25 s can show a cropped close-up (coral_track.END_S)
        ts = np.linspace(clock.auto_end_vt + 5, clock.teleop_end_vt - 30, 8)
        frames = [normalize(f) for f in (video.frame_at(float(t)) for t in ts) if f is not None]
        side.write_text(json.dumps(coral_track.closeup_tags(frames, cams, year)))


def _moved_closeups(match_key: str) -> set:
    """Alliances whose REEF close-up seems to have moved in this match, against the event's other matches."""
    from .vision import coral_track

    side = RESULTS_DIR / f"{match_key}_closeup.json"
    if not side.exists():
        return set()
    event = match_key.split("_")[0]
    others = [json.loads(p.read_text()) for p in sorted(RESULTS_DIR.glob(f"{event}_*_closeup.json")) if p != side]
    moved = set()
    for a, (flag, px) in coral_track.closeup_moved(json.loads(side.read_text()), others).items():
        if flag:
            print(f"[{match_key}] the {a} REEF close-up seems to have moved ({px} px from where its tags "
                  "usually sit); not used for this match", flush=True)
            moved.add(a)
    return moved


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
