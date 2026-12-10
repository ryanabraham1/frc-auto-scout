"""Fine-tune the PARSeq bumper reader (vision/bumper_ocr.py) on bumper crops from our own matches.

The reader is PARSeq pretrained on street-scene text. Bumper numbers at broadcast size (10-25 px tall,
compressed, blurred, often skewed) are not what it learned, and it declines to read most of them. Team
2102 fine-tuned the same model on ~54k bumper crops and reports ~92% of readable bumpers right and <0.5%
wrong on events it never saw. This is our own version of that idea, with our own labels:

harvest  For tracklets whose team is known (a person labelled it on the dashboard, or a clear bumper
         read anchored it), cut the bumper windows (bumper_ocr.bumper_windows) every HARVEST_EVERY s
         and keep the window where that team scores best, if it scores best of the match's six teams
         there. Crops the reader already reads confidently are "easy"; the rest ("hard") are what
         fine-tuning should teach. Needs the match videos and a GPU.
synth    Bumper-like crops rendered from fonts (white digits on a red or blue band), degraded to
         broadcast quality. No labels needed.
train    Teacher-forced left-to-right loss (the same decoding the reader scores candidates with), with
         augmentation, on real crops plus a share of synthetic ones. Validation events are never trained on.
evaluate The reader's own decision rule (read_many's thresholds) on held-out crops with each crop's six
         candidates: right / wrong / declined, for the pretrained and the fine-tuned weights.
evaluate_boxes  The same, on whole bumper strips read exactly as the pipeline reads them (read_many over
         every window), for every sampled box. The crops cannot show a new misread: a crop is kept only
         where the pretrained reader already ranks the right team first. The strips include the ones
         with no readable number, and things a person marked as not a robot, where any read is wrong.

The deployed reader loads data/models/bumper_parseq.pt when it exists (bumper_ocr.FINETUNED); `promote`
copies a fine-tuned model there only when it reads more crops and more strips right, and no more strips
wrong.
"""
from __future__ import annotations

import functools
import json
import random
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from .. import config

OUT_DIR = config.DATA_DIR / "datasets" / "bumpers"
HARVEST_EVERY = 1.0  # s between crops of one tracklet
MIN_BOX_W = 24  # px: the tracker's own limit for reading a bumper
SYNTH_FONTS = ["arialbd.ttf", "arial.ttf", "impact.ttf", "verdanab.ttf", "tahomabd.ttf", "calibrib.ttf",
               "DejaVuSans-Bold.ttf", "DejaVuSansCondensed-Bold.ttf", "LiberationSans-Bold.ttf"]


# ---- harvest -------------------------------------------------------------------------------------
def anchors(tracklets: dict, manual: dict[int, int], teams: list[int]) -> dict[int, tuple[int, str]]:
    """{tracklet id: (team, source)} for tracklets whose team is known: a person's label first, else a
    clear bumper read (the top team read at least 1.5 times as much evidence and the rest under 30% of it)."""
    out = {}
    for x in tracklets["tracklets"]:
        tid = int(x["id"])
        if tid in manual:  # a person's word wins, including "not a robot" (0)
            if manual[tid] in teams:
                out[tid] = (manual[tid], "manual")
            continue
        reads = {int(k): v for k, v in x.get("reads", {}).items()}
        if not reads:
            continue
        top = max(reads, key=reads.get)
        rest = sum(v for k, v in reads.items() if k != top)
        if top in teams and reads[top] >= 1.5 and rest <= 0.3 * reads[top]:
            out[tid] = (top, "read")
    return out


def sample_obs(obs: list, every: float = HARVEST_EVERY) -> list[tuple[float, tuple]]:
    last, rows = -1e9, []
    for o in obs:
        t, box = o[0], o[3]
        if t - last >= every and box[2] - box[0] >= MIN_BOX_W:
            rows.append((float(t), tuple(box)))
            last = t
    return rows


def pick_window(scores: np.ndarray, greedy: np.ndarray, k: int) -> tuple[int, bool] | None:
    """(window index, easy) of the window where candidate k scores best, if k is the top candidate in it;
    easy when the reader's own rule would have read it (margin >= 2 over the next, close to its free read)."""
    w = int(np.argmax(scores[:, k]))
    row = scores[w]
    if int(np.argmax(row)) != k:
        return None
    nxt = np.partition(row, -2)[-2] if len(row) > 1 else -30.0
    return w, bool(row[k] - nxt >= 2.0 and row[k] - greedy[w] >= -4.0)


def strip_of(frame: np.ndarray, box) -> tuple[np.ndarray, list[int]] | None:
    """(the part of the frame bumper_windows looks at for this box, the box in that part's coordinates),
    so the same windows can be cut again later without the video."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    w, h = x1 - x0, y1 - y0
    H, W = frame.shape[:2]
    xa, xb = max(0, x0 - int(0.06 * w)), min(W, x1 + int(0.06 * w))
    ya, yb = max(0, y0 + int(0.45 * h)), min(H, y1 + int(0.08 * h) + 1)
    if xb <= xa or yb <= ya:
        return None
    return frame[ya:yb, xa:xb], [x0 - xa, y0 - ya, x1 - xa, y1 - ya]


def harvest_match(match_key: str, out_dir: Path = OUT_DIR) -> int:
    """Labelled bumper crops of one processed match into out_dir (crops/ and manifest.jsonl), and the
    whole strip of every sampled box (strips/ and strips.jsonl, for evaluate_boxes). Returns the crops."""
    from ..pipeline import RESULTS_DIR, load_labels
    from ..video import VIDEO_DIR, Video
    from ..vision.bumper_ocr import bumper_windows, reader

    result = RESULTS_DIR / f"{match_key}.json"
    if not result.exists():  # its processing stopped before the end: tracklets only
        return 0
    res = json.loads(result.read_text())
    tp = RESULTS_DIR / f"{match_key}_tracklets.json"
    vid = VIDEO_DIR / f"{res.get('video')}.mp4"
    if not tp.exists() or not vid.exists():
        return 0
    trk = json.loads(tp.read_text())
    teams = [int(t) for t in res["red"] + res["blue"]]
    manual = load_labels(match_key)
    anc = anchors(trk, manual, teams)
    not_robot = {int(k) for k, v in manual.items() if v == 0}
    want: dict[float, list] = {}
    for x in trk["tracklets"]:
        if int(x["id"]) in anc or int(x["id"]) in not_robot:
            for t, box in sample_obs(x["obs"]):
                want.setdefault(round(t, 3), []).append((int(x["id"]), box))
    if not want:
        return 0
    video = Video(str(vid))
    (out_dir / "crops").mkdir(parents=True, exist_ok=True)
    (out_dir / "strips").mkdir(parents=True, exist_ok=True)
    cands = [str(t) for t in teams]
    rows, strips = [], []
    for t, frame in video.iter_at(want):
        boxes = []  # (tracklet, its windows' slice of `all_wins`), scored together
        all_wins: list[np.ndarray] = []
        for tid, box in want[t]:
            wins = bumper_windows(frame, box)
            if not wins:
                continue
            name = f"{match_key}_{tid}_{int(round(t * 1000))}.png"
            cut = strip_of(frame, box)
            if cut is not None:
                cv2.imwrite(str(out_dir / "strips" / name), cut[0])
                strips.append({"strip": f"strips/{name}", "box": cut[1], "teams": teams, "match": match_key,
                               "text": str(anc[tid][0]) if tid in anc else "", "event": match_key.split("_")[0]})
            if tid in anc:
                boxes.append((tid, name, len(all_wins), len(all_wins) + len(wins)))
                all_wins += wins
        if not boxes:
            continue
        S_all, G_all = reader().score(all_wins, cands)
        for tid, name, i0, i1 in boxes:
            team, source = anc[tid]
            S, G, wins = S_all[i0:i1], G_all[i0:i1], all_wins[i0:i1]
            got = pick_window(S, G, cands.index(str(team)))
            if got is None:
                continue
            w, easy = got
            cv2.imwrite(str(out_dir / "crops" / name), wins[w])
            rows.append({"crop": f"crops/{name}", "text": str(team), "teams": teams, "match": match_key,
                         "event": match_key.split("_")[0], "source": source, "easy": easy})
    with open(out_dir / "manifest.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(out_dir / "strips.jsonl", "a") as f:  # last: a match listed here is fully harvested
        for r in strips:
            f.write(json.dumps(r) + "\n")
    return len(rows)


def _load_rows(path: Path, key: str) -> list[dict]:
    if not path.exists():
        return []
    rows = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        rows.setdefault(r[key], r)  # harvesting a match twice appends it twice
    return list(rows.values())


def load_manifest(out_dir: Path = OUT_DIR) -> list[dict]:
    return _load_rows(out_dir / "manifest.jsonl", "crop")


def load_strips(out_dir: Path = OUT_DIR) -> list[dict]:
    return _load_rows(out_dir / "strips.jsonl", "strip")


# ---- synthetic bumpers ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _truetype(name: str, size: int):
    """The font, or None if this machine does not have it. Kept: opening a font costs more than drawing
    with it, and a missing one is searched for across every font folder."""
    from PIL import ImageFont

    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return None


def _font(size: int, rng: random.Random):
    from PIL import ImageFont

    for name in rng.sample(SYNTH_FONTS, len(SYNTH_FONTS)):
        font = _truetype(name, size)
        if font is not None:
            return font
    return ImageFont.load_default()


def synth_bumper(text: str, rng: random.Random) -> np.ndarray:
    """A bumper-like crop: white digits on a red or blue band, degraded to broadcast size (BGR)."""
    from PIL import Image, ImageDraw

    red = rng.random() < 0.5
    base = np.array((rng.randint(20, 70), rng.randint(15, 50), rng.randint(150, 230)) if red else
                    (rng.randint(110, 200), rng.randint(40, 90), rng.randint(10, 50)), np.float32)  # BGR
    font = _font(rng.randint(40, 64), rng)
    pad_x, pad_y = rng.randint(10, 60), rng.randint(6, 18)
    l, t, r, b = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), text, font=font)
    W, H = (r - l) + 2 * pad_x, (b - t) + 2 * pad_y
    img = Image.new("RGB", (W, H), tuple(int(v) for v in base[::-1]))
    ImageDraw.Draw(img).text((pad_x - l, pad_y - t), text, font=font,
                             fill=tuple(rng.randint(215, 255) for _ in range(3)))
    out = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR).astype(np.float32)
    out *= np.linspace(rng.uniform(0.7, 1.0), rng.uniform(0.7, 1.1), W)[None, :, None]  # uneven light
    out = np.clip(out, 0, 255).astype(np.uint8)
    # squash (perspective-like) and skew
    sx = rng.uniform(0.6, 1.2)
    out = cv2.resize(out, (max(8, int(W * sx)), H))
    h, w = out.shape[:2]
    shear = rng.uniform(-0.15, 0.15)
    M = np.float32([[1, shear, -shear * h / 2], [0, 1, 0]])
    out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return degrade(out, rng)


def degrade(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Broadcast quality: small, blurred, compressed (BGR in, BGR out at the small size)."""
    h, w = img.shape[:2]
    th = rng.randint(10, 30)
    small = cv2.resize(img, (max(8, int(w * th / h)), th), interpolation=cv2.INTER_AREA)
    # blur in proportion to size: a 10 px number blurred by 5 px is unreadable, and training on
    # unreadable crops with labels would teach the reader to guess
    if rng.random() < 0.5:
        small = cv2.GaussianBlur(small, (3, 3), rng.uniform(0.3, 0.4 + 0.03 * th))
    if rng.random() < 0.4 and th >= 14:  # horizontal motion
        n = rng.randint(2, max(2, th // 6))
        small = cv2.filter2D(small, -1, np.ones((1, n), np.float32) / n)
    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 90)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else small


def synth_text(rng: random.Random) -> str:
    return str(rng.randint(1, 11999) if rng.random() < 0.85 else rng.randint(1, 999))


def augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Training-time changes to a real crop: trimmed edges, brightness, sometimes degraded again."""
    h, w = img.shape[:2]
    x0, x1 = int(w * rng.uniform(0, 0.08)), w - int(w * rng.uniform(0, 0.08))
    y0, y1 = int(h * rng.uniform(0, 0.1)), h - int(h * rng.uniform(0, 0.1))
    out = img[y0:max(y1, y0 + 4), x0:max(x1, x0 + 4)]
    out = np.clip(out.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        out = degrade(out, rng)
    return out


# ---- training and evaluation ---------------------------------------------------------------------
def _fresh_model():
    import torch

    from ..vision.bumper_ocr import _ssl_certs

    _ssl_certs()
    m = torch.hub.load("baudm/parseq:main", "parseq", pretrained=True, trust_repo=True, verbose=False)
    dev = "cuda" if config.device() == "cuda" else "cpu"
    return m.to(dev), dev


def split_rows(rows: list[dict], val_events: set[str]) -> tuple[list[dict], list[dict]]:
    return [r for r in rows if r["event"] not in val_events], [r for r in rows if r["event"] in val_events]


def train(rows: list[dict], val_events: set[str], out: Path, epochs: int = 8, batch: int = 192,
          lr: float = 1e-4, synth_frac: float = 0.3, seed: int = 0, out_dir: Path = OUT_DIR) -> Path:
    """Fine-tune on the harvested crops outside val_events; returns the saved state dict's path."""
    import torch
    import torch.nn.functional as Fn

    from ..vision.bumper_ocr import _prep_many

    tr, _ = split_rows(rows, val_events)
    if not tr:
        raise ValueError("no training crops outside the validation events")
    rng = random.Random(seed)
    m, dev = _fresh_model()
    tok = m.tokenizer
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    n_real = len(tr)
    steps = epochs * max(1, int(np.ceil(n_real / ((1 - synth_frac) * batch))))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    imgs = {r["crop"]: cv2.imread(str(out_dir / r["crop"])) for r in tr}
    m.train()
    step = 0
    for ep in range(epochs):
        order = list(range(n_real))
        rng.shuffle(order)
        per = max(1, int(round((1 - synth_frac) * batch)))
        total = 0.0
        for i in range(0, n_real, per):
            if step >= steps:
                break
            crops, texts = [], []
            for j in order[i:i + per]:
                r = tr[j]
                if imgs[r["crop"]] is None:
                    continue
                crops.append(augment(imgs[r["crop"]], rng))
                texts.append(r["text"])
            for _ in range(batch - len(crops)):
                t = synth_text(rng)
                crops.append(synth_bumper(t, rng))
                texts.append(t)
            x = _prep_many(crops).to(dev)
            tgt = tok.encode(texts, dev)
            tin, tout = tgt[:, :-1], tgt[:, 1:]
            L = tin.shape[1]
            mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=dev), 1)
            pad = (tin == tok.pad_id) | (tin == tok.eos_id)
            mem = m.model.encode(x)
            logits = m.model.head(m.model.decode(tin, mem, mask, pad, tgt_query_mask=mask))
            loss = Fn.cross_entropy(logits.flatten(0, 1), tout.flatten(), ignore_index=tok.pad_id)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            total += float(loss)
        print(f"epoch {ep + 1}/{epochs}: loss {total / max(1, int(np.ceil(n_real / per))):.4f}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(m.state_dict(), out)
    return out


def decide(s: np.ndarray, g: float, cands: list[str]) -> int | None:
    """The reader's rule (BumperReader.read_many) for one window: the candidate it would read, or None."""
    order = np.argsort(-s)
    top = int(order[0])
    nxt = s[order[1]] if len(order) > 1 else -30.0
    p = float(np.exp(s[top] / max(len(cands[top]), 1)))
    if s[top] - nxt < 2.0 or s[top] - g < -4.0 or p < 0.25:
        return None
    return top


@contextmanager
def _reader_with(weights: Path | None):
    """A BumperReader that scores with these weights (None: the pretrained ones)."""
    import torch

    from ..vision import bumper_ocr

    m, dev = _fresh_model()
    if weights is not None:
        m.load_state_dict(torch.load(weights, map_location=dev))
    m.eval()
    prev = bumper_ocr.model
    bumper_ocr.model = lambda: (m, dev)
    try:
        yield bumper_ocr.BumperReader()
    finally:
        bumper_ocr.model = prev


def _by_teams(rows: list[dict]) -> dict[tuple, list[dict]]:
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r["teams"])].append(r)
    return groups


def evaluate(rows: list[dict], weights: Path | None = None, out_dir: Path = OUT_DIR) -> dict:
    """right / wrong / declined of the reader's rule on crops, with each crop's six teams as candidates;
    split into crops the pretrained reader read when harvested ("easy") and the rest ("hard")."""
    out = {k: {"right": 0, "wrong": 0, "declined": 0} for k in ("all", "easy", "hard")}
    with _reader_with(weights) as rd:
        for teams, group in _by_teams(rows).items():  # one match's crops share their candidates
            pairs = [(r, cv2.imread(str(out_dir / r["crop"]))) for r in group]
            pairs = [(r, img) for r, img in pairs if img is not None]
            cands = [str(t) for t in teams]
            S, G = rd.score([img for _, img in pairs], cands)
            for (r, _), s, g in zip(pairs, S, G):
                k = decide(s, float(g), cands)
                kind = "declined" if k is None else "right" if cands[k] == r["text"] else "wrong"
                for name in ("all", "easy" if r.get("easy") else "hard"):
                    out[name][kind] += 1
    return out


def evaluate_boxes(rows: list[dict], weights: Path | None = None, out_dir: Path = OUT_DIR,
                   chunk: int = 32) -> dict:
    """right / wrong / declined of the pipeline's own read of whole bumper strips (load_strips rows).
    A read of something a person marked as not a robot (text "") is wrong."""
    out = {"right": 0, "wrong": 0, "declined": 0}
    with _reader_with(weights) as rd:
        for teams, group in _by_teams(rows).items():
            for i in range(0, len(group), chunk):
                pairs = [(r, cv2.imread(str(out_dir / r["strip"]))) for r in group[i:i + chunk]]
                pairs = [(r, img) for r, img in pairs if img is not None]
                reads = rd.read_many([(img, tuple(r["box"])) for r, img in pairs], list(teams))
                for (r, _), got in zip(pairs, reads):
                    out["declined" if not got else "right" if str(max(got, key=got.get)) == r["text"] else "wrong"] += 1
    return out


def gains(base: dict, tuned: dict, slack: float = 0.0) -> bool:
    """More right reads, and wrong ones no higher than the baseline's (or `slack`, as a share)?"""
    nb, nt = max(1, sum(base.values())), max(1, sum(tuned.values()))
    return tuned["right"] / nt > base["right"] / nb and tuned["wrong"] / nt <= max(base["wrong"] / nb, slack)
