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

The deployed reader loads data/models/bumper_parseq.pt when it exists (bumper_ocr.FINETUNED); `promote`
copies a fine-tuned model there only when it reads more crops right with no more wrong.
"""
from __future__ import annotations

import json
import random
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


def harvest_match(match_key: str, out_dir: Path = OUT_DIR) -> int:
    """Labelled bumper crops of one processed match into out_dir (crops/ and manifest.jsonl)."""
    from ..pipeline import RESULTS_DIR, load_labels
    from ..video import VIDEO_DIR, Video
    from ..vision.bumper_ocr import bumper_windows, reader

    res = json.loads((RESULTS_DIR / f"{match_key}.json").read_text())
    tp = RESULTS_DIR / f"{match_key}_tracklets.json"
    vid = VIDEO_DIR / f"{res.get('video')}.mp4"
    if not tp.exists() or not vid.exists():
        return 0
    trk = json.loads(tp.read_text())
    teams = [int(t) for t in res["red"] + res["blue"]]
    anc = anchors(trk, load_labels(match_key), teams)
    want: dict[float, list] = {}
    for x in trk["tracklets"]:
        if int(x["id"]) in anc:
            for t, box in sample_obs(x["obs"]):
                want.setdefault(round(t, 3), []).append((int(x["id"]), box))
    if not want:
        return 0
    video = Video(str(vid))
    times = np.array(sorted(want))
    half = 0.5 / video.fps
    (out_dir / "crops").mkdir(parents=True, exist_ok=True)
    cands = [str(t) for t in teams]
    rows = []
    for t, frame in video.iter_frames(float(times[0]) - half, float(times[-1]) + half):
        i = int(np.searchsorted(times, t - half))
        if i >= len(times) or abs(times[i] - t) > half:
            continue
        for tid, box in want.pop(float(times[i]), []):
            team, source = anc[tid]
            wins = bumper_windows(frame, box)
            if not wins:
                continue
            S, G = reader().score(wins, cands)
            got = pick_window(S, G, cands.index(str(team)))
            if got is None:
                continue
            w, easy = got
            name = f"{match_key}_{tid}_{int(round(t * 1000))}.png"
            cv2.imwrite(str(out_dir / "crops" / name), wins[w])
            rows.append({"crop": f"crops/{name}", "text": str(team), "teams": teams, "match": match_key,
                         "event": match_key.split("_")[0], "source": source, "easy": easy})
    with open(out_dir / "manifest.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return len(rows)


def load_manifest(out_dir: Path = OUT_DIR) -> list[dict]:
    p = out_dir / "manifest.jsonl"
    if not p.exists():
        return []
    seen, rows = set(), []
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if r["crop"] not in seen:  # harvesting a match twice appends it twice
            seen.add(r["crop"])
            rows.append(r)
    return rows


# ---- synthetic bumpers ---------------------------------------------------------------------------
def _font(size: int, rng: random.Random):
    from PIL import ImageFont

    for name in rng.sample(SYNTH_FONTS, len(SYNTH_FONTS)):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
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


def evaluate(rows: list[dict], weights: Path | None = None, out_dir: Path = OUT_DIR) -> dict:
    """right / wrong / declined of the reader's rule on crops, with each crop's six teams as candidates;
    split into crops the pretrained reader read when harvested ("easy") and the rest ("hard")."""
    import torch

    from ..vision.bumper_ocr import BumperReader
    from ..vision import bumper_ocr

    m, dev = _fresh_model()
    if weights is not None:
        m.load_state_dict(torch.load(weights, map_location=dev))
    m.eval()
    prev = bumper_ocr.model
    bumper_ocr.model = lambda: (m, dev)  # score with these weights
    try:
        rd = BumperReader()
        out = {k: {"right": 0, "wrong": 0, "declined": 0} for k in ("all", "easy", "hard")}
        for r in rows:
            img = cv2.imread(str(out_dir / r["crop"]))
            if img is None:
                continue
            cands = [str(t) for t in r["teams"]]
            S, G = rd.score([img], cands)
            k = decide(S[0], float(G[0]), cands)
            kind = "declined" if k is None else "right" if cands[k] == r["text"] else "wrong"
            for group in ("all", "easy" if r.get("easy") else "hard"):
                out[group][kind] += 1
    finally:
        bumper_ocr.model = prev
    return out
