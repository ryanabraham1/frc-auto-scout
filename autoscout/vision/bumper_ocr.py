"""Bumper-number identification by *scoring the match's team numbers* against a robot crop.

Free-form OCR on a 20 px bumper must get every digit right and has no idea which strings are
possible. In a match only six team numbers are, so instead every candidate is scored with a
scene-text recognizer (PARSeq, teacher-forced): log P(text = "6696" | window) for windows slid
along the bumper strip. The best candidate's margin over the recognizer's own unconstrained read
and over the runner-up candidate says how sure the read is. This works on partial / blurred
digits that free OCR returns as "66" or "G696", and almost never invents a team.

The recognizer is downloaded once through torch.hub (baudm/parseq, ~90 MB) and runs on the GPU.
"""
from __future__ import annotations

import functools
import os
import threading

import cv2
import numpy as np

H_IN, W_IN = 32, 128  # PARSeq input size
# PARSeq fine-tuned on our bumper crops (train/bumper_digits.py), used when present. Only
# scripts/train_bumper_reader.py promote puts it there, after it read more held-out crops and
# whole bumper strips right, with no higher share of strips read wrong. Delete the file to go back.
LOOKALIKE = True  # decline a read the recognizer's own text leaves between two look-alike numbers
FINETUNED = None  # resolved lazily: config.DATA_DIR / "models" / "bumper_parseq.pt"


def _ssl_certs():
    """The Windows-store Python ships without CA roots for urllib: use certifi's for downloads."""
    if not os.environ.get("SSL_CERT_FILE"):
        try:
            import certifi

            os.environ["SSL_CERT_FILE"] = certifi.where()
        except ImportError:
            pass


@functools.lru_cache(maxsize=1)
def model():
    import torch

    from .. import config

    _ssl_certs()
    m = torch.hub.load("baudm/parseq:main", "parseq", pretrained=True, trust_repo=True, verbose=False).eval()
    dev = "cuda" if config.device() == "cuda" else "cpu"
    tuned = FINETUNED or config.DATA_DIR / "models" / "bumper_parseq.pt"
    if tuned.exists():
        m.load_state_dict(torch.load(tuned, map_location="cpu"))
    if dev == "cuda" and os.getenv("AUTOSCOUT_OCR_REUSE", "1") == "1":
        from .parseq_attention import ImageAttention

        for layer in m.model.decoder.layers:
            layer.cross_attn = ImageAttention(layer.cross_attn)
    return m.to(dev), dev


def _prep(img: np.ndarray):
    import torch

    img = cv2.cvtColor(cv2.resize(img, (W_IN, H_IN), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
    return (x - 0.5) / 0.5


def _prep_many(crops: list[np.ndarray]):
    """Apply the same resize and float32 normalization in one tensor batch."""
    import torch

    images = np.stack([cv2.cvtColor(cv2.resize(c, (W_IN, H_IN), interpolation=cv2.INTER_CUBIC),
                                  cv2.COLOR_BGR2RGB) for c in crops])
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
    return ((x - 0.5) / 0.5).contiguous()


def bumper_windows(frame: np.ndarray, box, min_h: int = 7) -> list[np.ndarray]:
    """Crops of a robot box's bumper strip where a number can be: the whole strip and windows
    about as wide as a 3-5 digit number at the strip's height, slid across it."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    w, h = x1 - x0, y1 - y0
    if w < 12 or h < 8:
        return []
    H, W = frame.shape[:2]
    ya, yb = max(0, y0 + int(0.45 * h)), min(H, y1 + int(0.08 * h))
    xa, xb = max(0, x0 - int(0.06 * w)), min(W, x1 + int(0.06 * w))
    strip = frame[ya:yb, xa:xb]
    if strip.shape[0] < min_h or strip.shape[1] < 2 * min_h:
        return []
    out = [strip]
    sh, sw = strip.shape[:2]
    # digits are ~0.55 of the strip height wide; a number with margins ~ 3.5 strip heights
    for k in (2.6, 3.8):
        ww = int(min(sw, k * sh))
        if ww >= sw * 0.9:
            continue
        n = max(2, int(np.ceil((sw - ww) / (0.35 * ww))) + 1)
        for s in np.linspace(0, sw - ww, n):
            out.append(strip[:, int(s): int(s) + ww])
    # the number often sits in the upper or lower half of a tall strip (box includes the floor)
    if sh > 26:
        out += [strip[: int(0.7 * sh)], strip[int(0.3 * sh):]]
    # Big robots (close-up cameras): the digits are a thin band low in the box, much shorter than the
    # strip, and a corner view shows two bumper faces side by side. Slide windows sized to that band.
    if h > 60:
        for top, bot in ((0.68, 1.04), (0.74, 1.08), (0.62, 0.96)):
            ta, tb = max(0, y0 + int(top * h)), min(H, y0 + int(bot * h))
            band = frame[ta:tb, xa:xb]
            bh, bw = band.shape[:2]
            if bh < min_h:
                continue
            for k in (3.0, 4.5):
                ww = int(min(bw, k * bh))
                n = max(1, int(np.ceil((bw - ww) / (0.3 * ww))) + 1) if ww < bw else 1
                for s0 in np.linspace(0, bw - ww, n):
                    out.append(band[:, int(s0): int(s0) + ww])
    return out


def _greedy_logprobs(greedy, eos_id: int) -> list[float]:
    """Keep the original per-crop reductions, with two transfers per batch.

    Calling nonzero() and float() on CUDA inside the crop loop synchronizes
    the GPU hundreds of times. Locate EOS on the CPU, then transfer all the
    unchanged scalar sums together. No probability or precision changes.
    """
    import torch

    g = greedy.max(-1)
    ids = g.indices.cpu().numpy()
    sums = []
    for b in range(len(ids)):
        e = np.flatnonzero(ids[b] == eos_id)
        n = int(e[0]) + 1 if len(e) else ids.shape[1]
        sums.append(g.values[b, :n].sum())
    return torch.stack(sums).cpu().tolist() if sums else []


def _greedy_text(tokenizer, probabilities):
    """PARSeq greedy decoding with one transfer for the batch instead of one per crop."""
    if not hasattr(tokenizer, "_ids2tok"):
        return tokenizer.decode(probabilities)[0]
    rows = probabilities.max(-1).indices.tolist()
    eos = tokenizer.eos_id
    return [tokenizer._ids2tok(row[:row.index(eos)] if eos in row else row) for row in rows]


def _recognize_with_memory(m, x):
    """Reuse the encoder output from the unmodified greedy forward pass.

    Wide-shot and close-up reads share a model, so only capture this thread's
    output. Remove the observation hook even if recognition fails.
    """
    from .parseq_attention import image_projections

    encoded = []
    owner = threading.get_ident()

    def capture(module, args, output):
        if threading.get_ident() == owner:
            encoded.append(output)

    hook = m.model.encoder.register_forward_hook(capture)
    try:
        with image_projections():
            greedy = m(x)
    finally:
        hook.remove()
    return greedy, encoded[0] if encoded else m.model.encode(x)


def _edits(a: str, b: str) -> int:
    """Digits to change, add or drop to turn one number into the other."""
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def lookalike(free: str | None, cands: list[str], top: int) -> bool:
    """Is what the recognizer read on its own one digit from another team in the match, and no further
    from it than from the team picked? Then the pick is a coin toss between two numbers that look alike
    on this bumper ("491" on 4191's bumper, in a match with 401: the picker took 401), and it is no read."""
    digits = "".join(ch for ch in free or "" if ch.isdigit())
    if not digits:
        return False
    mine = _edits(digits, cands[top])
    return any(k != top and _edits(digits, c) <= min(1, mine) for k, c in enumerate(cands))


class BumperReader:
    def __init__(self, batch: int = 256):
        self.batch = batch
        self.local = threading.local()

    def score(self, crops: list[np.ndarray], candidates: list[str], free: list | None = None):
        """(n_crops, n_cand) teacher-forced log-probabilities of each candidate string in each crop,
        and (n_crops,) log-probability of the recognizer's own greedy read (its text is added to `free`)."""
        m, dev = model()
        if not crops:
            return np.zeros((0, len(candidates))), np.zeros(0)
        if dev == "cuda":
            import torch

            if not hasattr(self.local, "stream"):
                self.local.stream = torch.cuda.Stream()
                self.local.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.local.stream):
                return self._score(m, dev, crops, candidates, free)
        return self._score(m, dev, crops, candidates, free)

    def _targets(self, tok, candidates, dev):
        import torch

        key = tok, tuple(candidates), dev
        if getattr(self.local, "key", None) == key:
            return self.local.targets
        tgt = tok.encode(candidates, dev)  # (K, L): bos, chars, eos, pad
        tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
        L = tgt_in.shape[1]
        mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=dev), 1)
        pad = (tgt_in == tok.pad_id) | (tgt_in == tok.eos_id)
        self.local.key = key
        self.local.targets = tgt_in, tgt_out, mask, pad
        return self.local.targets

    def _score(self, m, dev, crops, candidates, free):
        import torch

        tok = m.tokenizer
        tgt_in, tgt_out, mask, pad = self._targets(tok, candidates, dev)
        K = len(candidates)
        S, G = [], []
        with torch.no_grad():
            for i in range(0, len(crops), self.batch):
                x = _prep_many(crops[i: i + self.batch]).to(dev)
                greedy, mem = _recognize_with_memory(m, x)
                greedy = greedy.log_softmax(-1)  # (B, T, C)
                # greedy read's log-prob up to and including its EOS
                G += _greedy_logprobs(greedy, tok.eos_id)
                if free is not None:
                    free += _greedy_text(tok, greedy.exp())
                B = mem.shape[0]
                memk = mem.repeat_interleave(K, 0)
                tin = tgt_in.repeat(B, 1)
                tout = tgt_out.repeat(B, 1)
                out = m.model.decode(tin, memk, mask, pad.repeat(B, 1), tgt_query_mask=mask)
                logp = m.model.head(out).log_softmax(-1)
                is_pad = tout == tok.pad_id  # the head has no BOS/PAD outputs
                ll = logp.gather(-1, tout.masked_fill(is_pad, 0).unsqueeze(-1)).squeeze(-1)
                ll = ll.masked_fill(is_pad, 0.0).sum(-1)
                S.append(ll.view(B, K).float().cpu().numpy())
        return np.vstack(S), np.array(G)

    def read(self, frame: np.ndarray, box, teams: list[int]) -> dict[int, float]:
        """Evidence {team: weight} that the robot in `box` is one of `teams` (empty if unsure)."""
        return self.read_many([(frame, box)], teams)[0]

    def read_many(self, items: list[tuple[np.ndarray, tuple]], teams: list[int]) -> list[dict[int, float]]:
        cands = [str(t) for t in teams]
        wins, owner = [], []
        for k, (frame, box) in enumerate(items):
            ws = bumper_windows(frame, box)
            wins += ws
            owner += [k] * len(ws)
        out: list[dict[int, float]] = [{} for _ in items]
        if not wins:
            return out
        free: list[str] = []
        S, G = self.score(wins, cands, free)
        owner = np.array(owner)
        for k in range(len(items)):
            sel = owner == k
            if not sel.any():
                continue
            s = S[sel]  # (n_win, K)
            g = G[sel]
            best_w = s.max(0)  # per candidate, its best window
            order = np.argsort(-best_w)
            top, second = order[0], order[1] if len(order) > 1 else None
            # the window where the top candidate scores best: how far is it from the free read?
            w = int(np.argmax(s[:, top]))
            vs_free = s[w, top] - g[w]  # 0 when the free read is exactly the candidate
            vs_next = best_w[top] - (best_w[second] if second is not None else -30.0)
            p = float(np.exp(best_w[top] / max(len(cands[top]), 1)))  # per-character confidence
            if vs_next < 2.0 or vs_free < -4.0 or p < 0.25:
                continue
            if LOOKALIKE and lookalike(free[int(np.flatnonzero(sel)[w])], cands, int(top)):
                continue
            out[k][teams[top]] = float(min(1.0, vs_next / 6.0) * min(1.0, p / 0.6))
        return out


    def read_text_regions(self, img: np.ndarray, teams: list[int]) -> list[tuple[int, float]]:
        """Team numbers in a larger image (e.g. a close-up camera pane): EasyOCR finds where text
        is, then each text region (padded) is scored against the teams. Returns [(team, weight)]."""
        from .. import ocr

        boxes = []
        H, W = img.shape[:2]
        for (x, y, w, h), _txt, _conf in ocr.read_text(img):
            if h < 6 or w < 6:
                continue
            px, py = int(0.15 * w) + 2, int(0.2 * h) + 2
            boxes.append(img[max(0, y - py): min(H, y + h + py), max(0, x - px): min(W, x + w + px)])
        if not boxes:
            return []
        cands = [str(t) for t in teams]
        S, G = self.score(boxes, cands)
        out = []
        for s, g in zip(S, G):
            k = int(np.argmax(s))
            nxt = np.partition(s, -2)[-2] if len(s) > 1 else -30.0
            p = float(np.exp(s[k] / len(cands[k])))
            if s[k] - nxt >= 2.0 and s[k] - g > -4.0 and p >= 0.3:
                out.append((teams[k], float(min(1.0, (s[k] - nxt) / 6.0) * min(1.0, p / 0.6))))
        return out


    def view_scores(self, items: list[tuple[np.ndarray, tuple]], teams: list[int]) -> np.ndarray:
        """(n_items, n_teams): each team's log probability in its best window of each robot; NaN with no window."""
        wins, owner = [], []
        for k, (frame, box) in enumerate(items):
            ws = bumper_windows(frame, box)
            wins += ws
            owner += [k] * len(ws)
        out = np.full((len(items), len(teams)), np.nan)
        if wins:
            scores, _ = self.score(wins, [str(t) for t in teams])
            owner = np.array(owner)
            for k in set(owner.tolist()):
                out[k] = scores[owner == k].max(0)
        return out


@functools.lru_cache(maxsize=1)
def reader():
    """The bumper reader in use: the small network (small_reader), which reads more bumpers in a fraction of the
    time. AUTOSCOUT_BUMPER_READER=parseq, or missing weights, gives PARSeq."""
    from . import small_reader

    if os.environ.get("AUTOSCOUT_BUMPER_READER", "small") != "parseq" and small_reader.available():
        small_reader.model()  # loaded here, once, before two threads ask for it
        return small_reader.SmallReader()
    return BumperReader()
