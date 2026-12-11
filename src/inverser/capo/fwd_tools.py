"""Forward think-time tools (locate + calc) and aligned FAPO-v2 forward rewards.

Leaves locked modules (skills.py, capo_env.py, capo_grpo.py, tool_grpo.py, t5_grpo.py) byte-identical.
"""

import math
import re
from statistics import mean, pstdev

import numpy as np
from PIL import Image
from scipy import ndimage

from inverser.benchmark.vlm_suite import VLMForwardOutput, forward_scores
from inverser.capo.capo_env import ForwardReward, twin_contrast
from inverser.capo.skills import Locate, calc, fmt

FWD_TOOLS = ("locate", "calc")
FWD_CALC_TAG = (
    " Tools: locate, calc. Inside <think> you may write <call>locate: initial</call> (ball centres "
    "measured on the image) and <call>calc: name = expression; ...</call> (numbers, + - * / **, sqrt, "
    "hypot, heading(dx, dy) in degrees, cosd, sind, wrap, abs, min, max); results come back as "
    "<result>...</result>."
)
COS15 = (1.0, 0.9659, 0.8660, 0.7071, 0.5000, 0.2588, 0.0)


class FwdLocate(Locate):
    """Locate ball centres on forward renders (*-fwd.png) by masking out the #63eeff cyan cue ray."""

    def positions(self, image: Image.Image) -> list[tuple[str, float, float]]:
        pixels = np.asarray(image.convert("RGB")).astype(int)
        h, w, _ = pixels.shape
        proj, s, lower, upper, pockets = self._frame((w, h))
        yy, xx = np.mgrid[0:h, 0:w]
        inside = (xx >= lower[0] + 2 * s) & (xx <= upper[0] - 2 * s)
        inside &= (yy >= lower[1] + 2 * s) & (yy <= upper[1] - 2 * s)
        for px, py, pr in pockets:
            inside &= (xx - px) ** 2 + (yy - py) ** 2 > (pr + 3 * s) ** 2
        felt = np.array([0x22, 0x6B, 0x47])
        not_cyan = (pixels[..., 2] - pixels[..., 0]) <= 80
        raw = inside & not_cyan & (np.abs(pixels - felt).sum(-1) > 90)
        # Restore cyan-ray pixels crossing a ball face without reconnecting the external 3-px ray.
        mask = ndimage.binary_fill_holes(ndimage.binary_closing(raw, structure=np.ones((5, 5))))
        labels, count = ndimage.label(mask)
        found = []
        for k in range(1, count + 1):
            blob = labels == k
            if not 60 * s * s <= blob.sum() <= 260 * s * s:
                continue
            cy, cx = ndimage.center_of_mass(blob)
            rgb = pixels[blob & not_cyan].mean(0) if (blob & not_cyan).any() else pixels[blob].mean(0)
            kind = "red" if rgb[0] - rgb[1] > 60 else "cue"
            x = (cx + 0.5 - proj.left_px) / proj.pixels_per_m
            y = proj.maximum_y_m - (cy + 0.5 - proj.top_px) / proj.pixels_per_m
            found.append((kind, x, y))
        return sorted(found, key=lambda f: (f[0] != "cue", f[1], f[2]))


def fwd_tool_result(trace: str, job: dict, image: Image.Image, locate: FwdLocate, max_calls: int = 8) -> str:
    """Execute the latest <call> on a single-image forward prompt (`locate: initial` or `calc: ...`)."""
    m = re.match(r"(calc|rollout|locate|replay):(.*)</call>\s*$", trace.rsplit("<call>", 1)[-1], re.S)
    tool, src = (m.group(1), m.group(2).strip()) if m else (None, "")
    job["calls"] += 1
    if tool is None:
        res = "error: write <call>locate: initial</call> or <call>calc: ...</call>"
    elif tool not in FWD_TOOLS:
        res = f"error: {tool} is not available"
    elif job["calls"] > max_calls:
        res = "error: call budget used up; answer now"
    elif tool == "calc":
        res = calc(src, job["memory"])
    elif src != "initial":
        res = "error: locate: initial"
    else:
        res = locate(image)
    job["errors"] += res.startswith("error")
    return res


def trig_text(ux_name: str, uy_name: str, deg: float) -> tuple[str, float, float]:
    """White-box (cosd, sind) via quadrant reduction, 15-deg table and 2-term Taylor (error < 5e-4)."""
    d = deg % 360
    q = int(d // 90)
    acute = d - 90 * q if q % 2 == 0 else 90 * (q + 1) - d
    k = round(acute / 15)
    c0, s0 = COS15[k], COS15[6 - k]
    r = round((acute - 15 * k) * 0.017453, 4)
    ca = round(c0 * (1 - 0.5 * r * r) - s0 * r, 4)
    sa = round(s0 * (1 - 0.5 * r * r) + c0 * r, 4)
    sx = 1 if q in (0, 3) else -1
    sy = 1 if q in (0, 1) else -1
    ux, uy = round(sx * ca, 4), round(sy * sa, 4)
    text = (
        f"trig {fmt(d)} deg (acute {fmt(acute)} near {15 * k} deg, r = {fmt(r)}): "
        f"cos = {fmt(ca)}, sin = {fmt(sa)} -> {ux_name} = {fmt(ux)}, {uy_name} = {fmt(uy)}"
    )
    return text, ux, uy


def forward_reward_v2(
    prediction: VLMForwardOutput,
    truth: VLMForwardOutput,
    radius_m: float,
    *,
    alpha: float = 0.25,
    reasoning_tokens: int | None = None,
    budget: int = 1024,
) -> ForwardReward:
    """Aligned forward reward: includes exact T1 + ordered T2 sequence and multi-scale 1r/3r coordinates."""
    if not 0 <= alpha <= 1 or (reasoning_tokens is not None and reasoning_tokens < 0):
        raise ValueError("Invalid event gate or reasoning length")
    scores = forward_scores(prediction, truth, radius_m)
    left = {i for i, v in enumerate(prediction.object_collisions) if v}
    right = {i for i, v in enumerate(truth.object_collisions) if v}
    f1 = 2 * len(left & right) / (len(left) + len(right)) if left or right else 1.0
    event = 0.25 * (
        f1
        + float(scores["T1"])
        + float(scores["T2_cushion_set"])
        + float(scores["T2"])
    )
    distances = [
        math.dist(p, t) / radius_m
        if isinstance(p, tuple) and isinstance(t, tuple)
        else 0.0
        if p == t
        else 15.0
        for observed, target in zip(
            (*prediction.frames, prediction.resting_state),
            (*truth.frames, truth.resting_state),
            strict=True,
        )
        for p, t in zip(observed, target, strict=True)
    ]
    mean_d = sum(distances) / len(distances)
    coordinate = (
        float(scores["T3_1r"])
        + 0.4 * float(scores["T3_3r"])
        + 0.3 * math.exp(-mean_d / 2.5)
        + 0.2 * max(0.0, 1.0 - mean_d / 15.0)
    )
    penalty = min(0.25, 0.25 * max(0, (reasoning_tokens or 0) - budget) / max(1, budget))
    return ForwardReward(event, coordinate, (alpha + (1 - alpha) * event) * coordinate, penalty)


def pair_shaped_rewards_v2(
    a: list[tuple[float, VLMForwardOutput | None]],
    b: list[tuple[float, VLMForwardOutput | None]],
    truths: tuple[VLMForwardOutput, VLMForwardOutput],
    radius: float,
    weight: float = 0.5,
) -> tuple[list[float], list[float]]:
    """All-pairs mean twin contrast: removes the random partner-index variance of zip(a, b)."""
    va = [pa for _, pa in a if pa is not None]
    vb = [pb for _, pb in b if pb is not None]
    if not va or not vb:
        return [ra for ra, _ in a], [rb for rb, _ in b]
    left = [
        ra + (weight * mean(twin_contrast((pa, pb), truths, radius) for pb in vb) if pa is not None else 0.0)
        for ra, pa in a
    ]
    right = [
        rb + (weight * mean(twin_contrast((pa, pb), truths, radius) for pa in va) if pb is not None else 0.0)
        for rb, pb in b
    ]
    return left, right


def group_length_scales(lengths: list[int], group_size: int = 8) -> list[float]:
    """Per-completion advantage scales so TRL's batch-token DAPO loss acts equally on each group."""
    if not lengths or len(lengths) % group_size != 0:
        raise ValueError("Completion count must be a positive multiple of group_size")
    groups = [max(1, sum(lengths[j : j + group_size])) for j in range(0, len(lengths), group_size)]
    avg = sum(groups) / len(groups)
    return [avg / g for g in groups for _ in range(group_size)]


ACTION_TAG_RE = re.compile(r"<(?:azimuth_deg|speed_mps)>")


def ffpo_token_advantages(
    base_adv: list[float],
    events: list[float | None],
    kinds: list[str],
    completion_ids: list[list[int]],
    pieces_of,
    *,
    lam: float,
    shared: bool = False,
    group_size: int = 8,
    pad_len: int | None = None,
) -> list[list[float]]:
    """Build (B, T) token advantages for FFPO (`A_act = A_g`, `A_pred = A_g + lam * GN(E)`) or Shared-Advantage."""
    n = len(base_adv)
    if n == 0 or n % group_size != 0:
        raise ValueError("Batch size must be a positive multiple of group_size")
    ae = [0.0] * n
    if lam != 0.0:
        for g in range(0, n, group_size):
            if kinds[g] == "forward":
                continue
            vals = [0.0 if events[k] is None else float(events[k]) for k in range(g, g + group_size)]
            sd = pstdev(vals)
            if sd > 1e-8:
                mu = mean(vals)
                for k, v in zip(range(g, g + group_size), vals, strict=True):
                    ae[k] = (v - mu) / (sd + 1e-4)

    t_max = pad_len if pad_len is not None else max((len(ids) for ids in completion_ids), default=0)
    out: list[list[float]] = []
    for i, ids in enumerate(completion_ids):
        a_act = float(base_adv[i])
        a_pred = a_act + lam * ae[i]
        if lam == 0.0 or kinds[i] == "forward":
            row = [a_act] * len(ids)
        elif shared:
            row = [a_pred] * len(ids)
        else:
            pieces = pieces_of(ids)
            text = "".join(pieces)
            think_end = text.find("</think>")
            search_from = think_end + len("</think>") if think_end >= 0 else 0
            m = ACTION_TAG_RE.search(text, search_from)
            if m is None:
                row = [a_act] * len(ids)
            else:
                split_char = m.start()
                row = []
                pos = 0
                for p in pieces:
                    end = pos + len(p)
                    row.append(a_pred if end <= split_char else a_act)
                    pos = end
        if len(row) < t_max:
            row.extend([0.0] * (t_max - len(row)))
        else:
            row = row[:t_max]
        out.append(row)
    return out

