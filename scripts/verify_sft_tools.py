"""Replay a tools corpus (scripts/build_sft_tools.py) and check every trace it can:
calc results, rollout results, <answer> = the last Aim line, step-by-step headings against the exact
atan2 of their own dx/dy (or ex/ey), step-by-step hypots, and the strike factor f against the tips.
Usage: verify_sft_tools.py SFT_JSONL [STRIDE]   (STRIDE 40 checks every 40th scene)."""

import json
import math
import re
import sys

from pathlib import Path

from PIL import Image

from inverser.capo.skills import Locate, Rollout, calc
from inverser.physics import SnookerSimulator
from inverser.schemas import PhysicsConfig

path, stride = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
sim = SnookerSimulator(PhysicsConfig())
rollout, signed, locate = Rollout(sim), Rollout(sim, signed=True), Locate(sim)
corpus = Path(path).parent
keys = ("calc", "rollout", "locate", "answer", "heading", "hypot", "factor")
n, bad = dict.fromkeys(keys, 0), dict.fromkeys(keys, 0)
worst = 0.0
for i, line in enumerate(open(path)):
    if i % 2 == 0 or (i // 2) % stride:
        continue
    row = json.loads(line)
    c = row["completion"][0]["content"]
    think = c.split("</think>")[0]
    memory: dict[str, float] = {}  # calc keeps its memory within one trace
    for m in re.finditer(r"<call>calc: (.*?)</call>\n<result>(.*?)</result>", think):
        n["calc"] += 1
        bad["calc"] += calc(m.group(1), memory) != m.group(2)
    for m in re.finditer(r"<call>rollout: (.*?)</call>\n<result>(.*?)</result>", think):
        n["rollout"] += 1
        tool = rollout if m.group(2).startswith("rest:") else signed  # the signed form omits rest:
        bad["rollout"] += tool(m.group(1), think[: m.start()]) != m.group(2)
    for m in re.finditer(r"<call>locate: (initial|goal)</call>\n<result>(.*?)</result>", think):
        n["locate"] += 1
        with Image.open(corpus / row["image_paths"][0 if m.group(1) == "initial" else 1]) as image:
            bad["locate"] += locate(image) != m.group(2)
    aims = re.findall(r"azimuth = (?:[^\n;]*?= )?(-?[\d.]+) deg; stick (-?[\d.]+) m/s", think)
    if aims:
        az = re.search(r"<azimuth_deg>(.*?)</azimuth_deg>", c).group(1)
        sp = re.search(r"<cue_speed_mps>(.*?)</cue_speed_mps>", c).group(1)
        n["answer"] += 1
        bad["answer"] += (float(az), float(sp)) != (float(aims[-1][0]), float(aims[-1][1]))
    for m in re.finditer(r"(\w+): u = [^\n]*?-> \1 = ([\d.]+)", think):
        last = {}
        for k, v in re.findall(r"\b(dx|dy|ex|ey) = [^;]*?(-?[\d.]+)(?=;)", think[: m.start()]):
            last[k] = (float(v), len(last))
        pairs = [(last.get(a), last.get(b)) for a, b in (("dx", "dy"), ("ex", "ey"))]
        pairs = [p for p in pairs if p[0] and p[1]]
        if not pairs:
            continue
        (dx, _), (dy, _) = max(pairs, key=lambda p: max(p[0][1], p[1][1]))
        err = abs((math.degrees(math.atan2(dy, dx)) % 360 - float(m.group(2)) + 180) % 360 - 180)
        n["heading"] += 1
        bad["heading"] += err > 0.02
        worst = max(worst, err)
    for m in re.finditer(r"= sqrt\(([\d.]+)\^2 \+ ([\d.]+)\^2\) = sqrt\(([\d.]+) \+ ([\d.]+)\) = ([\d.]+)", think):
        a, b, v = float(m.group(1)), float(m.group(2)), float(m.group(5))
        n["hypot"] += 1
        bad["hypot"] += abs(v - math.hypot(a, b)) > 1e-3
    tips = [re.search(f"<{k}>(-?[\\d.]+)</{k}>", c) for k in ("tip_side", "tip_vertical")]
    if all(tips):
        side, vert = (float(t.group(1)) for t in tips)
        want = 2 / (1 + 0.247 + 2.5 * (side * side + vert * vert))
        for value in re.findall(r"\bf = (?:2/\([^=]*\) = )?(\d+\.\d+)", think):
            n["factor"] += 1
            bad["factor"] += abs(float(value) / want - 1) > 2e-3
print({k: f"{bad[k]}/{n[k]} mismatched" for k in keys}, f"worst step-by-step heading error {worst:.4f} deg")
