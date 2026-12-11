"""C2-style tool use on the curling benchmark with in-process vLLM; a port of InverseR's
scripts/tool_t4_eval.py loop (same budgets, prompts in the same shape, greedy, seed 42).

Tools inside <think> (mode all): <call>locate: initial|goal</call> reads stone centres from that
render; <call>calc: ...</call> is InverseR's calculator; <call>rollout: speed = ...; aim = ...;
turn = cw</call> plays the delivery in the reference physics on the model's last Read: line and
reports each stone's miss from its last Goal: line. Mode none: no tools. T5 / T5H: up to 3 attempts,
each a fresh request with the earlier observations and GOAL | latest outcome as the second image.
Mode t5 (InverseR's t5 tool set, for T5 / T5H): the all tools, plus <call>locate: outcome</call> (the
latest outcome), <call>replay: attempt = k; friction = ..; curl = ..</call> (attempt k's delivery on the
Read: line with the ice scaled, each stone against where that attempt's stones were seen) and friction /
curl scale factors in rollout. Budgets: all 16 calls / 6 rollouts; t5 20 calls / 6 rollouts / 4 replays.

Usage (GCR, PYTHONPATH=~/InverseR/src): python curling_tools_eval.py --model MERGED --bench BENCH
    --split test --tasks T4,T5,T5H --mode all --count 400 --out OUT.jsonl
"""
import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_score as B   # noqa: E402
import build_bench as BB  # noqa: E402
import curlsim as cs      # noqa: E402
import render             # noqa: E402
from curling_eval import CAUSAL_PROMPT, observation, pair  # noqa: E402
from inverser.capo.skills import calc  # noqa: E402  (domain-free calculator)

CONTEXT, IMAGE_TOKENS, ANSWER_ROOM = 16384, 1300, 320
TAGS = {"none": "", "fwd_calc": (
    " Tools: locate, calc. Inside <think> you may write <call>locate: initial</call> (stone centres measured "
    "on the image) and <call>calc: name = expression; ...</call> (numbers, + - * / **, sqrt, hypot, "
    "heading(dx, dy) in degrees, cosd, sind, wrap, abs, min, max); results come back as <result>...</result>."),
    "all": (
    " Tools: locate, calc, rollout. Inside <think> you may write <call>locate: initial</call> or "
    "<call>locate: goal</call> (stone centres measured on that image), <call>calc: name = expression; "
    "...</call> (numbers, + - * / **, sqrt, hypot, heading(dx, dy) in degrees, cosd, sind, wrap, abs, "
    "min, max) and <call>rollout: speed = ...; aim_x = ...; turn = cw</call> (speed in m/s at the hack, aim_x "
    "= broom x on the tee line in metres, as in the answer), which simulates that delivery on your Read: line "
    "(the INITIAL stones, e.g. stone 1 (x, y); stone 2 (x, y)), reports the first stone hit and where stone 0 "
    "is when it hits it, and each stone's miss from your Goal: "
    "line (stone 0 is the delivered stone; write 'stone k out' for a stone that leaves play; unlisted stones "
    "are assumed to stay), per stone as (dx, dy) in stone radii; results come back as <result>...</result>.")}
TAGS["t5"] = TAGS["all"] + (
    " After a failed attempt you may also write <call>locate: outcome</call> (stone centres where your latest "
    "delivery left them) and <call>replay: attempt = 1; friction = 1.0; curl = 1.0</call>, which replays attempt k's "
    "delivery on your Read: line with the ice's friction and curl scaled by those factors (1 = standard ice), says "
    "what that delivery was, and reports each stone's miss from where that attempt's stones were seen to stop; rollout also takes "
    "friction = ...; curl = ... (default 1).")
SCALE = re.compile(r"\b(friction|curl)\s*=\s*(-?\d+(?:\.\d+)?)")


def scaled(src, ref):
    """Physics with the friction / curl factors written in src (default 1), or None if out of range."""
    got = {k: float(v) for k, v in SCALE.findall(src)}
    f, c = got.get("friction", 1.0), got.get("curl", 1.0)
    return (ref[0] * f, ref[1] * c, *ref[2:]) if 0.5 <= f <= 2 and 0.5 <= c <= 2 else None
STONE = re.compile(r"(red|yellow)?[\s:]*(?:stone\s*)?(\d+)?[\s:]*\((-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)\)", re.I)


def locate(path):
    """Stone centres on a bench render: grey granite rings find the stones, the centre colour gives the
    team and, with the number label filled in, the centre itself."""
    px = np.asarray(Image.open(path).convert("RGB")).astype(int)
    ring = (np.abs(px - 125).max(-1) <= 14)
    lab, n = ndimage.label(ring)
    r_px = cs.R * render.SCALE
    found, area1 = [], np.pi * ((r_px - 2) ** 2 - (0.7 * r_px) ** 2)   # grey band between outline and centre
    sizes = ndimage.sum_labels(ring, lab, range(1, n + 1))
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        if sizes[k - 1] < 0.4 * area1:
            continue
        ys, xs = np.nonzero(lab[sl] == k)
        ys, xs = ys + sl[0].start, xs + sl[1].start
        m = max(1, round(len(ys) / area1))
        pts = np.c_[xs, ys].astype(float)
        cents = pts[np.linspace(0, len(pts) - 1, m).astype(int)]
        for _ in range(20):                      # k-means for rings that touch
            g = np.argmin(((pts[:, None] - cents[None]) ** 2).sum(-1), axis=1)
            cents = np.array([pts[g == c].mean(0) if (g == c).any() else cents[c] for c in range(m)])
        for cx, cy in cents:
            y0, x0 = int(cy), int(cx)
            h = int(0.65 * r_px)
            disc = px[max(0, y0 - h): y0 + h + 1, max(0, x0 - h): x0 + h + 1].reshape(-1, 3)
            red = ((disc[:, 0] > 150) & (disc[:, 1] < 110) & (disc[:, 2] < 110)).sum()
            yellow = ((disc[:, 0] > 180) & (disc[:, 1] > 150) & (disc[:, 2] < 110)).sum()
            team = "yellow" if yellow > red else "red"
            h = int(np.ceil(0.8 * r_px))         # inside the grey band: only this stone's colour disc
            y1, x1 = max(0, y0 - h), max(0, x0 - h)
            sub = px[y1: y0 + h + 1, x1: x0 + h + 1]
            disc = ndimage.binary_fill_holes(((sub[..., 0] > 150) & (sub[..., 1] < 110) & (sub[..., 2] < 110)) if team == "red"
                                             else ((sub[..., 0] > 180) & (sub[..., 1] > 150) & (sub[..., 2] < 110)))
            if disc.sum() > 0.5 * np.pi * (0.7 * r_px) ** 2:   # disc centre is ~4x tighter than the band's
                ys, xs = np.nonzero(disc)
                cx, cy = xs.mean() + x1, ys.mean() + y1
            found.append((team, (cx + 0.5 - render.X0) / render.SCALE - render.HALF,
                          render.Y_HI - (cy + 0.5 - render.Y0) / render.SCALE))
    found.sort(key=lambda f: (f[0] != "red", f[1], f[2]))
    return "; ".join(f"{t} ({x:.4f}, {y:.4f})" for t, x, y in found) if found else "error: no stones found"


def stones_in(line, teams):
    """(number or None, team, x, y) for each entry; team from a colour word, else from the INITIAL
    numbering (stone 0 = delivered = red), else red."""
    out = []
    for colour, num, x, y in STONE.findall(line):
        k = int(num) if num else None
        team = (2 if colour.lower() == "yellow" else 1) if colour else (teams[k - 1] if k and k <= len(teams) else 1)
        out.append((k, team, float(x), float(y)))
    return out


def last_line(trace, key):
    i = trace.rfind(key)
    return None if i < 0 else trace[i + len(key):].split("\n", 1)[0]


def rollout(src, trace, ref, teams):
    nums = {k: re.search(rf"\b(?:{k})\s*=\s*(-?\d+(?:\.\d+)?)", src) for k in ("speed", "aim_x|aim")}
    turn = re.search(r"turn\s*=\s*(cw|ccw)", src, re.I)
    if not all(nums.values()) or not turn:
        return "error: rollout needs speed, aim_x, turn"
    v, aim = float(nums["speed"].group(1)), float(nums["aim_x|aim"].group(1))
    if not (0 < v <= 4 and -4 <= aim <= 4):
        return "error: speed is m/s at the hack in (0, 4]; aim_x is the broom x on the tee line in metres, in [-4, 4]"
    ref = scaled(src, ref)
    if ref is None:
        return "error: friction and curl are factors of the standard ice, in [0.5, 2]"
    read = last_line(trace, "Read:")
    if read is None:
        return "error: write the Read: line before calling rollout"
    before = [e for e in stones_in(read, teams) if e[0] != 0]
    start = np.array([[0.0, 0.0]] + [[x, y + cs.TEE_Y] for _, _, x, y in before])
    final, _, _, first, at = cs.simulate(start, v, np.arctan2(cs.TEE_Y, aim), cs.spin(turn.group(1).lower()), ref)
    out = [(t, p) for t, p in zip([1] + [t for _, t, _, _ in before], final)]
    head = (f"first contact stone {before[first - 1][0] or first} with stone 0 at ({at[0]:.3f}, {at[1] - cs.TEE_Y:.3f})"
            if first > 0 else "first contact none")
    goal_line = last_line(trace, "Goal:")
    if goal_line is None:
        return head + "; outcome: " + "; ".join(
            f"{'red' if t == 1 else 'yellow'} " + ("out" if not np.isfinite(p[0]) else f"({p[0]:.3f}, {p[1] - cs.TEE_Y:.3f})")
            for t, p in out)
    listed = stones_in(goal_line, teams)
    gone = {int(k) for k in re.findall(r"stone\s*(\d+)\s*(?:out|removed)", goal_line, re.I)}
    if all(k is not None for k, *_ in listed + before):  # numbered: report per stone, unlisted stones stay
        sim = {0: out[0][1], **{k: p for (k, _, _, _), (_, p) in zip(before, out[1:])}}
        want = {k: (x, y) for k, _, x, y in before}
        want.update({k: (x, y) for k, _, x, y in listed})
        rows = []
        for k in sorted(set(sim) | set(want)):
            p = sim.get(k)
            here = p is not None and np.isfinite(p[0])
            if k in gone or k not in want:
                rows.append(f"stone {k} out ok" if not here else f"stone {k} stays in play at ({p[0]:.3f}, {p[1] - cs.TEE_Y:.3f})")
            elif not here:
                rows.append(f"stone {k} left play")
            else:
                dx, dy = (p[0] - want[k][0]) / cs.R, (p[1] - cs.TEE_Y - want[k][1]) / cs.R
                rows.append(f"stone {k} {np.hypot(dx, dy):.1f}r ({dx:+.2f}, {dy:+.2f})")
        return head + "; miss: " + ", ".join(rows)
    goal = [(t, x, y) for _, t, x, y in listed]
    misses = []
    for team, name in ((1, "red"), (2, "yellow")):
        g = [(x, y) for t, x, y in goal if t == team]
        o = [(p[0], p[1] - cs.TEE_Y) for t, p in out if t == team and np.isfinite(p[0])]
        if len(o) != len(g):
            misses.append(f"{name}: {len(o)} in play, Goal: line has {len(g)}")
            continue
        if not g:
            continue
        d = np.asarray(o)[:, None] - np.asarray(g)[None]
        perm = min(itertools.permutations(range(len(g))), key=lambda q: np.linalg.norm(d[range(len(g)), q], axis=1).max())
        for i, j in enumerate(perm):
            dx, dy = d[i, j] / cs.R
            misses.append(f"{name} {np.hypot(dx, dy):.1f}r ({dx:+.2f}, {dy:+.2f})")
    return head + "; miss: " + ", ".join(misses)


def replay(src, trace, attempts, ref, teams):
    """Attempt k's delivery replayed on the Read: line with scaled ice; each simulated stone (0 = delivered,
    k = Read: stone k) against a seen stone of its team: a seen stone at a Read: place is that stone, the
    rest pair up closest first. attempts: (action, seen) per attempt, seen = [(team, x, y)] from locate on
    that attempt's outcome (None: no outcome)."""
    read = last_line(trace, "Read:")
    if read is None:
        return "error: write the Read: line before calling replay"
    if not attempts:
        return "error: no earlier attempt to replay"
    k = re.search(r"\battempt\s*=\s*(\d+)", src)
    if not k or not 1 <= int(k.group(1)) <= len(attempts):
        return f"error: replay needs attempt = 1..{len(attempts)}"
    k = int(k.group(1))
    if attempts[k - 1] is None:
        return f"error: attempt {k} has no outcome to replay"
    prm = scaled(src, ref)
    if prm is None:
        return "error: friction and curl are factors of the standard ice, in [0.5, 2]"
    action, seen = attempts[k - 1]
    before = [e for e in stones_in(read, teams) if e[0] != 0]
    start = np.array([[0.0, 0.0]] + [[x, y + cs.TEE_Y] for _, _, x, y in before])
    final = cs.simulate(start, action["speed_mps"], np.arctan2(cs.TEE_Y, action["aim_x_m"]), cs.spin(action["turn"]), prm)[0]
    sims = [(0, 1, final[0])] + [(n or i, t, p) for (i, (n, t, _, _)), p in zip(enumerate(before, 1), final[1:])]
    free, got = list(seen), {}
    for num, team, x, y in [(n or i, t, x, y) for i, (n, t, x, y) in enumerate(before, 1)]:
        q = min((q for q in free if q[0] == team), key=lambda q: np.hypot(x - q[1], y - q[2]), default=None)
        if q and np.hypot(x - q[1], y - q[2]) < 0.25 * cs.R:     # a seen stone at a Read: place is that stone, unmoved
            got[num] = q
            free.remove(q)
    pairs = sorted((np.hypot(p[0] - q[1], p[1] - cs.TEE_Y - q[2]), num, q) for num, team, p in sims
                   if num not in got and np.isfinite(p[0]) for q in free if q[0] == team)
    for _, num, q in pairs:                                     # the rest: closest pairs first
        if num not in got and q in free:
            got[num] = q
            free.remove(q)
    rows = []
    for num, team, p in sims:
        q = got.get(num)
        if not np.isfinite(p[0]) or q is None:
            rows.append(f"stone {num} " + ("left play" if not np.isfinite(p[0]) else "not seen")
                        + (" (seen in place)" if q is not None else ""))
            continue
        dx, dy = (p[0] - q[1]) / cs.R, (p[1] - cs.TEE_Y - q[2]) / cs.R
        rows.append(f"stone {num} {np.hypot(dx, dy):.1f}r ({dx:+.2f}, {dy:+.2f})")
    return (f"vs outcome {k} (speed = {action['speed_mps']:.4f}; aim_x = {action['aim_x_m']:.4f}; turn = {action['turn']}): miss: "
            + ", ".join(rows))


def seen_of(text):
    """[(team, x, y)] from a locate result."""
    return [] if text.startswith("error") else [(1 if t == "red" else 2, float(x), float(y)) for t, _, x, y in STONE.findall(text) if t]


BUDGETS = {"all": (16, 6, 0), "t5": (20, 6, 4), "none": (12, 3, 0), "fwd_calc": (8, 0, 0)}   # calls, rollouts, replays
THINK = {"all": 5120, "t5": 5120, "none": 2048, "fwd_calc": 1536}                              # generated think tokens


def tool_result(j, mode, ref):
    """Run the latest <call> of j["gen"] the way evaluation does; shared with the SFT checks (and RL).
    j holds the counters calls / rollouts / replays / errors, calc's memory, lab (INITIAL teams), located
    (INITIAL and GOAL renders), outcome (locate's reading of the latest outcome) and attempts."""
    max_calls, max_rollouts, max_replays = BUDGETS[mode]
    m = re.match(r"(calc|rollout|locate|replay):(.*)</call>\s*$", j["gen"].rsplit("<call>", 1)[-1], re.S)
    t, src = (m.group(1), m.group(2).strip()) if m else (None, "")
    j["calls"] += 1
    teams = [st["team"] for st in j["lab"]["initial"]]
    if t is None:
        res = ("error: write <call>locate: initial</call> or <call>calc: ...</call>" if mode == "fwd_calc"
               else "error: write <call>calc: ...</call> or <call>rollout: ...</call>")
    elif mode == "none" or (mode == "fwd_calc" and t not in ("locate", "calc")) or (t == "replay" and mode != "t5"):
        res = f"error: {t} is not available"
    elif (j["calls"] > max_calls or (t == "rollout" and j["rollouts"] >= max_rollouts)
          or (t == "replay" and j["replays"] >= max_replays)):
        res = "error: call budget used up; answer now"
    elif t == "calc":
        res = calc(src, j["memory"])
    elif t == "locate" and mode == "fwd_calc":
        res = "error: locate: initial" if src != "initial" else locate(j["located"][0])
    elif t == "locate" and src == "outcome" and mode == "t5" and j["outcome"]:
        res = j["outcome"]
    elif t == "locate":
        res = "error: locate: initial or goal" if src not in ("initial", "goal") else locate(j["located"][src == "goal"])
    elif t == "replay":
        j["replays"] += 1
        res = replay(src, j["gen"], j["attempts"], ref, teams)
    else:
        j["rollouts"] += 1
        res = rollout(src, j["gen"], ref, teams)
    j["errors"] += res.startswith("error")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tasks", default="T4")
    ap.add_argument("--mode", choices=("all", "none", "t5", "fwd_calc"), default="all")
    ap.add_argument("--count", type=int, default=400)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu-memory", type=float, default=0.85)
    a = ap.parse_args()
    think = THINK[a.mode]
    prefix = "1. Read:" if a.mode == "none" else "1. Locate:"
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    root = a.bench / a.split
    scenes = [json.loads(x) for x in (root / "public" / "scenes.jsonl").read_text().splitlines()]
    labels = [json.loads(x) for x in (root / "private" / "labels.jsonl").read_text().splitlines()]
    order = np.random.default_rng(42).permutation(len(scenes))[: a.count]   # same subset as curling_eval
    processor = AutoProcessor.from_pretrained(a.model)
    system = CAUSAL_PROMPT + TAGS[a.mode]

    def chat(text, n_img=2):
        imgs = [{"type": "image"} for _ in range(n_img)]
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": imgs + [{"type": "text", "text": text}]}]
        p = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        assert p.endswith("<|im_start|>assistant\n<think>\n"), p[-60:]
        return p

    names = {"T4": "T4_visual_inverse", "T5": "T5_interactive_adaptation", "T5H": "T5_hidden_ice"}
    jobs = []
    for task in a.tasks.split(","):
        for i in order:
            sc, lab = scenes[i], labels[i]
            pub = root / "public"
            if task == "FWD":
                f = sc["forward"]
                fwd_pfx = "1. Read:" if (a.mode == "none" or not lab["initial"]) else "1. Locate:"
                jobs.append(dict(task="FWD", lab=lab, g={"max_attempts": 1}, base=f["prompt"],
                                 init=pub / f["image"], goalp=None, prompt=chat(f["prompt"], n_img=1),
                                 images=[Image.open(pub / f["image"]).convert("RGB")],
                                 located=[pub / f["image"]], goal=None, prm=B.physics(lab),
                                 history=[], turns=[], gen=fwd_pfx, used=0, answer_used=0, calls=0,
                                 rollouts=0, errors=0, forced=False, done=False, memory={}, replays=0,
                                 attempts=[], outcome=None))
                continue
            g = next((x for x in sc["goals"] if x["task_id"] == names[task]), None)
            if g is None:
                continue
            text = g["prompt"] + "\nThe images in order are INITIAL and GOAL."
            jobs.append(dict(task=task, lab=lab, g=g, base=g["prompt"], init=pub / g["initial_image"], goalp=pub / g["goal_image"],
                             prompt=chat(text), images=[Image.open(pub / g["initial_image"]).convert("RGB"),
                                                        Image.open(pub / g["goal_image"]).convert("RGB")],
                             located=[pub / g["initial_image"], pub / g["goal_image"]],
                             goal=lab["hidden"]["goal"] if task == "T5H" else lab["goal"], prm=B.physics(lab, task == "T5H"),
                             history=[], turns=[], gen=prefix, used=0, answer_used=0, calls=0, rollouts=0, errors=0,
                             forced=False, done=False, memory={}, replays=0, attempts=[], outcome=None))
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=CONTEXT, gpu_memory_utilization=a.gpu_memory,
              limit_mm_per_prompt={"image": 2}, enable_prefix_caching=True, enforce_eager=True, seed=42)
    tok = processor.tokenizer
    ref = B.physics(labels[order[0]])                          # tools assume the reference (nominal) ice

    def tool(j):
        return tool_result(j, a.mode, ref)

    def finish(j):
        j["done"] = True
        if j["task"] == "FWD":
            ans = j["gen"].split("</think>")[-1]
            sc_f = B.forward_scores(ans, j["lab"])
            j["turns"].append(dict(success=bool(sc_f.get("Joint", 0)), scores=sc_f, calls=j["calls"],
                                   rollouts=j["rollouts"], errors=j["errors"], forced=j["forced"],
                                   tokens=j["used"], text=j["gen"]))
            return
        res = B.attempt(j["lab"], j["gen"].split("</think>")[-1], j["prm"], j["goal"])
        j["turns"].append(dict(success=res["success"], error_m=res.get("error_m"), failure=res.get("failure"),
                               calls=j["calls"], rollouts=j["rollouts"], errors=j["errors"], forced=j["forced"],
                               tokens=j["used"], text=j["gen"]))
        if res["success"] or len(j["turns"]) >= j["g"]["max_attempts"]:
            return
        j["history"].append(observation(len(j["turns"]), res))
        second = Image.open(j["goalp"]).convert("RGB")
        j["attempts"].append(None)
        if res.get("outcome") is not None:
            tmp = a.out.with_suffix(".tmp.png")
            render.render(BB.local_labels(res["outcome"]), tmp, "OUTCOME of your last delivery | numbers are local")
            second = Image.open(__import__("io").BytesIO(pair(j["goalp"], tmp))).convert("RGB")
            j["outcome"] = locate(tmp)                       # t5: what locate: outcome reads and replay compares with
            j["attempts"][-1] = (B.parse(j["gen"].split("</think>")[-1]), seen_of(j["outcome"]))
        text = (j["base"] + "\nAttempt observations in order:\n" + "\n".join(j["history"]) +
                "\nImages: INITIAL; GOAL (left) and the latest outcome (right).")
        j.update(prompt=chat(text), images=[j["images"][0], second], gen=prefix, used=0, answer_used=0, calls=0,
                 rollouts=0, errors=0, forced=False, done=False, memory={}, replays=0)

    # Continuous batching across tool rounds: each job's next segment is queued as soon as its tool
    # result is ready, so one long trace does not hold up the others (generate() per round would).
    engine, inflight, counter = llm.llm_engine, {}, itertools.count()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["task"], r["scene_id"]) for r in map(json.loads, a.out.read_text().splitlines())} if a.out.exists() else set()
    pending = [j for j in jobs if (j["task"], j["lab"]["scene_id"]) not in done]
    fh, finished = a.out.open("a"), 0

    def submit(j):
        """Queue the job's next segment, or close it when the context is nearly full."""
        while not j["done"]:
            length = len(tok(j["prompt"] + j["gen"])["input_ids"]) + IMAGE_TOKENS + (600 if j["turns"] else 0)
            if "</think>" not in j["gen"] and length > CONTEXT - ANSWER_ROOM - 64:
                j["gen"] += "\n</think>\n\n"
                j["forced"] = True
            if length > CONTEXT - 64:
                finish(j)
                continue                      # a T5 job may restart on its next attempt
            room = (ANSWER_ROOM - j["answer_used"]) if "</think>" in j["gen"] else think - j["used"]
            rid = str(next(counter))
            inflight[rid] = j
            engine.add_request(rid, {"prompt": j["prompt"] + j["gen"], "multi_modal_data": {"image": j["images"]}},
                               SamplingParams(temperature=0.0, max_tokens=max(1, room), stop=["</call>"],
                                              include_stop_str_in_output=True))
            return
        record(j)

    def record(j):
        nonlocal finished
        if j["task"] == "FWD":
            t0 = j["turns"][0]
            rec = {"task": "FWD", "scene_id": j["lab"]["scene_id"], "family": j["lab"]["family"],
                   "mode": a.mode, "text": t0["text"].split("</think>")[-1], "turns": j["turns"], **t0["scores"]}
        else:
            rec = {"task": j["task"], "scene_id": j["lab"]["scene_id"], "family": j["lab"]["family"],
                   "mode": a.mode, "success": any(t["success"] for t in j["turns"]), "turns": j["turns"]}
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        finished += 1
        if finished % 50 == 0:
            print(f"finished {finished}/{len(pending)}", flush=True)

    for j in pending:
        submit(j)
    while engine.has_unfinished_requests():
        for out in engine.step():
            if not out.finished:
                continue
            j, o = inflight.pop(out.request_id), out.outputs[0]
            thinking_before = "</think>" not in j["gen"]
            j["gen"] += o.text
            j["used" if thinking_before else "answer_used"] += len(o.token_ids)
            thinking = "</think>" not in j["gen"]
            if thinking and o.text.endswith("</call>"):
                j["gen"] += f"\n<result>{tool(j)}</result>"
                if j["used"] >= think:
                    j["gen"] += "\n</think>\n\n"
                    j["forced"] = True
            elif thinking and o.finish_reason == "length":
                j["gen"] += "\n</think>\n\n"
                j["forced"] = True
            elif not thinking and "</answer>" not in j["gen"] and o.finish_reason == "length" and j["answer_used"] < ANSWER_ROOM:
                pass
            else:
                finish(j)
            submit(j)
    fh.close()
    rows = [json.loads(x) for x in a.out.read_text().splitlines()]
    summ = {t: {"n": sum(r["task"] == t for r in rows),
                "success": round(float(np.mean([r["success"] for r in rows if r["task"] == t])), 4),
                "by_family": {f: round(float(np.mean([r["success"] for r in rows if r["task"] == t and r["family"] == f] or [0])), 4)
                              for f in ("contact", "come_around", "draw")}}
            for t in a.tasks.split(",")}
    a.out.with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))



if __name__ == "__main__":
    main()
