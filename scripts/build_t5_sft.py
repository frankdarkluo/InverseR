"""T5 cold-start corpus (docs/research/t5_calibrate_plan.md, A3): calibrate-then-act traces on unknown tables.

Scenes. SFT-split layouts and witness shots replayed under sampled physics; the replay's end is the new GOAL,
so it is reachable. Friction scale log-uniform in [0.35, 3.0] without [0.5/1.15, 0.5*1.15] and
[2/1.15, 2*1.15]; cushion restitution uniform in [0.6, 1.0] (user-approved 2026-11-29). The dev/test regimes
(x0.5 / 0.65, x2 / 0.97) are thereby never trained on. INITIAL/GOAL are drawn by render_vlm_goal_pair, the T5
task copies the OOD dev template (same withheld parameters), and prompts, feedback images and episodes come
from the evaluation's own code (GoalEpisode, t5_feedback, feedback_pair, t5_turn_prompt).
Teacher (route and tips from the witness, as C2's). Turn 1 plans with standard physics, exactly C2's
all-tools trace. Later turns read the outcome (locate: outcome) and calibrate on the last attempt from standard
physics: the student's prompt shows no earlier reasoning, so no estimate is carried over (--carry keeps turn 2's
estimate: the A4b ablation). Shots without cushions estimate the friction scale from the moved ball's travel
(rolling distance goes as 1/friction; calc) and check it with replay; cushion shots fit friction and restitution
together by Gauss-Newton on the replay misses, with a second step while still over 1r (<= 8 replays per turn).
Then re-plan: the closed form with speed x sqrt(friction), and Gauss-Newton with friction/restitution in every
rollout.
Rows. Turn 1 on 40% of scenes (an unknown table can only be met with standard physics first, as C2 does);
later turns only when that attempt succeeds on the true table. Tool outputs stay in <result> tags (train with --mask-tool-results).
Usage: build_t5_sft.py OUT [--scenes 6000] [--anchors 0.3] [--workers 64] [--carry] [--eval-dev]
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import build_sft_think as bt  # noqa: E402
import build_sft_tools as st  # noqa: E402
from build_inverser import WITHHELD  # noqa: E402

from inverser.benchmark.vlm_suite import VLMGoalInput, format_goal_answer, forward_truth, normalize_goal_reply  # noqa: E402
from inverser.capo.capo_env import GoalEpisode  # noqa: E402
from inverser.capo.capo_trainer import TAG_CAUSAL_PROMPT  # noqa: E402
from inverser.capo.skills import calc, fmt, read_balls  # noqa: E402
from inverser.capo.t5_feedback import feedback_pair, t5_feedback, t5_turn_prompt  # noqa: E402
from inverser.core.preview import render_layout, render_vlm_goal_pair  # noqa: E402
from inverser.metrics import score_endpoint  # noqa: E402
from inverser.physics import SimulationFailure, SnookerSimulator  # noqa: E402
from inverser.schemas import CueAction, Layout, PhysicsConfig  # noqa: E402
from inverser.study import public_physics  # noqa: E402

SEED = 42
CORPUS = Path("data/research/inverser-sft-tools-C2")  # anchors
TEMPLATE = Path("data/research/inverser-ood-dev/public/scenes.jsonl")  # a T5 task to copy (withheld parameters)
SYSTEM = TAG_CAUSAL_PROMPT + st.TAGS["t5"]
CARRY = False  # --carry: turn 3 starts from turn 2's estimate, which the student cannot see (the A4b leak, 12-01)
NOMINAL_E = PhysicsConfig().cushion_restitution
TURN1_SHARE = 0.4  # turn 1 is C2's all-tools trace: keep it on this share of scenes, keep every verified later turn
R = None


def sample_physics(rng: random.Random) -> tuple[float, float]:
    while True:
        k = math.exp(rng.uniform(math.log(0.35), math.log(3.0)))
        if not any(c / 1.15 <= k <= c * 1.15 for c in (0.5, 2.0)):
            return round(k, 3), round(rng.uniform(0.6, 1.0), 3)


def simulator(k: float, e: float) -> SnookerSimulator:
    c = PhysicsConfig()
    return SnookerSimulator(PhysicsConfig.model_validate(c.model_dump() | {
        "sliding_friction": c.sliding_friction * k, "rolling_friction": c.rolling_friction * k, "cushion_restitution": e}))


def _init():
    global R
    st._init()
    R = st.bt.R


def shot_of(label: dict, sim: SnookerSimulator) -> bt.Shot:
    """bt.Shot replays the witness with bt.SIM; use the scene's own table for that replay."""
    saved, bt.SIM = bt.SIM, sim
    try:
        s = bt.Shot(label)
    finally:
        bt.SIM = saved
    tips = [round(x, 2) for x in (s.action.tip_side, s.action.tip_vertical)]
    if math.hypot(*tips) > 0.5:
        tips = [math.trunc(x * 100) / 100 for x in (s.action.tip_side, s.action.tip_vertical)]
    s.plan_action = s.action.model_copy(update={"tip_side": tips[0], "tip_vertical": tips[1]})
    s.plan_squirt = s.squirt
    return s


def think_of(t: st.Trace) -> str:
    return "\n".join(f"{n}. {line}" for n, line in enumerate(t.lines, start=1))


def answer_of(action: CueAction, initial: Layout, sim: SnookerSimulator, table) -> str:
    """The shot with its own contact forecast, from the table the trace believes in."""
    try:
        forecast = forward_truth(initial, sim.replay(initial, action), sim.config, table)
    except (SimulationFailure, ValueError):
        forecast = None
    return format_goal_answer(action, forecast)


def joint_fit(t: st.Trace, replay, res: str, k0: float, e0: float | None):
    """Cushion shots: friction and restitution both move the balls, so fit them together. Probe each
    (friction x1.3; restitution -/+0.1), solve the 2x2 damped normal equations on every seen ball's miss
    (calc), then check the step: 3 more replays (4 in all). Returns [(worst miss, k, e)] tried, or None."""
    vec = lambda r: {m[0]: (float(m[1]), float(m[2])) for m in re.findall(r"(cue|ball \d+) \d+\.\dr \(([+-]\d+\.\d+), ([+-]\d+\.\d+)\)", r)}
    en = e0 if e0 is not None else NOMINAL_E
    kp = round(k0 * 1.3, 2)
    ep = round(en - 0.1 if en > 0.75 else en + 0.1, 2)
    a1, r1, w1 = replay(kp, e0)
    t.say(f"The shot used cushions, so fit friction and cushion restitution together. Probe friction {kp:.2f}: "
          f"<call>replay: {a1}</call>\n<result>{r1}</result>")
    a2, r2, w2 = replay(k0, ep)
    t.say(f"Probe restitution {ep:.2f}: <call>replay: {a2}</call>\n<result>{r2}</result>")
    b, pk, pe = vec(res), vec(r1), vec(r2)
    comps = [(nm, i) for nm in b if nm in pk and nm in pe for i in (0, 1)]
    if not comps:
        return [(w1, kp, e0), (w2, k0, ep)]
    dk, de = kp - k0, ep - en
    ops = [f"jk{j} = ({pk[nm][i]:.2f} - ({b[nm][i]:.2f}))/{dk:.3f}" for j, (nm, i) in enumerate(comps, 1)]
    ops += [f"je{j} = ({pe[nm][i]:.2f} - ({b[nm][i]:.2f}))/({de:.2f})" for j, (nm, i) in enumerate(comps, 1)]
    ev = {j: b[nm][i] for j, (nm, i) in enumerate(comps, 1)}
    js = range(1, len(comps) + 1)
    ops += [
        "a11 = " + " + ".join(f"jk{j}**2" for j in js) + " + 0.1",
        "a12 = " + " + ".join(f"jk{j}*je{j}" for j in js),
        "a22 = " + " + ".join(f"je{j}**2" for j in js) + " + 0.1",
        "g1 = -(" + " + ".join(f"jk{j}*({ev[j]:.2f})" for j in js) + ")",
        "g2 = -(" + " + ".join(f"je{j}*({ev[j]:.2f})" for j in js) + ")",
        "det = a11*a22 - a12**2",
        f"k = max({0.5 * k0:.3f}, min({2 * k0:.3f}, {k0:.2f} + (a22*g1 - a12*g2)/det))",
        f"e = max(0.5, min(1, {en:.2f} + max(-0.3, min(0.3, (a11*g2 - a12*g1)/det))))",
    ]
    src = "; ".join(ops)
    out = calc(src, {})
    t.say(f"Gauss-Newton on friction and restitution over the seen balls (misses in r; damping 0.1):\n"
          f"<call>calc: {src}</call>\n<result>{out}</result>")
    k1 = float(re.search(r"\bk = (-?[\d.]+)", out).group(1))
    e1 = float(re.search(r"\be = (-?[\d.]+)", out).group(1))
    a3, r3, w3 = replay(round(k1, 2), round(e1, 2))
    t.say(f"Check: <call>replay: {a3}</call>\n<result>{r3}</result>")
    return [(w1, kp, e0), (w2, k0, ep), (w3, round(k1, 2), round(e1, 2))]


def calibrate(t: st.Trace, history: list, seen_text: str, start_k: float, cushions: bool, start_e: float | None = None):
    """Calibration lines for the latest attempt, appended to `t`; returns (friction scale, restitution or None).
    history: [(action, seen)] per attempt, seen = locate's [(kind, x, y)] on that attempt's outcome."""
    n = len(history)
    t.say(f"Outcome {n}: <call>locate: outcome</call>\n<result>{seen_text}</result>")
    read = read_balls(re.findall(r"Read: ([^\n]*)", "\n".join(t.lines))[-1])
    action, seen = history[-1]

    def replay(k: float | None, e: float | None = None) -> tuple[str, str, float]:
        args = f"attempt = {n}" + ("" if k is None else f"; friction = {k:.2f}") + ("" if e is None else f"; restitution = {e:.2f}")
        res = st.SIGNED.replay(args, "\n".join(t.lines), history)
        return args, res, max((float(x) for x in re.findall(r" (\d+\.\d)r", res)), default=math.inf)

    def miss_of(name: str, res: str):
        m = re.search(re.escape(name) + r" \d+\.\dr \(([+-]\d+\.\d+), ([+-]\d+\.\d+)\)", res)
        return (float(m.group(1)), float(m.group(2))) if m else None

    args, res, worst = replay(None if start_k == 1.0 else start_k, start_e)
    t.say(f"Replay attempt {n} on {'standard physics' if start_k == 1.0 and start_e is None else 'my current table'}: "
          f"<call>replay: {args}</call>\n<result>{res}</result>")
    tried = [(worst, start_k, start_e)]
    try:  # where the replay put each ball, to pair it with the ball seen nearest (as replay does)
        ends = {b.ball_id.replace("_", " "): b.xy_m for b in
                st.SIGNED._sim(None if start_k == 1.0 else str(start_k), None if start_e is None else str(start_e))
                .replay(st.SIGNED._layout(read), action).goal.balls}
    except (SimulationFailure, ValueError):
        ends = {}
    travel = {}
    for name, (x0, y0) in read.items():
        end, miss = ends.get(name), miss_of(name, res)
        near = [c for c in seen if c[0] == ("cue" if name == "cue" else "red")]
        if end is not None and miss is not None and near:
            _, sx, sy = min(near, key=lambda c: math.dist(c[1:], end))
            travel[name] = (x0, y0, sx, sy, *miss)
    k, k_ratio = start_k, None
    if travel:
        name, (x0, y0, sx, sy, mx, my) = max(travel.items(), key=lambda kv: math.dist(kv[1][:2], kv[1][2:4]))
        if math.dist((x0, y0), (sx, sy)) > 4 * R:  # rolling distance goes as 1/friction
            src = (f"ds = hypot({fmt(sx)} + ({mx:.2f})*{R:.5f} - {fmt(x0)}, {fmt(sy)} + ({my:.2f})*{R:.5f} - {fmt(y0)}); "
                   f"dt = hypot({fmt(sx)} - {fmt(x0)}, {fmt(sy)} - {fmt(y0)}); k = {start_k:.2f}*ds/dt")
            out = calc(src, {})
            k = k_ratio = min(3.5, max(0.25, float(re.search(r"k = (-?[\d.]+)", out).group(1))))
            ratio_line = (f"{name} rolled dt; the replay rolled it ds. Rolling distance goes as 1/friction, so friction is "
                          f"about {start_k:.2f} x ds/dt:\n<call>calc: {src}</call>\n<result>{out}</result>")
    if cushions:  # cushions also change how far balls go: fit both
        fit = joint_fit(t, replay, res, start_k, start_e)
        if fit is not None:
            tried += fit
            best = min(tried, key=lambda x: x[0])
            if best[0] > 1.0:  # a second step: dev teacher 20.5% -> 30.8% within 3 attempts (12-01)
                args2, res2, _ = replay(best[1], best[2])
                t.say(f"Still over 1r; step again from the best point: <call>replay: {args2}</call>\n<result>{res2}</result>")
                tried += joint_fit(t, replay, res2, best[1], best[2]) or []
                best = min(tried, key=lambda x: x[0])
            t.say(f"Table: friction {best[1]:.2f} x standard, cushion restitution "
                  f"{best[2] if best[2] is not None else NOMINAL_E:.2f} (worst replay miss {best[0]}r); speeds scale by sqrt(friction).")
            return best[1], best[2]
    if k_ratio is not None:
        t.say(ratio_line)
        for _ in range(2):
            args, res, worst = replay(k, start_e)
            t.say(f"Check: <call>replay: {args}</call>\n<result>{res}</result>")
            tried.append((worst, k, start_e))
            miss = miss_of(name, res)
            if worst <= 1.0 or miss is None:
                break
            d_sim = math.dist((sx + miss[0] * R, sy + miss[1] * R), (x0, y0))
            k = min(3.5, max(0.25, k * d_sim / math.dist((sx, sy), (x0, y0))))
    best = min(tried, key=lambda x: x[0])
    if cushions and best[0] > 1.0:
        for guess in (0.7, 0.95):
            if len(tried) >= 4:
                break
            args, res, worst = replay(best[1], guess)
            t.say(f"The shot used cushions; try their restitution: <call>replay: {args}</call>\n<result>{res}</result>")
            tried.append((worst, best[1], guess))
        best = min(tried, key=lambda x: x[0])
    k, e = best[1], best[2]
    t.say(f"Table: friction {k:.2f} x standard" + (f", cushion restitution {e:.2f}" if e is not None else "")
          + f" (worst replay miss {best[0]}r); speeds scale by sqrt(friction).")
    return k, e


def episode(item):
    label, idx, out = item[:3]
    rng = random.Random(SEED * 1_000_003 + idx)
    k_true, e_true = item[3] if len(item) > 3 else sample_physics(rng)  # item[3]: fixed physics (--eval-dev)
    sim = simulator(k_true, e_true)
    table = public_physics(sim, withheld_parameters=WITHHELD).table
    initial, action = Layout.model_validate(label["initial"]), CueAction.model_validate(label["action"])
    try:
        replay = sim.replay(initial, action)
    except SimulationFailure:
        return None
    goal = replay.goal
    if any(b.xy_m is None for b in goal.balls) or score_endpoint(goal, initial, R).success:
        return None  # pots and shots that leave the table as it was are out of the closed forms
    scene = label["scene_id"] if len(item) > 3 else f"t5sft-{idx:06d}"
    rel = {"init": f"images/t5/{scene}-init.png", "goal": f"images/t5/{scene}-goal.png"}
    init_png, goal_png = render_vlm_goal_pair(initial.endpoint_view(), goal.endpoint_view(), table)
    for key, image in (("init", init_png), ("goal", goal_png)):
        (out / rel[key]).parent.mkdir(parents=True, exist_ok=True)
        image.save(out / rel[key])
    template = next(g for g in json.loads(TEMPLATE.open().readline())["goals"] if g["task_id"].startswith("T5_"))
    task = VLMGoalInput.model_validate(template | {"episode_id": scene, "initial_image": rel["init"], "goal_image": rel["goal"], "ball_count": len(initial.balls)})
    new = label | {"goal": goal.model_dump(mode="json")}
    try:
        s = shot_of(new, sim)
    except (AssertionError, Exception):
        return None
    if not st.locate_reads(s, (str(out / rel["init"]), str(out / rel["goal"]))):
        return None
    ep = GoalEpisode(task, initial, goal, sim)
    images = [str(out / rel["init"]), str(out / rel["goal"])]
    history, rows, stats = [], [], {"physics": (k_true, e_true), "turns": []}
    attempts, k, e = [], 1.0, None
    replies, plays = [], []  # plays: each later turn as the evaluation poses it (build_t5_rl.py)
    for turn in range(1, 4):
        if turn > 1:
            plays.append({"turn": turn, "prompt": t5_turn_prompt(task, history, with_outcome=True),
                          "images": [Path(p).relative_to(out).as_posix() for p in images], "replies": list(replies),
                          "attempts": [(a.model_dump(mode="json"), s) for a, s in attempts]})
        st.PREC = 4
        out_plan = st.plan(s, "calc")
        if out_plan is None:
            break
        t, plan_action, _ = out_plan
        physics = ""
        if turn > 1:
            located = t.lines[:3]  # Locate, Read, Goal
            rest = t.lines[3:]
            t.lines = located
            seen = attempts[-1][1]
            seen_text = "; ".join(f"{c} ({x:.4f}, {y:.4f})" for c, x, y in seen)
            cushions = bool(json.loads(history[-1])["cushions"])
            k, e = calibrate(t, attempts, seen_text, k if CARRY else 1.0, cushions, e if CARRY else None)
            stats.setdefault("fits", []).append({"turn": turn, "k": k, "e": e, "cushions": cushions})
            t.lines += rest
            v = plan_action.cue_speed_mps * math.sqrt(k)
            res = calc(f"stick = {fmt(plan_action.cue_speed_mps)}*sqrt({k:.2f})", {})
            t.say(f"Unknown table: speed x sqrt(friction): <call>calc: stick = {fmt(plan_action.cue_speed_mps)}*sqrt({k:.2f})</call>\n<result>{res}</result>")
            plan_action = plan_action.model_copy(update={"cue_speed_mps": min(3.0, float(fmt(v)))})
            physics = f"; friction = {k:.2f}" + ("" if e is None else f"; restitution = {e:.2f}")
        final = st.refine_gn(t, plan_action, physics)
        if final is None:
            break
        believed = simulator(k, e if e is not None else PhysicsConfig().cushion_restitution) if turn > 1 else st.SIM
        text = f"<think>\n{think_of(t)}\n</think>\n{answer_of(final, initial, believed, table)}"
        prompt = t5_turn_prompt(task, history, with_outcome=turn > 1)
        replays = []

        def capture(a: CueAction):
            replays.append(sim.replay(initial, a))
            return replays[-1]

        attempt = ep.step(text.split("</think>")[-1], replay_action=capture)
        replies.append(normalize_goal_reply(text.split("</think>")[-1]))
        stats["turns"].append(bool(attempt.success))
        if (turn == 1 and rng.random() < TURN1_SHARE) or (turn > 1 and attempt.success):
            rows.append({"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                         "completion": [{"role": "assistant", "content": text}], "image_paths": [Path(p).relative_to(out).as_posix() for p in images]})
        if ep.done or attempt.outcome is None:
            break
        feedback, latest = t5_feedback(ep, replays[-1] if replays else None)
        history.append(feedback)
        seen = [(kind, x, y) for kind, x, y in st.LOCATE.positions(render_layout(attempt.outcome, table)[0])]
        attempts.append((attempt.action, seen))
        fb = f"images/t5/{scene}-fb{turn}.png"
        with Image.open(out / rel["goal"]) as g:
            feedback_pair(g.copy(), latest).save(out / fb)
        images = [str(out / rel["init"]), str(out / fb)]
    return {"scene": scene, "rows": rows, "plays": plays, "task": task.model_dump(mode="json"), "initial": label["initial"],
            "goal": goal.model_dump(mode="json"), "goal_image": rel["goal"], **stats}


def eval_dev(args) -> None:
    """The teacher itself on the OOD dev set (friction x0.5 / restitution 0.65 and x2 / 0.97): success within
    1/2/3 attempts over all scenes, and how often the fitted friction points the wrong way, by regime and by
    whether the attempt it was fitted on hit a cushion."""
    regimes = {"slow_friction": (0.5, 0.65), "fast_friction": (2.0, 0.97)}
    labels = [json.loads(line) for line in open("data/research/inverser-ood-dev/private/labels.jsonl")]
    items = [(lab, i, args.out, regimes[lab["regime"]]) for i, lab in enumerate(labels)]
    with ProcessPoolExecutor(args.workers, initializer=_init) as pool:
        eps = list(pool.map(episode, items, chunksize=2))
    n = len(labels)
    done = [e for e in eps if e]
    by_attempt = [sum(any(e["turns"][: k + 1]) for e in done) / n for k in range(3)]
    wrong = {}
    for lab, e in zip(labels, eps):
        for f in (e or {}).get("fits", []):
            key = f"{lab['regime']}/{'cushions' if f['cushions'] else 'no cushions'}"
            right = f["k"] > 1 if lab["regime"] == "fast_friction" else f["k"] < 1
            w = wrong.setdefault(key, [0, 0])
            w[0] += not right
            w[1] += 1
    stats = {"carry": CARRY, "scenes": n, "run": len(done), "success_by_attempt": by_attempt,
             "wrong_direction": {k: f"{a}/{b} = {a / max(1, b):.2f}" for k, (a, b) in sorted(wrong.items())}}
    (args.out / "teacher_dev.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--scenes", type=int, default=6000)
    ap.add_argument("--anchors", type=float, default=0.3, help="share of C2 rows in the corpus")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--carry", action="store_true", help="turn 3 starts from turn 2's estimate (A4b ablation; hidden from the student)")
    ap.add_argument("--eval-dev", action="store_true", help="run the teacher on the 308 OOD dev scenes with their own physics; stats only")
    args = ap.parse_args()
    global CARRY
    CARRY = args.carry
    args.out.mkdir(parents=True)  # never overwrite a corpus
    if args.eval_dev:
        eval_dev(args)
        return
    with open("data/research/inverser/sft/private/labels.jsonl") as f:
        labels = [json.loads(line) for line in f]
    step = max(1, len(labels) // (2 * args.scenes))
    items = [(lab, i, args.out) for i, lab in enumerate(labels[::step][: 2 * args.scenes])]
    with ProcessPoolExecutor(args.workers, initializer=_init) as pool:
        episodes = [e for e in pool.map(episode, items, chunksize=8) if e][: args.scenes]
    rows = [r for e in episodes for r in e["rows"]]
    n_anchor = int(len(rows) * args.anchors / (1 - args.anchors))
    with (CORPUS / "sft.jsonl").open() as f:
        pool_rows = [json.loads(line) for n, line in enumerate(f) if n % 2]  # inverse rows only
    for r in random.Random(SEED).sample(pool_rows, n_anchor):
        for rel in r["image_paths"]:
            (args.out / rel).parent.mkdir(parents=True, exist_ok=True)
            if not (args.out / rel).exists():
                os.link(CORPUS / rel, args.out / rel)
        rows.append(r)
    random.Random(SEED).shuffle(rows)
    with (args.out / "sft.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    turns = [e["turns"] for e in episodes]
    summary = {
        "scenes": len(episodes),
        "t5_rows": len(rows) - n_anchor,
        "anchor_rows": n_anchor,
        "success_by_turn": [sum(len(t) > i and t[i] for t in turns) / max(1, len(turns)) for i in range(3)],
        "solved_within_3": sum(any(t) for t in turns) / max(1, len(turns)),
    }
    manifest = {
        "dataset": args.out.name,
        "schema_version": "inverser-sft-v2",
        "split": "train",
        "source": {"labels": "data/research/inverser/sft", "anchor": str(CORPUS), "template": str(TEMPLATE)},
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": SEED,
        "physics": "friction x logU[0.35, 3.0] minus 0.5 and 2.0 x/÷ 1.15; restitution U[0.6, 1.0]",
        "summary": summary,
        "sft_examples": {"total": len(rows)},
        "artifact_sha256": {"sft.jsonl": hashlib.sha256((args.out / "sft.jsonl").read_bytes()).hexdigest()},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
