"""Curling SFT corpus in InverseR's inverser-sft-v2 format, from the bench's SFT pool.

Per group: one forward row (T1-T3, no tools) and one T4 row, kept whether or not the teacher's answer
reaches the goal, as in C2 (--drop-failed keeps only those that do). T4 rows are C2-style teacher traces,
mode by scene-id hash: 'all' (70%: locate, Read:/Goal: lines, closed-form first guess with calc,
then rollout Gauss-Newton from the best tested delivery, answer = best tested) or 'none' (30%: the same
plan in text, answer = the first guess). Tool results come from curling_tools_eval's own functions and
InverseR's calc. The forecast tags of every answer come from simulating that answer on the true layout.
The manifest records teacher success on the true layout (the gate before SFT), a replay of every tool
call with the eval's tools (must be 0 mismatched) and generated-token lengths against the eval budgets.
On 30% of the 'all' groups a T5 episode follows (2/3 hidden ice, 1/3 standard; t5 tools), as InverseR's
inverser-sft-t5c: attempt 1 rows on 40% of episodes, later attempts only when they succeed on the true ice.

Usage: python -I build_curling_sft.py <bench_dir> <out_dir under InverseR/data> [--limit N] [--procs N]
"""
import argparse
import hashlib
import json
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
for _cand in (os.environ.get("INVERSER_SRC"), str(Path(__file__).resolve().parents[2] / "src"), str(Path.home() / "InverseR/src")):
    if _cand and Path(_cand).exists():
        sys.path.insert(0, _cand)
        break
import bench_score as B          # noqa: E402
import curlsim as cs             # noqa: E402
import curling_tools_eval as T   # noqa: E402
import build_bench as BB         # noqa: E402
import render                    # noqa: E402
from curling_eval import CAUSAL_PROMPT, observation, pair  # noqa: E402
from inverser.capo.skills import calc  # noqa: E402

SEED = 42
KEEP_FAILED = True             # T4 rows whose teacher answer misses are kept (C2); --drop-failed for success-only
BENCH = None
DIAG = {}
TOKENIZER = next((p for p in (os.environ.get("QWEN_MODEL"), str(Path.home() / "models/Qwen3.5-9B"))
                  if p and Path(p).exists()), os.environ.get("QWEN_MODEL", "Qwen/Qwen3.5-9B"))
CALL = re.compile(r"<call>(locate|calc|rollout|replay): (.*?)</call>\n<result>(.*?)</result>", re.S)
TEE = cs.TEE_Y


def mode_of(sid):
    return "all" if int(hashlib.sha256(f"{SEED}:{sid}".encode()).hexdigest()[:8], 16) % 10 < 7 else "none"


def fwd_mode_of(sid):
    return "fwd_calc" if int(hashlib.sha256(f"{SEED}:fwd:{sid}".encode()).hexdigest()[:8], 16) % 10 < 6 else "fwd_none"


def f3(v):
    return f"{v:.3f}"


def located(path):
    """[(team, x, y)] from the eval's locate tool on that render."""
    text = T.locate(path)
    return [(1 if t == "red" else 2, float(x), float(y)) for t, _, x, y in T.STONE.findall(text)
            if t] if not text.startswith("error") else [], text


def match(points, truth):
    """For each truth (team, x, y) the nearest same-team located point (or None)."""
    out, used = [], set()
    for team, x, y in truth:
        best = min(((np.hypot(px - x, py - y), i) for i, (pt, px, py) in enumerate(points)
                    if pt == team and i not in used), default=(None, None))
        if best[1] is None or best[0] > 2 * cs.R:
            out.append(None)
        else:
            used.add(best[1])
            out.append(points[best[1]][1:])
    return out


def answer(label, action, prm):
    """<answer> block: forecast from simulating the action on the true layout, then the action."""
    start = np.array([[0.0, 0.0]] + [[s["xy_m"][0], s["xy_m"][1] + TEE] for s in label["initial"]])
    angle = np.arctan2(TEE, action["aim_x_m"])
    final, _, _, first, _ = cs.simulate(start, action["speed_mps"], angle, cs.spin(action["turn"]), prm)
    moved = ~np.isfinite(final[1:, 0]) | (np.linalg.norm(np.nan_to_num(final[1:]) - start[1:], axis=1) > 0.001)
    n = len(label["initial"])
    cols = "none" if n == 0 else " | ".join(f"{k}:{'true' if m else 'false'}" for k, m in enumerate(moved, 1))
    return (f"<answer>\n<collisions>{cols}</collisions>\n<first_contact>{first if first > 0 else 'none'}</first_contact>\n"
            f"<speed_mps>{action['speed_mps']:.4f}</speed_mps>\n<aim_x_m>{action['aim_x_m']:.4f}</aim_x_m>\n"
            f"<turn>{action['turn']}</turn>\n</answer>")


def forward_row(scene, label, out):
    t, f, n = label["forward_truth"], scene["forward"], len(label["initial"])
    a = f["action"]
    fmode = fwd_mode_of(label["scene_id"])
    loc_line = None
    read_xy = [(s["xy_m"][0], s["xy_m"][1]) for s in label["initial"]]
    if fmode == "fwd_calc" and n > 0:
        pts, init_txt = located(BENCH / "public" / f["image"])
        matched = match(pts, [(s["team"], *s["xy_m"]) for s in label["initial"]])
        if any(p is None for p in matched):
            fmode = "fwd_none"
        else:
            read_xy = matched
            loc_line = f"Locate: <call>locate: initial</call>\n<result>{init_txt}</result>"
    prec = (lambda v: f"{v:.4f}") if fmode == "fwd_calc" else f3
    read = "; ".join(f"{'red' if s['team'] == 1 else 'yellow'} stone {k} ({prec(x)}, {prec(y)})"
                     for k, (s, (x, y)) in enumerate(zip(label["initial"], read_xy), 1)) or "no stones"
    s_turn = 1 if a["turn"] == "cw" else -1
    side = "right" if s_turn > 0 else "left"
    mem, steps = {}, ([] if loc_line is None else [loc_line]) + [f"Read: {read}."]

    def add_calc(head, src):
        res = calc(src, mem)
        assert not res.startswith("error"), (src, res)
        if fmode == "fwd_calc":
            steps.append(f"{head} <call>calc: {src}</call>\n<result>{res}</result>")
        else:
            steps.append(f"{head} {res}.")

    v_val, aim_val = float(a["speed_mps"]), float(a["aim_x_m"])
    add_calc(
        f"Free path ({a['turn']} curls {side}):",
        f"s = {s_turn}; v = {v_val:.4f}; aim = {aim_val:.4f}; l0 = hypot(aim, 38.405); ux = aim/l0; uy = 38.405/l0; "
        "d = max((v**2 - 0.4269)/0.1393, 0); L = 2.109 + 0.0647*(d - 38.405); "
        "yf = sqrt(max(d**2 - L**2, 0)); rx0 = yf*ux + s*L*uy; ry0 = yf*uy - s*L*ux - 38.405",
    )
    if n > 0:
        # Check clearance against the first touched stone (or nearest stone in play along the sheet).
        k_chk = int(t["first_contact"]) if t["first_contact"] else min(
            range(1, n + 1), key=lambda k: np.hypot(read_xy[k - 1][0] - mem["rx0"], read_xy[k - 1][1] - mem["ry0"])
        )
        sx, sy = read_xy[k_chk - 1]
        add_calc(
            f"Check stone {k_chk} clearance:",
            f"dk = hypot({prec(sx)}, 38.405 + ({prec(sy)})); Lk = 2.109 + 0.0647*(dk - 38.405); "
            f"yk = sqrt(max(dk**2 - Lk**2, 0)); xk = yk*ux + s*Lk*uy; ykp = yk*uy - s*Lk*ux - 38.405; "
            f"gap{k_chk} = hypot({prec(sx)} - xk, ({prec(sy)}) - ykp)/0.145",
        )
    if not any(t["collisions"]) and v_val >= 2.26:
        add_calc(
            "Glide after far hog line (1, 3, 5 s):",
            "vh = sqrt(max(1.0428*v**2 - 4.8387, 0.01)); trem = max(14.79*vh - 4.33, 0.1); "
            "dye = max(yf - 32.004, 0.01); u1 = max(1 - 1/trem, 0); u3 = max(1 - 3/trem, 0); u5 = max(1 - 5/trem, 0); "
            "y1 = (32.004 + dye*(1 - u1**2))*uy - 38.405; y3 = (32.004 + dye*(1 - u3**2))*uy - 38.405; "
            "y5 = (32.004 + dye*(1 - u5**2))*uy - 38.405",
        )
    moved = [k for k, m in enumerate(t["collisions"], 1) if m]
    rest = "; ".join(f"stone {k} " + ("out" if p is None else f"({f3(p[0])}, {f3(p[1])})") for k, p in enumerate(t["resting"]))
    steps += [
        f"Contacts & exits: first hit {t['first_contact'] or 'none'}; moved {', '.join(map(str, moved)) or 'none'}; exits {', '.join(t['exits']) or 'none'}.",
        f"Rest: {rest}.",
    ]
    think = "\n".join(f"{i}. {line}" for i, line in enumerate(steps, 1))
    row = lambda r: " | ".join(f"{k}: out" if p is None else f"{k}: {f3(p[0])}, {f3(p[1])}" for k, p in enumerate(r))  # noqa: E731
    cols = "none" if n == 0 else " | ".join(f"{k}:{'true' if m else 'false'}" for k, m in enumerate(t["collisions"], 1))
    ans = (f"<answer>\n<collisions>{cols}</collisions>\n<first_contact>{t['first_contact'] or 'none'}</first_contact>\n"
           f"<exits>{', '.join(t['exits']) or 'none'}</exits>\n"
           + "".join(f"<t{k}s>{row(r)}</t{k}s>\n" for k, r in enumerate(t["frames"], 1))
           + f"<resting>{row(t['resting'])}</resting>\n</answer>")
    sys_prompt = CAUSAL_PROMPT + (T.TAGS["fwd_calc"] if fmode == "fwd_calc" else "")
    return {"prompt": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f["prompt"]}],
            "completion": [{"role": "assistant", "content": f"<think>\n{think}\n</think>\n{ans}"}],
            "image_paths": [link(out, f["image"])]}


def link(out, rel):
    """Hard link a bench image into the corpus (the trainer rejects symlinks)."""
    dst = out / rel                                    # rel is already images/<family>/<file>
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(BENCH / "public" / rel, dst)
        except FileExistsError:
            pass
    return rel


def first_guess(label, goal_xy, read_xy, turn, needs_contact=True, prm=None, f=1.0, kc=1.0):
    """Closed-form delivery as calc source (draw to stone 0's goal, or hit the first stone the witness hits).
    goal_xy: Goal positions by stone (0 = delivered, k = INITIAL stone k; None = out). A struck stone that
    stays in play is sent along its Goal chord at the speed its travel needs; one that leaves play, barely
    moves, was knocked backward (its chord is not a first-hit direction) or goes on to hit a stone the Goal
    lists (a chain: "hit stone k into stone j") takes the witness's direction and speed. A stone the witness only grazes (< 1 cm) gives no hit plan: draw instead. prm: the ice the goal
    was made on (witness). f, kc: calibrated friction and curl factors; on scaled ice every distance in the
    standard-ice formulas becomes f times longer, the curl drift scales by k / f^2 and headings by k / f.
    Hits (fitted on FCV1, tmp-free; see README "Teacher and tools"): three passes of contact point -> heading at
    the contact -> cut -> impact speed -> delivery speed -> deflection of the struck stone off the line of
    centres (stone-stone friction) and its own curl; then the curl drift at the contact and the aim."""
    s = 1 if turn == "cw" else -1
    a = label["action"]
    start = np.array([[0.0, 0.0]] + [[st["xy_m"][0], st["xy_m"][1] + TEE] for st in label["initial"]])
    _, _, path, first, _ = cs.simulate(start, a["speed_mps"], a["angle_rad"], cs.spin(turn), prm or B.physics(label), every=10, cap=20000)
    sc = (f, kc) != (1.0, 1.0)
    fd, ice = ("f*", f"f = {f:.3f}; k = {kc:.3f}; ") if sc else ("", "")
    drift = (lambda e: f"k/f**2*({e})") if sc else (lambda e: e)  # noqa: E731
    gx, gy = goal_xy[0] or (0.0, 0.0)
    draw = ("draw", None, ice + f"gx = {gx:.4f}; gy = {gy:.4f}; s = {s}; d = hypot(gx, 38.405 + gy); v = sqrt(0.1393*{fd}d + 0.4269); "
            f"L = {drift(f'2.109 + 0.0647*({fd}d - 38.405)')}; aim = (gx - s*L)*38.405/(38.405 + gy)", None)
    if first <= 0 or read_xy[first - 1] is None or not needs_contact:
        return draw
    k = first
    sx, sy = read_xy[k - 1]
    moved = np.isfinite(path[:, k, 0]) & (np.linalg.norm(np.nan_to_num(path[:, k]) - start[k], axis=1) > 0.01)
    if not moved.any():
        return draw
    j = int(np.argmax(moved))                         # the witness's struck-stone direction and speed
    later = path[min(j + 5, len(path) - 1), k]
    if not np.isfinite(later[0]):
        later = path[j, k]
    u = later - path[j - 1, k]
    u = u / max(np.hypot(*u), 1e-9)
    speed_k = np.hypot(*(path[j + 1, k] - path[j, k])) / 0.01 if j + 1 < len(path) and np.isfinite(path[j + 1, k, 0]) else 1.0
    tx, ty = goal_xy[k] or (sx, sy)
    D = np.hypot(tx - sx, ty - sy)
    kf, kff = ("k/f*", "k/f**2*") if sc else ("", "")
    second, t2 = None, None                     # chain: the stone the struck stone hits next (witness), if the Goal lists it
    for m in range(1, len(start)):
        mv = ~np.isfinite(path[:, m, 0]) | (np.linalg.norm(np.nan_to_num(path[:, m]) - start[m], axis=1) > 0.01)
        if m == k or read_xy[m - 1] is None or not mv.any():
            continue
        t = int(np.argmax(mv))
        near = min((np.hypot(*(path[max(t - 1, 0), i] - path[max(t - 1, 0), m])), i) for i in range(len(start))
                   if i != m and np.isfinite(path[max(t - 1, 0), i, 0]))[1]
        listed = goal_xy[m] is None or np.hypot(goal_xy[m][0] - read_xy[m - 1][0], goal_xy[m][1] - read_xy[m - 1][1]) > 0.5 * cs.R
        if near == k and listed and (second is None or t < t2):
            second, t2 = m, t
    if second is not None:                      # chain: the Goal cannot show how the struck stone was sent; witness start
        head = f"sx = {sx:.4f}; sy = {sy:.4f}; ach = {np.degrees(np.arctan2(u[1], u[0])) % 360:.2f}; V = {speed_k:.2f}; "
        bend = ""
    elif D > 0.5 * cs.R and (tx - sx) * sx + (ty - sy) * (TEE + sy) > 0.2 * D * np.hypot(sx, TEE + sy):   # listed in Goal: chord
        head = (f"sx = {sx:.4f}; sy = {sy:.4f}; tx = {tx:.4f}; ty = {ty:.4f}; D = hypot(tx - sx, ty - sy); ach = heading(tx - sx, ty - sy); "
                f"V = sqrt(0.0639*{fd}D + 0.1659*({fd}D)**0.7915); ")
        bend = f" + {kf}1.2694*sqrt({fd}D)*dev/max(abs(dev), 0.000001)"    # the struck stone curls off its start line
    else:
        head = f"sx = {sx:.4f}; sy = {sy:.4f}; ach = {np.degrees(np.arctan2(u[1], u[0])) % 360:.2f}; V = {speed_k:.2f}; "
        bend = ""
    step = (f"gx = sx - 0.29*cosd(hn); gy = sy - 0.29*sind(hn); r = hypot(gx, 38.405 + gy); hc = heading(gx, 38.405 + gy); "
            f"cut = wrap(hn - hc + s*hoff); vi = min(max(V/max(cosd(cut), 0.1), 0.05), 3.4); "
            f"u = {fd}r + 7.84527*vi**2 - 3.78192*vi + 3.04245*vi**0.2; v = min(sqrt(0.140344*u - 0.000027*u*u + 0.199455), 4); "
            f"hoff = {kf}(21.4502 + 3.4615*(v - 2.5) - 0.0323*({fd}r - 38) - 15.6533*vi**0.2 - 1.7334*vi); "
            f"t = min(max(-0.1389*sind(cut)/cosd(cut) - 0.0267*s/vi, -0.179), 0.179); dev = wrap(heading(1, t)); hn = ach{bend} - dev")
    return ("hit", first, ice + head + f"s = {s}; hn = ach; hoff = 0; " + "; ".join([step] * 3) +
            f"; L = {kff}(3.10126 + 0.48*(v - 2.5) - 0.80548*(v - 2.5)**2 + 0.0447*({fd}r - 38) + 0.00882*(v - 2.5)*({fd}r - 38) "
            f"+ 10.57258*vi + 1.21159*vi**2 - 11.18802*vi**1.2 - 2.10676*vi**0.2); h0 = hc + s*57.2958*L/r; "
            f"aim = 38.405*cosd(h0)/sind(h0)", second)


def misses(result):
    """{stone: (dx, dy) in radii, or None for 'left play' / 'stays in play' / 'not seen'} from a numbered
    rollout or replay result."""
    out = {}
    for k, dx, dy, tail in re.findall(r"stone (\d+) (?:[\d.]+r \(([+-][\d.]+), ([+-][\d.]+)\)|(out ok|left play|stays in play|not seen))",
                                       result.split("miss: ", 1)[-1]):
        out[int(k)] = (0.0, 0.0) if tail == "out ok" else (None if tail else (float(dx), float(dy)))
    return out


def worst(m):
    return max((np.inf if v is None else np.hypot(*v)) for v in m.values()) if m else np.inf


TASK_ID = {"T4": "T4_visual_inverse", "T5": "T5_interactive_adaptation", "T5H": "T5_hidden_ice"}


def goal_row(scene, label, out, mode, task="T4", history=()):
    """One goal attempt as an SFT row: T4, or attempt len(history) + 1 of a T5 / T5H episode (t5 tools).
    history: earlier attempts, dicts with action, obs (observation line), pair / outcome (corpus images:
    GOAL | OUTCOME and the clean outcome render) and seen (locate on that outcome). Later attempts read the
    outcome and calibrate friction and curl by replaying the last attempt. On scaled ice they plan afresh
    on it; on standard ice they carry on from the last delivery (the replay says what it was).
    Returns row, status (ok / miss on the true ice), DIAG, action, attempt result."""
    DIAG.clear()
    g = next(x for x in scene["goals"] if x["task_id"] == TASK_ID[task])
    prm, true_prm = B.physics(label), B.physics(label, task == "T5H")    # tools assume the standard ice
    turn = label["action"]["turn"]
    teams = [s["team"] for s in label["initial"]]
    init_pts, init_txt = located(BENCH / "public" / g["initial_image"])
    goal_pts, goal_txt = located(BENCH / "public" / g["goal_image"])
    truth_init = [(s["team"], *s["xy_m"]) for s in label["initial"]]
    read_xy = match(init_pts, truth_init) if mode == "all" else [(x, y) for _, x, y in truth_init]
    goal_layout = label["hidden"]["goal"] if task == "T5H" else label["goal"]   # delivered, then INITIAL 1..n
    truth_goal = [(s["team"], *s["xy_m"]) if s["xy_m"] else None for s in goal_layout]
    pts = match(goal_pts, [t for t in truth_goal if t]) if mode == "all" else [t[1:] for t in truth_goal if t]
    it = iter(pts)
    goal_xy = [next(it) if t else None for t in truth_goal]
    if any(r is None for r in read_xy) or (truth_goal[0] and goal_xy[0] is None):
        return None, "locate_mismatch", {}, None, {}
    prec = (lambda v: f"{v:.4f}") if mode == "all" else f3
    read = "; ".join(f"{'red' if s['team'] == 1 else 'yellow'} stone {k} ({prec(x)}, {prec(y)})"
                     for k, (s, (x, y)) in enumerate(zip(label["initial"], read_xy), 1)) or "no stones"
    goal_parts = []
    for k, (s, xy) in enumerate(zip(goal_layout, goal_xy)):
        if s["xy_m"] is None:
            goal_parts.append(f"stone {k} out")
        elif k == 0 or np.hypot(xy[0] - read_xy[k - 1][0], xy[1] - read_xy[k - 1][1]) > 0.5 * cs.R:
            goal_parts.append(f"{'red' if s['team'] == 1 else 'yellow'} stone {k} ({prec(xy[0])}, {prec(xy[1])})")
    needs_contact = any(int(k) != 0 for k in re.findall(r"stone (\d+)", "; ".join(goal_parts)))
    lines = []
    if mode == "all":
        lines.append(f"1. Locate: <call>locate: initial</call>\n<result>{init_txt}</result>\n<call>locate: goal</call>\n<result>{goal_txt}</result>"
                     + (f"\n<call>locate: outcome</call>\n<result>{history[-1]['seen']}</result>" if history else ""))
    lines += [f"{len(lines) + 1}. Read: {read}.", f"{len(lines) + 2}. Goal: {'; '.join(goal_parts)}; others stay."]
    memory, f, kc = {}, 1.0, 1.0
    if history:                                          # calibrate the ice on the latest attempt
        head = trace = "\n".join(lines)
        n = len(history)
        attempts = [(h["action"], T.seen_of(h["seen"])) for h in history]

        def rep(f_, k_):
            nonlocal trace
            src_ = f"attempt = {n}; friction = {f_:.3f}; curl = {k_:.3f}"
            trace += f"\n<call>replay: {src_}</call>"
            r = T.replay(src_, trace, attempts, prm, teams)
            trace += f"\n<result>{r}</result>"
            return misses(r)

        trace += f"\n{len(lines) + 1}. Ice: replay attempt {n} on standard ice."
        m1, cal = rep(1, 1), "match"
        if worst(m1) > 0.5:
            cal = "no residual"
            trace += "\nIt misses the outcome: probe friction +0.05 and curl +0.05."
            mf, mk = rep(1.05, 1), rep(1, 1.05)
            keys = [j for j in sorted(m1) if all(m.get(j) is not None for m in (m1, mf, mk))]
            key = 0 if 0 in keys else max(keys, key=lambda j: np.hypot(*m1[j])) if keys else None
            if key is not None:
                r0, rf, rk = m1[key], mf[key], mk[key]
                csrc = (f"fx = {(rf[0] - r0[0]) / 0.05:.4f}; fy = {(rf[1] - r0[1]) / 0.05:.4f}; kx = {(rk[0] - r0[0]) / 0.05:.4f}; "
                        f"ky = {(rk[1] - r0[1]) / 0.05:.4f}; rx = {r0[0]:.4f}; ry = {r0[1]:.4f}; det = fx*ky - kx*fy; "
                        "f = min(max(1 - (ky*rx - kx*ry)/det, 0.6), 1.6); k = min(max(1 - (fx*ry - fy*rx)/det, 0.6), 1.6)")
                trial = {}
                calc(csrc, trial)
                if "f" in trial and "k" in trial:
                    trace += f"\nSolve stone {key}'s miss for the ice: <call>calc: {csrc}</call>\n<result>{calc(csrc, memory)}</result>"
                    mc, cal = rep(memory["f"], memory["k"]), "worse"
                    if worst(mc) < worst(m1):
                        f, kc, cal = round(memory["f"], 3), round(memory["k"], 3), "solved"
        trace += f"\nIce: friction = {f:.3f}; curl = {kc:.3f}."
        lines.append(trace[len(head) + 1:])
        DIAG.update(ice=(f, kc), true_ice=true_prm[:2], cal=cal)
    kind, target, src, second = first_guess(label, goal_xy, read_xy, turn, needs_contact, true_prm, f, kc)
    plan = f"turn {turn}; " + (f"hit stone {target} into stone {second}" if second else f"hit stone {target} along its Goal path"
                               if kind == "hit" else "draw stone 0 to its Goal")
    resume = bool(history) and (f, kc) == (1.0, 1.0)   # standard ice: carry on from the last delivery, not from scratch
    if resume:
        prev = history[-1]["action"]
        v, aim = prev["speed_mps"], prev["aim_x_m"]
        lines.append(f"{len(lines) + 1}. Plan: {plan}; start from attempt {len(history)}'s delivery "
                     f"(speed = {v:.4f}; aim_x = {aim:.4f}) and correct it.")
    else:
        lines.append(f"{len(lines) + 1}. Plan: {plan}.")
        res = calc(src, memory)
        v, aim = memory["v"], memory["aim"]
    if mode == "none":
        lines.append(f"{len(lines) + 1}. First guess: {src.replace('; ', ', ')} -> v = {v:.4f}, aim = {aim:.4f}.")
        best = (v, aim)
    else:
        if not resume:
            lines.append(f"{len(lines) + 1}. First guess: <call>calc: {src}</call>\n<result>{res}</result>")
        trace = "\n".join(lines)
        tried = []
        ice = f"; friction = {f:.3f}; curl = {kc:.3f}" if (f, kc) != (1.0, 1.0) else ""

        def key_of(m):
            """Residual stone for Gauss-Newton: the worst finite miss (success needs every stone within 1r)."""
            finite = {k: np.hypot(*v) for k, v in m.items() if v is not None}
            return max(finite, key=finite.get) if finite else None

        def roll(v_, a_):
            nonlocal trace
            src_ = f"speed = {v_:.4f}; aim_x = {a_:.4f}; turn = {turn}{ice}"
            trace += f"\n<call>rollout: {src_}</call>"
            r = T.rollout(src_, trace, prm, teams)
            trace += f"\n<result>{r}</result>"
            m = misses(r)
            tried.append((worst(m), v_, a_, m))
            return m

        trace += f"\n{len(lines) + 1}. Check:"
        m0 = roll(v, aim)
        dv, da0 = (0.01, 0.02) if kind == "draw" else (0.004, 0.01) if v < 2.6 else (0.03, 0.01)   # draw-weight taps: 1r ~ 0.2% speed
        dv = -dv if v + dv > 4 else dv                                  # speeds stay within the 4 m/s cap
        if worst(m0) > 0.5:
            trace += f"\nProbe aim +{da0} and speed {dv:+g}:"
            mf, ma, ms = m0, roll(v, aim + da0), roll(v + dv, aim)   # Jacobian from these probes, kept fixed
            lam, ta, tv = 0.0, 0.3, 0.1        # damping and step limits (aim m, speed m/s); damping starts after a worse step
            keys, last = None, None            # residual stones (fixed at the first step); base of the last step
            for _ in range(3):
                bw, bv, ba, bm = min(tried, key=lambda x: x[0])               # always step from the best tested
                head = ""
                if keys is None:                     # slopes from the probes
                    ok3 = lambda k: k is not None and all(m.get(k) is not None for m in (bm, mf, ma, ms))  # noqa: E731
                    keys = ([k for k in ([second, target, 0] if second else [target, 0] if kind == "hit" else [0]) if ok3(k)]
                            or [k for k in [key_of(bm)] if ok3(k)])
                    head = "".join(f"a{axis}{i} = {(ma[k][c] - mf[k][c]) / da0:.4f}; s{axis}{i} = {(ms[k][c] - mf[k][c]) / dv:.4f}; "
                                   for i, k in enumerate(keys) for c, axis in enumerate("xy"))
                elif all(m0.get(k) is not None for k in keys):
                    # secant (Broyden) update of the slopes along the last step
                    usrc = (f"da = aim - {last[1]:.4f}; ds = v - {last[0]:.4f}; n = (da/{da0:g})**2 + (ds/{dv:g})**2; " + "; ".join(
                        f"e{axis}{i} = {m0[k][c]:.4f} - r{axis}{i} - (a{axis}{i}*da + s{axis}{i}*ds); "
                        f"a{axis}{i} = a{axis}{i} + e{axis}{i}*da/{da0 ** 2:g}/n; s{axis}{i} = s{axis}{i} + e{axis}{i}*ds/{dv ** 2:g}/n"
                        for i, k in enumerate(keys) for c, axis in enumerate("xy")))
                    trace += f"\nUpdate the slopes along that step: <call>calc: {usrc}</call>\n<result>{calc(usrc, memory)}</result>"
                if not keys or len(tried) >= 6 or any(bm.get(k) is None for k in keys):
                    break
                names = [f"{axis}{i}" for i in range(len(keys)) for axis in "xy"]
                a11 = " + ".join(f"a{n}*a{n}" for n in names)
                a12 = " + ".join(f"a{n}*s{n}" for n in names)
                a22 = " + ".join(f"s{n}*s{n}" for n in names)
                b1 = " + ".join(f"a{n}*r{n}" for n in names)
                b2 = " + ".join(f"s{n}*r{n}" for n in names)
                csrc = (head + "; ".join(f"r{axis}{i} = {bm[k][c]:.4f}" for i, k in enumerate(keys) for c, axis in enumerate("xy"))
                        + f"; lam = {lam:g}; p = ({a11})*(1 + lam); q = {a12}; w = ({a22})*(1 + lam); "
                        f"b1 = {b1}; b2 = {b2}; det = p*w - q*q; da = -(w*b1 - q*b2)/det; ds = -(p*b2 - q*b1)/det; "
                        f"aim = {ba:.4f} + min(max(da, -{ta:g}), {ta:g}); v = min({bv:.4f} + min(max(ds, -{tv:g}), {tv:g}), 4)")
                trial = dict(memory)
                calc(csrc, trial)
                if not np.isfinite(trial.get("da", np.nan)) or abs(trial["det"]) < 1e-9:
                    break
                if trial["aim"] == float(f"{ba:.4f}") and trial["v"] == float(f"{bv:.4f}"):
                    break                                   # a zero step: the same delivery again teaches nothing
                trace += f"\nGauss-Newton step from the best so far: <call>calc: {csrc}</call>\n<result>{calc(csrc, memory)}</result>"
                v, aim, last = memory["v"], memory["aim"], (bv, ba)
                m0 = roll(v, aim)
                if worst(m0) <= 0.5 or len(tried) >= 6:
                    break
                if worst(m0) >= bw:
                    lam, ta, tv = 4 * lam + 0.1, ta / 2, tv / 2
                    trace += "\nNot better: more damping, half the step limits."
        w, bv, ba, _ = min(tried, key=lambda x: x[0])
        DIAG.update(kind=kind, first_worst=float(tried[0][0]), best_worst=float(w), rollouts=len(tried))
        best = (bv, ba)
        trace += f"\nBest tested (worst miss {'out' if not np.isfinite(w) else f'{w:.1f}r'}): speed = {bv:.4f}; aim_x = {ba:.4f}."
        lines = [trace]
    action = {"speed_mps": float(round(best[0], 4)), "aim_x_m": float(round(best[1], 4)), "turn": turn}
    res = B.attempt(label, f"<speed_mps>{action['speed_mps']}</speed_mps><aim_x_m>{action['aim_x_m']}</aim_x_m><turn>{turn}</turn>",
                    true_prm, goal_layout)
    think = "\n".join(lines)
    system = CAUSAL_PROMPT + T.TAGS["t5" if task != "T4" else mode]
    user = g["prompt"] + ("\nAttempt observations in order:\n" + "\n".join(h["obs"] for h in history) +
                          "\nImages: INITIAL; GOAL (left) and the latest outcome (right)." if history else
                          "\nThe images in order are INITIAL and GOAL.")
    return ({"prompt": [{"role": "system", "content": system}, {"role": "user", "content": user}],
             "completion": [{"role": "assistant", "content": f"<think>\n{think}\n</think>\n{answer(label, action, true_prm)}"}],
             "image_paths": [link(out, g["initial_image"]), history[-1]["pair"] if history else link(out, g["goal_image"])]},
            "ok" if res["success"] else "miss", DIAG, action, res)


def t5_episode(scene, label, out, task):
    """A T5 / T5H episode with the t5 tools until success or 3 attempts. Rows: attempt 1 on 40% of episodes
    (it plans on standard ice, as T4), every later attempt that succeeds on the true ice. Each later
    attempt's GOAL | OUTCOME image and clean outcome render go to images/t5/; states hold what replay and
    locate: outcome need to re-check the row."""
    sid, rows, states, history, status = label["scene_id"], [], [], [], []
    g = next(x for x in scene["goals"] if x["task_id"] == TASK_ID[task])
    for k in range(1, 4):
        row, st, _, action, res = goal_row(scene, label, out, "all", task, history)
        status.append(st)
        if st == "ok" and (k > 1 or int(hashlib.sha256(f"{SEED}:t5-first:{sid}".encode()).hexdigest()[:8], 16) % 10 < 4):
            rows.append(row)
            if k > 1:
                rows.append(json.loads(json.dumps(row)))     # 3x weight on calibrated turn 2-3 rows (~15% T5 share)
                rows.append(json.loads(json.dumps(row)))
            if history:
                states.append({"pair": history[-1]["pair"], "outcome": history[-1]["outcome"], "goal": link(out, g["goal_image"]),
                               "attempts": [[h["action"], h["seen"]] for h in history]})
        if st != "miss" or res.get("outcome") is None or k == 3:
            break
        stem = f"images/t5/{sid}-{task.lower()}-a{k}"
        (out / "images" / "t5").mkdir(parents=True, exist_ok=True)
        render.render(BB.local_labels(res["outcome"]), out / f"{stem}-outcome.png", "OUTCOME of your last delivery | numbers are local")
        (out / f"{stem}.png").write_bytes(pair(BENCH / "public" / g["goal_image"], out / f"{stem}-outcome.png"))
        history.append({"action": action, "obs": observation(k, res), "pair": f"{stem}.png", "outcome": f"{stem}-outcome.png",
                        "seen": T.locate(out / f"{stem}-outcome.png")})
    return rows, states, status


def work(args):
    scene, label, out = args
    rows, states = [forward_row(scene, label, out)], []
    sid = label["scene_id"]
    mode = mode_of(sid)
    try:
        r, status, diag, _, _ = goal_row(scene, label, out, mode)
    except Exception as e:  # recorded, never silent
        r, status, diag = None, f"error: {type(e).__name__}", {}
    if r and (status == "ok" or KEEP_FAILED):
        rows.append(r)
    stats = {"mode": mode, "status": status, "family": label["family"], "scene_id": sid, **diag}
    h = int(hashlib.sha256(f"{SEED}:t5:{sid}".encode()).hexdigest()[:8], 16) % 3
    if mode == "all":                                    # T5 episodes on all 'all' groups: 2/3 hidden ice, 1/3 standard
        task = "T5H" if h < 2 else "T5"
        try:
            t5, states, t5_status = t5_episode(scene, label, out, task)
        except Exception as e:
            t5, t5_status = [], [f"error: {type(e).__name__}"]
        rows += t5
        stats.update(t5_task=task, t5_status=t5_status, t5_rows=len(t5))
    return rows, stats, states


def sid_of_img(rel):
    name = Path(rel).name
    return name.rsplit("-init", 1)[0] if "-init" in name else name.rsplit("-fwd", 1)[0]


def replay(args):
    """(calls, mismatches) per tool when one row's calls are rerun through the eval's own dispatch
    (curling_tools_eval.tool_result: same tools, error texts and call / rollout / replay budgets), plus
    answer = best tested."""
    row, teams, out, prm, state = args                 # state: a later T5 attempt's goal / outcome images and attempts
    content = row["completion"][0]["content"]
    think = content.split("</think>")[0][len("<think>\n"):]
    is_fwd = len(row["image_paths"]) == 1
    mode = "fwd_calc" if is_fwd else ("t5" if row["prompt"][0]["content"].endswith(T.TAGS["t5"]) else "all")
    located_paths = ([out / row["image_paths"][0]] if is_fwd
                     else [out / row["image_paths"][0], out / (state["goal"] if state else row["image_paths"][1])])
    j = dict(gen="", lab={"initial": [{"team": t} for t in teams]}, calls=0, rollouts=0, replays=0, errors=0, memory={},
             located=located_paths,
             outcome=state and T.locate(out / state["outcome"]),
             attempts=[(a, T.seen_of(seen)) for a, seen in state["attempts"]] if state else [])
    n, bad = {}, {}
    for m in CALL.finditer(think):
        t, _, want = m.groups()
        j["gen"] = think[: m.end(2) + len("</call>")]
        got = T.tool_result(j, mode, prm)
        n[t], bad[t] = n.get(t, 0) + 1, bad.get(t, 0) + (got != want)
    best = re.findall(r"Best tested [^:]*: speed = ([\d.]+); aim_x = (-?[\d.]+)\.", think)
    if best:
        ans = tuple(re.search(rf"<{k}>(.*?)</{k}>", content.split("</think>")[-1]).group(1) for k in ("speed_mps", "aim_x_m"))
        n["answer"], bad["answer"] = 1, int(ans != best[-1])
    return n, bad


def kind_of(row):
    system = row["prompt"][0]["content"]
    if len(row["image_paths"]) == 1:
        return "fwd_calc" if "Tools:" in system else "fwd_none"
    return "t5" if system.endswith(T.TAGS["t5"]) else ("t4_all" if "Tools:" in system else "t4_none")


def lengths(rows):
    """Generated tokens (think without tool results; answer) and full context per row kind, against the eval budgets."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    budget = {"fwd_calc": 1536, "fwd_none": 1024, "t4_all": 5120, "t4_none": 2048, "t5": 5120}
    out = {}
    for kind in budget:
        rs = [r for r in rows if kind == kind_of(r)]
        if not rs:
            continue
        think = [len(tok(re.sub(r"<result>.*?</result>", "", r["completion"][0]["content"].split("</think>")[0], flags=re.S))["input_ids"])
                 for r in rs]
        ans = [len(tok(r["completion"][0]["content"].split("</think>")[-1])["input_ids"]) for r in rs]
        ctx = [len(tok(r["prompt"][0]["content"] + r["prompt"][1]["content"] + r["completion"][0]["content"])["input_ids"])
               + T.IMAGE_TOKENS * len(r["image_paths"]) for r in rs]
        out[kind] = {"rows": len(rs), "think_p50": int(np.median(think)), "think_p99": int(np.percentile(think, 99)),
                     "think_max": max(think), "think_budget": budget[kind], "over_budget": sum(t > budget[kind] for t in think),
                     "answer_max": max(ans), "context_max": max(ctx), "context_limit": T.CONTEXT}
    return out


def _init(bench):
    global BENCH
    BENCH = bench


def _init_all(bench, keep_failed):
    global BENCH, KEEP_FAILED
    BENCH, KEEP_FAILED = bench, keep_failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--drop-failed", action="store_true", help="keep only T4 rows whose teacher answer reaches the goal")
    a = ap.parse_args()
    global KEEP_FAILED
    KEEP_FAILED = not a.drop_failed
    root = a.bench / "train"
    scenes = [json.loads(x) for x in (root / "public" / "scenes.jsonl").read_text().splitlines()]
    labels = [json.loads(x) for x in (root / "private" / "labels.jsonl").read_text().splitlines()]
    pairs = [(s, lab) for s, lab in zip(scenes, labels) if lab["pool"] == "sft"]
    if a.limit:
        pairs = [pairs[i] for i in np.random.default_rng(SEED).permutation(len(pairs))[: a.limit]]
    a.out.mkdir(parents=True, exist_ok=True)
    _init(root)
    with Pool(a.procs, initializer=_init_all, initargs=(root, KEEP_FAILED)) as pool:
        res = pool.map(work, [(s, lab, a.out) for s, lab in pairs], chunksize=8)
    rows = [r for rs, _, _ in res for r in rs]
    stats = [st for _, st, _ in res]
    states = {st["pair"]: st for _, _, sts in res for st in sts}
    (a.out / "t5_state.jsonl").write_text("".join(json.dumps(st) + "\n" for st in states.values()))
    (a.out / "sft.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    teams = {lab["scene_id"]: [s["team"] for s in lab["initial"]] for _, lab in pairs}
    tool_rows = [r for r in rows if "<call>" in r["completion"][0]["content"]]
    with Pool(a.procs) as pool:
        checked = pool.map(replay, [(r, teams[sid_of_img(r["image_paths"][0])], a.out, B.physics(pairs[0][1]),
                                     states.get(r["image_paths"][1]) if len(r["image_paths"]) > 1 else None) for r in tool_rows], chunksize=8)
    tools = sorted({t for n, _ in checked for t in n})
    checks = {"replay": {t: f"{sum(b.get(t, 0) for _, b in checked)}/{sum(n.get(t, 0) for n, _ in checked)} mismatched" for t in tools},
              "tokens": lengths(rows)}
    teacher = {}
    for mode in ("all", "none"):
        ss = [st for st in stats if st["mode"] == mode]
        teacher[mode] = {"rows": len(ss), "success": round(float(np.mean([st["status"] == "ok" for st in ss] or [0])), 4),
                         "contact_success": round(float(np.mean([st["status"] == "ok" for st in ss if st["family"] == "contact"] or [0])), 4),
                         "dropped": {k: sum(st["status"] == k for st in ss) for k in sorted({st["status"] for st in ss}) if k not in ("ok", "miss")}}
    for task in ("T5H", "T5"):
        ss = [st for st in stats if st.get("t5_task") == task]
        teacher[task] = {"episodes": len(ss), "rows": sum(st["t5_rows"] for st in ss),
                         "pass@1/2/3": [round(float(np.mean([any(x == "ok" for x in st["t5_status"][:k]) for st in ss] or [0])), 4)
                                        for k in (1, 2, 3)]}
    kinds = [kind_of(r) for r in rows]
    manifest = {"dataset": a.out.name, "schema_version": "inverser-sft-v2", "split": "train", "seed": SEED,
                "source": str(a.bench), "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "sft_examples": {"total": len(rows), **{k: kinds.count(k) for k in ("fwd_calc", "fwd_none", "t4_all", "t4_none", "t5")}},
                "teacher": teacher, "checks": checks,
                "artifact_sha256": {name: hashlib.sha256((a.out / name).read_bytes()).hexdigest() for name in ("sft.jsonl", "t5_state.jsonl")}}
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (a.out / "teacher_stats.jsonl").write_text("".join(json.dumps(st) + "\n" for st in stats))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
