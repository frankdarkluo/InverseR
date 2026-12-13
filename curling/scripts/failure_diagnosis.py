"""Failure diagnosis of curling runs in three categories:

1. Reading / coordinate frame: forward-task resting error of stones that never move (pure reading),
   mirrored or out-of-sheet coordinates, and (tool traces) the model's own Read: line against truth.
2. Physical priors (T4, first attempt): speed too low to pass the far hog line, speed error, turn
   (spin direction) accuracy, curl compensation = (aim - straight-line aim) / (reference aim - same),
   and action-component oracles: success after swapping in the reference turn, speed or aim.
3. Using feedback: tool traces (rollouts, repeated identical rollouts, tool errors by type, first ->
   best rollout miss, answer = best tested, call budget used up) and T5 attempts (error to goal going
   down from one attempt to the next, pass@1/2/3).

Usage: python -I failure_diagnosis.py <bench_dir> <split> name=run.jsonl [...]
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_score as B   # noqa: E402
import curlsim as cs      # noqa: E402

HOG_REACH = 2.21          # m/s at the hack: slower deliveries stop short of the far hog line (FCV1, curl 1)
HALF, Y_LO, Y_HI = cs.HALF_W, cs.HOG_Y - cs.TEE_Y - 0.3, cs.BACK_Y - cs.TEE_Y + 0.6


def med(a, nd=3):
    return round(float(np.median(a)), nd) if len(a) else None


def share(a, nd=3):
    return round(float(np.mean(a)), nd) if len(a) else None


def action_of(text):
    tail = text.split("</think>")[-1]
    g = {k: re.search(rf"<{k}>\s*([^<]+?)\s*</{k}>", tail) for k in ("speed_mps", "aim_x_m", "turn")}
    try:
        return {"speed_mps": float(g["speed_mps"].group(1)), "aim_x_m": float(g["aim_x_m"].group(1)),
                "turn": g["turn"].group(1).strip().lower()}
    except (AttributeError, ValueError):
        return None


def success(label, action):
    if action["turn"] not in ("cw", "ccw") or not (0 < action["speed_mps"] <= 4 and -4 <= action["aim_x_m"] <= 4):
        return False
    return B.match_error(B.replay(label, action, B.physics(label))[0], label["goal"]) <= cs.R


def straight_aim(label):
    """Aim that points the delivery straight at its target: the first stone the reference hits, else stone 0's goal."""
    a = label["action"]
    start = np.array([[0.0, 0.0]] + [[s["xy_m"][0], s["xy_m"][1] + cs.TEE_Y] for s in label["initial"]])
    first = cs.simulate(start, a["speed_mps"], a["angle_rad"], cs.spin(a["turn"]), B.physics(label))[3]
    tx, ty = (label["initial"][first - 1]["xy_m"] if first > 0 else (label["goal"][0]["xy_m"] or (0.0, 0.0)))
    return tx * cs.TEE_Y / (cs.TEE_Y + ty)


def reading(rows, labels):
    """Forward rows: error on stones that never move, mirrored x, positions off the sheet."""
    still, mirrored, off, total = [], 0, 0, 0
    for r in rows:
        lab = labels[r["scene_id"]]
        p = B.parse_forward(r.get("text", ""), len(lab["initial"]))
        if not p:
            continue
        for k, (pp, tt) in enumerate(zip(p["resting"], lab["forward_truth"]["resting"])):
            if k == 0 or tt is None or not isinstance(pp, list):
                continue
            total += 1
            off += not (-HALF <= pp[0] <= HALF and Y_LO <= pp[1] <= Y_HI)
            ini = lab["initial"][k - 1]["xy_m"]
            if np.hypot(ini[0] - tt[0], ini[1] - tt[1]) < 0.01:
                e = np.hypot(pp[0] - tt[0], pp[1] - tt[1])
                still.append(e / cs.R)
                mirrored += abs(tt[0]) > 0.3 and np.hypot(pp[0] + tt[0], pp[1] - tt[1]) < e
    s = np.array(still)
    return {"unmoved_stone_err_r_p50": med(s, 2), "within_0.25r": share(s <= 0.25), "within_1r": share(s <= 1),
            "mirrored_x": share(np.ones(mirrored).tolist() + np.zeros(len(s) - mirrored).tolist()),
            "off_sheet": round(off / max(total, 1), 3)}


def read_lines(rows, labels):
    """Tool traces: the last Read: line against the true INITIAL positions (by stone number)."""
    errs, wrong_id, n_lines = [], 0, 0
    for r in rows:
        tx = r["turns"][0]["text"]
        lines = re.findall(r"Read:([^\n]*)", tx)
        if not lines:
            continue
        n_lines += 1
        ini = [s["xy_m"] for s in labels[r["scene_id"]]["initial"]]
        for k, x, y in re.findall(r"stone\s*(\d+)\D{0,12}?\((-?[\d.]+),\s*(-?[\d.]+)\)", lines[-1]):
            k, x, y = int(k), float(x), float(y)
            if 1 <= k <= len(ini):
                e = np.hypot(x - ini[k - 1][0], y - ini[k - 1][1])
                errs.append(e / cs.R)
                wrong_id += e > cs.R and min(np.hypot(x - q[0], y - q[1]) for q in ini) < 0.5 * cs.R
    e = np.array(errs)
    return {"traces_with_read_line": n_lines, "read_err_r_p50": med(e, 2), "read_within_0.25r": share(e <= 0.25),
            "wrong_stone_number": round(wrong_id / max(len(e), 1), 3)}


def priors(rows, labels):
    """T4 first answers: speed regime, turn, curl compensation, action-component oracles."""
    out = Counter()
    sp_err, comp, n = [], [], 0
    for r in rows:
        lab = labels[r["scene_id"]]
        a = action_of((r.get("attempts") or r.get("turns"))[0]["text"])
        if a is None:
            out["invalid"] += 1
            continue
        n += 1
        ref = lab["action"]
        out["too_slow"] += a["speed_mps"] < HOG_REACH
        out["turn_right"] += a["turn"] == ref["turn"]
        sp_err.append(abs(a["speed_mps"] / ref["speed_mps"] - 1))
        s0 = straight_aim(lab)
        if abs(ref["aim_x_m"] - s0) > 0.3:
            comp.append((a["aim_x_m"] - s0) / (ref["aim_x_m"] - s0))
        for name, fix in (("as_is", {}), ("fix_turn", {"turn": ref["turn"]}), ("fix_speed", {"speed_mps": ref["speed_mps"]}),
                          ("fix_aim", {"aim_x_m": ref["aim_x_m"]}), ("fix_turn_aim", {"turn": ref["turn"], "aim_x_m": ref["aim_x_m"]}),
                          ("fix_speed_turn", {"speed_mps": ref["speed_mps"], "turn": ref["turn"]})):
            out[name] += success(lab, {**a, **fix})
    c = np.array(comp)
    res = {"answers": n, "invalid": out["invalid"], "too_slow_to_pass_hog": round(out["too_slow"] / max(n, 1), 3),
           "speed_err_pct_p50": round(100 * float(np.median(sp_err)), 1) if sp_err else None,
           "turn_right": round(out["turn_right"] / max(n, 1), 3),
           "curl_compensation_p50": med(c, 2), "straight_aim_share": share(np.abs(c) < 0.25),
           "wrong_side_share": share(c < 0)}
    res["success_if"] = {k: round(out[k] / max(n, 1), 3) for k in ("as_is", "fix_turn", "fix_speed", "fix_aim",
                                                                    "fix_turn_aim", "fix_speed_turn")}
    return res


def worst_of(result):
    vals = [float(v) for v in re.findall(r"stone \d+ ([\d.]+)r", result)]
    if "left play" in result or "stays in play" in result or ": " in result.split("miss:", 1)[-1]:
        vals.append(np.inf)
    return max(vals) if vals else np.inf


def feedback_tools(rows):
    """Tool traces: what happens between rollouts."""
    errs, rep, n_pairs, impr, best_used, budget, rolls, calls, forced = Counter(), 0, 0, [], 0, 0, [], [], 0
    for r in rows:
        t = r["turns"][0]
        tx = t["text"]
        calls.append(t["calls"])
        rolls.append(t["rollouts"])
        forced += t["forced"]
        for m in re.findall(r"<result>(error[^<]*)</result>", tx):
            kind = ("call budget used up" if "budget" in m else "argument names" if "needs speed" in m else
                    "values out of range (e.g. aim in degrees)" if "speed is m/s" in m else "missing Read: line" if "Read:" in m else "other")
            errs[kind] += 1
        budget += "budget used up" in tx
        args = re.findall(r"<call>rollout:([^<]*)</call>", tx)
        n_pairs += max(len(args) - 1, 0)
        rep += sum(x.strip() == y.strip() for x, y in zip(args, args[1:]))
        res = [worst_of(x) for x in re.findall(r"<result>(first contact[^<]*)</result>", tx)]
        if len(res) >= 2 and np.isfinite(res[0]):
            impr.append(res[0] - min(res))
        a = action_of(tx)
        ran = re.findall(r"<call>rollout:\s*speed\s*=\s*([-\d.]+);\s*aim(?:_x)?\s*=\s*([-\d.]+)[^<]*</call>\s*<result>(first contact[^<]*)</result>", tx)
        if a and ran:
            best = min(ran, key=lambda z: worst_of(z[2]))
            best_used += abs(float(best[0]) - a["speed_mps"]) < 1e-3 and abs(float(best[1]) - a["aim_x_m"]) < 1e-3
    n = len(rows)
    return {"calls_per_trace": round(float(np.mean(calls)), 2), "rollouts_per_trace": round(float(np.mean(rolls)), 2),
            "tool_errors_per_trace": {k: round(v / n, 2) for k, v in errs.most_common()},
            "identical_repeat_share": round(rep / max(n_pairs, 1), 3), "call_budget_hit": round(budget / n, 3),
            "think_budget_forced": round(forced / n, 3),
            "first_to_best_miss_gain_r_p50": med(impr, 2), "answer_is_best_tested": round(best_used / n, 3)}


def feedback_attempts(rows):
    """T5 rows: does the error to goal go down from one attempt to the next?"""
    down, pairs, k_ok = 0, 0, np.zeros(3)
    for r in rows:
        att = r.get("attempts") or r.get("turns")
        err = [x.get("error_m", np.inf) for x in att]
        err = [e if e is not None else np.inf for e in err]
        for e1, e2 in zip(err, err[1:]):
            pairs += 1
            down += e2 < e1
        ok = [x["success"] for x in att]
        k_ok += [any(ok[:k]) for k in (1, 2, 3)]
    n = max(len(rows), 1)
    return {"episodes": len(rows), "error_down_between_attempts": round(down / max(pairs, 1), 3),
            "pass@1/2/3": [round(x / n, 3) for x in k_ok]}


def main(bench, split, specs):
    labels = {json.loads(x)["scene_id"]: json.loads(x) for x in (Path(bench) / split / "private" / "labels.jsonl").read_text().splitlines()}
    report = {}
    for spec in specs:
        name, path = spec.split("=", 1)
        rows = [json.loads(x) for x in Path(path).read_text().splitlines()]
        by = {t: [r for r in rows if r["task"] == t] for t in ("FWD", "T4", "T5", "T5H")}
        tools = bool(by["T4"]) and "turns" in by["T4"][0] and any(t.get("calls") for r in by["T4"] for t in r["turns"])
        rep = {}
        if by["FWD"]:
            rep["reading_forward"] = reading(by["FWD"], labels)
        if tools:
            rep["reading_read_lines"] = read_lines(by["T4"], labels)
        if by["T4"]:
            rep["physical_priors_T4"] = priors(by["T4"], labels)
        if tools:
            rep["feedback_tools_T4"] = feedback_tools(by["T4"])
        for t in ("T5", "T5H"):
            if by[t]:
                rep[f"feedback_attempts_{t}"] = feedback_attempts(by[t])
        report[name] = rep
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
