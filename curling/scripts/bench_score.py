"""Score curling T4/T5 answers and verify a built benchmark.

Success (as in InverseR): after the delivery, each team has the same number of stones in play as
the GOAL and, under the best same-team matching, every stone is within one stone radius (0.145 m).

  python -I bench_score.py verify <bench_dir>
  python -I bench_score.py score <bench_dir> <split> <answers.jsonl>
      answers.jsonl rows: {"episode_id": ..., "task_id": ..., "attempts": ["<answer>...</answer>", ...]}
For a T5 harness, attempt() returns the outcome layout; draw it with render.render and
build_bench.local_labels for the feedback image.
"""
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curlsim as cs  # noqa: E402

DIAG_R = np.hypot(2 * cs.HALF_W, 9.0) / cs.R + 1          # status-mismatch penalty, in radii


def parse(text):
    """speed_mps, aim_x_m, turn from an <answer> block (ValueError if missing or out of range)."""
    tag = lambda t: re.search(rf"<{t}>\s*([^<]+?)\s*</{t}>", text)  # noqa: E731
    got = {t: tag(t) for t in ("speed_mps", "aim_x_m", "turn")}
    if not all(got.values()):
        raise ValueError("missing tag")
    speed, aim, turn = float(got["speed_mps"].group(1)), float(got["aim_x_m"].group(1)), got["turn"].group(1).lower()
    if not (0 < speed <= 4 and -4 <= aim <= 4 and turn in ("cw", "ccw")):
        raise ValueError("out of range")
    return {"speed_mps": speed, "aim_x_m": aim, "turn": turn}


def replay(label, action, prm):
    """Bench-frame outcome layout of an action from the label's INITIAL layout."""
    start = [[0.0, 0.0]] + [[s["xy_m"][0], s["xy_m"][1] + cs.TEE_Y] for s in label["initial"]]
    angle = action.get("angle_rad", np.arctan2(cs.TEE_Y, action["aim_x_m"]))
    final, _, _, first, _ = cs.simulate(np.array(start), action["speed_mps"], angle, cs.spin(action["turn"]), prm)
    teams = [1] + [s["team"] for s in label["initial"]]
    out = [{"team": t, "status": "in_play" if np.isfinite(p[0]) else "out",
            "xy_m": [float(p[0]), float(p[1] - cs.TEE_Y)] if np.isfinite(p[0]) else None}
           for t, p in zip(teams, final)]
    return out, first


def match_error(pred, goal):
    """Largest distance (m) under the best same-team matching; inf if in-play counts differ."""
    worst = 0.0
    for team in (1, 2):
        p = [s["xy_m"] for s in pred if s["team"] == team and s["xy_m"] is not None]
        g = [s["xy_m"] for s in goal if s["team"] == team and s["xy_m"] is not None]
        if len(p) != len(g):
            return np.inf
        if p:
            d = np.linalg.norm(np.asarray(p)[:, None] - np.asarray(g)[None], axis=-1)
            worst = max(worst, min(d[range(len(p)), perm].max() for perm in itertools.permutations(range(len(g)))))
    return float(worst)


FWD_TAGS = ("t1s", "t2s", "t3s", "t4s", "t5s", "resting")


def _tag(text, t):
    m = re.findall(rf"<{t}>(.*?)</{t}>", text.split("</think>")[-1], re.S)
    return m[-1].strip() if m else None


def parse_forward(text, n):
    """Forward answer -> dict, or None if a required tag is missing (InverseR scores that as 0)."""
    cols, first, exits = _tag(text, "collisions"), _tag(text, "first_contact"), _tag(text, "exits")
    rows = [_tag(text, t) for t in FWD_TAGS]
    if cols is None or first is None or exits is None or any(r is None for r in rows):
        return None
    mask = [False] * n
    for k, v in re.findall(r"(\d+)\s*:\s*(true|false)", cols, re.I):
        if 1 <= int(k) <= n:
            mask[int(k) - 1] = v.lower() == "true"
    fc = re.search(r"\d+", first)
    seq = [f"{k}:{line.upper()}" for k, line in re.findall(r"(\d+)\s*:\s*(BACK|LEFT|RIGHT|HOG)", exits, re.I)]

    def positions(row):
        out = [None] * (n + 1)
        for k, rest in re.findall(r"(\d+)\s*:\s*([^|]+)", row):
            k = int(k)
            if k > n:
                continue
            nums = re.findall(r"-?\d+(?:\.\d+)?", rest)
            out[k] = "out" if "out" in rest.lower() or len(nums) < 2 else [float(nums[0]), float(nums[1])]
        return out

    return {"collisions": mask, "first_contact": int(fc.group()) if fc else None, "exits": seq,
            "frames": [positions(r) for r in rows[:5]], "resting": positions(rows[5])}


def forward_scores(text, label):
    """InverseR's forward metrics with stones: T1 (mask and first contact exact), T2 (exit sequence
    exact; T2_set: same set), T3@kr (share of stone-time slots within k radii; out vs out = 0),
    S_total = 0.3 T1 + 0.3 T2 + 0.4 T3@1r, S_total_3r = 0.3 T1_per_stone + 0.3 T2_set + 0.4 T3@3r,
    Joint = T1 and T2_set and every slot within 1r."""
    truth, n = label["forward_truth"], len(label["initial"])
    keys = ("T1", "T1_per_stone", "T2", "T2_set", "T3@1r", "T3@2r", "T3@3r", "T3@5r", "S_total", "S_total_3r", "Joint")
    pred = parse_forward(text, n)
    if pred is None:
        return {**dict.fromkeys(keys, 0.0), "valid": False}
    t1 = pred["collisions"] == truth["collisions"] and pred["first_contact"] == truth["first_contact"]
    per = float(np.mean([a == b for a, b in zip(pred["collisions"], truth["collisions"])])) if n else 1.0
    t2, t2s = pred["exits"] == truth["exits"], set(pred["exits"]) == set(truth["exits"])
    dist = []
    for prow, trow in zip(pred["frames"] + [pred["resting"]], truth["frames"] + [truth["resting"]]):
        for p, t in zip(prow, trow):
            if t is None:
                dist.append(0.0 if p == "out" else np.inf)
            else:
                dist.append(np.inf if not isinstance(p, list) else float(np.hypot(p[0] - t[0], p[1] - t[1])))
    dist = np.array(dist) / cs.R
    t3 = {k: float(np.mean(dist <= k)) for k in (1, 2, 3, 5)}
    return {"T1": float(t1), "T1_per_stone": per, "T2": float(t2), "T2_set": float(t2s),
            **{f"T3@{k}r": v for k, v in t3.items()}, "S_total": 0.3 * t1 + 0.3 * t2 + 0.4 * t3[1],
            "S_total_3r": 0.3 * per + 0.3 * t2s + 0.4 * t3[3], "Joint": float(t1 and t2s and bool(np.all(dist <= 1))),
            "valid": True}


def attempt(label, text, prm, goal):
    try:
        action = parse(text)
    except ValueError as e:
        return {"success": False, "failure": f"invalid_submission: {e}", "loss_radii": None}
    outcome, first = replay(label, action, prm)
    err = match_error(outcome, goal)
    return {"success": err <= cs.R, "error_m": err, "loss_radii": err / cs.R if np.isfinite(err) else DIAG_R,
            "outcome": outcome, "first_contact": first}


def physics(label, hidden=False):
    p = label["parameters"]
    h = label["hidden"] if hidden else p
    return (h["friction_scale"], h["curl_scale"], p["restitution"], p["stone_friction"])


def verify(root):
    games, problems, n = {}, [], 0
    for split in ("train", "valid", "test"):
        labels = [json.loads(x) for x in (root / split / "private" / "labels.jsonl").read_text().splitlines()]
        scenes = [json.loads(x) for x in (root / split / "public" / "scenes.jsonl").read_text().splitlines()]
        games[split] = {lab["game"] for lab in labels}
        for lab, sc in zip(labels, scenes):
            n += 1
            ref = {**lab["action"]}
            if lab["scene_id"] != sc["scene_id"]:
                problems.append(f"{lab['scene_id']}: scene order")
            if match_error(replay(lab, ref, physics(lab))[0], lab["goal"]) > 1e-6:
                problems.append(f"{lab['scene_id']}: reference action misses the goal")
            if "hidden" in lab and match_error(replay(lab, ref, physics(lab, True))[0], lab["hidden"]["goal"]) > 1e-6:
                problems.append(f"{lab['scene_id']}: reference action misses the hidden goal")
            for g in sc["goals"]:
                for key in ("initial_image", "goal_image"):
                    if not (root / split / "public" / g[key]).exists():
                        problems.append(f"{g['episode_id']}: missing {g[key]}")
        share = np.mean([lab["requires_contact"] for lab in labels])
        if not 0.6 <= share <= 0.7:
            problems.append(f"{split}: contact share {share:.3f}")
    for a, b in itertools.combinations(games, 2):
        if games[a] & games[b]:
            problems.append(f"games shared by {a} and {b}")
    print(json.dumps({"groups": n, "problems": problems[:20], "n_problems": len(problems)}, indent=1))
    return not problems


def score(root, split, answers):
    labels = {json.loads(x)["scene_id"]: json.loads(x) for x in (root / split / "private" / "labels.jsonl").read_text().splitlines()}
    res = {}
    for row in map(json.loads, Path(answers).read_text().splitlines()):
        hidden = row["episode_id"].endswith("-hidden")
        lab = labels[row["episode_id"].removesuffix("-hidden")]
        goal = lab["hidden"]["goal"] if hidden else lab["goal"]
        task = row.get("task_id") or ("T5_hidden_ice" if hidden else "T4_visual_inverse")
        cap = 1 if task.startswith("T4") else 3
        tries = [attempt(lab, t, physics(lab, hidden), goal) for t in row["attempts"][:cap]]
        res.setdefault(task, []).append(any(t["success"] for t in tries))
    print(json.dumps({k: {"n": len(v), "success": round(float(np.mean(v)), 4)} for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        sys.exit(0 if verify(Path(sys.argv[2])) else 1)
    score(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
