"""Summarise curling eval runs: success by task and family, forward metrics, and for T4 how far the
first answer is from the reference delivery (turn right?, speed and aim errors).

Usage: python -I eval_report.py <bench_dir> <split> <run.jsonl> [...]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_score as B  # noqa: E402

FWD_KEYS = ("T1", "T2", "T2_set", "T3@1r", "T3@3r", "S_total", "S_total_3r", "Joint")


def first_answer(row):
    turns = row.get("attempts") or row.get("turns") or []
    text = turns[0]["text"].split("</think>")[-1] if turns else ""
    got = {t: re.search(rf"<{t}>\s*([^<]+?)\s*</{t}>", text) for t in ("speed_mps", "aim_x_m", "turn")}
    if not all(got.values()):
        return None
    try:
        return float(got["speed_mps"].group(1)), float(got["aim_x_m"].group(1)), got["turn"].group(1).strip().lower()
    except ValueError:
        return None


AUC_W = np.diff(np.log(np.arange(1, 5)))           # PHYRE AUCCESS weights log(k+1) - log(k), k = 1..3
HOUSE = 1.829 + 0.145


def house_state(layout):
    """(team holding shot, number of counting stones) or (0, 0) for an empty house."""
    d = sorted((np.hypot(*s["xy_m"]), s["team"]) for s in layout if s["xy_m"] is not None and np.hypot(*s["xy_m"]) <= HOUSE)
    if not d:
        return (0, 0)
    team, other = d[0][1], [x for x, t in d if t != d[0][1]]
    return (team, sum(1 for x, t in d if t == team and (not other or x < other[0])))


def attempts_of(row):
    return [t["success"] for t in (row.get("attempts") or row.get("turns") or [])]


def main(bench, split, runs):
    labels = {json.loads(x)["scene_id"]: json.loads(x) for x in (Path(bench) / split / "private" / "labels.jsonl").read_text().splitlines()}
    report = {}
    for run in runs:
        rows = [json.loads(x) for x in Path(run).read_text().splitlines()]
        out = {}
        for task in sorted({r["task"] for r in rows}):
            rs = [r for r in rows if r["task"] == task]
            if task == "FWD":                       # rescored from the reply text with the current scorer
                rs = [{**r, **B.forward_scores(r.get("text", ""), labels[r["scene_id"]])} for r in rs]
                errs = []
                for r in rs:
                    pred = B.parse_forward(r.get("text", ""), len(labels[r["scene_id"]]["initial"]))
                    if pred:
                        errs += [np.hypot(p[0] - t[0], p[1] - t[1]) for p, t in
                                 zip(pred["resting"], labels[r["scene_id"]]["forward_truth"]["resting"])
                                 if isinstance(p, list) and t is not None]
                out[task] = {"n": len(rs), "valid": round(float(np.mean([r.get("valid", False) for r in rs])), 3),
                             **{k: round(float(np.mean([r.get(k, 0.0) for r in rs])), 4) for k in FWD_KEYS},
                             "resting_err_m_p50": round(float(np.median(errs)), 3) if errs else None}
                continue
            fam = {f: round(float(np.mean([r["success"] for r in rs if r["family"] == f])), 4)
                   for f in ("contact", "come_around", "draw") if any(r["family"] == f for r in rs)}
            out[task] = {"n": len(rs), "success": round(float(np.mean([r["success"] for r in rs])), 4), "by_family": fam}
            if task != "T4":                         # Pass@k, mean attempts on successes, AUCCESS@3
                ok = [attempts_of(r) for r in rs]
                passk = [float(np.mean([any(a[:k]) for a in ok])) for k in (1, 2, 3)]
                out[task].update({"pass@1/2/3": [round(x, 4) for x in passk],
                                  "mean_attempts_on_success": round(float(np.mean([a.index(True) + 1 for a in ok if any(a)] or [0])), 2),
                                  "auccess@3": round(float(np.dot(AUC_W, passk) / AUC_W.sum()), 4)})
            if task == "T4":
                house = []
                for r in rs:
                    lab, a = labels[r["scene_id"]], first_answer(r)
                    if a is None:
                        house.append(False)
                        continue
                    outcome = B.replay(lab, {"speed_mps": a[0], "aim_x_m": a[1], "turn": a[2]}, B.physics(lab))[0]
                    house.append(house_state(outcome) == house_state(lab["goal"]))
                out[task]["house_state_match"] = round(float(np.mean(house)), 4)
                acts = [(first_answer(r), labels[r["scene_id"]]["action"]) for r in rs]
                ok = [(a, ref) for a, ref in acts if a]
                out[task]["valid_answer"] = round(len(ok) / len(rs), 3)
                if ok:
                    out[task]["turn_right"] = round(float(np.mean([a[2] == ref["turn"] for a, ref in ok])), 3)
                    out[task]["speed_err_pct_p50"] = round(float(np.median([100 * abs(a[0] / ref["speed_mps"] - 1) for a, ref in ok])), 2)
                    out[task]["aim_err_m_p50"] = round(float(np.median([abs(a[1] - ref["aim_x_m"]) for a, ref in ok])), 3)
        report[Path(run).stem] = out
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
