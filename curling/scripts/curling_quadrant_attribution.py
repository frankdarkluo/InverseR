"""Curling (S x E) four-quadrant Prediction-Control Gap & fluke-rate attribution.

Parses explicit contact forecasts (<collisions>, <first_contact>) and continuous deliveries
(<speed_mps>, <aim_x_m>, <turn>) from curling evaluation JSONL files, replays each delivery in
`curlsim` on the true sheet physics, and reports:
  1. Forecast-Supported Success Pr(S = 1, E = 1)
  2. Unverified / Fluke Success Pr(S = 1, E < 1) & Conditional Fluke Rate Pr(E < 1 | S = 1)
  3. Prediction-Correct Miss    Pr(S = 0, E = 1) (split into Hit-Stone vs Zero-Contact)
  4. Both-Wrong                 Pr(S = 0, E < 1)

Usage:
  python -I curling/scripts/curling_quadrant_attribution.py <bench> <split> <out.jsonl> k=f.jsonl
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_score as B  # noqa: E402
import curlsim as cs  # noqa: E402


def parse_curling_goal_forecast(text: str, n_stones: int) -> dict | None:
    """Parse `<collisions>` and `<first_contact>` from a curling `<answer>` block."""
    tail = text.split("</think>")[-1]
    cols_m = re.findall(r"<collisions>\s*(.*?)\s*</collisions>", tail, re.S)
    first_m = re.findall(r"<first_contact>\s*(.*?)\s*</first_contact>", tail, re.S)
    if not cols_m or not first_m:
        return None
    raw_cols, raw_first = cols_m[-1].strip(), first_m[-1].strip().lower()
    if n_stones == 0:
        if raw_cols.lower() != "none":
            return None
        mask: list[bool] = []
    elif raw_cols.lower() == "none":
        mask = [False] * n_stones
    else:
        mask = [False] * n_stones
        pairs = re.findall(r"(\d+)\s*:\s*(true|false)", raw_cols, re.I)
        if len(pairs) != n_stones:
            return None
        for idx_s, flag_s in pairs:
            idx = int(idx_s)
            if not 1 <= idx <= n_stones:
                return None
            mask[idx - 1] = flag_s.lower() == "true"
    if raw_first in ("none", "null"):
        fc = None
    elif raw_first.isdigit():
        fc = int(raw_first)
        if not 1 <= fc <= n_stones:
            return None
    else:
        return None
    return {"collisions": tuple(mask), "first_contact": fc}


def simulated_curling_contacts(label: dict, action: dict, prm: tuple[float, ...]) -> dict:
    """Ground-truth stone-displacement mask and first contact for `action` on `label`."""
    start = np.array(
        [[0.0, 0.0]] + [[s["xy_m"][0], s["xy_m"][1] + cs.TEE_Y] for s in label["initial"]]
    )
    angle = action.get("angle_rad", float(np.arctan2(cs.TEE_Y, action["aim_x_m"])))
    final, _, _, first, _ = cs.simulate(
        start, action["speed_mps"], angle, cs.spin(action["turn"]), prm
    )
    if len(label["initial"]) == 0:
        moved: tuple[bool, ...] = ()
    else:
        mv = ~np.isfinite(final[1:, 0]) | (
            np.linalg.norm(np.nan_to_num(final[1:]) - start[1:], axis=1) > 0.001
        )
        moved = tuple(bool(x) for x in mv)
    fc = int(first) if first > 0 else None
    return {
        "collisions": moved,
        "first_contact": fc,
        "zero_contact": float(fc is None and not any(moved)),
    }


def curling_event_agreement(pred: dict, truth: dict) -> float:
    """E in [0, 1]: 0.5 * F1(stone collisions) + 0.5 * I[first_contact == truth]."""
    left = {i for i, v in enumerate(pred["collisions"]) if v}
    right = {i for i, v in enumerate(truth["collisions"]) if v}
    f1 = 2 * len(left & right) / (len(left) + len(right)) if (left or right) else 1.0
    fc_ok = float(pred["first_contact"] == truth["first_contact"])
    return 0.5 * (f1 + fc_ok)


def needs_stone_contact(label: dict, hidden: bool = False) -> bool:
    """True when at least one initial stone (index >= 1) moves > 0.5r or leaves play in GOAL."""
    goal = label["hidden"]["goal"] if hidden else label["goal"]
    for ini, g in zip(label["initial"], goal[1:]):
        if g["xy_m"] is None:
            return True
        if np.hypot(g["xy_m"][0] - ini["xy_m"][0], g["xy_m"][1] - ini["xy_m"][1]) > 0.5 * cs.R:
            return True
    return False


def score_curling_reply(text: str, label: dict, *, hidden: bool = False) -> dict | None:
    """Parse and simulate one curling reply; None when forecast or delivery tags are invalid."""
    forecast = parse_curling_goal_forecast(text, len(label["initial"]))
    if forecast is None:
        return None
    tail = text.split("</think>")[-1]
    try:
        action = B.parse(tail)
    except ValueError:
        return None
    prm = B.physics(label, hidden)
    goal = label["hidden"]["goal"] if hidden else label["goal"]
    res = B.attempt(label, tail, prm, goal)
    contacts = simulated_curling_contacts(label, action, prm)
    ev = curling_event_agreement(forecast, contacts)
    return {
        "success": bool(res["success"]),
        "loss_radii": float(res["loss_radii"]),
        "event": float(ev),
        "zero_contact": float(contacts["zero_contact"]),
        "outcome": res.get("outcome"),
        "action": action,
    }


def print_table(rows: list[dict], contact_only: bool) -> None:
    print(
        "name\ttask\tscope\tn\tsucc_pct\tsupported_pct\tfluke_of_succ_pct\t"
        "pred_ok_miss_pct\thit_stone_miss_pct\tzero_contact_miss_pct\tboth_wrong_pct\ttotal_E1_pct"
    )
    keys = sorted({(r["name"], r["task"]) for r in rows})
    for name, task in keys:
        sub = [
            r
            for r in rows
            if (r["name"], r["task"]) == (name, task)
            and (not contact_only or r["family"] == "contact")
        ]
        if not sub:
            continue
        n = len(sub)
        e1 = lambda r: r["event"] is not None and r["event"] >= 1.0 - 1e-9  # noqa: E731
        s1_e1 = sum(1 for r in sub if r["success"] and e1(r))
        s1_e0 = sum(1 for r in sub if r["success"] and not e1(r))
        s0_e1_rows = [r for r in sub if not r["success"] and e1(r)]
        s0_e1 = len(s0_e1_rows)
        zc_miss = sum(1 for r in s0_e1_rows if r.get("zero_contact", 0.0) > 0.5)
        hit_miss = s0_e1 - zc_miss
        s0_e0 = n - s1_e1 - s1_e0 - s0_e1
        succ = s1_e1 + s1_e0
        scope = "contact" if contact_only else "all"
        print(
            f"{name}\t{task}\t{scope}\t{n}\t"
            f"{100 * succ / n:.1f}\t{100 * s1_e1 / n:.1f}\t{100 * s1_e0 / max(1, succ):.1f}\t"
            f"{100 * s0_e1 / n:.1f}\t{100 * hit_miss / n:.1f}\t{100 * zc_miss / n:.1f}\t"
            f"{100 * s0_e0 / n:.1f}\t{100 * (s1_e1 + s0_e1) / n:.1f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bench", type=Path)
    ap.add_argument("split", type=str)
    ap.add_argument("out_jsonl", type=Path)
    ap.add_argument("specs", nargs="+", help="name=eval.jsonl")
    args = ap.parse_args()

    labels = {
        json.loads(line)["scene_id"]: json.loads(line)
        for line in (args.bench / args.split / "private" / "labels.jsonl").read_text().splitlines()
    }
    out_rows: list[dict] = []
    for spec in args.specs:
        name, path = spec.split("=", 1)
        for line in Path(path).read_text().splitlines():
            rec = json.loads(line)
            task = rec.get("task", "T4")
            if task == "FWD":
                continue
            lab = labels[rec["scene_id"]]
            hidden = task == "T5H"
            turns = rec.get("turns") or rec.get("attempts") or [{"text": rec["text"]}]
            for k, t in enumerate(turns, 1):
                txt = t["text"] if isinstance(t, dict) else str(t)
                scored = score_curling_reply(txt, lab, hidden=hidden)
                if scored is None:
                    goal = lab["hidden"]["goal"] if hidden else lab["goal"]
                    raw = B.attempt(lab, txt.split("</think>")[-1], B.physics(lab, hidden), goal)
                    scored = {"success": bool(raw["success"]), "event": None, "zero_contact": 0.0}
                out_rows.append(
                    {
                        "name": name,
                        "task": task,
                        "scene_id": rec["scene_id"],
                        "family": lab["family"],
                        "attempt": k,
                        "success": scored["success"],
                        "event": scored["event"],
                        "zero_contact": scored["zero_contact"],
                    }
                )
                if scored["success"]:
                    break

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    print_table(out_rows, contact_only=False)
    print_table(out_rows, contact_only=True)


if __name__ == "__main__":
    main()
