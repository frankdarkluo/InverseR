"""Add forward tasks T1-T3 to a built curling benchmark (in place).

For every group, the delivery is the group's reference action in the reference physics. The model
sees the INITIAL layout with the aim line drawn (FORWARD image) plus the delivery parameters, and
predicts: T1 which INITIAL stones the delivery moves and the first stone stone 0 touches; T2 the
ordered stones that leave play with the line they leave by (BACK, LEFT, RIGHT, or HOG for a
delivered stone removed short of the hog line); T3 all stone positions 1-5 s after stone 0
crosses the far hog line, and at rest.

Usage: python -I add_forward.py <bench_dir>
"""
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curlsim as cs  # noqa: E402
import render         # noqa: E402

TIMES = (1.0, 2.0, 3.0, 4.0, 5.0)
DT = 0.01
MOVED_M = 0.001


def truth(label):
    a, p = label["action"], label["parameters"]
    start = np.array([[0.0, 0.0]] + [[s["xy_m"][0], s["xy_m"][1] + cs.TEE_Y] for s in label["initial"]])
    prm = (p["friction_scale"], p["curl_scale"], p["restitution"], p["stone_friction"])
    final, _, path, first, _ = cs.simulate(start, a["speed_mps"], a["angle_rad"], cs.spin(a["turn"]), prm,
                                        every=int(DT * 1000), cap=200000)
    gone = ~np.isfinite(final[:, 0])
    moved = gone | (np.linalg.norm(np.nan_to_num(final) - start, axis=1) > MOVED_M)
    exits = []
    for k in np.where(gone)[0]:
        alive = np.isfinite(path[:, k, 0])
        last = path[alive][-1, k]                        # last sample before leaving (path is every 10 ms)
        if k == 0 and last[1] < cs.HOG_Y + cs.R:
            line = "HOG"
        elif abs(last[0]) + cs.R >= cs.HALF_W - 0.05:
            line = "LEFT" if last[0] < 0 else "RIGHT"
        else:
            line = "BACK"
        exits.append((len(path) if alive.all() else int(np.argmin(alive)), int(k), line))
    j = int(np.argmax(path[:, 0, 1] >= cs.HOG_Y))          # first sample past the far hog line
    y0, y1 = path[j - 1, 0, 1], path[j, 0, 1]
    hog = (j - 1 + (cs.HOG_Y - y0) / (y1 - y0)) * DT

    def bench(rows):
        return [[float(x), float(y - cs.TEE_Y)] if np.isfinite(x) else None for x, y in rows]

    return {"collisions": [bool(m) for m in moved[1:]], "first_contact": int(first) if first > 0 else None,
            "exits": [f"{k}:{line}" for _, k, line in sorted(exits)],
            "frames": [bench(path[min(int(round((hog + t) / DT)), len(path) - 1)]) for t in TIMES],
            "resting": bench(final)}


def prompt(n, action, params):
    stones = " | ".join(f"{k}: x, y" for k in range(n + 1))
    return (
        "Predict what the delivery does, from the FORWARD image (INITIAL stones 1..n, aim line and broom) "
        "and the delivery below. Coordinates are metres: x right, y up toward the back line, button at "
        "(0, 0). Stone 0 is delivered from the hack (0, -38.405) toward the broom at (aim_x_m, 0) with "
        "speed_mps and turn (cw curls right, ccw curls left). A stone that touches a side line or fully "
        "crosses the back line leaves play; a delivered stone that stops short of the hog line without "
        "touching a stone is removed. Return only the <answer> block: <collisions> marks for each stone "
        "1..n whether the delivery moves it (true/false, or none when n = 0); <first_contact> is the first "
        "stone that stone 0 touches, or none; <exits> lists in order the stones that leave play with the "
        "line they leave by (BACK, LEFT, RIGHT, or HOG for stone 0 removed short), or none; <t1s>..<t5s> "
        "give every stone's position 1-5 s after stone 0 crosses the far hog line (y = -6.401), and "
        "<resting> when all stones stop; write 'out' for a stone out of play.\n<answer>\n"
        f"<collisions>{'none' if n == 0 else ' | '.join(f'{k}:false' for k in range(1, n + 1))}</collisions>\n"
        "<first_contact>none</first_contact>\n<exits>none</exits>\n"
        + "".join(f"<t{k}s>{stones}</t{k}s>\n" for k in range(1, 6))
        + f"<resting>{stones}</resting>\n</answer>\n"
        + json.dumps({"stone_count": n + 1, "delivery": action, "sample_times_after_far_hog_s": TIMES,
                      "sheet": {"half_width_m": cs.HALF_W, "hog_line_y_m": round(cs.HOG_Y - cs.TEE_Y, 3),
                                "back_line_y_m": round(cs.BACK_Y - cs.TEE_Y, 3)},
                      "stone_radius_m": cs.R, "parameters": params}, separators=(",", ":")))


def work(args):
    root, split, label = args
    t = truth(label)
    a = label["action"]
    fam, sid = label["family"], label["scene_id"]
    rel = f"images/{fam}/{sid}-fwd.png"
    action = {"speed_mps": round(a["speed_mps"], 4), "aim_x_m": round(a["aim_x_m"], 4), "turn": a["turn"]}
    caption = f"FORWARD | speed {action['speed_mps']} m/s, broom x {action['aim_x_m']} m, turn {a['turn']}"
    render.render([(k, s["team"], *s["xy_m"]) for k, s in enumerate(label["initial"], 1)],
                  root / split / "public" / rel, caption, aim_x=a["aim_x_m"])
    n = len(label["initial"])
    fwd = {"task_ids": ["T1_stone_collision", "T2_exits", "T3_coordinates"], "scene_id": sid, "image": rel,
           "stone_count": n + 1, "action": action, "prompt": prompt(n, action, label["parameters"])}
    return fwd, t


def main(root):
    for split in ("train", "valid", "test"):
        pub, prv = root / split / "public" / "scenes.jsonl", root / split / "private" / "labels.jsonl"
        scenes = [json.loads(x) for x in pub.read_text().splitlines()]
        labels = [json.loads(x) for x in prv.read_text().splitlines()]
        # The forward delivery uses the rounded action shown to the model.
        for lab in labels:
            a = lab["action"]
            lab["forward_action"] = {"speed_mps": round(a["speed_mps"], 4), "aim_x_m": round(a["aim_x_m"], 4),
                                     "turn": a["turn"]}
        jobs = [(root, split, dict(lab, action=dict(lab["forward_action"], angle_rad=float(
            np.arctan2(cs.TEE_Y, lab["forward_action"]["aim_x_m"]))))) for lab in labels]
        with Pool(32) as pool:
            out = pool.map(work, jobs, chunksize=8)
        for sc, lab, (fwd, t) in zip(scenes, labels, out):
            sc["forward"], lab["forward_truth"] = fwd, t
        pub.write_text("".join(json.dumps(s, separators=(",", ":")) + "\n" for s in scenes))
        prv.write_text("".join(json.dumps(s, separators=(",", ":")) + "\n" for s in labels))
        n_hit = sum(any(lab["forward_truth"]["collisions"]) for lab in labels)
        print(split, len(labels), "groups;", n_hit, "with a moved stone", flush=True)
    man = json.loads((root / "manifest.json").read_text())
    man["forward"] = {"sample_times_after_far_hog_s": TIMES, "moved_threshold_m": MOVED_M}
    man["sha256"] = {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
                     for f in sorted(root.rglob("*.jsonl"))}
    (root / "manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
