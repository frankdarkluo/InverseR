"""Build multi-turn T5 & T5H RL episodes from the game-disjoint `pool == "rl"` curling split.

Mirrors InverseR's `scripts/build_t5_rl.py`: on each RL layout group, runs teacher Attempt 1 on
standard-ice assumptions; whenever Attempt 1 misses on the true sheet (`1/3` standard T5, `2/3`
hidden-ice T5H), renders the `GOAL | OUTCOME` pair image, records `locate: outcome` (`seen`) and
`baseline_radii` from Attempt 1, and emits a turn-2 (and turn-3 if needed) RL prompt row.

Usage:
  python -I curling/scripts/build_curling_t5_rl.py <bench_dir> <out_dir> [--limit N] [--procs N]
"""

import argparse
import hashlib
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
for _cand in (
    os.environ.get("INVERSER_SRC"),
    str(Path(__file__).resolve().parents[2] / "src"),
    str(Path.home() / "InverseR/src"),
):
    if _cand and Path(_cand).exists():
        sys.path.insert(0, _cand)
        break

import build_bench as BB  # noqa: E402
import build_curling_sft as SFT  # noqa: E402
import curling_tools_eval as T  # noqa: E402
import render  # noqa: E402
from curling_eval import CAUSAL_PROMPT, observation, pair  # noqa: E402

SEED = 42
_ROOT: Path


def _safe_link(out: Path, rel: str) -> str:
    dst = out / rel
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = (_ROOT / "public" / rel).resolve()
        try:
            os.link(src, dst)
        except OSError:
            os.symlink(src, dst)
    return rel


def _init(root: Path) -> None:
    global _ROOT
    _ROOT = root
    SFT._init(root)
    SFT.link = _safe_link


def _build_one(args: tuple[dict, dict, Path]) -> list[dict]:
    scene, label, out_dir = args
    sid = label["scene_id"]
    h = int(hashlib.sha256(f"{SEED}:rl-t5:{sid}".encode()).hexdigest()[:8], 16) % 3
    task = "T5H" if h < 2 else "T5"
    hidden = task == "T5H"
    task_id = SFT.TASK_ID[task]
    g = next((x for x in scene["goals"] if x["task_id"] == task_id), None)
    if g is None:
        return []

    history: list[dict] = []
    emitted: list[dict] = []
    pub = _ROOT / "public"
    for k in range(1, 3):
        try:
            _, st, _, action, res = SFT.goal_row(scene, label, out_dir, "all", task, history)
        except Exception:
            break
        if st != "miss" or action is None or res.get("outcome") is None:
            break
        stem = f"images/t5_rl/{sid}-{task.lower()}-a{k}"
        (out_dir / "images" / "t5_rl").mkdir(parents=True, exist_ok=True)
        out_img = out_dir / f"{stem}-outcome.png"
        pair_img = out_dir / f"{stem}.png"
        render.render(
            BB.local_labels(res["outcome"]),
            out_img,
            "OUTCOME of your last delivery | numbers are local",
        )
        pair_img.write_bytes(pair(pub / g["goal_image"], out_img))
        seen = T.locate(out_img)
        history.append(
            {
                "action": action,
                "obs": observation(k, res),
                "pair": str(pair_img),
                "seen": seen,
                "loss_radii": float(res["loss_radii"]),
            }
        )
        system = CAUSAL_PROMPT + T.TAGS["t5"]
        user = (
            g["prompt"]
            + "\nAttempt observations in order:\n"
            + "\n".join(item["obs"] for item in history)
            + "\nImages: INITIAL; GOAL (left) and the latest outcome (right)."
        )
        emitted.append(
            {
                "key": f"{sid}:{task}:turn{k + 1}",
                "scene_id": sid,
                "task": task,
                "hidden": hidden,
                "turn": k + 1,
                "prompt": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "images": [str(pub / g["initial_image"]), str(pair_img)],
                "located": [str(pub / g["initial_image"]), str(pub / g["goal_image"])],
                "outcome_seen": seen,
                "attempts": [[item["action"], item["seen"]] for item in history],
                "first_loss_radii": history[0]["loss_radii"],
            }
        )
    return emitted


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bench", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--procs", type=int, default=16)
    args = ap.parse_args()

    root = args.bench / "train"
    scenes = [json.loads(x) for x in (root / "public" / "scenes.jsonl").read_text().splitlines()]
    labels = [json.loads(x) for x in (root / "private" / "labels.jsonl").read_text().splitlines()]
    rl_pairs = [(s, lab) for s, lab in zip(scenes, labels, strict=True) if lab["pool"] == "rl"]
    if args.limit:
        rl_pairs = rl_pairs[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)

    with Pool(args.procs, initializer=_init, initargs=(root,)) as pool:
        chunks = pool.map(_build_one, [(s, lab, args.out) for s, lab in rl_pairs], chunksize=8)
    rows = [r for part in chunks for r in part]
    rows_path = args.out / "rows.jsonl"
    rows_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    manifest = {
        "schema_version": "curling-t5-rl-v1",
        "rl_layout_groups": len(rl_pairs),
        "emitted_rows": len(rows),
        "t5_rows": sum(1 for r in rows if r["task"] == "T5"),
        "t5h_rows": sum(1 for r in rows if r["task"] == "T5H"),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
