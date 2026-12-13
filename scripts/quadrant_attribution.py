"""Four-quadrant Prediction-Control Gap & fluke-rate attribution from evaluation records.

Replays every submitted shot on its true table and compares the model's explicit contact forecast
against simulated contacts (capo_grpo.score_goal_completion). Reports:
  1. Forecast-Supported Success Pr(S = 1, E = 1)
  2. Unverified / Fluke Success Pr(S = 1, E < 1) and Conditional Fluke Rate Pr(E < 1 | S = 1)
  3. Prediction-Correct Miss    Pr(S = 0, E = 1) (further split into Hit-Ball vs Zero-Contact)
  4. Both-Wrong                 Pr(S = 0, E < 1)

Usage:
  PYTHONPATH=src python scripts/quadrant_attribution.py OUT.jsonl DIR [DIR ...]
"""

import argparse
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPLITS = {
    "t4": ("data/research/inverser/valid", 1000, "T4_"),
    "t5": ("data/research/inverser-ood-dev", 308, "T5_"),
}
NAME = re.compile(r"(?:toolval-(.+)-checkpoint-(\d+)-(all|none)-n1000|t5eval-(.+)-(\d+)-s\d)$")
_cache: dict = {}


def _scenes(task: str) -> dict:
    if task not in _cache:
        split, count, _ = SPLITS[task]
        with (ROOT / split / "public/scenes.jsonl").open() as f:
            public = [json.loads(line) for _, line in zip(range(count), f)]
        with (ROOT / split / "private/labels.jsonl").open() as f:
            labels = [json.loads(line) for _, line in zip(range(count), f)]
        _cache[task] = {s["scene_id"]: (s, lab) for s, lab in zip(public, labels, strict=True)}
    return _cache[task]


def score_dir(item: tuple[Path, int]) -> list[dict]:
    path, limit = item
    from build_inverser import _simulators

    from inverser.benchmark.vlm_suite import VLMGoalInput, normalize_goal_reply
    from inverser.capo import capo_grpo
    from inverser.capo.capo_env import GoalEpisode
    from inverser.schemas import Layout

    m = NAME.search(path.name)
    if not m:
        raise ValueError(f"Unrecognized evaluation directory name: {path.name}")
    if m.group(1):
        run, step, mode = m.group(1), int(m.group(2)), m.group(3)
    else:
        run, step, mode = m.group(4), int(m.group(5)), "t5"
    task = "t5" if mode == "t5" else "t4"
    if "sims" not in _cache:
        _cache["sims"] = _simulators()
    table, sims, prefix = _scenes(task), _cache["sims"], SPLITS[task][2]
    out = []
    with (path / "jobs.jsonl").open() as f:
        rows = [json.loads(line) for line in f][:limit]
    for row in rows:
        scene, label = table[row["scene_id"]]
        goals = sorted(scene["goals"], key=lambda g: not g["task_id"].startswith(prefix))
        episode = GoalEpisode(
            VLMGoalInput.model_validate(goals[0]),
            Layout.model_validate(label["initial"]),
            Layout.model_validate(label["goal"]),
            sims[label["regime"]],
        )
        texts = row.get("texts") or [row["text"]]
        stored = row.get("attempt_success") or [row["success"]]
        for k, text in enumerate(texts):
            if episode.done:
                break
            answer = text.split("</think>")[-1]
            _, shot = capo_grpo.score_goal_completion(answer, episode, mode="capo", beta_e=0.0)
            if shot is None:
                attempt = episode.step(normalize_goal_reply(answer))
                shot = {
                    "success": float(attempt.success),
                    "event": None,
                    "near": None,
                    "zero_contact": None,
                }
            out.append(
                dict(
                    run=run,
                    step=step,
                    task=task,
                    mode=mode,
                    scene_id=row["scene_id"],
                    kind=row["kind"],
                    attempt=k + 1,
                    stored=bool(stored[k]),
                    success=bool(shot["success"]),
                    event=shot["event"],
                    zero_contact=shot["zero_contact"],
                )
            )
    return out


def print_quadrants(rows: list[dict], kind_filter: str | None) -> None:
    header = (
        "run\tstep\ttask\tmode\tkind\tn\tsucc_pct\tsupported_pct\tfluke_of_succ_pct\t"
        "pred_ok_miss_pct\thit_ball_miss_pct\tzero_contact_miss_pct\tboth_wrong_pct\ttotal_E1_pct"
    )
    print(header)
    keys = sorted({(r["run"], r["step"], r["task"], r["mode"]) for r in rows})
    for run, step, task, mode in keys:
        sub = [
            r
            for r in rows
            if (r["run"], r["step"], r["task"], r["mode"]) == (run, step, task, mode)
            and (kind_filter is None or r["kind"] == kind_filter)
        ]
        if not sub:
            continue
        n = len(sub)
        e1 = lambda r: r["event"] is not None and r["event"] >= 1.0 - 1e-9  # noqa: E731
        s1_e1 = sum(1 for r in sub if r["success"] and e1(r))
        s1_e0 = sum(1 for r in sub if r["success"] and not e1(r))
        s0_e1_rows = [r for r in sub if not r["success"] and e1(r)]
        s0_e1 = len(s0_e1_rows)
        zc_miss = sum(1 for r in s0_e1_rows if r.get("zero_contact"))
        hit_miss = s0_e1 - zc_miss
        s0_e0 = n - s1_e1 - s1_e0 - s0_e1
        succ = s1_e1 + s1_e0
        k_label = kind_filter or "all"
        print(
            f"{run}\t{step}\t{task}\t{mode}\t{k_label}\t{n}\t"
            f"{100 * succ / n:.1f}\t{100 * s1_e1 / n:.1f}\t{100 * s1_e0 / max(1, succ):.1f}\t"
            f"{100 * s0_e1 / n:.1f}\t{100 * hit_miss / n:.1f}\t{100 * zc_miss / n:.1f}\t"
            f"{100 * s0_e0 / n:.1f}\t{100 * (s1_e1 + s0_e1) / n:.1f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_jsonl", type=Path)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=10**9)
    args = ap.parse_args()

    rows: list[dict] = []
    with Pool(min(args.workers, len(args.dirs))) as pool:
        for part in pool.imap_unordered(score_dir, [(d, args.limit) for d in args.dirs]):
            rows.extend(part)
    rows.sort(
        key=lambda r: (r["run"], r["step"], r["task"], r["mode"], r["scene_id"], r["attempt"])
    )
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print_quadrants(rows, kind_filter=None)
    print_quadrants(rows, kind_filter="contact")


if __name__ == "__main__":
    main()
