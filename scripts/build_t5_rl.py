"""A5 RL rows (docs/research/t5_rl_design.md): single T5 turns 2-3 on unknown tables, for train-t5-grpo.

Scenes come from build_t5_sft.episode: the same physics sampling (never the dev/test regimes), renders, T5 task
template and teacher, on SFT anchor layouts that the A3/A4b corpora did not use. The
teacher plays the earlier attempts. A T5 prompt shows only the earlier outcomes (feedback text and the
GOAL|outcome image), never the earlier replies, so each row is exactly the evaluation's prompt after those
attempts. A row also keeps what the RL tools and reward need: the earlier replies (replayed before scoring),
each earlier action with locate's reading of its outcome (replay), the latest reading as text (locate: outcome),
the scene's physics, layouts and task.
Usage: build_t5_rl.py OUT [--scenes 2000] [--workers 64]
"""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_t5_sft as t5  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--scenes", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()
    args.out.mkdir(parents=True)  # never overwrite a row set
    with open("data/research/inverser/sft/private/labels.jsonl") as f:
        labels = [json.loads(line) for line in f]
    # The A3/A4b corpora took every (n // 12000)th label from offset 0: anchors only, as labels alternate anchor, twin.
    # Take the other anchors, spread over the file (a first build on twins: teacher 36.5% at turn 2 vs 20.5%).
    a3 = set(range(0, len(labels), len(labels) // 12000)[:12000])
    pool = [i for i, lab in enumerate(labels) if lab["scene_id"].endswith("-anchor") and i not in a3]
    step = max(1, len(pool) // (2 * args.scenes))
    items = [(labels[i], 1_000_000 + i, args.out) for i in pool[::step]][: 2 * args.scenes]
    with ProcessPoolExecutor(args.workers, initializer=t5._init) as pool:
        episodes = [e for e in pool.map(t5.episode, items, chunksize=8) if e][: args.scenes]
    rows = [
        play | {"key": f"{e['scene']}-turn{play['turn']}", "prompt": [{"role": "system", "content": t5.SYSTEM}, {"role": "user", "content": play["prompt"]}],
                "outcome": "; ".join(f"{c} ({x:.4f}, {y:.4f})" for c, x, y in play["attempts"][-1][1]),
                "goal_image": e["goal_image"], "physics": e["physics"], "task": e["task"], "initial": e["initial"], "goal": e["goal"]}
        for e in episodes
        for play in e["plays"]
    ]
    with (args.out / "rows.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {
        "scenes": len(episodes),
        "rows": len(rows),
        "rows_by_turn": {t: sum(r["turn"] == t for r in rows) for t in (2, 3)},
        "teacher_success_by_turn": [sum(len(e["turns"]) > i and e["turns"][i] for e in episodes) / max(1, len(episodes)) for i in range(3)],
    }
    manifest = {
        "dataset": args.out.name,
        "purpose": "A5 T5 tool RL rows (train-t5-grpo --rows)",
        "source": {"labels": "data/research/inverser/sft", "layouts": f"every {step}th SFT anchor not in the A3/A4b corpora", "template": str(t5.TEMPLATE)},
        "builder_sha256": {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest() for name in ("build_t5_rl.py", "build_t5_sft.py")},
        "seed": t5.SEED,
        "teacher_carry": t5.CARRY,
        "physics": "friction x logU[0.35, 3.0] minus 0.5 and 2.0 x/÷ 1.15; restitution U[0.6, 1.0]",
        "summary": summary,
        "artifact_sha256": {"rows.jsonl": hashlib.sha256((args.out / "rows.jsonl").read_bytes()).hexdigest()},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
