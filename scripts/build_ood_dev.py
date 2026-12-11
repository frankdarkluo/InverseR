"""A small unknown-friction dev set for the tool-claim controls (2026-11-28, user-approved).

Fresh layouts under the test split's two OOD regimes (slow: friction x0.5, cushion restitution
0.65; fast: friction x2, restitution 0.97), made by build_inverser's own OOD sampler and scene
exporter, so each scene is built exactly like a test OOD row. Every layout and 5 mm cell of sft,
rl, valid and test is excluded, and the seed differs from the dataset's, so test stays unseen.
Usage: build_ood_dev.py OUT [--seed 7] [--free-roll 19] [--multi 15] [--workers 16]
"""

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_inverser as bi  # noqa: E402

from inverser.schemas import Layout  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=7, help="the dataset itself used 20261122")
    ap.add_argument("--free-roll", type=int, default=19, help="scenes per regime (test: 77)")
    ap.add_argument("--multi", type=int, default=15, help="per regime/family/balls (test: 60)")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    (args.out / "public").mkdir(parents=True)  # refuses an existing directory
    (args.out / "private").mkdir()
    seen: set[str] = set()
    for split in ("sft", "rl", "valid", "test"):
        with open(f"data/research/inverser/{split}/private/labels.jsonl") as f:
            for line in f:
                initial = Layout.model_validate(json.loads(line)["initial"]).endpoint_view()
                seen |= {bi.layout_group(initial), bi._layout_bin(initial)}
    bi.OOD_PER_STRATUM = {"free_roll": args.free_roll, "multi": args.multi}
    episodes = bi._ood(args.seed, seen)
    ordinals: Counter[tuple] = Counter()
    tasks = []
    for meta in episodes:
        key = meta["regime"], meta["family"], meta["balls"]
        ordinals[key] += 1
        tasks.append((args.out, "oodev", meta["regime"], ordinals[key], meta))
    with (
        ProcessPoolExecutor(args.workers, initializer=bi._init) as pool,
        (args.out / "public/scenes.jsonl").open("w") as public,
        (args.out / "private/labels.jsonl").open("w") as private,
    ):
        for scenes, labels, _, _ in pool.map(bi._export, tasks, chunksize=4):
            public.write(scenes)
            private.write(labels)
    counts = Counter((m["regime"], m["family"]) for m in episodes)
    print(json.dumps({"scenes": len(episodes), "seed": args.seed, "excluded_keys": len(seen),
                      "by_regime_family": {f"{r}/{f}": n for (r, f), n in sorted(counts.items())}}))


if __name__ == "__main__":
    main()
