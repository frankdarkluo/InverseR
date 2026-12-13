"""Summarize unified evaluation tables across Forward (T1-T3), T4 (No-Tool & With-Tool), and T5.

Usage:
  PYTHONPATH=src python scripts/summarize_unified_eval.py [EVAL_ROOT [RUN_NAME]]
"""

import json
import re
import sys
from pathlib import Path
from statistics import mean

from inverser.eval.paper_analysis import summarize_rows
from inverser.eval.study_calls import load_job


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    run_name = sys.argv[2] if len(sys.argv) > 2 else "unified-rl-capo-seed42"
    tag = "unified" if run_name == "sft-unified-seed42" else run_name
    research = root / "data/research"
    with (research / "inverser/valid/public/scenes.jsonl").open() as f:
        order = [json.loads(line)["scene_id"] for line in f]
    first = {"1000": set(order[:1000]), "400": set(order[:400])}
    fwd_keys = ("T1", "T2_cushion_set", "T3_1r", "T3_3r", "S_total", "S_total_3r")

    def forward_row(step: int) -> dict[str, str]:
        run_dir = research / f"table1-fwd-{tag}-{step}-valid1000"
        if not (run_dir / "summary.json").is_file():
            return {}
        if json.loads((run_dir / "summary.json").read_text()).get("status") != "complete":
            return {}
        run_hash = json.loads((run_dir / "manifest.json").read_text())["run_hash"]
        jobs = sorted((run_dir / "jobs").glob("*.json"))
        rows = [r for r in (load_job(j, run_hash) for j in jobs) if r]
        if len(rows) != 1000:
            return {}
        out = {}
        for n, ids in first.items():
            s = summarize_rows([r for r in rows if r["scene_id"] in ids])["forward"]["all"]
            out |= {f"{k}@{n}": f"{100 * s['mean'][k]:.1f}" for k in fwd_keys}
        return out

    def t4_row(step: int, mode: str) -> dict[str, str]:
        path = research / f"toolval-{run_name}-checkpoint-{step}-{mode}-n1000/jobs.jsonl"
        rows = [json.loads(line) for line in path.open()] if path.is_file() else []
        if len(rows) != 1000:
            return {}
        return {
            f"T4{mode}@{n}": f"{100 * mean(r['success'] for r in rows if r['scene_id'] in ids):.1f}"
            for n, ids in first.items()
        }

    def t5_map() -> dict[int, str]:
        path = root / "artifacts/t5/t5_eval.tsv"
        hits: dict[int, float] = {}
        seen: dict[int, int] = {}
        for line in path.open() if path.is_file() else ():
            name, mode, n, succ = line.split("\t")[:4]
            m = re.fullmatch(re.escape(run_name) + r"/checkpoint-(\d+)(#[sr]\d+)?", name)
            if m and mode == "t5":
                st = int(m.group(1))
                hits[st] = hits.get(st, 0.0) + int(n) * float(succ)
                seen[st] = seen.get(st, 0) + int(n)
        return {
            st: f"{100 * hits[st] / tot:.1f}"
            for st, tot in seen.items()
            if tot and tot % 308 == 0
        }

    ckpts = (research / run_name).glob("checkpoint-*")
    steps = sorted(int(p.name.rsplit("-", 1)[1]) for p in ckpts)
    t5_scores = t5_map()
    fwd_cols = [f"{k}@{n}" for n in ("400", "1000") for k in fwd_keys]
    t4_cols = [f"T4{m}@{n}" for n in ("400", "1000") for m in ("none", "all")]
    cols = fwd_cols + t4_cols + ["T5"]
    print("step\t" + "\t".join(cols))
    for st in steps:
        t5_entry = {"T5": t5_scores[st]} if st in t5_scores else {}
        row = forward_row(st) | t4_row(st, "none") | t4_row(st, "all") | t5_entry
        print(f"{st}\t" + "\t".join(row.get(c, "-") for c in cols))


if __name__ == "__main__":
    main()
