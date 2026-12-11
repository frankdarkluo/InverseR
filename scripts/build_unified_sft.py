"""Unified SFT corpus (T1-T5, each row once): every C2 row plus the T5 rows of inverser-sft-t5c.
With --c2-rows N it keeps a random N of the C2 rows instead (seed 42), e.g. the T5 top-up corpus
inverser-sft-t5mix: the T5 rows plus as many original rows, forward and inverse in their original mix.

t5c's anchor rows are byte-identical copies of C2 rows, so only its T5 rows (images under images/t5/) are kept.
Images are hard-linked: the trainer refuses image paths that leave the corpus, and symlinks resolve outside it.

Usage: PYTHONPATH=src build_unified_sft.py [--output data/research/inverser-sft-unified] [--c2-rows N]
"""

import argparse
import json
import os
import random
import shutil
from pathlib import Path

from inverser.runtime import file_sha256

C2 = Path("data/research/inverser-sft-tools-C2")
T5 = Path("data/research/inverser-sft-t5c")


def read(corpus: Path) -> tuple[dict, list[str]]:
    manifest = json.loads((corpus / "manifest.json").read_text())
    assert manifest["schema_version"] == "inverser-sft-v2" and manifest["split"] == "train", corpus
    assert file_sha256(corpus / "sft.jsonl") == manifest["artifact_sha256"]["sft.jsonl"], corpus
    lines = (corpus / "sft.jsonl").read_text(encoding="utf-8").rstrip("\n").split("\n")
    assert len(lines) == manifest["sft_examples"]["total"], corpus
    return manifest, lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=Path("data/research/inverser-sft-unified"))
    ap.add_argument("--c2", type=Path, default=C2, help="C2 / forward-tools corpus")
    ap.add_argument("--t5", type=Path, default=T5, help="T5 SFT corpus (keeps images/t5/ rows)")
    ap.add_argument("--c2-rows", type=int, help="a random sample of this many C2 rows (default: all of them)")
    args = ap.parse_args()
    out = args.output
    c2_dir, t5_dir = args.c2, args.t5
    c2_manifest, c2 = read(c2_dir)
    t5_manifest, t5_all = read(t5_dir)
    keep = [json.loads(line)["image_paths"][0].startswith("images/t5/") for line in t5_all]
    t5 = [line for line, k in zip(t5_all, keep) if k]
    assert len(t5) == t5_manifest["summary"]["t5_rows"]
    if c2_dir == C2 and t5_dir == T5:
        assert {line for line, k in zip(t5_all, keep) if not k} <= set(c2), "t5c anchors must be C2 rows"

    out.mkdir(parents=True)  # never overwrite a corpus
    shutil.copytree(c2_dir / "images", out / "images", copy_function=os.link)
    shutil.copytree(t5_dir / "images" / "t5", out / "images" / "t5", copy_function=os.link)
    if args.c2_rows is not None:
        c2 = random.Random(42).sample(c2, args.c2_rows)
    rows = c2 + t5
    for line in rows:
        for rel in json.loads(line)["image_paths"]:
            assert (out / rel).is_file(), rel
    (out / "sft.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    manifest = {
        "dataset": out.name,
        "schema_version": "inverser-sft-v2",
        "split": "train",
        "source": {
            "c2": str(c2_dir),
            "c2_sha256": c2_manifest["artifact_sha256"]["sft.jsonl"],
            "t5": str(t5_dir),
            "t5_sha256": t5_manifest["artifact_sha256"]["sft.jsonl"],
        },
        "builder_sha256": file_sha256(Path(__file__)),
        "sft_examples": {"total": len(rows), "c2": len(c2), "t5": len(t5),
                         "c2_forward": sum(len(json.loads(line)["image_paths"]) == 1 for line in c2)},
        "c2_sample": {"rows": args.c2_rows, "seed": 42} if args.c2_rows is not None else None,
        "artifact_sha256": {"sft.jsonl": file_sha256(out / "sft.jsonl")},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["sft_examples"]))


if __name__ == "__main__":
    main()
