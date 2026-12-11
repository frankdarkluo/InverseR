"""Inject VideoPkg-style error-recovery segments into Billiards SFT tool traces (`--share 0.15`).

Inserts one `failed <call> -> real tool error <result> -> 1-line fix -> original <call>` segment into a
deterministic hash-chosen share of tool rows across Forward (`locate+calc`), T4 (`all`) and T5 (`t5`).
Train with `--mask-tool-results --mask-failed-calls` so failed calls stay in context with zero loss.

Usage:
  PYTHONPATH=src envs/main/bin/python scripts/build_inverser_recover.py \
    --input data/research/inverser-sft-v4 --output data/research/inverser-sft-v4-recover [--share 0.15]
"""

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from inverser.capo.fwd_tools import FwdLocate, fwd_tool_result
from inverser.capo.skills import MODE_TOOLS, Locate, Rollout, calc, tool_result
from inverser.physics import SnookerSimulator
from inverser.runtime import file_sha256
from inverser.schemas import PhysicsConfig

SEED = 42
CALL_RE = re.compile(r"<call>(calc|rollout|locate|replay):\s*(.*?)</call>\n<result>(.*?)</result>", re.S)
BUDGETS = {
    "fwd_calc": (8, 0, 1536),    # (max_calls, max_rollouts, think_token_cap_approx_chars)
    "t4_all": (16, 6, 5120),
    "t5": (25, 6, 6144),
}
MIX = {
    "fwd_calc": {"unsupported": 45, "syntax": 35, "bad_locate": 12, "no_rollout": 8},
    "t4_all": {"args": 38, "unsupported": 32, "range": 16, "syntax": 14},
    "t5": {"unsupported": 40, "args": 20, "syntax": 16, "range": 14, "early": 10},
}
FIX = {
    "args": "Rollout requires az, v, side, and vert:",
    "range": "Cue speed v must be in (0, 3] m/s and tip offsets within [-0.5, 0.5] (norm <= 0.5):",
    "syntax": "Calc takes name = expression statements only, without inline '= result':",
    "unsupported": "Calc supports only numbers, + - * / **, sqrt, hypot, heading, cosd, sind, wrap, abs, min, max:",
    "bad_locate": "Forward prompts have one image; call locate: initial:",
    "no_rollout": "Rollout is unavailable here; derive positions with calc:",
    "early": "No prior attempt has run yet, so outcome and replay are unavailable:",
}
SIM = ROLLOUT = SIGNED = LOCATE = FWD_LOCATE = None


def _init() -> None:
    global SIM, ROLLOUT, SIGNED, LOCATE, FWD_LOCATE
    SIM = SnookerSimulator(PhysicsConfig())
    ROLLOUT, SIGNED = Rollout(SIM), Rollout(SIM, signed=True)
    LOCATE, FWD_LOCATE = Locate(SIM), FwdLocate(SIM)


def draw(key: str, salt: str, n: int) -> int:
    return int(hashlib.sha256(f"{SEED}:{salt}:{key}".encode()).hexdigest()[:8], 16) % n


def row_kind(row: dict) -> str:
    comp = row["completion"][0]["content"]
    if "<call>" not in comp:
        return "no_tool"
    imgs = row["image_paths"]
    if len(imgs) == 1:
        return "fwd_calc"
    if imgs[0].startswith("images/t5/"):
        return "t5"
    return "t4_all"


def make_faulty_call(kind: str, tool: str, src: str, key: str) -> tuple[str, str] | None:
    if kind == "bad_locate" and tool == "locate":
        return "locate", "goal"
    if kind == "no_rollout" and tool == "calc":
        return "rollout", "az = 90.0; v = 1.0; side = 0.00; vert = 0.00"
    if kind == "args" and tool == "rollout":
        return "rollout", re.sub(r";\s*vert\s*=\s*-?[\d.]+", "", src)
    if kind == "range" and tool == "rollout":
        pick = draw(key, "range", 3)
        if pick == 0:
            return "rollout", re.sub(r"\bv\s*=\s*-?[\d.]+", "v = 0.0000", src, count=1)
        if pick == 1:
            return "rollout", re.sub(r"\bv\s*=\s*-?[\d.]+", "v = 9.5000", src, count=1)
        return "rollout", re.sub(r"\bside\s*=\s*-?[\d.]+", "side = 0.90", src, count=1)
    if kind == "syntax" and tool == "calc":
        first = src.split(";")[0].strip()
        if "=" not in first:
            return None
        # Fail on statement #0 so calc's persistent memory is untouched before the fix.
        return "calc", f"{first} = 0.0; " + src
    if kind == "unsupported" and tool == "calc":
        first_var = re.match(r"\s*([A-Za-z_]\w*)\s*=", src)
        var = first_var.group(1) if first_var else "x"
        pick = draw(key, "unsup", 3)
        if pick == 0 and "cosd(" in src:
            return "calc", f"_bad = cos(0.5); " + src
        if pick == 1:
            return "calc", f"{var} += 0; " + src
        return "calc", f"_bad = atan2(1, 1); " + src
    return None


def inject_one(args: tuple[dict, str, Path]) -> tuple[dict, str | None]:
    row, kind_r, root = args
    content = row["completion"][0]["content"]
    think, rest_part = content.split("</think>", 1)
    body = think[len("<think>\n") :]
    calls = list(CALL_RE.finditer(body))
    max_calls, max_rollouts, tok_cap = BUDGETS[kind_r]
    if len(calls) + 1 > max_calls:
        return row, None

    key = kind_r + "|" + "|".join(row["image_paths"])
    weights = MIX[kind_r]
    ordered_kinds = sorted(weights, key=lambda k: draw(key, f"ord:{k}", 10_000) / max(1, weights[k]))
    is_turn1_t5 = kind_r == "t5" and "-fb" not in row["image_paths"][1]

    imgs = [Image.open(root / rel) for rel in row["image_paths"]]
    try:
        for err_kind in ordered_kinds:
            if err_kind == "early" and not is_turn1_t5:
                continue
            if err_kind in ("args", "range"):
                n_roll = sum(m.group(1) == "rollout" for m in calls)
                if n_roll == 0 or n_roll + 1 > max_rollouts:
                    continue
                spots = [m for m in calls if m.group(1) == "rollout"]
            elif err_kind == "bad_locate":
                spots = [m for m in calls if m.group(1) == "locate"]
            elif err_kind == "early":
                spots = calls[:1]
            else:
                spots = [m for m in calls if m.group(1) == "calc"]
            if not spots:
                continue

            m = spots[draw(key, f"spot:{err_kind}", len(spots))]
            if err_kind == "early":
                faulty = ("locate", "outcome") if draw(key, "early_t", 2) == 0 else ("replay", "attempt = 1")
            else:
                faulty = make_faulty_call(err_kind, m.group(1), m.group(2), key)
            if faulty is None:
                continue

            # Replay memory and counts up to m.start() so error dispatch matches evaluation byte-for-byte.
            job = {"calls": 0, "rollouts": 0, "replays": 0, "errors": 0, "memory": {}}
            for prev in calls:
                if prev.start() >= m.start():
                    break
                if prev.group(1) == "calc":
                    got = calc(prev.group(2), job["memory"])
                    assert got == prev.group(3), (got, prev.group(3))
                elif prev.group(1) == "rollout":
                    job["rollouts"] += 1
                elif prev.group(1) == "replay":
                    job["replays"] += 1
                job["calls"] += 1

            bad_tag = f"<call>{faulty[0]}: {faulty[1]}</call>"
            prefix = body[: m.start()] + bad_tag
            if kind_r == "fwd_calc":
                err_res = fwd_tool_result(prefix, job, imgs[0], FWD_LOCATE, max_calls=max_calls)
            else:
                mode_key = "t5" if kind_r == "t5" else "all"
                err_res = tool_result(
                    prefix, job, imgs, SIGNED, LOCATE, MODE_TOOLS[mode_key], max_calls, max_rollouts, max_replays=8
                )
            if not err_res.startswith("error:") or "budget" in err_res:
                continue

            new_body = body[: m.start()] + f"{bad_tag}\n<result>{err_res}</result>\n{FIX[err_kind]} " + body[m.start() :]
            # Approximate generated token check (~3.5 chars/token excluding <result> blocks).
            gen_only = re.sub(r"<result>.*?</result>", "", new_body, flags=re.S)
            if len(gen_only) > tok_cap * 3.6:
                continue

            # Verify every subsequent calc call in new_body still produces the exact stored <result>.
            mem_check: dict[str, float] = {}
            ok = True
            for cm in CALL_RE.finditer(new_body):
                if cm.group(3).startswith("error:"):
                    continue
                if cm.group(1) == "calc":
                    if calc(cm.group(2), mem_check) != cm.group(3):
                        ok = False
                        break
            if not ok:
                continue

            out_row = json.loads(json.dumps(row))
            out_row["completion"][0]["content"] = f"<think>\n{new_body}</think>{rest_part}"
            return out_row, err_kind
    finally:
        for im in imgs:
            im.close()
    return row, None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--share", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    src = args.input.resolve()
    src_manifest = json.loads((src / "manifest.json").read_text())
    rows = [json.loads(line) for line in (src / "sft.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    args.output.mkdir(parents=True)
    for r in rows:
        for rel in r["image_paths"]:
            dst = args.output / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(src / rel, dst)
                except OSError:
                    os.symlink((src / rel).resolve(), dst)

    kinds = [row_kind(r) for r in rows]
    chosen = [
        i
        for i, (r, k) in enumerate(zip(rows, kinds, strict=True))
        if k != "no_tool" and draw(k + "|" + "|".join(r["image_paths"]), "pick", 10_000) < args.share * 10_000
    ]
    with ProcessPoolExecutor(args.workers, initializer=_init) as pool:
        injected = list(pool.map(inject_one, [(rows[i], kinds[i], args.output) for i in chosen], chunksize=16))

    counts = Counter()
    for idx, (new_row, err_kind) in zip(chosen, injected, strict=True):
        rows[idx] = new_row
        counts[err_kind or "skipped"] += 1

    out_jsonl = args.output / "sft.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    manifest = {
        **src_manifest,
        "dataset": args.output.name,
        "source_corpus": str(args.input),
        "source_sha256": src_manifest["artifact_sha256"],
        "builder_sha256": file_sha256(Path(__file__)),
        "recover": {
            "share": args.share,
            "rows_chosen": len(chosen),
            "inserted": {k: v for k, v in counts.items() if k != "skipped"},
            "skipped": counts.get("skipped", 0),
            "train_with": "--mask-tool-results --mask-failed-calls",
        },
        "artifact_sha256": {"sft.jsonl": file_sha256(out_jsonl)},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["recover"]))


if __name__ == "__main__":
    main()
