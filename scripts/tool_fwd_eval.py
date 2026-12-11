"""Forward (T1-T3) evaluation across No-Tool (`none`), With-Tool (`calc` = locate+calc), and `rollout` ceiling.

- `none` / `calc`: offline vLLM generation (`calc` pauses at `</call>` and runs `fwd_tool_result`).
- `rollout`: deterministic visual-read upper bound (`FwdLocate` on the forward image + nominal Pooltool replay, CPU).
Writes per-scene scores to `--output/jobs.jsonl` and appends one summary line to `--tsv`.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from PIL import Image

from inverser.benchmark.vlm_suite import (
    CueAction,
    VLMForwardInput,
    VLMForwardOutput,
    forward_scores,
    forward_truth,
    invalid_forward_scores,
    parse_forward_answer,
)
from inverser.capo.capo_trainer import TAG_CAUSAL_PROMPT
from inverser.capo.fwd_tools import FWD_CALC_TAG, FwdLocate, fwd_tool_result
from inverser.physics import SimulationFailure, SnookerSimulator
from inverser.schemas import Layout, PhysicsConfig
from inverser.study import public_physics

CONTEXT = 8192
ANSWER_ROOM = 512
CLOSE = "\n</think>\n\n"


def _layout_from_blobs(blobs: list[tuple[str, float, float]]) -> Layout | None:
    cues = [b for b in blobs if b[0] == "cue"]
    reds = [b for b in blobs if b[0] != "cue"]
    if len(cues) != 1:
        return None
    balls = [{"ball_id": "cue", "kind": "cue", "status": "on_table", "xy_m": [cues[0][1], cues[0][2]]}]
    for k, (_, x, y) in enumerate(reds, start=1):
        balls.append({"ball_id": f"red_{k}", "kind": "red", "status": "on_table", "xy_m": [x, y]})
    return Layout.model_validate({"balls": balls})


def eval_rollout_ceiling(scenes: list[dict], labels: list[dict], public_dir: Path) -> tuple[list[dict], int, int]:
    sim = SnookerSimulator(PhysicsConfig())
    loc = FwdLocate(sim)
    table = public_physics(sim).table
    out_rows = []
    calls, errors = 0, 0
    for sc, lab in zip(scenes, labels, strict=True):
        fwd = VLMForwardInput.model_validate(sc["forward"])
        truth = VLMForwardOutput.model_validate(lab["truth"])
        calls += 1
        with Image.open(public_dir / fwd.image) as im:
            blobs = loc.positions(im)
        lay = _layout_from_blobs(blobs) if len(blobs) == fwd.ball_count else None
        pred = None
        if lay is not None:
            try:
                rep = sim.replay(lay, CueAction.model_validate(fwd.action))
                pred = forward_truth(lay, rep, sim.config, table)
            except (SimulationFailure, ValueError):
                pred = None
        if pred is None:
            errors += 1
            sc_dict = invalid_forward_scores()
        else:
            sc_dict = forward_scores(pred, truth, fwd.ball_radius_m)
        out_rows.append({"scene_id": sc["scene_id"], "valid": pred is not None, "scores": sc_dict})
    return out_rows, calls, errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, help="merged model dir (not needed for --mode rollout)")
    ap.add_argument("--mode", choices=("none", "calc", "rollout"), required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", type=Path, default=Path("data/research/inverser/valid"))
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--think-budget", type=int)
    ap.add_argument("--max-calls", type=int, default=8)
    ap.add_argument("--prefix", type=str)
    ap.add_argument("--gpu-memory", type=float, default=0.75)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tsv", type=Path, default=Path("artifacts/sft-unified/fwd_tools_valid1000.tsv"))
    args = ap.parse_args()

    public_dir = args.split / "public"
    with (public_dir / "scenes.jsonl").open() as f:
        scenes = [json.loads(line) for _, line in zip(range(args.offset + args.count), f)][args.offset :]
    with (args.split / "private/labels.jsonl").open() as f:
        labels = [json.loads(line) for _, line in zip(range(args.offset + args.count), f)][args.offset :]
    assert [s["scene_id"] for s in scenes] == [l["scene_id"] for l in labels]

    if args.mode == "rollout":
        rows, total_calls, total_errors = eval_rollout_ceiling(scenes, labels, public_dir)
    else:
        if args.model is None:
            ap.error("--model is required for --mode none and --mode calc")
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        think_budget = args.think_budget or (2048 if args.mode == "calc" else 1536)
        prefix = args.prefix if args.prefix is not None else ("1. Locate:" if args.mode == "calc" else "1. Read:")
        system = TAG_CAUSAL_PROMPT + (FWD_CALC_TAG if args.mode == "calc" else "")
        processor = AutoProcessor.from_pretrained(args.model)
        llm = LLM(
            model=str(args.model),
            dtype="bfloat16",
            max_model_len=CONTEXT,
            gpu_memory_utilization=args.gpu_memory,
            limit_mm_per_prompt={"image": 1},
            seed=args.seed,
            enforce_eager=True,
        )
        loc = FwdLocate(SnookerSimulator(PhysicsConfig()))
        prompts, imgs, jobs = [], [], []
        for sc in scenes:
            fwd = VLMForwardInput.model_validate(sc["forward"])
            messages = [
                {"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": fwd.prompt()}]},
            ]
            p = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompts.append(p)
            imgs.append(Image.open(public_dir / fwd.image).convert("RGB"))
            jobs.append({"gen": prefix, "used": 0, "answer_used": 0, "calls": 0, "errors": 0, "memory": {}, "done": False})

        while any(not j["done"] for j in jobs):
            todo = [i for i, j in enumerate(jobs) if not j["done"]]
            reqs, params = [], []
            for i in todo:
                j = jobs[i]
                if "</think>" not in j["gen"] and len(processor.tokenizer.encode(prompts[i] + j["gen"], add_special_tokens=False)) > CONTEXT - ANSWER_ROOM - 512:
                    j["gen"] += CLOSE
                thinking = "</think>" not in j["gen"]
                room = max(1, (think_budget - j["used"]) if thinking else (ANSWER_ROOM - j["answer_used"]))
                stop = ["</call>"] if (thinking and args.mode == "calc") else None
                reqs.append({"prompt": prompts[i] + j["gen"], "multi_modal_data": {"image": imgs[i]}})
                params.append(
                    SamplingParams(
                        temperature=args.temperature,
                        max_tokens=room,
                        stop=stop,
                        include_stop_str_in_output=bool(stop),
                        seed=args.seed,
                    )
                )
            outs = llm.generate(reqs, params, use_tqdm=False)
            for i, out in zip(todo, outs, strict=True):
                o = out.outputs[0]
                j = jobs[i]
                was_thinking = "</think>" not in j["gen"]
                j["gen"] += o.text
                if was_thinking:
                    j["used"] += len(o.token_ids)
                else:
                    j["answer_used"] += len(o.token_ids)
                thinking = "</think>" not in j["gen"]
                if thinking and args.mode == "calc" and o.text.endswith("</call>"):
                    res = fwd_tool_result(j["gen"], j, imgs[i], loc, max_calls=args.max_calls)
                    j["gen"] += ("" if j["gen"].endswith("\n") else "\n") + f"<result>{res}</result>"
                    if j["used"] >= think_budget:
                        j["gen"] += CLOSE
                elif thinking and o.finish_reason == "length":
                    j["gen"] += CLOSE
                elif not thinking and "</answer>" not in j["gen"] and o.finish_reason == "length" and j["answer_used"] < ANSWER_ROOM:
                    continue
                else:
                    j["done"] = True

        for im in imgs:
            im.close()
        rows = []
        total_calls = sum(j["calls"] for j in jobs)
        total_errors = sum(j["errors"] for j in jobs)
        for sc, lab, j in zip(scenes, labels, jobs, strict=True):
            fwd = VLMForwardInput.model_validate(sc["forward"])
            truth = VLMForwardOutput.model_validate(lab["truth"])
            text = "<think>\n" + j["gen"]
            ans_only = j["gen"].split("</think>", 1)[-1] if "</think>" in j["gen"] else j["gen"]
            try:
                pred = parse_forward_answer(ans_only, ball_count=fwd.ball_count, allow_json_fallback=False, lenient=True)
                sc_dict = forward_scores(pred, truth, fwd.ball_radius_m)
                valid = True
            except ValueError:
                sc_dict = invalid_forward_scores()
                valid = False
            rows.append(
                {
                    "scene_id": sc["scene_id"],
                    "valid": valid,
                    "calls": j["calls"],
                    "errors": j["errors"],
                    "text": text,
                    "scores": sc_dict,
                }
            )

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "jobs.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    pct = lambda k: 100 * mean(float(r["scores"][k]) for r in rows)
    valid_pct = 100 * mean(float(r["valid"]) for r in rows)
    err_rate = total_errors / max(1, total_calls)
    summary = {
        "name": args.name,
        "mode": args.mode,
        "n": len(rows),
        "valid": round(valid_pct, 2),
        "T1": round(pct("T1"), 2),
        "T2_set": round(pct("T2_cushion_set"), 2),
        "T2_seq": round(pct("T2"), 2),
        "T3_1r": round(pct("T3_1r"), 2),
        "T3_3r": round(pct("T3_3r"), 2),
        "S_total": round(pct("S_total"), 2),
        "S_total_3r": round(pct("S_total_3r"), 2),
        "calls_per_scene": round(total_calls / max(1, len(rows)), 3),
        "tool_error_rate": round(err_rate, 4),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    args.tsv.parent.mkdir(parents=True, exist_ok=True)
    header = "name\tmode\tn\tvalid\tT1\tT2_set\tT2_seq\tT3_1r\tT3_3r\tS_total\tS_total_3r\tcalls_per_scene\ttool_error_rate\n"
    if not args.tsv.exists():
        args.tsv.write_text(header)
    with args.tsv.open("a", encoding="utf-8") as f:
        f.write("\t".join(str(summary[k.strip()]) for k in header.strip().split("\t")) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
