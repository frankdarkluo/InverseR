"""T4 validation with think-time tools (tool pilot, arms C/D).

vLLM runs offline; generation pauses at </call>, the tool runs (inverser.capo.skills), its
<result>...</result> is appended and generation resumes, all inside <think>. Modes:
  none     the training system prompt, no tools (calls get an error result)
  calc     + the calc tag of build_sft_tools
  rollout  + the calc, rollout tag
Prompts match training and run-vlm-eval byte for byte (system TAG_CAUSAL_PROMPT, INITIAL and GOAL
images, query.prompt() + the image line). Scores the first valid <answer> on the true layout.
Appends one row per run to --tsv and writes per-scene rows to --output/jobs.jsonl.
--t5 --attempts 3: T5 with outcome feedback between attempts (any attempt counts); --t5 --samples 3
gives three precommitted shots instead. --oracle-locate: locate reports the true centres.
"""

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from build_inverser import _simulators  # noqa: E402
from build_sft_tools import TAGS  # noqa: E402

from inverser.capo.capo_env import GoalEpisode  # noqa: E402
from inverser.capo.capo_trainer import TAG_CAUSAL_PROMPT  # noqa: E402
from inverser.capo.skills import MODE_TOOLS, Locate, Rollout, tool_result  # noqa: E402
from inverser.capo.t5_feedback import feedback_pair, t5_feedback, t5_turn_prompt  # noqa: E402
from inverser.core.preview import render_layout  # noqa: E402
from inverser.metrics import endpoint_loss, score_endpoint  # noqa: E402
from inverser.physics import SimulationFailure, SnookerSimulator  # noqa: E402
from inverser.schemas import CueAction, Layout, PhysicsConfig  # noqa: E402
from inverser.benchmark.vlm_suite import VLMGoalInput, normalize_goal_reply  # noqa: E402

FIELDS = ("azimuth_deg", "cue_speed_mps", "tip_side", "tip_vertical")
CONTEXT = 16384  # all-tools traces plus tool results can pass 8k
IMAGE_TOKENS = 1300  # two 595x1024 renders expand to about 1,200 visual tokens


def shot(text: str) -> CueAction | None:
    answer = text.split("</think>")[-1]
    values = {k: re.search(f"<{k}>\\s*(-?[\\d.]+)\\s*</{k}>", answer) for k in FIELDS}
    if not all(values.values()):
        return None
    try:
        return CueAction(**{k: float(m.group(1)) for k, m in values.items()})
    except ValueError:
        return None


def kind(label: dict) -> str:
    if label["family"] == "free_roll":
        return "free_roll"
    if label["truth"] is None:  # unknown-friction rows keep the witness events, not forward truth
        return "contact" if any(e["event_type"] == "ball_ball" for e in label["events"]) else "cue_direct"
    return "contact" if label["truth"].get("first_contact") else "cue_direct"


def oracle_locate(layout: Layout) -> str:
    """Locate's reply built from the true centres (diagnosis: planning on exact positions)."""
    found = [("cue" if b.kind == "cue" else "red", *b.xy_m) for b in layout.balls if b.status == "on_table"]
    found.sort(key=lambda f: (f[0] != "cue", f[1], f[2]))
    return "; ".join(f"{kind} ({x:.4f}, {y:.4f})" for kind, x, y in found)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--mode", choices=("none", "calc", "rollout", "all", "t5"), required=True)
    ap.add_argument("--name", required=True, help="row label, e.g. RUN/checkpoint-600")
    ap.add_argument("--split", type=Path, default=Path("data/research/inverser/valid"))
    ap.add_argument("--count", type=int, default=400)
    ap.add_argument("--offset", type=int, default=0, help="skip this many rows (locked set: 400)")
    ap.add_argument("--think-budget", type=int, default=2048)
    # Budgets follow each trace style's teacher: C rollout traces use <=3 rollouts and <=10 calls,
    # C2 all-tools traces (locate + Gauss-Newton) use <=6 rollouts and <=14 calls.
    ap.add_argument("--max-calls", type=int, help="default 12, all mode 16")
    ap.add_argument("--max-rollouts", type=int, help="default 3, all mode 6")
    ap.add_argument("--max-replays", type=int, default=4, help="t5 mode: replays of earlier attempts per attempt")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tsv", type=Path, default=Path("artifacts/sft-tools/rolling.tsv"))
    ap.add_argument("--gpu-memory", type=float, default=0.85)
    ap.add_argument("--prefix", default="", help="forced start of the think, e.g. '1. Read:' (trace style)")
    ap.add_argument("--locate-split", type=Path, help="locate reads this split's renders (same names, e.g. "
                    "the 2048-px copy) while the model still sees --split")
    ap.add_argument("--samples", type=int, default=1, help="traces per scene (RSI sampling, docs/research/rsi_plan.md)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42, help="vLLM seed; resampling a policy already sampled needs a new one")
    ap.add_argument("--oracle-locate", action="store_true", help="locate reports the true centres (diagnosis)")
    ap.add_argument("--t5", action="store_true", help="score each scene's T5 goal instead of its T4 goal")
    ap.add_argument("--attempts", type=int, default=1, help="T5 attempts with feedback, built as capo_grpo._t5_turn")
    args = ap.parse_args()
    if args.attempts > 1 and not (args.t5 and args.samples == 1):
        ap.error("--attempts needs --t5 and one sample per scene")
    args.max_calls = args.max_calls or {"all": 16, "t5": 20}.get(args.mode, 12)
    args.max_rollouts = args.max_rollouts or (6 if args.mode in ("all", "t5") else 3)

    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    public = args.split / "public"
    with (public / "scenes.jsonl").open() as f:
        scenes = [json.loads(line) for _, line in zip(range(args.offset + args.count), f)][args.offset:]
    with (args.split / "private/labels.jsonl").open() as f:
        labels = [json.loads(line) for _, line in zip(range(args.offset + args.count), f)][args.offset:]
    assert [s["scene_id"] for s in scenes] == [lab["scene_id"] for lab in labels]
    processor = AutoProcessor.from_pretrained(args.model)
    system = TAG_CAUSAL_PROMPT + TAGS.get(args.mode, "")

    def chat(text: str) -> str:
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "image"}] + [{"type": "text", "text": text}]},
        ]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        assert prompt.endswith("<|im_start|>assistant\n<think>\n"), prompt[-60:]
        return prompt

    sim = SnookerSimulator(PhysicsConfig())  # the tools assume nominal physics: friction is unknown
    truth = _simulators()  # scoring uses each scene's own regime (unknown-friction rows differ)
    jobs = []
    for i, scene in enumerate(scenes):
        # Unknown-friction scenes ship only T5 (the schema forbids T4 with withheld parameters):
        # score the first attempt of its first turn, which differs from T4 only in task_id,
        # max_attempts and the withheld friction values.
        task = "T5_" if args.t5 else "T4_"
        goals = sorted(scene["goals"], key=lambda g: not g["task_id"].startswith(task))
        query = VLMGoalInput.model_validate(goals[0])
        prompt = chat(query.prompt() + "\nThe images in order are INITIAL and GOAL.")  # = t5_turn_prompt(query, [], False)
        images = [Image.open(public / name).convert("RGB") for name in (query.initial_image, query.goal_image)]
        located = images
        if args.locate_split:
            located = [Image.open(args.locate_split / "public" / name).convert("RGB") for name in (query.initial_image, query.goal_image)]
        if args.oracle_locate:
            located = [Layout.model_validate(labels[i][key]) for key in ("initial", "goal")]
        for k in range(args.samples):
            jobs.append(dict(i=i, k=k, prompt=prompt, images=images, located=located, gen=args.prefix, used=0, answer_used=0, calls=0, rollouts=0, errors=0, forced=False, done=False, memory={}))
            if args.attempts > 1:
                lab = labels[i]
                initial, target = (Layout.model_validate(lab[key]) for key in ("initial", "goal"))
                with Image.open(public / query.goal_image) as image:
                    goal_png = image.copy()  # feedback_pair gets the PNG as capo_grpo._t5_turn decodes it
                episode = GoalEpisode(query, initial, target, truth[lab["regime"]])
                jobs[-1].update(query=query, goal_png=goal_png, history=[], turns=[], episode=episode)

    llm = LLM(
        model=str(args.model),
        dtype="bfloat16",
        max_model_len=CONTEXT,
        gpu_memory_utilization=args.gpu_memory,
        limit_mm_per_prompt={"image": 2},
        enable_prefix_caching=True,
        enforce_eager=True,
        seed=args.seed,
    )
    rollout = Rollout(sim, signed=args.mode in ("all", "t5"))  # the all-tools format reports signed misses
    locate = oracle_locate if args.oracle_locate else Locate(sim)
    outcome_locator = Locate(sim)  # t5: reads a clean render of each outcome (no rings or dots)
    answer_room = 320  # tokens for </think> + <answer> once thinking is over
    tokenizer = processor.tokenizer

    def finish(j: dict) -> None:
        """T4: the job is over. T5 with feedback: play the reply on the true table and, while the
        episode goes on, restart the job on the next turn's prompt and images (capo_grpo._t5_turn)."""
        j["done"] = True
        if "episode" not in j:
            return
        episode, replays = j["episode"], []

        def capture(action: CueAction):
            replays.append(episode.simulator.replay(episode.initial, action))
            return replays[-1]

        attempt = episode.step(normalize_goal_reply(j["gen"].split("</think>")[-1]), replay_action=capture)
        j["turns"].append(dict(success=attempt.success, loss_radii=attempt.loss_radii, calls=j["calls"], rollouts=j["rollouts"], replays=j.get("replays", 0), errors=j["errors"], forced=j["forced"], tokens=j["used"], text=j["gen"]))
        if args.mode == "t5":  # what locate: outcome reads, and what replay compares against
            seen = None
            if attempt.outcome is not None:
                if args.oracle_locate:
                    seen = [("cue" if b.kind == "cue" else "red", *b.xy_m) for b in attempt.outcome.balls if b.xy_m is not None]
                else:
                    seen = outcome_locator.positions(render_layout(attempt.outcome, episode.table)[0])
            j.setdefault("attempts", []).append(None if seen is None or attempt.action is None else (attempt.action, seen))
            j["outcome"] = None if seen is None else "; ".join(f"{k} ({x:.4f}, {y:.4f})" for k, x, y in seen)
        if episode.done or len(j["turns"]) >= args.attempts:
            return
        feedback, latest = t5_feedback(episode, replays[-1] if replays else None)
        j["history"].append(feedback)
        second = j["goal_png"].convert("RGB") if latest is None else feedback_pair(j["goal_png"], latest)
        j.update(
            prompt=chat(t5_turn_prompt(j["query"], j["history"], with_outcome=latest is not None)),
            images=[j["images"][0], second],
            image_tokens=IMAGE_TOKENS + 600,  # the GOAL|outcome image is about 1.5x as wide as GOAL
            gen=args.prefix, used=0, answer_used=0, calls=0, rollouts=0, replays=0, errors=0, forced=False, done=False, memory={},
        )

    while active := [j for j in jobs if not j["done"]]:
        params = []
        for j in active:
            # Tool results are not generated tokens, so a long trace can outgrow the context: close the
            # think early instead of letting one request fail the whole batch.
            length = len(tokenizer(j["prompt"] + j["gen"])["input_ids"]) + j.get("image_tokens", IMAGE_TOKENS)
            if "</think>" not in j["gen"] and length > CONTEXT - answer_room - 64:
                j["gen"] += "\n</think>\n\n"
                j["forced"] = True
            if length > CONTEXT - 64:
                finish(j)
        active = [j for j in active if not j["done"]]
        if not active:
            break
        for j in active:
            room = answer_room - j["answer_used"] if "</think>" in j["gen"] else args.think_budget - j["used"]
            params.append(
                SamplingParams(temperature=args.temperature, max_tokens=max(1, room), stop=["</call>"], include_stop_str_in_output=True)
            )
        outs = llm.generate(
            [{"prompt": j["prompt"] + j["gen"], "multi_modal_data": {"image": j["images"]}} for j in active],
            params,
            use_tqdm=False,
        )
        for j, out in zip(active, outs):
            o = out.outputs[0]
            was_thinking = "</think>" not in j["gen"]
            j["gen"] += o.text
            if was_thinking:
                j["used"] += len(o.token_ids)
            else:
                j["answer_used"] += len(o.token_ids)
            thinking = "</think>" not in j["gen"]
            if thinking and o.text.endswith("</call>"):
                res = tool_result(j["gen"], j, j["located"], rollout, locate, MODE_TOOLS[args.mode], args.max_calls, args.max_rollouts, args.max_replays)
                j["gen"] += f"\n<result>{res}</result>"
                if j["used"] >= args.think_budget:
                    j["gen"] += "\n</think>\n\n"
                    j["forced"] = True
            elif thinking and o.finish_reason == "length":
                j["gen"] += "\n</think>\n\n"  # think budget spent: close it and ask for the answer
                j["forced"] = True
            elif not thinking and "</answer>" not in j["gen"] and o.finish_reason == "length" and j["answer_used"] < answer_room:
                continue
            else:
                finish(j)

    rows, losses = [], []
    for j in jobs:
        scene, label = scenes[j["i"]], labels[j["i"]]
        action = shot(j["gen"])
        success, loss = False, None
        if action is not None:
            try:
                goal = Layout.model_validate(label["goal"])
                end = truth[label["regime"]].replay(Layout.model_validate(label["initial"]), action).goal
                success = bool(score_endpoint(end, goal, sim.config.ball_radius_m).success)
                diag = math.hypot(sim.config.table_width_m, sim.config.table_length_m)
                loss = endpoint_loss(end, goal, ball_radius_m=sim.config.ball_radius_m, table_diagonal_m=diag)
            except (SimulationFailure, ValueError):
                pass
        aims = re.findall(r"azimuth = (?:[^\n;]*?= )?(-?[\d.]+) deg; stick (-?[\d.]+) m/s", j["gen"])
        copied = None
        if aims and action is not None:
            copied = (float(aims[-1][0]), float(aims[-1][1])) == (
                round(action.azimuth_deg, 4),
                round(action.cue_speed_mps, 4),
            )
        rows.append(
            dict(
                scene_id=scene["scene_id"],
                sample=j["k"],
                kind=kind(label),
                success=success,
                loss_radii=loss,
                valid=action is not None,
                calls=j["calls"],
                rollouts=j["rollouts"],
                tool_errors=j["errors"],
                forced_close=j["forced"],
                tokens=j["used"],
                copied=copied,
                text=j["gen"],
            )
        )
        if "turns" in j:  # T5 with feedback: the episode decides; tool counts add up over attempts
            turns = j["turns"]
            found = [t["loss_radii"] for t in turns if t["loss_radii"] is not None]
            loss = min(found, default=None)
            rows[-1].update(
                success=any(t["success"] for t in turns),
                loss_radii=loss,
                attempt_success=[t["success"] for t in turns],
                **{key: sum(t[src] for t in turns) for key, src in (("calls", "calls"), ("rollouts", "rollouts"), ("tool_errors", "errors"), ("tokens", "tokens"))},
                forced_close=any(t["forced"] for t in turns),
                history=j["history"],
                texts=[t["text"] for t in turns],
            )
        if loss is not None:
            losses.append(loss)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "jobs.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    n = len(rows)
    by = {k: [r for r in rows if r["kind"] == k] for k in ("contact", "cue_direct", "free_roll")}
    calls = sum(r["calls"] for r in rows)
    copied = [r["copied"] for r in rows if r["copied"] is not None]
    cols = {
        "run": args.name,
        "mode": args.mode,
        "n": n,
        "succ": sum(r["success"] for r in rows) / n,
        **{f"succ_{k}": (sum(r["success"] for r in v) / len(v) if v else float("nan")) for k, v in by.items()},
        "median_miss_r": statistics.median(losses) if losses else float("nan"),
        "invalid": sum(not r["valid"] for r in rows) / n,
        "calls_per_scene": calls / n,
        "rollouts_per_scene": sum(r["rollouts"] for r in rows) / n,
        "tool_error_rate": sum(r["tool_errors"] for r in rows) / calls if calls else 0.0,
        "copy_fidelity": sum(copied) / len(copied) if copied else float("nan"),
        "forced_close": sum(r["forced_close"] for r in rows) / n,
        "median_tokens": statistics.median(r["tokens"] for r in rows),
    }
    new = not args.tsv.exists()
    args.tsv.parent.mkdir(parents=True, exist_ok=True)
    with args.tsv.open("a") as f:
        if new:
            f.write("\t".join(cols) + "\n")
        f.write("\t".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in cols.values()) + "\n")
    print(json.dumps(cols))


if __name__ == "__main__":
    main()
