"""Unified tool RL over T1-T5 (user, 12-06): one GRPO run trains forward, T4 and T5 together, 1:1:1.

Every optimizer step draws six rollout groups of eight: one forward anchor/twin pair (FAPO's paired
forward reward, as tool RL v2), one T4 scene with tools and one without (v2's --mode all / none, with
its prompts and budgets), and two A5 rows (T5 turns 2-3 on unknown tables, A5's budgets). Rollouts reuse
tool_grpo.tool_rollout (forward, T4) and t5_grpo.t5_rollout (T5) unchanged. Rewards reuse capo_grpo's
scorers: forward and T4 in capo mode (FAPO, as v2), T5 in outcome mode as A5 (arm "outcome") or in capo
mode (arm "capo": FAPO's contact gate on T5 as well), each plus v2's tool cost. base_arm="outcome" scores
forward and T4 in outcome mode as well (with the T5 arm "outcome": the outcome-GRPO baseline). Unlike v2 there is no
DAPO resampling of flat groups (a flat group of the six just adds no gradient). Constant learning rate,
KL to the start adapter; every logged number goes to W&B (online) and to metrics.jsonl.
tool_grpo.py, t5_grpo.py and capo_grpo.py stay byte-identical: other runs pin their hashes.
"""

import json
import os
import random
from pathlib import Path
from statistics import mean, pstdev
from typing import Any
from urllib.parse import urlparse

from inverser.capo import capo_grpo, t5_grpo, tool_grpo
from inverser.capo.capo_env import GoalEpisode
from inverser.physics import SnookerSimulator
from inverser.runtime import file_sha256, write_json
from inverser.schemas import Layout, PhysicsConfig
from inverser.vlm_suite import VLMForwardInput, VLMForwardOutput, VLMGoalInput

GROUP = capo_grpo.GROUP
PLAN = ("forward", "forward", "t4_tools", "t4_none", "t5", "t5")  # a step's six groups: anchor, twin, ...
KINDS = ("forward", "t4_tools", "t4_none", "t5")
T5_ARMS = ("outcome", "capo")
BASE_ARMS = ("capo", "outcome")  # forward and T4: FAPO as v2 (arms outcome / capo), or the outcome reward
NO_TOOL_SHARE = 0.5  # v2: this share of T4 scenes trains under --mode none
LEARNING_RATE = 5e-6
SAVE_EVERY = 60


def pools(split: Path, rows_path: Path, count: int | None) -> dict[str, Any]:
    """The rows each kind draws from: v2's forward pairs and T4 scenes of the RL split, A5's T5 rows."""
    forward = capo_grpo.rl_rows(split, stage=3, task="forward", limit=count)
    tools, plain = [], []
    for row in capo_grpo.rl_rows(split, stage=3, task="T4", limit=count):
        if tool_grpo.without_tools(row["label"]["scene_id"], NO_TOOL_SHARE):
            plain.append(row)
        else:
            row["prompt"][0]["content"] += tool_grpo.tool_tag()
            tools.append(row)
    pairs = capo_grpo.complete_twins(forward)
    t5 = t5_grpo.t5_rows(rows_path, count)
    if not (pairs and tools and plain and len(t5) >= 2):
        raise ValueError("Every kind needs rows: a forward twin pair, T4 scenes with and without tools, two T5 rows")
    return {
        "forward": {row["label"]["scene_id"]: row for row in forward},
        "pairs": pairs,
        "t4_tools": tools,
        "t4_none": plain,
        "t4": {row["label"]["scene_id"]: row for row in tools + plain},
        "t5": {row["key"]: row for row in t5},
    }


def draw(rng: random.Random, pool: dict[str, Any]) -> list[dict]:
    """One step's batch in PLAN order, each row repeated for its group of GROUP rollouts."""
    anchor, twin = rng.choice(pool["pairs"])
    picks = [
        (pool["forward"][anchor], "forward", anchor),
        (pool["forward"][twin], "forward", twin),
        *((row, kind, row["label"]["scene_id"]) for kind in ("t4_tools", "t4_none") for row in [rng.choice(pool[kind])]),
        *((pool["t5"][key], "t5", key) for key in rng.sample(sorted(pool["t5"]), 2)),
    ]
    batch = []
    for row, kind, key in picks:
        item = {"prompt": row["prompt"], "images": [t5_grpo.rgb(p) for p in row["images"]], "key": key, "kind": kind}
        # One dict per completion: TRL writes each rollout's tool fields into its input dict, so a shared
        # dict would give the whole group its last completion's tool cost (constant, cancelled by the group norm).
        batch.extend(dict(item) for _ in range(GROUP))
    return batch


def unified_rollout(prompts: list, trainer: Any) -> dict[str, list]:
    """TRL rollout_func: tool_grpo.tool_rollout on the forward and T4 groups, t5_grpo.t5_rollout on the T5
    groups, merged back into batch order (fields only one of them returns are 0 elsewhere)."""
    kinds, keys = trainer.unified_kinds, trainer.unified_keys
    t5 = [i for i, kind in enumerate(kinds) if kind == "t5"]
    rest = [i for i, kind in enumerate(kinds) if kind != "t5"]
    parts = [(rest, tool_grpo.tool_rollout([prompts[i] for i in rest], trainer))]
    trainer.t5_keys = [keys[i] for i in t5]
    parts.append((t5, t5_grpo.t5_rollout([prompts[i] for i in t5], trainer)))
    merged: dict[str, list] = {}
    for field in set().union(*(out.keys() for _, out in parts)):
        column: list = [0] * len(prompts)
        for idx, out in parts:
            for i, value in zip(idx, out.get(field, [0] * len(idx)), strict=True):
                column[i] = value
        merged[field] = column
    return merged


def make_reward(tokenizer: Any, t5_arm: str, pool: dict[str, Any], base_arm: str = "capo"):
    """Forward pairs and T4 in base_arm's mode (capo = FAPO), A5's T5 scoring in t5_arm's mode; logs per-kind numbers."""
    standard = SnookerSimulator(PhysicsConfig())
    cost = tool_grpo.make_tool_cost(t5_grpo.OVER_BUDGET_COST, t5_grpo.MAX_TOOL_COST)

    def unified_reward(completion_ids, key, kind, tool_mode, tool_calls, tool_rollouts, tool_errors, tool_over,
                       tool_forced, tool_replays, log_metric=None, **_):
        rewards, valid, hits, events, forward = [], [], [], [], []
        for n, (ids, k, kd) in enumerate(zip(completion_ids, key, kind, strict=True)):
            _, answer, thought = capo_grpo.decode_completion(tokenizer, ids)
            if kd == "forward":
                row = pool["forward"][k]
                radius = VLMForwardInput.model_validate(row["scene"]["forward"]).ball_radius_m
                truth = VLMForwardOutput.model_validate(row["label"]["truth"])
                reward, prediction = capo_grpo.score_forward_completion(
                    answer, truth, radius, mode=base_arm, reasoning_tokens=thought
                )
                forward.append((n, reward, prediction, truth, radius))
                valid.append(prediction is not None)
                hits.append(None)
                events.append(capo_grpo.event_agreement(prediction, truth) if prediction is not None else None)
            else:
                if kd == "t5":
                    row, mode = pool["t5"][k], t5_arm
                    episode = GoalEpisode(
                        VLMGoalInput.model_validate(row["task"]),
                        Layout.model_validate(row["initial"]),
                        Layout.model_validate(row["goal"]),
                        t5_grpo.table(*(row["physics"] or ())),
                    )
                    for earlier in row["replies"]:  # the teacher's attempts, played as the evaluation plays them
                        episode.step(earlier)
                else:
                    row, mode = pool["t4"][k], base_arm
                    episode = GoalEpisode(
                        VLMGoalInput.model_validate(row["scene"]["goals"][0]),
                        Layout.model_validate(row["label"]["initial"]),
                        Layout.model_validate(row["label"]["goal"]),
                        standard,
                    )
                reward, shot = capo_grpo.score_goal_completion(answer, episode, mode=mode, beta_e=0.0)
                valid.append(shot is not None)
                hits.append(shot["success"] if shot else 0.0)
                events.append(shot["event"] if shot else None)
            rewards.append(reward)
        # FAPO's twin contrast: the anchor group comes first, its twin second (PLAN)
        a, b = forward[:GROUP], forward[GROUP:]
        if len(a) == len(b) == GROUP:
            left, right = capo_grpo.pair_shaped_rewards(
                [(r, p) for _, r, p, _, _ in a], [(r, p) for _, r, p, _, _ in b], (a[0][3], b[0][3]), a[0][4]
            )
            for (n, *_), shaped in zip(a + b, left + right, strict=True):
                rewards[n] = shaped
        if log_metric is not None:
            costs = cost(completion_ids, tool_mode, tool_calls, tool_rollouts, tool_errors, tool_over, tool_forced)
            totals = [r + c for r, c in zip(rewards, costs, strict=True)]
            for name in KINDS:
                on = [n for n, kd in enumerate(kind) if kd == name]
                if not on:
                    continue
                part = [rewards[n] for n in on]
                log_metric(f"{name}/reward_mean", mean(part))
                log_metric(f"{name}/reward_std", pstdev(part))
                log_metric(f"{name}/reward_min", min(part))
                log_metric(f"{name}/reward_max", max(part))
                log_metric(f"{name}/tool_cost_mean", mean(costs[n] for n in on))
                log_metric(f"{name}/total_reward_mean", mean(totals[n] for n in on))
                log_metric(f"{name}/valid_rate", mean(valid[n] for n in on))
                agreed = [events[n] for n in on if events[n] is not None]
                if agreed:
                    log_metric(f"{name}/event_agreement", mean(agreed))
                if name != "forward":
                    log_metric(f"{name}/success", mean(hits[n] for n in on))
                groups = [[totals[n] for n in on[j : j + GROUP]] for j in range(0, len(on), GROUP)]
                log_metric(f"{name}/frac_zero_std", mean(pstdev(g) == 0 for g in groups))
                spread = [(t - mean(g)) / (pstdev(g) + 1e-4) for g in groups for t in g]  # scale_rewards="group"
                log_metric(f"{name}/advantage_max", max(spread))
                log_metric(f"{name}/advantage_min", min(spread))
            on = [n for n, kd in enumerate(kind) if kd == "t5"]
            for field, values in (("calls", tool_calls), ("rollouts", tool_rollouts), ("replays", tool_replays),
                                  ("errors", tool_errors), ("over_budget", tool_over), ("forced_close", tool_forced)):
                log_metric(f"t5/{field}_per_completion", mean(values[n] for n in on))
        return rewards

    return unified_reward


def full_logger(run: Any, path: Path) -> Any:
    """Every numeric entry TRL logs (its own metrics and the reward functions' log_metric ones) goes to W&B
    and to metrics.jsonl; wandb_tracker's step callback keeps only a fixed set of keys."""
    from transformers import TrainerCallback

    class FullLog(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs or not state.is_world_process_zero:
                return
            row = {k: float(v) for k, v in logs.items() if isinstance(v, int | float) and v == v}
            row["global_step"] = state.global_step
            with path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            run.log(row, step=state.global_step)

    return FullLog()


def run_unified_grpo(
    rows_path: Path,
    split: Path,
    base: Path,
    adapter: Path,
    output: Path,
    *,
    t5_arm: str,
    steps: int,
    seed: int,
    server_url: str,
    kl_beta: float = 0.04,
    count: int | None = None,
    base_arm: str = "capo",
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from trl import GRPOConfig, GRPOTrainer

    from inverser.wandb_tracker import start_wandb_run

    if not torch.cuda.is_available() or steps <= 0 or t5_arm not in T5_ARMS:
        raise ValueError("Unified GRPO needs CUDA, positive steps and a T5 arm in " + str(T5_ARMS))
    if base_arm not in BASE_ARMS or (base_arm == "outcome" and t5_arm != "outcome"):
        raise ValueError("base_arm is capo, or outcome together with the T5 arm outcome (the outcome-GRPO baseline)")
    if os.environ.get("WANDB_MODE", "online").lower() != "online":
        raise ValueError("The unified runs log to W&B online; unset WANDB_MODE")
    output.mkdir(parents=True)  # a new run needs a new directory
    pool = pools(split, rows_path, count)
    t5_grpo.ROWS.update(pool["t5"])  # t5_rollout finds its rows by key
    here = Path(__file__)
    settings = {
        "purpose": "unified tool RL over T1-T5 (artifacts/unified-rl/run.sh)",
        "t5_arm": t5_arm,
        "base_arm": base_arm,
        "plan": PLAN,
        "group": GROUP,
        "no_tool_share": NO_TOOL_SHARE,
        "rows": str(rows_path),
        "rows_sha256": file_sha256(rows_path),
        "split": str(split),
        "split_manifest_sha256": file_sha256(split / "manifest.json"),
        "pool_sizes": {"forward_pairs": len(pool["pairs"]), "t4_tools": len(pool["t4_tools"]),
                       "t4_none": len(pool["t4_none"]), "t5": len(pool["t5"])},
        "adapter": str(adapter),
        "adapter_sha256": file_sha256(adapter / "adapter_model.safetensors"),
        "steps": steps,
        "seed": seed,
        "learning_rate": LEARNING_RATE,
        "lr_scheduler": "constant",
        "kl_beta": kl_beta,
        "tool_cost": {"rollout": tool_grpo.ROLLOUT_COST, "invalid": tool_grpo.INVALID_COST,
                      "over_budget": t5_grpo.OVER_BUDGET_COST, "max": t5_grpo.MAX_TOOL_COST},
        "sha256": {p.name: file_sha256(p) for p in (here, *(here.with_name(n) for n in (
            "tool_grpo.py", "t5_grpo.py", "capo_grpo.py", "skills.py")))},
    }
    arm = t5_arm if base_arm == "capo" else "outcome-all"  # outcome-all: the outcome reward on every task
    name = f"unified-{arm}-seed{seed}" + (f"-smoke{count}" if count else "")  # smoke runs stay apart
    run = start_wandb_run(name=name, job_type="rl", config=settings,
                          tags=["rl", "unified", arm], group="unified-rl")
    if run is None:
        raise RuntimeError("W&B did not start; the unified runs must log online (WANDB_API_KEY in .env)")
    backbone = AutoModelForImageTextToText.from_pretrained(
        base, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    policy = PeftModel.from_pretrained(backbone, adapter, is_trainable=True, local_files_only=True)
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    processor.tokenizer.padding_side = "left"  # TRL left-pads prompts (see capo_grpo.run_grpo)
    # TRL's sampler only paces the steps: each step's batch comes from draw().
    dataset = Dataset.from_list(
        [{"prompt": row["prompt"], "images": row["images"], "key": key, "kind": "t5"} for key, row in pool["t5"].items()]
    ).with_transform(lambda batch: batch | {"images": [[t5_grpo.rgb(p) for p in names] for names in batch["images"]]})
    rng = random.Random(seed)

    class UnifiedTrainer(GRPOTrainer):
        def _generate_and_score_completions(self, inputs: list[dict]) -> dict:
            batch = draw(rng, pool)
            if len(batch) != len(inputs):
                raise ValueError("The generation batch must hold the six groups of a step")
            self.unified_kinds = [x["kind"] for x in batch]
            self.unified_keys = [x["key"] for x in batch]
            return super()._generate_and_score_completions(batch)

    config = GRPOConfig(
        output_dir=str(output),
        max_steps=steps,
        seed=seed,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=len(PLAN) * GROUP // 4,  # one generation batch = the six groups of a step
        num_generations=GROUP,
        max_completion_length=1536,
        temperature=0.8,
        beta=kl_beta,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="constant",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        scale_rewards="group",
        loss_type="dapo",
        report_to=[],
        remove_unused_columns=False,
        logging_steps=1,
        save_strategy="steps",
        save_steps=SAVE_EVERY,
        disable_tqdm=True,
        use_vllm=True,
        vllm_mode="server",
        vllm_server_base_url=server_url,
        vllm_importance_sampling_mode="token_truncate",
        generation_kwargs={"thinking_token_budget": 1024},  # forward rollouts, as v2 (T4/T5 pass their own)
        vllm_group_port=51216 + urlparse(server_url).port - 18041,  # one port per server, as in tool RL
    )
    trainer = UnifiedTrainer(
        model=policy,
        reward_funcs=[make_reward(processor.tokenizer, t5_arm, pool, base_arm),
                      tool_grpo.make_tool_cost(t5_grpo.OVER_BUDGET_COST, t5_grpo.MAX_TOOL_COST)],
        args=config,
        processing_class=processor,
        train_dataset=dataset,
        rollout_func=unified_rollout,
        callbacks=[full_logger(run, output / "metrics.jsonl")],
    )
    write_json(output / "manifest.json", settings)
    result = trainer.train()
    trainer.save_model(str(output / "checkpoint"))
    run.finish()
    return {"status": "complete", "steps": result.global_step, **settings["pool_sizes"]}
