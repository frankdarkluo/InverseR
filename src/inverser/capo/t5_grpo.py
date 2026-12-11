"""T5 tool RL (A5; docs/research/t5_rl_design.md, user-approved 2026-12-01).

GRPO on single T5 turns 2-3 of unknown tables (rows from scripts/build_t5_rl.py, whose teacher played the
earlier attempts) mixed with T4 rows of the RL split. Rollouts follow scripts/tool_t4_eval.py: T5 rows run
--mode t5 as artifacts/t5/eval_t5.sh does with MAX_CALLS=25 MAX_REPLAYS=8 (forced "1. Locate:", think 6144, 25 calls, 6 rollouts, 8 replays;
locate reads INITIAL, GOAL and the latest outcome; replay re-plays earlier attempts); T4 rows run tool RL's
--mode all. Tool results are environment tokens (env_mask 0). Reward = capo_grpo.score_goal_completion
(mode "outcome") on the row's own table after its earlier attempts (goal reward + tail + T5 improvement
credit), minus tool_grpo's v2 tool cost (replays are free within their budget). KL to the start adapter.
One trainer rank; rollouts on a TRL vLLM server (artifacts/t5/a5/run.sh).
"""

import functools
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Any
from urllib.parse import urlparse

from PIL import Image

from inverser.capo import capo_grpo, tool_grpo
from inverser.capo.capo_env import GoalEpisode
from inverser.capo.skills import MODE_TOOLS, tool_result
from inverser.runtime import file_sha256, write_json
from inverser.schemas import CueAction, Layout
from inverser.vlm_suite import VLMGoalInput

T5_PREFIX, T5_THINK, T5_CALLS, T5_ROLLOUTS, T5_REPLAYS = "1. Locate:", 6144, 25, 6, 8  # = MAX_CALLS=25 MAX_REPLAYS=8 eval_t5.sh
OVER_BUDGET_COST, MAX_TOOL_COST = 0.2, 1.0  # tool RL v2
SAVE_EVERY = 60
ROWS: dict[str, dict] = {}  # key -> row; the rollout and the reward find their rows by the dataset's key


def rgb(path: str) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


@functools.lru_cache(maxsize=64)
def table(friction: float = 1.0, restitution: float | None = None) -> Any:
    """A row's true table (build_t5_sft.simulator's physics); no arguments: the standard table (T4 rows)."""
    from inverser.physics import SnookerSimulator
    from inverser.schemas import PhysicsConfig

    c = PhysicsConfig()
    if restitution is None:
        return SnookerSimulator(c)
    return SnookerSimulator(PhysicsConfig.model_validate(c.model_dump() | {
        "sliding_friction": c.sliding_friction * friction,
        "rolling_friction": c.rolling_friction * friction,
        "cushion_restitution": restitution,
    }))


def t5_rows(path: Path, count: int | None = None) -> list[dict]:
    """build_t5_rl.py rows, image paths made absolute."""
    rows = []
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            row["images"] = [str(path.parent / p) for p in row["images"]]
            row["goal_image"] = str(path.parent / row["goal_image"])
            rows.append(row)
    return rows[:count]


def t4_rows(split: Path, n: int, seed: int) -> list[dict]:
    """n T4 scenes of the RL split as tool RL trains them (capo_grpo.rl_rows + the all-tools tag)."""
    found = capo_grpo.rl_rows(split, stage=3, task="T4", limit=None)
    rows = []
    for row in random.Random(seed).sample(found, min(n, len(found))):
        row["prompt"][0]["content"] += tool_grpo.tool_tag()
        label = row["label"]
        rows.append({"key": label["scene_id"], "prompt": row["prompt"], "images": row["images"],
                     "task": row["scene"]["goals"][0], "initial": label["initial"], "goal": label["goal"],
                     "physics": None, "replies": []})
    return rows


def t5_rollout(prompts: list, trainer: Any) -> dict[str, list]:
    """tool_grpo.tool_rollout's loop (that file stays unchanged: other runs pin its hash) with per-row tools:
    rows with earlier attempts run --mode t5, the others --mode all."""
    trainer.accelerator.wait_for_everyone()
    gen = trainer.vllm_generation
    kit = tool_grpo._tools()
    if len(kit["rollout"].sims) > 256:  # the model's own friction/restitution guesses, cached per pair
        kit["rollout"].sims.clear()
    client = tool_grpo._client(gen, trainer.args.vllm_server_base_url)
    tok = trainer.processing_class.tokenizer
    prompt_ids, images, _ = trainer._tokenize_prompts(prompts)
    features = client.image_features(images)
    rows = [ROWS[key] for key in trainer.t5_keys]
    sample = dict(
        n=1,
        temperature=gen.temperature,
        top_p=gen.top_p,
        top_k=gen.top_k,
        min_p=gen.min_p or 0.0,
        repetition_penalty=gen.repetition_penalty,
        logprobs=0,
    )

    def one(i: int) -> tuple[list[int], list[float], list[int], dict]:
        row, ids, logps, mask = rows[i], [], [], []
        t5 = "attempts" in row
        job = {"mode": "t5" if t5 else "all", "calls": 0, "rollouts": 0, "replays": 0, "errors": 0, "over": 0,
               "memory": {}, "forced": 0}
        if t5:
            job |= {"attempts": [(CueAction.model_validate(a), seen) for a, seen in row["attempts"]],
                    "outcome": row["outcome"]}
            located = [rgb(row["images"][0]), rgb(row["goal_image"])]  # the 2nd prompt image is GOAL|outcome
            think, max_calls, max_rollouts = T5_THINK, T5_CALLS, T5_ROLLOUTS
        else:
            located = images[i]
            think, max_calls, max_rollouts = tool_grpo.THINK_BUDGET, tool_grpo.MAX_CALLS, tool_grpo.MAX_ROLLOUTS

        def generate(room: int, kwargs: dict) -> list[int]:
            full = prompt_ids[i] + ids
            out = client.generate(
                prompts=[full],
                features=[gen._place_features(features[i], full)],
                max_tokens=room,
                generation_kwargs=kwargs,
                **sample,
            )
            new = out["completion_ids"][0]
            ids.extend(new)
            logps.extend(lp[0] for lp in out["logprobs"][0])
            mask.extend([1] * len(new))
            return new

        def env(text: str) -> None:
            new = tok.encode(text, add_special_tokens=False)
            ids.extend(new)
            logps.extend([0.0] * len(new))
            mask.extend([0] * len(new))

        if t5:
            env(T5_PREFIX)
        used = answer_used = 0
        while len(prompt_ids[i]) + len(ids) <= tool_grpo.CONTEXT - 64:
            thinking = "</think>" not in tok.decode(ids)
            if thinking and len(prompt_ids[i]) + len(ids) > tool_grpo.CONTEXT - tool_grpo.ANSWER_ROOM - 64:
                env(tool_grpo.CLOSE)
                job["forced"], thinking = 1, False
            room = think - used if thinking else tool_grpo.ANSWER_ROOM - answer_used
            new = generate(max(1, room), {"stop": ["</call>"], "include_stop_str_in_output": True})
            if thinking:
                used += len(new)
            else:
                answer_used += len(new)
            trace = tok.decode(ids)
            if thinking and "</think>" not in trace and "</call>" in tok.decode(new):
                with tool_grpo._lock:
                    res = tool_result(trace, job, located, kit["rollout"], kit["locate"], MODE_TOOLS[job["mode"]],
                                      max_calls, max_rollouts, T5_REPLAYS)
                job["over"] += res.startswith("error: call budget used up")
                env(("" if trace.endswith("\n") else "\n") + f"<result>{res}</result>")
                if used >= think:
                    env(tool_grpo.CLOSE)
                    job["forced"] = 1
            elif thinking and "</think>" not in trace and len(new) >= room:
                env(tool_grpo.CLOSE)
                job["forced"] = 1
            elif (
                "</think>" in trace
                and "</answer>" not in trace
                and len(new) >= room
                and answer_used < tool_grpo.ANSWER_ROOM
            ):
                continue
            else:
                break
        return ids, logps, mask, job

    with ThreadPoolExecutor(len(prompts)) as pool:
        runs = list(pool.map(one, range(len(prompts))))
    return {
        "prompt_ids": prompt_ids,
        "completion_ids": [run[0] for run in runs],
        "logprobs": [run[1] for run in runs],
        "env_mask": [run[2] for run in runs],
        **{
            f"tool_{key}": [run[3][key] for run in runs]
            for key in ("mode", "calls", "rollouts", "replays", "errors", "over", "forced")
        },
    }


def make_reward(tokenizer: Any):
    """The goal reward of each reply on its row's own table, after the row's earlier attempts."""

    def t5_reward(completion_ids, key, tool_mode, tool_calls, tool_rollouts, tool_replays, log_metric=None, **_):
        rewards, hits = [], []
        for ids, k in zip(completion_ids, key, strict=True):
            row = ROWS[k]
            episode = GoalEpisode(
                VLMGoalInput.model_validate(row["task"]),
                Layout.model_validate(row["initial"]),
                Layout.model_validate(row["goal"]),
                table(*(row["physics"] or ())),
            )
            for earlier in row["replies"]:  # the teacher's attempts, played as the evaluation plays them
                episode.step(earlier)
            answer = capo_grpo.decode_completion(tokenizer, ids)[1]
            reward, shot = capo_grpo.score_goal_completion(answer, episode, mode="outcome", beta_e=0.0)
            rewards.append(reward)
            hits.append(shot["success"] if shot else 0.0)
        if log_metric is not None:
            for mode, name in (("t5", "t5"), ("all", "t4")):
                on = [n for n, m in enumerate(tool_mode) if m == mode]
                if on:
                    log_metric(f"{name}/success", mean(hits[n] for n in on))
                    log_metric(f"{name}/goal_reward", mean(rewards[n] for n in on))
                    for field, values in (("calls", tool_calls), ("rollouts", tool_rollouts), ("replays", tool_replays)):
                        log_metric(f"{name}/{field}_per_completion", mean(values[n] for n in on))
        return rewards

    return t5_reward


def run_t5_grpo(
    rows_path: Path,
    split: Path,
    base: Path,
    adapter: Path,
    output: Path,
    *,
    steps: int,
    seed: int,
    server_url: str,
    kl_beta: float = 0.04,
    t4_share: float = 0.3,
    count: int | None = None,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from trl import GRPOConfig, GRPOTrainer

    from inverser.wandb_tracker import make_hf_wandb_callback

    if not torch.cuda.is_available() or steps <= 0 or not 0 <= t4_share < 1:
        raise ValueError("T5 GRPO needs CUDA, positive steps and a T4 share in [0, 1)")
    output.mkdir(parents=True)  # a new run needs a new directory
    t5 = t5_rows(rows_path, count)
    t4 = t4_rows(split, round(len(t5) * t4_share / (1 - t4_share)), seed)
    ROWS.update({row["key"]: row for row in t5 + t4})
    backbone = AutoModelForImageTextToText.from_pretrained(
        base, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    policy = PeftModel.from_pretrained(backbone, adapter, is_trainable=True, local_files_only=True)
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    processor.tokenizer.padding_side = "left"  # TRL left-pads prompts (see capo_grpo.run_grpo)
    dataset = Dataset.from_list(
        [{"prompt": row["prompt"], "images": row["images"], "key": row["key"]} for row in ROWS.values()]
    ).with_transform(lambda batch: batch | {"images": [[rgb(p) for p in names] for names in batch["images"]]})

    class T5Trainer(GRPOTrainer):
        def _generate_and_score_completions(self, inputs: list[dict]) -> dict:
            self.t5_keys = [x["key"] for x in inputs]  # TRL hands the rollout prompts in this order
            return super()._generate_and_score_completions(inputs)

    config = GRPOConfig(
        output_dir=str(output),
        max_steps=steps,
        seed=seed,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,  # two rollout groups per step, as in tool RL
        num_generations=capo_grpo.GROUP,
        max_completion_length=1536,
        temperature=0.8,
        beta=kl_beta,
        learning_rate=5e-6,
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
        vllm_group_port=51216 + urlparse(server_url).port - 18041,  # one port per server, as in tool RL
    )
    trainer = T5Trainer(
        model=policy,
        reward_funcs=[make_reward(processor.tokenizer), tool_grpo.make_tool_cost(OVER_BUDGET_COST, MAX_TOOL_COST)],
        args=config,
        processing_class=processor,
        train_dataset=dataset,
        rollout_func=t5_rollout,
        callbacks=[make_hf_wandb_callback(None, csv_path=output / "metrics.csv")],
    )
    here = Path(__file__)
    write_json(output / "manifest.json", {
        "purpose": "A5 T5 tool RL (docs/research/t5_rl_design.md)",
        "rows": str(rows_path),
        "rows_sha256": file_sha256(rows_path),
        "t4_split": str(split),
        "t5_rows": len(t5),
        "t4_rows": len(t4),
        "adapter": str(adapter),
        "adapter_sha256": file_sha256(adapter / "adapter_model.safetensors"),
        "steps": steps,
        "seed": seed,
        "kl_beta": kl_beta,
        "t5_budgets": {"prefix": T5_PREFIX, "think": T5_THINK, "calls": T5_CALLS, "rollouts": T5_ROLLOUTS, "replays": T5_REPLAYS},
        "tool_cost": {"rollout": tool_grpo.ROLLOUT_COST, "invalid": tool_grpo.INVALID_COST, "over_budget": OVER_BUDGET_COST, "max": MAX_TOOL_COST},
        "reward": "capo_grpo.score_goal_completion(mode='outcome') on the row's own table after its earlier attempts",
        "sha256": {path.name: file_sha256(path) for path in (here, here.with_name("tool_grpo.py"), here.with_name("skills.py"), here.with_name("capo_grpo.py"))},
    })
    result = trainer.train()
    trainer.save_model(str(output / "checkpoint"))
    return {"status": "complete", "steps": result.global_step, "t5_rows": len(t5), "t4_rows": len(t4)}
