"""Strict single-variable FFPO & Shared-Advantage unified RL trainer.

Identical to `unified_grpo.py` in pools, RNG stream, rollouts, rewards, tool costs, and KL penalty
when `ffpo_lambda == 0` (= Scalar FAPO / Outcome GRPO). When `ffpo_lambda > 0`:
  - FFPO (`shared_advantage=False`): `A_act = A_g`, `A_pred = A_g + ffpo_lambda * GN(E)`
  - Shared-Advantage (`shared_advantage=True`): `A_act = A_pred = A_g + ffpo_lambda * GN(E)`
where `A_g` is TRL's group-normalized scalar advantage and `GN(E)` is group-normalized simulator
contact agreement (with trivial zero-contact shots zeroed when an object ball must move).
"""

import argparse
import os
from pathlib import Path
import random
from typing import Any
from unittest import mock
from urllib.parse import urlparse

from inverser.capo import capo_grpo, t5_grpo, tool_grpo, unified_grpo
from inverser.capo.fapo_v2_grpo import _needs_object_move
from inverser.capo.fwd_tools import ffpo_token_advantages
from inverser.runtime import file_sha256, write_json

GROUP = unified_grpo.GROUP
PLAN = unified_grpo.PLAN


def wrap_reward_with_events(base_reward_fn, state_holder: dict[str, Any]):
    """Run `unified_grpo.make_reward` unchanged while capturing per-completion effective `E_i`."""
    orig_score = capo_grpo.score_goal_completion

    def wrapped_reward(completion_ids, key, kind, *args, **kwargs):
        goal_evs: list[float | None] = []

        def spy_score(text, episode, *, mode, beta_e):
            r, shot = orig_score(text, episode, mode=mode, beta_e=beta_e)
            if shot is None:
                goal_evs.append(0.0)
            elif shot.get("zero_contact", 0.0) > 0.5 and _needs_object_move(episode.initial, episode.target):
                goal_evs.append(0.0)
            else:
                goal_evs.append(shot["event"])
            return r, shot

        with mock.patch.object(capo_grpo, "score_goal_completion", side_effect=spy_score):
            rewards = base_reward_fn(completion_ids, key, kind, *args, **kwargs)

        it = iter(goal_evs)
        state_holder["ffpo_events"] = [None if kd == "forward" else next(it) for kd in kind]
        state_holder["completion_ids"] = [list(x) for x in completion_ids]
        state_holder["kinds"] = list(kind)
        return rewards

    return wrapped_reward


def run_ffpo_grpo(
    rows_path: Path,
    split: Path,
    base: Path,
    adapter: Path,
    output: Path,
    *,
    t5_arm: str = "capo",
    base_arm: str = "capo",
    ffpo_lambda: float = 0.5,
    shared_advantage: bool = False,
    steps: int = 480,
    seed: int = 42,
    server_url: str,
    kl_beta: float = 0.04,
    count: int | None = None,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from trl import GRPOConfig, GRPOTrainer

    from inverser.wandb_tracker import start_wandb_run

    if not torch.cuda.is_available() or steps <= 0:
        raise ValueError("FFPO GRPO needs CUDA and positive steps")
    if os.environ.get("WANDB_MODE", "online").lower() != "online":
        raise ValueError("Unified runs log to W&B online; unset WANDB_MODE")
    output.mkdir(parents=True)
    pool = unified_grpo.pools(split, rows_path, count)
    t5_grpo.ROWS.update(pool["t5"])
    here = Path(__file__)
    mode_tag = "shared-adv" if shared_advantage else "ffpo"
    arm_name = f"{mode_tag}-lam{ffpo_lambda:g}" if ffpo_lambda != 0.0 else f"scalar-{base_arm}"
    settings = {
        "purpose": "Controlled FFPO vs Shared-Advantage pilot (matched to unified_grpo)",
        "arm": arm_name,
        "ffpo_lambda": ffpo_lambda,
        "shared_advantage": shared_advantage,
        "t5_arm": t5_arm,
        "base_arm": base_arm,
        "plan": PLAN,
        "group": GROUP,
        "no_tool_share": unified_grpo.NO_TOOL_SHARE,
        "rows": str(rows_path),
        "split": str(split),
        "adapter": str(adapter),
        "steps": steps,
        "seed": seed,
        "learning_rate": unified_grpo.LEARNING_RATE,
        "kl_beta": kl_beta,
        "sha256": {
            p.name: file_sha256(p)
            for p in (here, here.with_name("fwd_tools.py"), here.with_name("unified_grpo.py"))
        },
    }
    name = f"unified-{arm_name}-seed{seed}" + (f"-smoke{count}" if count else "")
    run = start_wandb_run(name=name, job_type="rl", config=settings, tags=["rl", "ffpo", arm_name], group="ffpo-pilot")
    if run is None:
        raise RuntimeError("W&B did not start; ensure WANDB_API_KEY is set")

    backbone = AutoModelForImageTextToText.from_pretrained(
        base, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    policy = PeftModel.from_pretrained(backbone, adapter, is_trainable=True, local_files_only=True)
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    dataset = Dataset.from_list(
        [{"prompt": row["prompt"], "images": row["images"], "key": key, "kind": "t5"} for key, row in pool["t5"].items()]
    ).with_transform(lambda b: b | {"images": [[t5_grpo.rgb(p) for p in names] for names in b["images"]]})
    rng = random.Random(seed)
    step_state: dict[str, Any] = {}
    tok = processor.tokenizer

    class FFPOTrainer(GRPOTrainer):
        def _generate_and_score_completions(self, inputs: list[dict]) -> dict:
            batch = unified_grpo.draw(rng, pool)
            if len(batch) != len(inputs):
                raise ValueError("Generation batch must hold the six groups of a step")
            self.unified_kinds = [x["kind"] for x in batch]
            self.unified_keys = [x["key"] for x in batch]
            out = super()._generate_and_score_completions(batch)
            if ffpo_lambda != 0.0 and "ffpo_events" in step_state:
                _, t_pad = out["completion_mask"].shape
                tok_adv = ffpo_token_advantages(
                    out["advantages"].tolist(),
                    step_state["ffpo_events"],
                    step_state["kinds"],
                    step_state["completion_ids"],
                    lambda xs: tok.batch_decode([[i] for i in xs]),
                    lam=ffpo_lambda,
                    shared=shared_advantage,
                    group_size=self.num_generations,
                    pad_len=t_pad,
                )
                out["advantages"] = torch.tensor(
                    tok_adv, dtype=out["advantages"].dtype, device=out["completion_mask"].device
                )
            return out

    config = GRPOConfig(
        output_dir=str(output),
        max_steps=steps,
        seed=seed,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=len(PLAN) * GROUP // 4,
        num_generations=GROUP,
        max_completion_length=1536,
        temperature=0.8,
        beta=kl_beta,
        learning_rate=unified_grpo.LEARNING_RATE,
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
        save_steps=unified_grpo.SAVE_EVERY,
        disable_tqdm=True,
        use_vllm=True,
        vllm_mode="server",
        vllm_server_base_url=server_url,
        vllm_importance_sampling_mode="token_truncate",
        generation_kwargs={"thinking_token_budget": 1024},
        vllm_group_port=51216 + urlparse(server_url).port - 18041,
    )
    base_rew = unified_grpo.make_reward(processor.tokenizer, t5_arm, pool, base_arm)
    trainer = FFPOTrainer(
        model=policy,
        reward_funcs=[
            wrap_reward_with_events(base_rew, step_state),
            tool_grpo.make_tool_cost(t5_grpo.OVER_BUDGET_COST, t5_grpo.MAX_TOOL_COST),
        ],
        args=config,
        processing_class=processor,
        train_dataset=dataset,
        rollout_func=unified_grpo.unified_rollout,
        callbacks=[unified_grpo.full_logger(run, output / "metrics.jsonl")],
    )
    write_json(output / "manifest.json", settings)
    result = trainer.train()
    trainer.save_model(str(output / "checkpoint"))
    run.finish()
    return {"status": "complete", "steps": result.global_step, **settings["sha256"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=Path, default=Path("data/research/inverser-t5-rl/rows.jsonl"))
    ap.add_argument("--split", type=Path, default=Path("data/research/inverser/rl"))
    ap.add_argument("--model-path", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--t5-reward", choices=unified_grpo.T5_ARMS, default="capo")
    ap.add_argument("--base-reward", choices=unified_grpo.BASE_ARMS, default="capo")
    ap.add_argument("--ffpo-lambda", type=float, default=0.5)
    ap.add_argument("--shared-advantage", action="store_true")
    ap.add_argument("--steps", type=int, default=480)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--count", type=int)
    ap.add_argument("--vllm-server-url", required=True)
    args = ap.parse_args()
    run_ffpo_grpo(
        args.rows,
        args.split,
        args.model_path,
        args.adapter,
        args.output,
        t5_arm=args.t5_reward,
        base_arm=args.base_reward,
        ffpo_lambda=args.ffpo_lambda,
        shared_advantage=args.shared_advantage,
        steps=args.steps,
        seed=args.seed,
        server_url=args.vllm_server_url,
        kl_beta=args.kl_beta,
        count=args.count,
    )


if __name__ == "__main__":
    main()
