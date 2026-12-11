"""FAPO-v2 Unified RL trainer across Forward (T1-T3), T4, and T5.

Drop-in companion to `unified_grpo.py` (`vllm_mode="server"` + PEFT adapter) that fixes all four causes of
Forward (T1-T3) RL degradation while leaving locked files (`unified_grpo.py`, `tool_grpo.py`, `capo_grpo.py`,
`capo_env.py`, `t5_grpo.py`, `skills.py`) byte-identical:
1. Isomorphic Forward rollouts: `fwd_calc` (`FwdLocate + calc` inside `<think>`) and `fwd_none` (`No-Tool`),
   annealed from `--fwd-no-tool-share` (default 0.40) to `--fwd-no-tool-end` (default 0.60).
2. Metric-aligned `forward_reward_v2` (exact T1 + ordered T2 sequence + multi-scale 1r/3r/exp T3).
3. Zero-partner-noise `pair_shaped_rewards_v2` (all-pairs mean twin contrast).
4. Exact per-group DAPO token normalization (`FAPOV2Trainer`) so short Forward/No-Tool groups receive
   equal per-group gradient scale alongside 5,000-token T5 episodes.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import random
from statistics import mean, pstdev
import threading
from typing import Any
from urllib.parse import urlparse

from inverser.benchmark.vlm_suite import VLMForwardInput, VLMForwardOutput, VLMGoalInput, parse_forward_answer
from inverser.capo import capo_grpo, t5_grpo, tool_grpo, unified_grpo
from inverser.capo.capo_env import GoalEpisode
from inverser.capo.fwd_tools import (
    FWD_CALC_TAG,
    FwdLocate,
    ffpo_token_advantages,
    forward_reward_v2,
    fwd_tool_result,
    group_length_scales,
    pair_shaped_rewards_v2,
)
from inverser.physics import SnookerSimulator
from inverser.runtime import file_sha256, write_json
from inverser.schemas import Layout, PhysicsConfig

GROUP = unified_grpo.GROUP
PLAN = unified_grpo.PLAN
FWD_THINK, FWD_MAX_CALLS = 1536, 8
FWD_CALC_PREFIX = "1. Locate:"
FWD_NONE_PREFIX = "1. Read:"
_fwd_lock = threading.Lock()
_fwd_loc: FwdLocate | None = None


def _get_fwd_locate() -> FwdLocate:
    global _fwd_loc
    if _fwd_loc is None:
        _fwd_loc = FwdLocate(SnookerSimulator(PhysicsConfig()))
    return _fwd_loc


def draw_v2(
    rng: random.Random,
    pool: dict[str, Any],
    fwd_no_tool_p: float,
) -> list[dict]:
    """One step's 6-group batch in PLAN order; forward anchor & twin share `fwd_calc` or `fwd_none`."""
    anchor, twin = rng.choice(pool["pairs"])
    use_fwd_none = rng.random() < fwd_no_tool_p
    fwd_mode = "fwd_none" if use_fwd_none else "fwd_calc"

    def _fwd_item(key: str) -> tuple[dict, str, str]:
        base_row = pool["forward"][key]
        prompt = [dict(m) for m in base_row["prompt"]]
        if fwd_mode == "fwd_calc":
            prompt[0] = {**prompt[0], "content": prompt[0]["content"] + FWD_CALC_TAG}
        return {**base_row, "prompt": prompt}, "forward", key

    picks = [
        _fwd_item(anchor),
        _fwd_item(twin),
        *((row, kind, row["label"]["scene_id"]) for kind in ("t4_tools", "t4_none") for row in [rng.choice(pool[kind])]),
        *((pool["t5"][key], "t5", key) for key in rng.sample(sorted(pool["t5"]), 2)),
    ]
    batch = []
    for row, kind, key in picks:
        item = {
            "prompt": row["prompt"],
            "images": [t5_grpo.rgb(p) for p in row["images"]],
            "key": key,
            "kind": kind,
            "fwd_mode": fwd_mode if kind == "forward" else "",
        }
        batch.extend(dict(item) for _ in range(GROUP))
    return batch


def _fwd_rollout(prompts: list, fwd_modes: list[str], trainer: Any) -> dict[str, list]:
    """Think-time vLLM rollout loop for Forward (`fwd_calc` with FwdLocate+calc or `fwd_none`)."""
    gen = trainer.vllm_generation
    client = tool_grpo._client(gen, trainer.args.vllm_server_base_url)
    tok = trainer.processing_class.tokenizer
    prompt_ids, images, _ = trainer._tokenize_prompts(prompts)
    features = client.image_features(images)
    loc = _get_fwd_locate()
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
        ids: list[int] = []
        logps: list[float] = []
        mask: list[int] = []
        job = {"calls": 0, "rollouts": 0, "errors": 0, "over": 0, "memory": {}, "forced": 0}

        def generate(room: int, kwargs: dict | None) -> list[int]:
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

        is_calc = fwd_modes[i] == "fwd_calc"
        env(FWD_CALC_PREFIX if is_calc else FWD_NONE_PREFIX)
        used = answer_used = 0
        while len(prompt_ids[i]) + len(ids) <= tool_grpo.CONTEXT - 64:
            thinking = "</think>" not in tok.decode(ids)
            if thinking and len(prompt_ids[i]) + len(ids) > tool_grpo.CONTEXT - tool_grpo.ANSWER_ROOM - 64:
                env(tool_grpo.CLOSE)
                job["forced"], thinking = 1, False
            room = FWD_THINK - used if thinking else tool_grpo.ANSWER_ROOM - answer_used
            stop_kw = {"stop": ["</call>"], "include_stop_str_in_output": True} if (thinking and is_calc) else None
            new = generate(max(1, room), stop_kw)
            if thinking:
                used += len(new)
            else:
                answer_used += len(new)
            trace = tok.decode(ids)
            if thinking and is_calc and "</think>" not in trace and "</call>" in tok.decode(new):
                with _fwd_lock:
                    res = fwd_tool_result(trace, job, images[i][0], loc, max_calls=FWD_MAX_CALLS)
                job["over"] += res.startswith("error: call budget used up")
                env(("" if trace.endswith("\n") else "\n") + f"<result>{res}</result>")
                if used >= FWD_THINK:
                    env(tool_grpo.CLOSE)
                    job["forced"] = 1
            elif thinking and "</think>" not in trace and len(new) >= room:
                env(tool_grpo.CLOSE)
                job["forced"] = 1
            elif "</think>" in trace and "</answer>" not in trace and len(new) >= room and answer_used < tool_grpo.ANSWER_ROOM:
                continue
            else:
                break
        return ids, logps, mask, job

    with ThreadPoolExecutor(len(prompts)) as ex:
        runs = list(ex.map(one, range(len(prompts))))
    return {
        "prompt_ids": prompt_ids,
        "completion_ids": [r[0] for r in runs],
        "logprobs": [r[1] for r in runs],
        "env_mask": [r[2] for r in runs],
        "tool_mode": fwd_modes,
        **{f"tool_{k}": [r[3][k] for r in runs] for k in ("calls", "rollouts", "errors", "over", "forced")},
    }


def fapo_v2_rollout(prompts: list, trainer: Any) -> dict[str, list]:
    """Dispatches Forward (`fwd_calc`/`fwd_none`), T4 (`tool_grpo.tool_rollout`), and T5 (`t5_grpo.t5_rollout`)."""
    kinds, keys, fwd_modes = trainer.unified_kinds, trainer.unified_keys, trainer.unified_fwd_modes
    fwd_idx = [i for i, kd in enumerate(kinds) if kd == "forward"]
    t4_idx = [i for i, kd in enumerate(kinds) if kd in ("t4_tools", "t4_none")]
    t5_idx = [i for i, kd in enumerate(kinds) if kd == "t5"]
    parts = []
    if fwd_idx:
        trainer.accelerator.wait_for_everyone()
        parts.append((fwd_idx, _fwd_rollout([prompts[i] for i in fwd_idx], [fwd_modes[i] for i in fwd_idx], trainer)))
    if t4_idx:
        parts.append((t4_idx, tool_grpo.tool_rollout([prompts[i] for i in t4_idx], trainer)))
    if t5_idx:
        trainer.t5_keys = [keys[i] for i in t5_idx]
        parts.append((t5_idx, t5_grpo.t5_rollout([prompts[i] for i in t5_idx], trainer)))
    merged: dict[str, list] = {}
    for field in set().union(*(out.keys() for _, out in parts)):
        col: list = [0] * len(prompts)
        for idx, out in parts:
            for i, val in zip(idx, out.get(field, [0] * len(idx)), strict=True):
                col[i] = val
        merged[field] = col
    return merged


def _needs_object_move(initial: Layout, goal: Layout) -> bool:
    """True when at least one non-cue object ball changes status or moves by > 0.25r in the goal."""
    init_reds = {b.ball_id: (b.status, b.xy_m) for b in initial.balls if b.kind != "cue"}
    for b in goal.balls:
        if b.kind == "cue" or b.ball_id not in init_reds:
            continue
        st0, xy0 = init_reds[b.ball_id]
        if b.status != st0:
            return True
        if xy0 is not None and b.xy_m is not None and ((b.xy_m[0] - xy0[0]) ** 2 + (b.xy_m[1] - xy0[1]) ** 2) > 0.007**2:
            return True
    return False


def score_forward_v2(
    answer: str,
    truth: VLMForwardOutput,
    radius_m: float,
    ball_count: int,
    *,
    mode: str = "capo",
    reasoning_tokens: int = 0,
) -> tuple[float, VLMForwardOutput | None, float | None]:
    try:
        pred = parse_forward_answer(answer, ball_count=ball_count, allow_json_fallback=False, lenient=False)
    except ValueError:
        return 0.0, None, None
    alpha = 1.0 if mode == "outcome" else 0.25
    fr = forward_reward_v2(pred, truth, radius_m, alpha=alpha, reasoning_tokens=reasoning_tokens, budget=FWD_THINK)
    return max(0.0, fr.total), pred, fr.event


def make_fapo_v2_reward(
    tokenizer: Any,
    t5_arm: str,
    pool: dict[str, Any],
    base_arm: str = "capo",
    *,
    beta_e: float = 0.0,
    fixed_forward: bool = True,
    state_holder: dict[str, Any] | None = None,
):
    standard = SnookerSimulator(PhysicsConfig())
    cost = tool_grpo.make_tool_cost(t5_grpo.OVER_BUDGET_COST, t5_grpo.MAX_TOOL_COST)
    fwd_mode = "capo" if fixed_forward else base_arm

    def reward_fn(
        completion_ids,
        key,
        kind,
        tool_mode,
        tool_calls,
        tool_rollouts,
        tool_errors,
        tool_over,
        tool_forced,
        tool_replays,
        log_metric=None,
        **_,
    ):
        rewards, valid, hits, events, ffpo_evs, forward = [], [], [], [], [], []
        for n, (ids, k, kd) in enumerate(zip(completion_ids, key, kind, strict=True)):
            _, answer, thought = capo_grpo.decode_completion(tokenizer, ids)
            if kd == "forward":
                row = pool["forward"][k]
                fwd_in = VLMForwardInput.model_validate(row["scene"]["forward"])
                truth = VLMForwardOutput.model_validate(row["label"]["truth"])
                r, pred, ev = score_forward_v2(
                    answer, truth, fwd_in.ball_radius_m, fwd_in.ball_count, mode=fwd_mode, reasoning_tokens=thought
                )
                forward.append((n, r, pred, truth, fwd_in.ball_radius_m))
                valid.append(pred is not None)
                hits.append(None)
                events.append(ev)
                ffpo_evs.append(None)
            else:
                if kd == "t5":
                    row, mode = pool["t5"][k], t5_arm
                    init_lay = Layout.model_validate(row["initial"])
                    goal_lay = Layout.model_validate(row["goal"])
                    episode = GoalEpisode(
                        VLMGoalInput.model_validate(row["task"]),
                        init_lay,
                        goal_lay,
                        t5_grpo.table(*(row["physics"] or ())),
                    )
                    for earlier in row["replies"]:
                        episode.step(earlier)
                else:
                    row, mode = pool["t4"][k], base_arm
                    init_lay = Layout.model_validate(row["label"]["initial"])
                    goal_lay = Layout.model_validate(row["label"]["goal"])
                    episode = GoalEpisode(
                        VLMGoalInput.model_validate(row["scene"]["goals"][0]),
                        init_lay,
                        goal_lay,
                        standard,
                    )
                r, shot = capo_grpo.score_goal_completion(answer, episode, mode=mode, beta_e=beta_e)
                valid.append(shot is not None)
                hits.append(shot["success"] if shot else 0.0)
                ev_raw = shot["event"] if shot else None
                events.append(ev_raw)
                # Guard against trivial zero-contact forecasts when an object ball must move to reach the goal.
                if shot is None or (shot.get("zero_contact", 0.0) > 0.5 and _needs_object_move(init_lay, goal_lay)):
                    ffpo_evs.append(0.0)
                else:
                    ffpo_evs.append(ev_raw)
            rewards.append(r)

        if state_holder is not None:
            state_holder["ffpo_events"] = ffpo_evs
            state_holder["completion_ids"] = [list(x) for x in completion_ids]
            state_holder["kinds"] = list(kind)

        a, b = forward[:GROUP], forward[GROUP:]
        if len(a) == len(b) == GROUP:
            left, right = pair_shaped_rewards_v2(
                [(r, p) for _, r, p, _, _ in a], [(r, p) for _, r, p, _, _ in b], (a[0][3], b[0][3]), a[0][4]
            )
            for (n, *_), shaped in zip(a + b, left + right, strict=True):
                rewards[n] = shaped

        if log_metric is not None:
            costs = cost(completion_ids, tool_mode, tool_calls, tool_rollouts, tool_errors, tool_over, tool_forced)
            totals = [r + c for r, c in zip(rewards, costs, strict=True)]
            for name in unified_grpo.KINDS:
                on = [n for n, kd in enumerate(kind) if kd == name]
                if not on:
                    continue
                part = [rewards[n] for n in on]
                log_metric(f"{name}/reward_mean", mean(part))
                log_metric(f"{name}/reward_std", pstdev(part))
                log_metric(f"{name}/total_reward_mean", mean(totals[n] for n in on))
                log_metric(f"{name}/valid_rate", mean(valid[n] for n in on))
                agreed = [events[n] for n in on if events[n] is not None]
                if agreed:
                    log_metric(f"{name}/event_agreement", mean(agreed))
                if name != "forward":
                    log_metric(f"{name}/success", mean(hits[n] for n in on))
        return rewards

    return reward_fn


def run_fapo_v2_grpo(
    rows_path: Path,
    split: Path,
    base: Path,
    adapter: Path,
    output: Path,
    *,
    t5_arm: str = "capo",
    base_arm: str = "capo",
    beta_e: float = 0.0,
    ffpo_lambda: float = 0.0,
    shared_advantage: bool = False,
    fixed_forward: bool = True,
    steps: int = 900,
    seed: int = 42,
    server_url: str,
    kl_beta: float = 0.04,
    fwd_no_tool_share: float = 0.40,
    fwd_no_tool_end: float = 0.60,
    group_length_norm: bool = True,
    count: int | None = None,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from trl import GRPOConfig, GRPOTrainer

    from inverser.wandb_tracker import start_wandb_run

    valid_arms = ("capo", "outcome", "additive")
    if not torch.cuda.is_available() or steps <= 0 or t5_arm not in valid_arms or base_arm not in valid_arms:
        raise ValueError("FAPO-v2 / FFPO GRPO needs CUDA, positive steps and arms in " + str(valid_arms))
    if os.environ.get("WANDB_MODE", "online").lower() != "online":
        raise ValueError("The unified runs log to W&B online; unset WANDB_MODE")
    output.mkdir(parents=True)
    pool = unified_grpo.pools(split, rows_path, count)
    t5_grpo.ROWS.update(pool["t5"])
    here = Path(__file__)
    settings = {
        "purpose": "FFPO / FAPO-v2 unified tool RL over T1-T5",
        "t5_arm": t5_arm,
        "base_arm": base_arm,
        "beta_e": beta_e,
        "ffpo_lambda": ffpo_lambda,
        "shared_advantage": shared_advantage,
        "fixed_forward": fixed_forward,
        "plan": PLAN,
        "group": GROUP,
        "fwd_no_tool_share": fwd_no_tool_share,
        "fwd_no_tool_end": fwd_no_tool_end,
        "group_length_norm": group_length_norm,
        "rows": str(rows_path),
        "split": str(split),
        "adapter": str(adapter),
        "steps": steps,
        "seed": seed,
        "kl_beta": kl_beta,
        "sha256": {
            p.name: file_sha256(p)
            for p in (here, here.with_name("fwd_tools.py"), here.with_name("unified_grpo.py"))
        },
    }
    if ffpo_lambda != 0.0:
        tag_mode = "shared-adv" if shared_advantage else "ffpo"
        arm = f"{tag_mode}-lam{ffpo_lambda:g}-{base_arm}"
    else:
        arm = f"fapo-v2-{t5_arm}" if base_arm == "capo" else f"fapo-v2-{base_arm}"
    name = f"{arm}-seed{seed}" + (f"-smoke{count}" if count else "")
    run = start_wandb_run(name=name, job_type="rl", config=settings, tags=["rl", "ffpo", arm], group="ffpo")
    if run is None:
        raise RuntimeError("W&B did not start; set WANDB_API_KEY in .env")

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

    class FAPOV2Trainer(GRPOTrainer):
        def _generate_and_score_completions(self, inputs: list[dict]) -> dict:
            frac = min(1.0, max(0.0, self.state.global_step / max(1, steps)))
            p_none = fwd_no_tool_share + frac * (fwd_no_tool_end - fwd_no_tool_share)
            batch = draw_v2(rng, pool, p_none)
            if len(batch) != len(inputs):
                raise ValueError("Generation batch must hold the six groups of a step")
            self.unified_kinds = [x["kind"] for x in batch]
            self.unified_keys = [x["key"] for x in batch]
            self.unified_fwd_modes = [x["fwd_mode"] for x in batch]
            out = super()._generate_and_score_completions(batch)
            cmask = out["completion_mask"]
            b_local, t_pad = cmask.shape
            if ffpo_lambda != 0.0 and "ffpo_events" in step_state:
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
                out["advantages"] = torch.tensor(tok_adv, dtype=out["advantages"].dtype, device=cmask.device)
            if not group_length_norm:
                return out
            lmask = cmask if "tool_mask" not in out else cmask * out["tool_mask"]
            local_lens = lmask.sum(dim=1)
            all_lens = self.accelerator.gather(local_lens).tolist()
            scales = group_length_scales(all_lens, self.num_generations)
            start = self.accelerator.process_index * b_local
            s_tensor = torch.tensor(
                scales[start : start + b_local], dtype=out["advantages"].dtype, device=local_lens.device
            )
            if out["advantages"].dim() == 2:
                s_tensor = s_tensor.unsqueeze(1)
            out["advantages"] = out["advantages"] * s_tensor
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
        vllm_group_port=51216 + urlparse(server_url).port - 18041,
    )
    # In FAPO-v2, forward tool calls also incur the standard tool/invalid-call cost alongside T4 and T5.
    orig_cost = tool_grpo.make_tool_cost(t5_grpo.OVER_BUDGET_COST, t5_grpo.MAX_TOOL_COST)

    def v2_cost(completion_ids, tool_mode, tool_calls, tool_rollouts, tool_errors, tool_over, tool_forced, **_):
        remapped = ["all" if m == "fwd_calc" else ("none" if m == "fwd_none" else m) for m in tool_mode]
        return orig_cost(completion_ids, remapped, tool_calls, tool_rollouts, tool_errors, tool_over, tool_forced)

    trainer = FAPOV2Trainer(
        model=policy,
        reward_funcs=[
            make_fapo_v2_reward(
                processor.tokenizer,
                t5_arm,
                pool,
                base_arm,
                beta_e=beta_e,
                fixed_forward=fixed_forward,
                state_holder=step_state,
            ),
            v2_cost,
        ],
        args=config,
        processing_class=processor,
        train_dataset=dataset,
        rollout_func=fapo_v2_rollout,
        callbacks=[unified_grpo.full_logger(run, output / "metrics.jsonl")],
    )
    write_json(output / "manifest.json", settings)
    result = trainer.train()
    trainer.save_model(str(output / "checkpoint"))
    run.finish()
    return {"status": "complete", "steps": result.global_step}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=Path, default=Path("data/research/inverser-t5-rl/rows.jsonl"))
    ap.add_argument("--split", type=Path, default=Path("data/research/inverser/rl"))
    ap.add_argument("--model-path", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--t5-reward", choices=("capo", "outcome", "additive"), default="capo")
    ap.add_argument("--base-reward", choices=("capo", "outcome", "additive"), default="capo")
    ap.add_argument("--beta-e", type=float, default=0.0, help="additive physics reward weight")
    ap.add_argument("--ffpo-lambda", type=float, default=0.0, help="FFPO forecast advantage weight (e.g. 0.25, 0.5, 1.0)")
    ap.add_argument("--shared-advantage", action="store_true", help="ablation: apply A_g + lambda*A_E to all tokens")
    ap.add_argument("--no-fixed-forward", action="store_true", help="vary forward alpha with base_arm instead of keeping FAPO forward fixed")
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--fwd-no-tool-share", type=float, default=0.40)
    ap.add_argument("--fwd-no-tool-end", type=float, default=0.60)
    ap.add_argument("--no-group-length-norm", action="store_true")
    ap.add_argument("--count", type=int)
    ap.add_argument("--vllm-server-url", required=True)
    args = ap.parse_args()
    run_fapo_v2_grpo(
        args.rows,
        args.split,
        args.model_path,
        args.adapter,
        args.output,
        t5_arm=args.t5_reward,
        base_arm=args.base_reward,
        beta_e=args.beta_e,
        ffpo_lambda=args.ffpo_lambda,
        shared_advantage=args.shared_advantage,
        fixed_forward=not args.no_fixed_forward,
        steps=args.steps,
        seed=args.seed,
        server_url=args.vllm_server_url,
        kl_beta=args.kl_beta,
        fwd_no_tool_share=args.fwd_no_tool_share,
        fwd_no_tool_end=args.fwd_no_tool_end,
        group_length_norm=not args.no_group_length_norm,
        count=args.count,
    )


if __name__ == "__main__":
    main()
