"""Standalone Unified RL trainer supporting both:
1. `binary_outcome`: Standard 100%-fair Binary Outcome GRPO / RLVR (Table 1 `SFT + GRPO`),
   scoring inverse control strictly by task success `Succ@1r in {0, 1}` and Forward strictly by
   `S_total in [0, 1]` (without hand-crafted continuous distance potentials, T5 step-delta
   shaping, twin-contrast shaping, or forecast gates).
2. `ffpo_v2`: Upgraded Forecast-Factorized Policy Optimization (`Ours`), combining dense FAPO
   reward, metric-aligned Forward v2 + all-pairs twin contrast, per-group DAPO length scaling,
   and exact `<events>`-only credit assignment so `<think>` and `<cue>` receive pure `A_act`.

Leaves all locked files (`unified_grpo.py`, `ffpo_grpo.py`, `fwd_tools.py`, `capo_grpo.py`,
`capo_env.py`, `tool_grpo.py`, `t5_grpo.py`, `skills.py`) byte-identical.
"""

import argparse
import os
import random
import re
from pathlib import Path
from statistics import mean, pstdev
from typing import Any
from urllib.parse import urlparse

from inverser.benchmark.vlm_suite import (
    VLMForwardInput,
    VLMForwardOutput,
    VLMGoalInput,
    forward_scores,
    forward_truth,
    parse_forward_answer,
    parse_goal_answer,
    parse_goal_forecast,
)
from inverser.capo import capo_grpo, t5_grpo, tool_grpo, unified_grpo
from inverser.capo.capo_env import GoalEpisode, event_agreement
from inverser.capo.fwd_tools import (
    ACTION_TAG_RE,
    forward_reward_v2,
    group_length_scales,
    pair_shaped_rewards_v2,
)
from inverser.physics import Replay, SnookerSimulator
from inverser.runtime import file_sha256, write_json
from inverser.schemas import CueAction, Layout, PhysicsConfig

GROUP = unified_grpo.GROUP
PLAN = unified_grpo.PLAN
KINDS = unified_grpo.KINDS
REWARD_MODES = ("binary_outcome", "ffpo_v2")
PRED_SPANS = ("events", "pre_action", "shared")
EVENTS_START_RE = re.compile(r"<collisions>")


def _group_norm_events(events: list[float | None], group_size: int = GROUP) -> list[float]:
    if len(events) % group_size != 0:
        raise ValueError(f"Expected events length divisible by {group_size}, got {len(events)}")
    ae = [0.0] * len(events)
    for g0 in range(0, len(events), group_size):
        grp = [0.0 if v is None else float(v) for v in events[g0 : g0 + group_size]]
        sd = pstdev(grp)
        if sd > 1e-8:
            mu = mean(grp)
            for j, v in enumerate(grp):
                ae[g0 + j] = (v - mu) / sd
    return ae


def exact_span_token_advantages(
    base_adv: list[float],
    events: list[float | None],
    kinds: list[str],
    completion_ids: list[list[int]],
    pieces_of: Any,
    *,
    lam: float,
    pred_span: str = "events",
    group_size: int = GROUP,
    pad_len: int | None = None,
) -> list[list[float]]:
    """Compute per-token advantages `(B, T)` with exact span isolation.

    - `pred_span == "events"` (default): ONLY the `<collisions>...<cushions>` forecast segment
      after `</think>` and before `<azimuth_deg>` receives `A_act + lam * GN(E)`; both `<think>`
      (candidate action search) and `<cue>` (continuous action output) receive pure `A_act`.
    - `pred_span == "pre_action"`: `<think>` + `<events>` receive `A_act + lam * GN(E)`.
    - `pred_span == "shared"`: entire completion receives `A_act + lam * GN(E)`.
    """
    if pred_span not in PRED_SPANS:
        raise ValueError(f"Unknown pred_span={pred_span!r}; expected one of {PRED_SPANS}")
    ae = _group_norm_events(events, group_size=group_size)
    t_max = pad_len if pad_len is not None else max((len(ids) for ids in completion_ids), default=0)
    out: list[list[float]] = []
    for i, ids in enumerate(completion_ids):
        a_act = float(base_adv[i])
        a_pred = a_act + lam * ae[i]
        if lam == 0.0 or kinds[i] == "forward":
            row = [a_act] * len(ids)
        elif pred_span == "shared":
            row = [a_pred] * len(ids)
        else:
            pieces = pieces_of(ids)
            text = "".join(pieces)
            think_end = text.find("</think>")
            after_think = think_end + len("</think>") if think_end >= 0 else 0
            act_m = ACTION_TAG_RE.search(text, after_think)
            if act_m is None:
                row = [a_act] * len(ids)
            else:
                act_start = act_m.start()
                if pred_span == "pre_action":
                    pred_start = 0
                else:
                    ev_m = EVENTS_START_RE.search(text, after_think)
                    pred_start = (
                        ev_m.start() if (ev_m and ev_m.start() < act_start) else after_think
                    )
                row = []
                pos = 0
                for p in pieces:
                    end = pos + len(p)
                    in_pred = end > pred_start and pos < act_start
                    row.append(a_pred if in_pred else a_act)
                    pos = end
        if len(row) < t_max:
            row.extend([0.0] * (t_max - len(row)))
        else:
            row = row[:t_max]
        out.append(row)
    return out


def score_binary_forward(
    text: str, truth: VLMForwardOutput, radius: float
) -> tuple[float, VLMForwardOutput | None]:
    """Pure evaluation-metric forward verifier: S_total = 0.3*T1 + 0.3*T2_set + 0.4*T3@1r."""
    try:
        pred = parse_forward_answer(
            text, ball_count=len(truth.resting_state), allow_json_fallback=False
        )
    except ValueError:
        return -1.0, None
    sc = forward_scores(pred, truth, radius)
    s_total = 0.3 * float(sc["T1"]) + 0.3 * float(sc["T2_cushion_set"]) + 0.4 * float(sc["T3"])
    return s_total, pred


def score_binary_goal(text: str, episode: GoalEpisode) -> tuple[float, dict[str, float] | None]:
    """Pure binary task-outcome verifier (`Succ@1r in {0.0, 1.0}`, `-1.0` if invalid)."""
    try:
        forecast = parse_goal_forecast(text, episode.task.ball_count)
        shot = parse_goal_answer(text, allow_json_fallback=False)
    except ValueError:
        return -1.0, None
    if forecast is None:
        return -1.0, None
    replays: list[Replay] = []

    def capture(action: CueAction) -> Replay:
        replays.append(episode.simulator.replay(episode.initial, action))
        return replays[-1]

    attempt = episode.step(shot.model_dump_json(), replay_action=capture)
    ev, zc = 0.0, 0.0
    if attempt.outcome is not None and replays:
        contacts = forward_truth(
            episode.initial, replays[-1], episode.simulator.config, episode.table
        )
        ev = event_agreement(forecast, contacts)
        zc = float(not any(contacts.object_collisions) and not contacts.cushion_sequence)
    hit = float(attempt.success)
    return hit, {"success": hit, "event": ev, "zero_contact": zc}


def _needs_contact(episode: GoalEpisode) -> bool:
    init_objs = {b.ball_id: (b.status, b.xy_m) for b in episode.initial.balls if b.kind != "cue"}
    goal_objs = {b.ball_id: (b.status, b.xy_m) for b in episode.target.balls if b.kind != "cue"}
    radius = episode.simulator.config.ball_radius_m
    for bid, (st0, xy0) in init_objs.items():
        st1, xy1 = goal_objs.get(bid, (st0, xy0))
        if st0 != st1:
            return True
        if xy0 is not None and xy1 is not None:
            if ((xy0[0] - xy1[0]) ** 2 + (xy0[1] - xy1[1]) ** 2) ** 0.5 > 0.5 * radius:
                return True
    return False


def make_v2_reward(
    tokenizer: Any, pool: dict[str, Any], trainer_holder: list[Any], *, reward_mode: str
):
    """Unified reward function for `binary_outcome` or `ffpo_v2`."""
    if reward_mode not in REWARD_MODES:
        raise ValueError(f"Unknown reward_mode={reward_mode!r}")
    standard = SnookerSimulator(PhysicsConfig())
    cost_fn = tool_grpo.make_tool_cost(t5_grpo.OVER_BUDGET_COST, t5_grpo.MAX_TOOL_COST)

    def v2_reward(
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
        rewards: list[float] = []
        valid: list[bool] = []
        hits: list[float | None] = []
        raw_events: list[float | None] = []
        ffpo_events: list[float | None] = []
        fwd_buf: list[tuple[int, float, VLMForwardOutput | None, VLMForwardOutput, float]] = []

        for n, (ids, k, kd) in enumerate(zip(completion_ids, key, kind, strict=True)):
            _, answer, thought = capo_grpo.decode_completion(tokenizer, ids)
            if kd == "forward":
                row = pool["forward"][k]
                radius = VLMForwardInput.model_validate(row["scene"]["forward"]).ball_radius_m
                truth = VLMForwardOutput.model_validate(row["label"]["truth"])
                if reward_mode == "binary_outcome":
                    r, pred = score_binary_forward(answer, truth, radius)
                else:
                    try:
                        pred = parse_forward_answer(
                            answer, ball_count=len(truth.resting_state), allow_json_fallback=False
                        )
                        r = forward_reward_v2(
                            pred, truth, radius, mode="capo", reasoning_tokens=thought
                        )
                    except ValueError:
                        pred, r = None, -1.0
                fwd_buf.append((n, r, pred, truth, radius))
                valid.append(pred is not None)
                hits.append(None)
                ev = event_agreement(pred, truth) if pred is not None else None
                raw_events.append(ev)
                ffpo_events.append(None)
                rewards.append(r)
            else:
                if kd == "t5":
                    row = pool["t5"][k]
                    episode = GoalEpisode(
                        VLMGoalInput.model_validate(row["task"]),
                        Layout.model_validate(row["initial"]),
                        Layout.model_validate(row["goal"]),
                        t5_grpo.table(*(row["physics"] or ())),
                    )
                    for earlier in row["replies"]:
                        episode.step(earlier)
                else:
                    row = pool["t4"][k]
                    episode = GoalEpisode(
                        VLMGoalInput.model_validate(row["scene"]["goals"][0]),
                        Layout.model_validate(row["label"]["initial"]),
                        Layout.model_validate(row["label"]["goal"]),
                        standard,
                    )
                if reward_mode == "binary_outcome":
                    r, shot = score_binary_goal(answer, episode)
                else:
                    r, shot = capo_grpo.score_goal_completion(
                        answer, episode, mode="capo", beta_e=0.0
                    )
                valid.append(shot is not None)
                hits.append(shot["success"] if shot else 0.0)
                ev = shot["event"] if shot else None
                raw_events.append(ev)
                if shot is None:
                    ffpo_events.append(None)
                elif shot.get("zero_contact", 0.0) > 0.5 and _needs_contact(episode):
                    ffpo_events.append(0.0)
                else:
                    ffpo_events.append(float(ev) if ev is not None else 0.0)
                rewards.append(r)

        if reward_mode == "ffpo_v2":
            a, b = fwd_buf[:GROUP], fwd_buf[GROUP:]
            if len(a) == len(b) == GROUP:
                left, right = pair_shaped_rewards_v2(
                    [(r, p) for _, r, p, _, _ in a],
                    [(r, p) for _, r, p, _, _ in b],
                    (a[0][3], b[0][3]),
                    a[0][4],
                )
                for (idx, *_), shaped in zip(a + b, left + right, strict=True):
                    rewards[idx] = shaped

        if trainer_holder:
            trainer_holder[0]._ffpo_v2_events = ffpo_events
            trainer_holder[0]._ffpo_v2_kinds = list(kind)

        if log_metric is not None:
            costs = cost_fn(
                completion_ids,
                tool_mode,
                tool_calls,
                tool_rollouts,
                tool_errors,
                tool_over,
                tool_forced,
            )
            totals = [r + c for r, c in zip(rewards, costs, strict=True)]
            for name in KINDS:
                on = [n for n, kd in enumerate(kind) if kd == name]
                if not on:
                    continue
                vals = [totals[n] for n in on]
                evs = [raw_events[n] for n in on if raw_events[n] is not None]
                log_metric(f"{name}/valid_rate", mean(valid[n] for n in on))
                log_metric(f"{name}/reward_mean", mean(rewards[n] for n in on))
                log_metric(f"{name}/total_reward_mean", mean(vals))
                if evs:
                    log_metric(f"{name}/event_agreement", mean(evs))
                if name != "forward":
                    log_metric(f"{name}/success", mean(hits[n] or 0.0 for n in on))
        return rewards

    v2_reward.__name__ = "unified_reward"
    return v2_reward


def run_ffpo_v2_grpo(
    rows_path: Path,
    split: Path,
    base: Path,
    adapter: Path,
    output: Path,
    *,
    reward_mode: str = "ffpo_v2",
    ffpo_lambda: float = 0.5,
    pred_span: str = "events",
    group_length_norm: bool | None = None,
    steps: int = 480,
    seed: int = 42,
    server_url: str,
    kl_beta: float = 0.04,
    count: int | None = None,
) -> Path:
    if reward_mode not in REWARD_MODES:
        raise ValueError(f"Unknown reward_mode={reward_mode!r}; expected {REWARD_MODES}")
    if pred_span not in PRED_SPANS:
        raise ValueError(f"Unknown pred_span={pred_span!r}; expected {PRED_SPANS}")
    use_len_norm = (reward_mode == "ffpo_v2") if group_length_norm is None else group_length_norm
    if os.environ.get("WANDB_MODE") in ("offline", "disabled"):
        raise ValueError("Unified RL requires online W&B logging")
    os.environ.setdefault("WANDB_PROJECT", "inverser")
    os.environ.setdefault("WANDB_RUN_GROUP", f"ffpo-v2-{reward_mode}")
    os.environ["WANDB_NAME"] = output.name

    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from trl import GRPOConfig, GRPOTrainer

    t5_grpo.ROWS = {row["key"]: row for row in t5_grpo.t5_rows(rows_path, count)}
    pool = unified_grpo.pools(split, rows_path, count)
    rng = random.Random(seed)
    items = [row for _ in range(steps) for row in unified_grpo.draw(rng, pool)]

    class FFPOV2Trainer(GRPOTrainer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._piece_cache: dict[int, str] = {}

        def _pieces_of(self, ids: list[int]) -> list[str]:
            tok = self.processing_class.tokenizer
            out: list[str] = []
            for tid in ids:
                s = self._piece_cache.get(tid)
                if s is None:
                    s = tok.decode([tid], skip_special_tokens=False)
                    self._piece_cache[tid] = s
                out.append(s)
            return out

        def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> dict[str, Any]:
            self.unified_kinds = [x["kind"] for x in inputs]
            self.unified_keys = [x["key"] for x in inputs]
            out = super()._generate_and_score_completions(inputs)
            mask = out["completion_mask"]
            pad_t = int(mask.shape[1])
            comp_ids_list = [
                row_ids[: int(row_m.sum().item())].tolist()
                for row_ids, row_m in zip(out["completion_ids"], mask, strict=True)
            ]

            adv = out["advantages"]
            if reward_mode == "ffpo_v2" and ffpo_lambda != 0.0:
                adv_2d = exact_span_token_advantages(
                    adv.detach().float().cpu().tolist(),
                    getattr(self, "_ffpo_v2_events", [None] * len(comp_ids_list)),
                    getattr(self, "_ffpo_v2_kinds", self.unified_kinds),
                    comp_ids_list,
                    self._pieces_of,
                    lam=ffpo_lambda,
                    pred_span=pred_span,
                    group_size=GROUP,
                    pad_len=pad_t,
                )
                adv = torch.tensor(adv_2d, dtype=adv.dtype, device=adv.device) * mask.to(adv.dtype)

            if use_len_norm:
                lengths = mask.sum(dim=1).detach().cpu().tolist()
                scales = group_length_scales([int(x) for x in lengths], group_size=GROUP)
                scale_t = torch.tensor(scales, dtype=adv.dtype, device=adv.device)
                adv = adv * (scale_t.unsqueeze(1) if adv.ndim == 2 else scale_t)

            out["advantages"] = adv
            return out

    parsed = urlparse(server_url)
    processor = AutoProcessor.from_pretrained(str(base), local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        str(base), dtype=torch.bfloat16, local_files_only=True
    )
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
    output.mkdir(parents=True, exist_ok=True)

    holder: list[Any] = []
    reward_fn = make_v2_reward(processor.tokenizer, pool, holder, reward_mode=reward_mode)
    cost_fn = tool_grpo.make_tool_cost(t5_grpo.OVER_BUDGET_COST, t5_grpo.MAX_TOOL_COST)

    cfg = GRPOConfig(
        output_dir=str(output),
        max_steps=steps,
        seed=seed,
        data_seed=seed,
        learning_rate=unified_grpo.LEARNING_RATE,
        lr_scheduler_type="constant",
        beta=kl_beta,
        loss_type="dapo",
        epsilon_high=0.28,
        per_device_train_batch_size=GROUP,
        gradient_accumulation_steps=len(PLAN),
        num_generations=GROUP,
        generation_batch_size=len(PLAN) * GROUP,
        shuffle_dataset=False,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_completion_length=tool_grpo.CONTEXT,
        temperature=1.0,
        use_vllm=True,
        vllm_mode="server",
        vllm_server_host=parsed.hostname or "127.0.0.1",
        vllm_server_port=parsed.port or 18091,
        vllm_importance_sampling_mode="sequence_mask",
        vllm_importance_sampling_cap=3.0,
        logging_steps=1,
        save_strategy="steps",
        save_steps=unified_grpo.SAVE_EVERY,
        report_to=["wandb"],
        run_name=output.name,
        remove_unused_columns=False,
    )
    trainer = FFPOV2Trainer(
        model=model,
        reward_funcs=[reward_fn, cost_fn],
        args=cfg,
        train_dataset=Dataset.from_list(items),
        processing_class=processor,
        rollout_func=unified_grpo.unified_rollout,
    )
    holder.append(trainer)
    trainer.add_callback(t5_grpo._JsonLog(output / "metrics.jsonl"))
    trainer.train()
    final = output / f"checkpoint-{steps}"
    if not final.is_dir():
        trainer.save_model(str(final))
    write_json(
        output / "manifest.json",
        {
            "schema_version": "ffpo-v2-grpo-v1",
            "reward_mode": reward_mode,
            "ffpo_lambda": ffpo_lambda if reward_mode == "ffpo_v2" else 0.0,
            "pred_span": pred_span if reward_mode == "ffpo_v2" else "none",
            "group_length_norm": use_len_norm,
            "steps": steps,
            "seed": seed,
            "kl_beta": kl_beta,
            "plan": list(PLAN),
            "base_model_path": str(base),
            "init_adapter": str(adapter),
            "init_adapter_sha256": file_sha256(adapter / "adapter_model.safetensors"),
            "rows_sha256": file_sha256(rows_path),
            "split_manifest_sha256": file_sha256(split / "manifest.json"),
            "code_sha256": {
                p: file_sha256(Path(__file__).resolve().parents[3] / p)
                for p in (
                    "src/inverser/capo/ffpo_v2_grpo.py",
                    "src/inverser/capo/unified_grpo.py",
                    "src/inverser/capo/fwd_tools.py",
                    "src/inverser/capo/t5_grpo.py",
                    "src/inverser/capo/tool_grpo.py",
                    "src/inverser/capo/capo_grpo.py",
                    "src/inverser/capo/skills.py",
                )
            },
        },
    )
    return final


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=Path, default=Path("data/research/inverser-t5-rl/rows.jsonl"))
    p.add_argument("--split", type=Path, default=Path("data/research/inverser/rl"))
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reward-mode", choices=REWARD_MODES, default="ffpo_v2")
    p.add_argument("--ffpo-lambda", type=float, default=0.5)
    p.add_argument("--pred-span", choices=PRED_SPANS, default="events")
    p.add_argument(
        "--group-length-norm", dest="group_length_norm", action="store_true", default=None
    )
    p.add_argument("--no-group-length-norm", dest="group_length_norm", action="store_false")
    p.add_argument("--steps", type=int, default=480)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--count", type=int)
    p.add_argument("--vllm-server-url", required=True)
    args = p.parse_args()
    run_ffpo_v2_grpo(
        args.rows,
        args.split,
        args.model_path,
        args.adapter,
        args.output,
        reward_mode=args.reward_mode,
        ffpo_lambda=args.ffpo_lambda,
        pred_span=args.pred_span,
        group_length_norm=args.group_length_norm,
        steps=args.steps,
        seed=args.seed,
        server_url=args.vllm_server_url,
        kl_beta=args.kl_beta,
        count=args.count,
    )


if __name__ == "__main__":
    main()
