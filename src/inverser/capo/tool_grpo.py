"""Tool RL for T4 (docs/research/tool_rl_plan.md; user-approved 2026-11-25).

FAPO joint GRPO (capo arm, forward + T4) in which T4 rollouts may call locate, calc and the signed
rollout inside <think> under the budgets of `scripts/tool_t4_eval.py --mode all`; the model decides
whether and how often. Tool results, forced prefixes and forced </think> are environment tokens
(env_mask 0: no loss, no importance weight). Reward = capo-arm reward - tool cost (0.03 per rollout,
0.05 per failed call; see make_tool_cost).
v2 (2026-11-27, after v1 kept all-tools flat and let no-tools fall 22.5% -> 12%): `kl_beta` anchors
the policy to the SFT start, `no_tool_share` of the T4 scenes train under --mode none, and calls
past the budget cost `over_budget_cost` with the total capped at `max_tool_cost`. Every v2 option
defaults to v1, which the outcome-arm control (another session, --mode outcome) is compared against.

capo_grpo.py must stay byte-identical (the unfinished v3 FAPO queue pins its sha256), so
run_tool_grpo calls its run_grpo with six hooks patched for the duration of the call: T4 rows get
the tool tag, the curriculum drops T5 (T4 draws from every family), DAPO pair resampling is bounded
instead of raising, the trainers derive from ToolTrainer (rollout_func, tool cost and a checkpoint
every 60 steps), GRPOConfig takes `kl_beta` and the W&B run name gets a "tools-" prefix.
"""

import functools
import hashlib
import math
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest import mock
from urllib.parse import urlparse

from inverser.capo import capo_grpo
from inverser.capo.capo_env import varied_group
from inverser.capo.skills import MODE_TOOLS, Locate, Rollout, tool_result
from inverser.runtime import file_sha256, write_json

THINK_BUDGET, ANSWER_ROOM, CONTEXT = 5120, 320, 16384  # = scripts/tool_t4_eval.py --mode all
MAX_CALLS, MAX_ROLLOUTS = 16, 6
# T4 scenes trained without tools follow --mode none of that script: its prefix, budgets, no tools
NONE_PREFIX, NONE_THINK, NONE_CALLS, NONE_ROLLOUTS = "1. Read:", 2048, 12, 3
ROLLOUT_COST, INVALID_COST = 0.03, 0.05
SAVE_EVERY = 60
CLOSE = "\n</think>\n\n"
V3_SCHEDULE = capo_grpo.curriculum_schedule  # captured before run_tool_grpo patches the name
_kit: dict[str, Any] = {}
_lock = threading.Lock()  # one simulator per process; the sequence threads take turns calling tools


@functools.cache
def tool_tag() -> str:
    """The system-prompt suffix of the C2 all-tools rows, read from the corpus builder itself."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
    from build_sft_tools import TAGS

    return TAGS["all"]


def _system_text(prompt: list[dict]) -> str:
    content = prompt[0]["content"]
    return (
        content if isinstance(content, str) else "".join(part.get("text", "") for part in content)
    )


def _tools() -> dict[str, Any]:
    if not _kit:
        from inverser.physics import SnookerSimulator
        from inverser.schemas import PhysicsConfig

        sim = SnookerSimulator(PhysicsConfig())
        _kit.update(rollout=Rollout(sim, signed=True), locate=Locate(sim))
    return _kit


def withheld(rollout: Any) -> Any:
    """Scaffold control (b): rollout calls still run, count and cost, but valid results are hidden."""

    def hidden(src: str, think: str) -> str:
        res = rollout(src, think)
        return res if res.startswith("error") else "result withheld"

    return hidden


def _client(gen: Any, server_url: str) -> Any:
    """TRL's client on the main rank; other FSDP ranks get their own, as run_grpo's T5 turns do."""
    if getattr(gen, "vllm_client", None) is not None:
        return gen.vllm_client
    if "client" not in _kit:
        from trl.generation.vllm_client import VLLMClient

        _kit["client"] = VLLMClient(base_url=server_url)
    return _kit["client"]


def tool_rollout(prompts: list, trainer: Any) -> dict[str, list]:
    """TRL rollout_func. T4 prompts (two images) run the evaluation loop: --mode all when the system
    text carries the tool tag, else --mode none. Forward prompts (one image) generate once with the
    run's own settings, as without tools."""
    trainer.accelerator.wait_for_everyone()  # rank 0 resets the server cache after the weight sync
    gen = trainer.vllm_generation
    kit = _tools()
    client = _client(gen, trainer.args.vllm_server_base_url)
    tok = trainer.processing_class.tokenizer
    prompt_ids, images, _ = trainer._tokenize_prompts(prompts)
    features = client.image_features(images)
    modes = [
        "all" if tool_tag() in _system_text(prompt) else "none" if len(pictures) == 2 else "forward"
        for prompt, pictures in zip(prompts, images, strict=True)
    ]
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

        if modes[i] == "forward":
            generate(gen.max_completion_length, gen.generation_kwargs)
            return ids, logps, mask, job
        think, max_calls, max_rollouts = (
            (THINK_BUDGET, MAX_CALLS, MAX_ROLLOUTS)
            if modes[i] == "all"
            else (NONE_THINK, NONE_CALLS, NONE_ROLLOUTS)
        )
        if modes[i] == "none":
            env(NONE_PREFIX)  # the evaluation forces this start of the no-tool think too
        used = answer_used = 0
        # Same control flow as scripts/tool_t4_eval.py, on token ids instead of text.
        while len(prompt_ids[i]) + len(ids) <= CONTEXT - 64:
            thinking = "</think>" not in tok.decode(ids)
            if thinking and len(prompt_ids[i]) + len(ids) > CONTEXT - ANSWER_ROOM - 64:
                env(CLOSE)
                job["forced"], thinking = 1, False
            room = think - used if thinking else ANSWER_ROOM - answer_used
            new = generate(max(1, room), {"stop": ["</call>"], "include_stop_str_in_output": True})
            if thinking:
                used += len(new)
            else:
                answer_used += len(new)
            trace = tok.decode(ids)
            if thinking and "</think>" not in trace and "</call>" in tok.decode(new):
                with _lock:
                    res = tool_result(
                        trace,
                        job,
                        images[i],
                        kit["rollout"],
                        kit["locate"],
                        MODE_TOOLS[modes[i]],
                        max_calls,
                        max_rollouts,
                    )
                job["over"] += res.startswith("error: call budget used up")
                # vLLM may end on a token like ">\n"; eval text is "</call>\n<result>" either way
                env(("" if trace.endswith("\n") else "\n") + f"<result>{res}</result>")
                if used >= think:
                    env(CLOSE)
                    job["forced"] = 1
            elif thinking and "</think>" not in trace and len(new) >= room:
                env(CLOSE)
                job["forced"] = 1
            elif (
                "</think>" in trace
                and "</answer>" not in trace
                and len(new) >= room
                and answer_used < ANSWER_ROOM
            ):
                continue  # the think closed mid-round and the round's budget cut the answer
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
        "tool_mode": modes,
        **{
            f"tool_{key}": [run[3][key] for run in runs]
            for key in ("calls", "rollouts", "errors", "over", "forced")
        },
    }


def make_tool_cost(over_budget_cost: float = INVALID_COST, max_cost: float = math.inf):
    """The second reward function: 0.03 per rollout, 0.05 per failed call, `over_budget_cost` per
    call past the budget, at most `max_cost` in total. The defaults are v1's cost; v2 charges 0.2
    per over-budget call (they start the greedy loops seen at v1 step 60) and caps the sum at 1.0.
    Forward prompts make no calls; calls in no-tool T4 prompts fail."""

    def tool_cost(
        completion_ids,
        tool_mode,
        tool_calls,
        tool_rollouts,
        tool_errors,
        tool_over,
        tool_forced,
        log_metric=None,
        **_,
    ):
        for mode, name in (("all", "tools"), ("none", "notools")):
            on = [k for k, m in enumerate(tool_mode) if m == mode]
            if log_metric is not None and on:
                calls = sum(tool_calls[k] for k in on)
                log_metric(f"{name}/calls_per_completion", calls / len(on))
                log_metric(
                    f"{name}/rollouts_per_completion", sum(tool_rollouts[k] for k in on) / len(on)
                )
                log_metric(f"{name}/error_rate", sum(tool_errors[k] for k in on) / max(1, calls))
                log_metric(
                    f"{name}/over_budget_per_completion", sum(tool_over[k] for k in on) / len(on)
                )
                log_metric(f"{name}/forced_close_rate", sum(tool_forced[k] for k in on) / len(on))
        return [
            -min(max_cost, ROLLOUT_COST * r + INVALID_COST * (e - o) + over_budget_cost * o)
            for r, e, o in zip(tool_rollouts, tool_errors, tool_over, strict=True)
        ]

    return tool_cost


def forward_t4_schedule(stage_steps: tuple[int, int, int]) -> list[tuple[int, str]]:
    """v3's curriculum (same budgets and checks) with forward and T4 alternating in every stage.
    T4 always draws from every family (stage 3): C2 solves free_roll and center shots almost
    deterministically, so their groups rarely vary (the first run stopped at step 10)."""
    V3_SCHEDULE(stage_steps)  # validates the budgets
    return [
        (stage if k % 2 == 0 else 3, ("forward", "T4")[k % 2])
        for stage, n in enumerate(stage_steps, 1)
        for k in range(n)
    ]


def without_tools(scene_id: str, share: float) -> bool:
    """Whether a T4 scene is trained without the tool tag: a fixed `share` of scenes by id hash."""
    return int(hashlib.sha256(scene_id.encode()).hexdigest(), 16) % 10_000 < share * 10_000


def resample_pair(draw: Any, stats: Any) -> dict:
    """v3's DAPO pair resampling, bounded and without its RuntimeError: at most 3 draws for a pair
    whose two groups both vary, else the draw with the most varied groups is kept (a flat group
    adds no gradient). Decisions use gathered rewards, so every rank makes the same ones."""
    best, best_n, group = None, -1, capo_grpo.GROUP
    for _ in range(3):
        scored, sampled = draw()
        if len(sampled) != 2 * group:
            raise ValueError("DAPO expects exactly two rollout groups")
        n = varied_group(sampled[:group]) + varied_group(sampled[group:])
        if n == 2:
            stats["accepted_pair_groups"] += 1
            stats["accepted_completions"] += 2 * group
            return scored
        stats["rejected_zero_variance_pair_groups"] += 1
        if n > best_n:
            best, best_n = scored, n
        del scored
    stats[f"accepted_after_3_draws_with_{best_n}_varied_groups"] += 1
    return best


def run_tool_grpo(
    split: Path,
    base: Path,
    adapter: Path,
    output: Path,
    *,
    steps: int,
    seed: int,
    server_url: str,
    stage_steps: tuple[int, int, int],
    fsdp: bool,
    count: int | None = None,
    mode: str = "capo",  # "outcome": control arm, same tools and tool cost without the contact gate
    kl_beta: float = 0.0,
    no_tool_share: float = 0.0,
    over_budget_cost: float = INVALID_COST,
    max_tool_cost: float = math.inf,
    withhold_rollout: bool = False,
) -> dict[str, Any]:
    """`kl_beta` > 0 adds TRL's KL term; with a pretrained LoRA, TRL keeps a frozen copy of the
    start adapter as the reference, so the policy is anchored to the SFT start. `no_tool_share` of
    the T4 scenes (fixed by a hash of the scene id) train without the tool tag (v1 drifted on them).
    """
    import trl
    from transformers import TrainerCallback

    from inverser import wandb_tracker

    settings = {
        "tool_tag": tool_tag(),
        "think_budget": THINK_BUDGET,
        "answer_room": ANSWER_ROOM,
        "context": CONTEXT,
        "max_calls": MAX_CALLS,
        "max_rollouts": MAX_ROLLOUTS,
        "no_tool_t4": {"share": no_tool_share, "prefix": NONE_PREFIX, "think_budget": NONE_THINK},
        "kl_beta": kl_beta,
        "rollout_cost": ROLLOUT_COST,
        "invalid_call_cost": INVALID_COST,
        "over_budget_call_cost": over_budget_cost,
        "max_tool_cost": None if math.isinf(max_tool_cost) else max_tool_cost,
        "withhold_rollout": withhold_rollout,
        "save_every": SAVE_EVERY,
        "sha256": {
            path.name: file_sha256(path)
            for path in (
                Path(__file__),
                Path(__file__).with_name("skills.py"),
                Path(__file__).resolve().parents[3] / "scripts/build_sft_tools.py",
            )
        },
    }

    class SaveEvery(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            control.should_save = control.should_save or state.global_step % SAVE_EVERY == 0
            return control

    class ToolTrainer(trl.GRPOTrainer):
        def __init__(
            self, *pos: Any, reward_funcs: Any, callbacks: list | None = None, **kwargs: Any
        ):
            super().__init__(
                *pos,
                reward_funcs=[reward_funcs, make_tool_cost(over_budget_cost, max_tool_cost)],
                rollout_func=tool_rollout,
                callbacks=[*(callbacks or []), SaveEvery()],
                **kwargs,
            )
            # run_grpo created `output` before building the trainer
            if self.accelerator.is_main_process:
                write_json(output / "tools.json", settings)
                import wandb

                if wandb.run is not None:
                    wandb.run.config.update({"tools": settings}, allow_val_change=True)

    rows, name, config = capo_grpo.rl_rows, wandb_tracker.format_capo_run_name, trl.GRPOConfig
    suffix = (f"-notools{no_tool_share:g}" if no_tool_share else "") + ("-withheld" if withhold_rollout else "")
    if withhold_rollout:
        _tools()["rollout"] = withheld(_tools()["rollout"])
    # One weight-transfer port per rollout server, so runs can share a machine: TRL's fixed default
    # 51216 made the second of two runs fail to bind (2026-11-28). Server port 18041 keeps 51216.
    group_port = 51216 + urlparse(server_url).port - 18041

    def tool_rows(split: Path, *, stage: int, task: str, limit: int | None) -> list[dict]:
        found = rows(split, stage=stage, task=task, limit=limit)
        for row in found if task == "T4" else ():
            if not without_tools(row["label"]["scene_id"], no_tool_share):
                row["prompt"][0]["content"] += tool_tag()
        return found

    with (
        mock.patch.object(capo_grpo, "rl_rows", tool_rows),
        mock.patch.object(capo_grpo, "curriculum_schedule", forward_t4_schedule),
        mock.patch.object(capo_grpo, "resample_informative_pair", resample_pair),
        mock.patch.object(trl, "GRPOTrainer", ToolTrainer),
        mock.patch.object(
            trl,
            "GRPOConfig",
            lambda **kw: config(**{**kw, "beta": kl_beta, "vllm_group_port": group_port}),
        ),
        mock.patch.object(
            wandb_tracker,
            "format_capo_run_name",
            lambda **kw: "tools-" + name(**{**kw, "kl_beta": kl_beta}) + suffix,
        ),
    ):
        return capo_grpo.run_grpo(
            split,
            base,
            adapter,
            output,
            mode=mode,
            task="joint",
            stage=3,
            steps=steps,
            seed=seed,
            count=count,
            server_url=server_url,
            stage_steps=stage_steps,
            fsdp=fsdp,
        )
