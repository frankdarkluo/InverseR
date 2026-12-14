"""Unified Curling RL trainer (`GRPO / FAPO / Shared-Advantage / FFPO-v2`) on FCV1 physics.

Trains across Curling Forward (`fwd_calc`, `fwd_none`), single-shot Control (`t4_tools`, `t4_none`),
and multi-turn Adaptation (`t5` standard ice, `t5h` hidden friction/curl ice) using the exact
`curling_tools_eval.tool_result` dispatch inside `<think>` (`mask = 0` on `<result>...</result>`).

Supported `--reward-mode`:
  - `binary_outcome`: Standard 0/1 Outcome RLVR (`Succ@1r in {0, 1}` on T4/T5/T5H, `S_total` on FWD)
  - `dense_outcome`:  Dense stone-matching distance shaping without forecast gating
  - `scalar_fapo`:    Sequence-level forecast-gated reward (`R_tail + R_near * (0.25 + 0.75 * E)`)
  - `ffpo_v2`:        `scalar_fapo` + exact `<events>`-only token advantage (`--pred-span events`)
                      + zero-contact guard + per-group DAPO token-length normalization
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, pstdev
from typing import Any
from urllib.parse import urlparse

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
for _cand in (
    os.environ.get("INVERSER_SRC"),
    str(Path(__file__).resolve().parents[2] / "src"),
    str(Path.home() / "InverseR/src"),
):
    if _cand and Path(_cand).exists():
        sys.path.insert(0, _cand)
        break

import bench_score as B  # noqa: E402
import curling_quadrant_attribution as QA  # noqa: E402
import curling_tools_eval as T  # noqa: E402
import curlsim as cs  # noqa: E402
from curling_eval import CAUSAL_PROMPT  # noqa: E402

from inverser.capo.fwd_tools import group_length_scales  # noqa: E402

GROUP = 8
ALPHA = 0.25
IMPROVEMENT_WEIGHT = 0.25
LEARNING_RATE = 5e-6
SAVE_EVERY = 60
REWARD_MODES = ("binary_outcome", "dense_outcome", "scalar_fapo", "ffpo_v2")
PRED_SPANS = ("events", "pre_action", "shared")
CURLING_ACTION_RE = re.compile(r"<(?:speed_mps|aim_x_m|turn)>")
CURLING_EVENTS_RE = re.compile(r"<collisions>")
CLOSE_THINK = "\n</think>\n"
_tool_lock = threading.Lock()


def do_nothing_radii(label: dict, hidden: bool = False) -> float:
    """Resting error in stone radii if no stone is delivered into play (clamped to [2.0, 20.0])."""
    goal = label["hidden"]["goal"] if hidden else label["goal"]
    noop = [{"team": 1, "status": "out", "xy_m": None}] + [
        {"team": s["team"], "status": "in_play", "xy_m": s["xy_m"]} for s in label["initial"]
    ]
    err = B.match_error(noop, goal)
    r = err / cs.R if np.isfinite(err) else 20.0
    return float(min(20.0, max(2.0, r)))


def curling_near_tail(
    loss_radii: float, success: bool, baseline_radii: float
) -> tuple[float, float]:
    """Continuous near-goal potential in [0, 2] and global tail potential in [0, 0.25]."""
    scale = min(20.0, max(2.0, baseline_radii))
    near = max(0.0, 1.0 - loss_radii / scale) + (1.0 if success else 0.0)
    tail = 0.25 * max(0.0, 1.0 - loss_radii / B.DIAG_R)
    return float(near), float(tail)


def score_curling_forward(
    text: str, label: dict, *, reward_mode: str
) -> tuple[float, float | None, bool]:
    """Return `(reward, event_agreement_or_None, valid)` for a curling forward reply."""
    pred = B.parse_forward(text, len(label["initial"]))
    if pred is None:
        return -1.0, None, False
    sc = B.forward_scores(text, label)
    ev = 0.5 * (float(sc["T1_per_stone"]) + float(sc["T2_set"]))
    if reward_mode == "binary_outcome":
        return float(sc["S_total"]), ev, True
    coord = float(sc["T3@1r"]) + 0.5 * float(sc["T3@3r"])
    if reward_mode == "dense_outcome":
        return 0.5 * float(sc["T1"]) + 0.5 * float(sc["T2"]) + coord, ev, True
    gated = (ALPHA + (1.0 - ALPHA) * ev) * coord
    return 0.5 * float(sc["T1"]) + 0.5 * float(sc["T2"]) + gated, ev, True


def score_curling_goal(
    text: str,
    label: dict,
    *,
    reward_mode: str,
    hidden: bool = False,
    first_loss_radii: float | None = None,
) -> tuple[float, dict[str, float] | None]:
    """Score a 5-tag curling control reply (`<collisions>`, `<first_contact>`, delivery)."""
    scored = QA.score_curling_reply(text, label, hidden=hidden)
    if scored is None:
        return -1.0, None
    hit = float(scored["success"])
    ev = float(scored["event"])
    zc = float(scored["zero_contact"])
    loss_r = float(scored["loss_radii"])
    if reward_mode == "binary_outcome":
        return hit, {"success": hit, "event": ev, "zero_contact": zc, "loss_radii": loss_r}

    base_r = do_nothing_radii(label, hidden=hidden)
    near, tail = curling_near_tail(loss_r, bool(scored["success"]), base_r)
    if reward_mode == "dense_outcome":
        rew = tail + near
    else:
        rew = tail + near * (ALPHA + (1.0 - ALPHA) * ev)
    if first_loss_radii is not None:
        n0, t0 = curling_near_tail(first_loss_radii, first_loss_radii <= 1.0, base_r)
        rew += IMPROVEMENT_WEIGHT * max(0.0, (near + tail) - (n0 + t0))
    return float(rew), {"success": hit, "event": ev, "zero_contact": zc, "loss_radii": loss_r}


def curling_token_advantages(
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
    """Per-token advantages `(B, T)` isolating `<collisions>...<first_contact>` from `<think>`."""
    if pred_span not in PRED_SPANS:
        raise ValueError(f"Unknown pred_span={pred_span!r}")
    if len(events) % group_size != 0:
        raise ValueError(f"events length {len(events)} must be divisible by {group_size}")
    ae = [0.0] * len(events)
    for g0 in range(0, len(events), group_size):
        grp = [0.0 if v is None else float(v) for v in events[g0 : g0 + group_size]]
        sd = pstdev(grp)
        if sd > 1e-8:
            mu = mean(grp)
            for j, v in enumerate(grp):
                ae[g0 + j] = (v - mu) / sd

    t_max = pad_len if pad_len is not None else max((len(ids) for ids in completion_ids), default=0)
    out: list[list[float]] = []
    for i, ids in enumerate(completion_ids):
        a_act = float(base_adv[i])
        a_pred = a_act + lam * ae[i]
        if lam == 0.0 or kinds[i].startswith("fwd"):
            row = [a_act] * len(ids)
        elif pred_span == "shared":
            row = [a_pred] * len(ids)
        else:
            pieces = pieces_of(ids)
            text = "".join(pieces)
            think_end = text.find("</think>")
            after_think = think_end + len("</think>") if think_end >= 0 else 0
            act_m = CURLING_ACTION_RE.search(text, after_think)
            if act_m is None:
                row = [a_act] * len(ids)
            else:
                act_start = act_m.start()
                if pred_span == "pre_action":
                    pred_start = 0
                else:
                    ev_m = CURLING_EVENTS_RE.search(text, after_think)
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


def build_pools(bench: Path, t5_rows_path: Path | None, limit: int | None = None) -> dict[str, Any]:
    """Load `pool == 'rl'` scenes/labels from `bench/train` plus multi-turn T5/T5H RL rows."""
    root = bench / "train"
    pub = root / "public"
    scenes = [json.loads(x) for x in (pub / "scenes.jsonl").read_text().splitlines()]
    labels = [json.loads(x) for x in (root / "private" / "labels.jsonl").read_text().splitlines()]
    rl_pairs = [(s, lab) for s, lab in zip(scenes, labels, strict=True) if lab["pool"] == "rl"]
    if limit:
        rl_pairs = rl_pairs[:limit]

    labels_by_id = {lab["scene_id"]: lab for _, lab in rl_pairs}
    fwd_calc, fwd_none, t4_tools, t4_none = [], [], [], []
    for sc, lab in rl_pairs:
        sid = lab["scene_id"]
        f = sc["forward"]
        f_img = str(pub / f["image"])
        if lab["initial"]:
            fwd_calc.append(
                {
                    "key": f"{sid}:fwd_calc",
                    "scene_id": sid,
                    "kind": "fwd_calc",
                    "tool_mode": "fwd_calc",
                    "prefix": "1. Locate:",
                    "prompt": [
                        {"role": "system", "content": CAUSAL_PROMPT + T.TAGS["fwd_calc"]},
                        {"role": "user", "content": f["prompt"]},
                    ],
                    "images": [f_img],
                    "located": [f_img],
                    "hidden": False,
                    "attempts": [],
                    "outcome_seen": None,
                    "first_loss_radii": None,
                }
            )
        fwd_none.append(
            {
                "key": f"{sid}:fwd_none",
                "scene_id": sid,
                "kind": "fwd_none",
                "tool_mode": "none",
                "prefix": "1. Read:",
                "prompt": [
                    {"role": "system", "content": CAUSAL_PROMPT},
                    {"role": "user", "content": f["prompt"]},
                ],
                "images": [f_img],
                "located": [f_img],
                "hidden": False,
                "attempts": [],
                "outcome_seen": None,
                "first_loss_radii": None,
            }
        )
        g = next((x for x in sc["goals"] if x["task_id"] == "T4_visual_inverse"), None)
        if g is None:
            continue
        imgs = [str(pub / g["initial_image"]), str(pub / g["goal_image"])]
        u_txt = g["prompt"] + "\nThe images in order are INITIAL and GOAL."
        is_none = int(hashlib.sha256(f"curling-rl:{sid}".encode()).hexdigest()[:8], 16) % 2 == 0
        if is_none:
            t4_none.append(
                {
                    "key": f"{sid}:t4_none",
                    "scene_id": sid,
                    "kind": "t4_none",
                    "tool_mode": "none",
                    "prefix": "1. Read:",
                    "prompt": [
                        {"role": "system", "content": CAUSAL_PROMPT},
                        {"role": "user", "content": u_txt},
                    ],
                    "images": imgs,
                    "located": imgs,
                    "hidden": False,
                    "attempts": [],
                    "outcome_seen": None,
                    "first_loss_radii": None,
                }
            )
        else:
            t4_tools.append(
                {
                    "key": f"{sid}:t4_tools",
                    "scene_id": sid,
                    "kind": "t4_tools",
                    "tool_mode": "all",
                    "prefix": "1. Locate:",
                    "prompt": [
                        {"role": "system", "content": CAUSAL_PROMPT + T.TAGS["all"]},
                        {"role": "user", "content": u_txt},
                    ],
                    "images": imgs,
                    "located": imgs,
                    "hidden": False,
                    "attempts": [],
                    "outcome_seen": None,
                    "first_loss_radii": None,
                }
            )

    t5_std, t5_hid = [], []
    if t5_rows_path and t5_rows_path.is_file():
        for line in t5_rows_path.read_text().splitlines():
            r = json.loads(line)
            if r["scene_id"] not in labels_by_id:
                continue
            item = {
                "key": r["key"],
                "scene_id": r["scene_id"],
                "kind": "t5h" if r["hidden"] else "t5",
                "tool_mode": "t5",
                "prefix": "1. Locate:",
                "prompt": r["prompt"],
                "images": r["images"],
                "located": r["located"],
                "hidden": bool(r["hidden"]),
                "attempts": [(a, T.seen_of(s)) for a, s in r["attempts"]],
                "outcome_seen": r["outcome_seen"],
                "first_loss_radii": float(r["first_loss_radii"]),
            }
            (t5_hid if r["hidden"] else t5_std).append(item)

    return {
        "labels": labels_by_id,
        "fwd_calc": fwd_calc,
        "fwd_none": fwd_none,
        "t4_tools": t4_tools,
        "t4_none": t4_none,
        "t5": t5_std,
        "t5h": t5_hid,
        "by_key": {
            x["key"]: x
            for lst in (fwd_calc, fwd_none, t4_tools, t4_none, t5_std, t5_hid)
            for x in lst
        },
    }


def _rgb(path: str) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def draw_step(rng: random.Random, pool: dict[str, Any], plan: tuple[str, ...]) -> list[dict]:
    batch = []
    for kd in plan:
        row = rng.choice(pool[kd])
        entry = {
            "prompt": row["prompt"],
            "images": [_rgb(p) for p in row["images"]],
            "key": row["key"],
            "kind": row["kind"],
        }
        batch.extend(dict(entry) for _ in range(GROUP))
    return batch


def make_rollout_func(pool: dict[str, Any]):
    """Multi-turn think-time tool rollout loop over TRL's vLLM server."""
    from inverser.capo import tool_grpo

    def curling_rollout(prompts: list, trainer: Any) -> dict[str, list]:
        trainer.accelerator.wait_for_everyone()
        gen = trainer.vllm_generation
        client = tool_grpo._client(gen, trainer.args.vllm_server_base_url)
        tok = trainer.processing_class.tokenizer
        prompt_ids, images, _ = trainer._tokenize_prompts(prompts)
        features = client.image_features(images)
        keys = trainer.curling_keys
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
            meta = pool["by_key"][keys[i]]
            lab = pool["labels"][meta["scene_id"]]
            mode = meta["tool_mode"]
            think_budget = T.THINK[mode]
            ref_prm = B.physics(lab, False)  # tools always simulate nominal reference sheet
            ids: list[int] = []
            logps: list[float] = []
            mask: list[int] = []
            j = {
                "gen": "",
                "lab": lab,
                "calls": 0,
                "rollouts": 0,
                "replays": 0,
                "errors": 0,
                "over": 0,
                "forced": 0,
                "memory": {},
                "located": [Path(p) for p in meta["located"]],
                "outcome": meta["outcome_seen"],
                "attempts": list(meta["attempts"]),
            }

            def env_tokens(txt: str) -> None:
                new = tok.encode(txt, add_special_tokens=False)
                ids.extend(new)
                logps.extend([0.0] * len(new))
                mask.extend([0] * len(new))

            def gen_tokens(room: int, stop_call: bool) -> list[int]:
                full = prompt_ids[i] + ids
                kw = {"stop": ["</call>"], "include_stop_str_in_output": True} if stop_call else {}
                out = client.generate(
                    prompts=[full],
                    features=[gen._place_features(features[i], full)],
                    max_tokens=room,
                    generation_kwargs=kw,
                    **sample,
                )
                new = out["completion_ids"][0]
                ids.extend(new)
                logps.extend(lp[0] for lp in out["logprobs"][0])
                mask.extend([1] * len(new))
                return new

            env_tokens(meta["prefix"])
            used = ans_used = 0
            while len(prompt_ids[i]) + len(ids) <= T.CONTEXT - 64:
                decoded = tok.decode(ids)
                thinking = "</think>" not in decoded
                if thinking and len(prompt_ids[i]) + len(ids) > T.CONTEXT - T.ANSWER_ROOM - 64:
                    env_tokens(CLOSE_THINK)
                    j["forced"], thinking = 1, False
                room = (think_budget - used) if thinking else (T.ANSWER_ROOM - ans_used)
                if room <= 0:
                    if thinking:
                        env_tokens(CLOSE_THINK)
                        j["forced"] = 1
                        continue
                    break
                stop_call = thinking and mode != "none"
                new = gen_tokens(max(1, room), stop_call=stop_call)
                if thinking:
                    used += len(new)
                else:
                    ans_used += len(new)
                trace = tok.decode(ids)
                if stop_call and "</think>" not in trace and "</call>" in tok.decode(new):
                    j["gen"] = trace
                    with _tool_lock:
                        res = T.tool_result(j, mode, ref_prm)
                    j["over"] += int(res.startswith("error: call budget used up"))
                    env_tokens(("" if trace.endswith("\n") else "\n") + f"<result>{res}</result>")
                    if used >= think_budget:
                        env_tokens(CLOSE_THINK)
                        j["forced"] = 1
                elif thinking and "</think>" not in trace and len(new) >= room:
                    env_tokens(CLOSE_THINK)
                    j["forced"] = 1
                else:
                    break
            return ids, logps, mask, j

        with ThreadPoolExecutor(max_workers=16) as ex:
            results = list(ex.map(one, range(len(prompts))))
        return {
            "prompt_ids": prompt_ids,
            "completion_ids": [r[0] for r in results],
            "logprobs": [r[1] for r in results],
            "env_mask": [r[2] for r in results],
            "tool_calls": [r[3]["calls"] for r in results],
            "tool_rollouts": [r[3]["rollouts"] for r in results],
            "tool_errors": [r[3]["errors"] for r in results],
            "tool_over": [r[3]["over"] for r in results],
            "tool_forced": [r[3]["forced"] for r in results],
        }

    return curling_rollout


def make_curling_rewards(
    tokenizer: Any,
    pool: dict[str, Any],
    holder: list[Any],
    *,
    reward_mode: str,
    rollout_cost: float = 0.0,
):
    """Build `(main_reward_fn, tool_cost_fn)` with zero in-budget rollout tax by default."""

    def main_reward(
        completion_ids,
        key,
        kind,
        tool_calls,
        tool_rollouts,
        tool_errors,
        tool_over,
        tool_forced,
        log_metric=None,
        **_,
    ):
        rewards: list[float] = []
        valid: list[bool] = []
        hits: list[float | None] = []
        raw_evs: list[float | None] = []
        ffpo_evs: list[float | None] = []
        for ids, k, kd in zip(completion_ids, key, kind, strict=True):
            txt = tokenizer.decode(ids, skip_special_tokens=False)
            meta = pool["by_key"][k]
            lab = pool["labels"][meta["scene_id"]]
            if kd.startswith("fwd"):
                r, ev, ok = score_curling_forward(txt, lab, reward_mode=reward_mode)
                rewards.append(r)
                valid.append(ok)
                hits.append(None)
                raw_evs.append(ev)
                ffpo_evs.append(None)
            else:
                r, shot = score_curling_goal(
                    txt,
                    lab,
                    reward_mode=reward_mode,
                    hidden=meta["hidden"],
                    first_loss_radii=meta["first_loss_radii"],
                )
                rewards.append(r)
                valid.append(shot is not None)
                hits.append(shot["success"] if shot else 0.0)
                ev = shot["event"] if shot else None
                raw_evs.append(ev)
                if shot is None:
                    ffpo_evs.append(None)
                elif shot["zero_contact"] > 0.5 and QA.needs_stone_contact(
                    lab, hidden=meta["hidden"]
                ):
                    ffpo_evs.append(0.0)
                else:
                    ffpo_evs.append(float(ev) if ev is not None else 0.0)

        if holder:
            holder[0]._curling_events = ffpo_evs
            holder[0]._curling_kinds = list(kind)
            holder[0]._curling_comp_ids = [list(x) for x in completion_ids]

        if log_metric is not None:
            for name in sorted(set(kind)):
                on = [i for i, kd in enumerate(kind) if kd == name]
                evs = [raw_evs[i] for i in on if raw_evs[i] is not None]
                log_metric(f"{name}/valid_rate", mean(valid[i] for i in on))
                log_metric(f"{name}/reward_mean", mean(rewards[i] for i in on))
                if evs:
                    log_metric(f"{name}/event_agreement", mean(evs))
                if not name.startswith("fwd"):
                    log_metric(f"{name}/success", mean(hits[i] or 0.0 for i in on))
        return rewards

    def tool_cost_fn(completion_ids, tool_rollouts, tool_errors, tool_over, tool_forced, **_):
        out = []
        for r_cnt, err_cnt, ov_cnt, fc_cnt in zip(
            tool_rollouts, tool_errors, tool_over, tool_forced, strict=True
        ):
            pen = rollout_cost * r_cnt + 0.05 * err_cnt + 0.20 * ov_cnt + 0.10 * fc_cnt
            out.append(-min(1.0, float(pen)))
        return out

    main_reward.__name__ = "curling_reward"
    tool_cost_fn.__name__ = "tool_cost"
    return main_reward, tool_cost_fn


def run_curling_grpo(
    bench: Path,
    t5_rows_path: Path | None,
    base_model: Path,
    adapter: Path,
    output: Path,
    *,
    reward_mode: str = "ffpo_v2",
    ffpo_lambda: float = 0.5,
    pred_span: str = "events",
    group_length_norm: bool | None = None,
    rollout_cost: float = 0.0,
    steps: int = 480,
    seed: int = 42,
    server_url: str,
    kl_beta: float = 0.04,
    limit: int | None = None,
) -> Path:
    if reward_mode not in REWARD_MODES:
        raise ValueError(f"Unknown reward_mode={reward_mode!r}")
    use_len_norm = (reward_mode == "ffpo_v2") if group_length_norm is None else group_length_norm
    os.environ.setdefault("WANDB_PROJECT", "inverser-curling")
    os.environ["WANDB_NAME"] = output.name

    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from trl import GRPOConfig, GRPOTrainer

    from inverser.capo import unified_grpo
    from inverser.capo.capo_trainer import LORA_TARGETS  # noqa: F401
    from inverser.wandb_tracker import start_wandb_run

    pool = build_pools(bench, t5_rows_path, limit=limit)
    plan = ("fwd_calc", "fwd_none", "t4_tools", "t4_none")
    if pool["t5"] and pool["t5h"]:
        plan = (*plan, "t5", "t5h")
    rng = random.Random(seed)
    seed_rows = [
        {"prompt": r["prompt"], "images": r["images"], "key": r["key"], "kind": r["kind"]}
        for r in pool["t4_tools"][: max(64, len(plan) * GROUP)]
    ]
    dataset = Dataset.from_list(seed_rows).with_transform(
        lambda batch: batch | {"images": [[_rgb(p) for p in names] for names in batch["images"]]}
    )

    class CurlingFFPOTrainer(GRPOTrainer):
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
            batch = draw_step(rng, pool, plan)
            if len(batch) != len(inputs):
                raise ValueError("Generation batch size mismatch")
            self.curling_kinds = [x["kind"] for x in batch]
            self.curling_keys = [x["key"] for x in batch]
            out = super()._generate_and_score_completions(batch)
            mask = out["completion_mask"]
            pad_t = int(mask.shape[1])
            comp_ids_list = getattr(
                self,
                "_curling_comp_ids",
                [row_ids.tolist() for row_ids in out["completion_ids"]],
            )
            adv = out["advantages"]
            if reward_mode == "ffpo_v2" and ffpo_lambda != 0.0:
                adv_2d = curling_token_advantages(
                    adv.detach().float().cpu().tolist(),
                    getattr(self, "_curling_events", [None] * len(comp_ids_list)),
                    getattr(self, "_curling_kinds", self.curling_kinds),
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

    settings = {
        "schema_version": "curling-grpo-v1",
        "reward_mode": reward_mode,
        "ffpo_lambda": ffpo_lambda if reward_mode == "ffpo_v2" else 0.0,
        "pred_span": pred_span if reward_mode == "ffpo_v2" else "none",
        "group_length_norm": use_len_norm,
        "rollout_cost": rollout_cost,
        "plan": list(plan),
        "steps": steps,
        "seed": seed,
        "kl_beta": kl_beta,
    }
    run = start_wandb_run(
        name=output.name,
        job_type="curling-rl",
        config=settings,
        tags=["rl", "curling", reward_mode],
        group="curling-rl",
    )
    processor = AutoProcessor.from_pretrained(str(base_model), local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        str(base_model), dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    )
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True, local_files_only=True)
    output.mkdir(parents=True, exist_ok=True)

    holder: list[Any] = []
    reward_fn, cost_fn = make_curling_rewards(
        processor.tokenizer, pool, holder, reward_mode=reward_mode, rollout_cost=rollout_cost
    )
    cfg = GRPOConfig(
        output_dir=str(output),
        max_steps=steps,
        seed=seed,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=len(plan) * GROUP // 4,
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
        generation_kwargs={"thinking_token_budget": 1024},
        vllm_group_port=51216 + (urlparse(server_url).port or 18111) - 18041,
    )
    cbs = [unified_grpo.full_logger(run, output / "metrics.jsonl")] if run else []
    trainer = CurlingFFPOTrainer(
        model=model,
        reward_funcs=[reward_fn, cost_fn],
        args=cfg,
        train_dataset=dataset,
        processing_class=processor,
        rollout_func=make_rollout_func(pool),
        callbacks=cbs,
    )
    holder.append(trainer)
    (output / "manifest.json").write_text(json.dumps(settings, indent=2) + "\n")
    res = trainer.train()
    trainer.save_model(str(output / "checkpoint"))
    if run:
        run.finish()
    return output / f"checkpoint-{res.global_step}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--t5-rows", type=Path, default=None)
    ap.add_argument("--model-path", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--reward-mode", choices=REWARD_MODES, default="ffpo_v2")
    ap.add_argument("--ffpo-lambda", type=float, default=0.5)
    ap.add_argument("--pred-span", choices=PRED_SPANS, default="events")
    ap.add_argument(
        "--group-length-norm", dest="group_length_norm", action="store_true", default=None
    )
    ap.add_argument("--no-group-length-norm", dest="group_length_norm", action="store_false")
    ap.add_argument("--rollout-cost", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=480)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--vllm-server-url", required=True)
    args = ap.parse_args()
    run_curling_grpo(
        args.bench,
        args.t5_rows,
        args.model_path,
        args.adapter,
        args.output,
        reward_mode=args.reward_mode,
        ffpo_lambda=args.ffpo_lambda,
        pred_span=args.pred_span,
        group_length_norm=args.group_length_norm,
        rollout_cost=args.rollout_cost,
        steps=args.steps,
        seed=args.seed,
        server_url=args.vllm_server_url,
        kl_beta=args.kl_beta,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
