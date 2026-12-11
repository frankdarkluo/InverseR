import copy
import re
from collections import Counter
from types import SimpleNamespace

import pytest

from inverser.capo import tool_grpo
from inverser.capo.skills import MODE_TOOLS, calc, tool_result


def eval_dispatch(gen, j, mode, max_calls, max_rollouts, rollout, locate, images):
    """scripts/tool_t4_eval.py's call handling before it moved into skills.tool_result."""
    m = re.match(r"(calc|rollout|locate):(.*)</call>$", gen.rsplit("<call>", 1)[-1], re.S)
    tool, src = (m.group(1), m.group(2).strip()) if m else (None, "")
    j["calls"] += 1
    if tool is None:
        res = "error: write <call>calc: ...</call> or <call>rollout: ...</call>"
    elif (
        mode == "none"
        or (tool == "rollout" and mode not in ("rollout", "all"))
        or (tool == "locate" and mode != "all")
    ):
        res = f"error: {tool} is not available"
    elif j["calls"] > max_calls or (tool == "rollout" and j["rollouts"] >= max_rollouts):
        res = "error: call budget used up; answer now"
    elif tool == "calc":
        res = calc(src, j["memory"])
    elif tool == "locate":
        res = (
            locate(images[1 if src == "goal" else 0])
            if src in ("initial", "goal")
            else "error: locate: initial or goal"
        )
    else:
        j["rollouts"] += 1
        res = rollout(src, gen)
    j["errors"] += res.startswith("error")
    return res


def fake_rollout(src, trace):
    return (
        "error: bad shot" if "bad" in src else f"rolled {src} after {trace.count('<call>')} calls"
    )


def fake_locate(image):
    return f"located {image}"


def test_shared_dispatch_keeps_the_eval_semantics():
    old = "1. <call>calc: a = 2</call>\n<result>a = 2.0000</result>\n"
    traces = [
        old + "<call>calc: b = a * 3</call>",
        old + "<call>calc: b = </call>",
        old + "<call>rollout: az = 10; v = 1; side = 0; vert = 0</call>",
        old + "<call>rollout: bad</call>",
        old + "<call>locate: initial</call>",
        old + "<call>locate: goal</call>",
        old + "<call>locate: middle</call>",
        old + "<call>teleport: now</call>",
        old + "calc: c = 1</call>",  # no opening tag: the latest <call> is the old, answered one
    ]
    states = [
        {"calls": 0, "rollouts": 0, "errors": 0, "memory": {"a": 2.0}},
        {"calls": 16, "rollouts": 2, "errors": 1, "memory": {}},
        {"calls": 3, "rollouts": 6, "errors": 0, "memory": {}},
    ]
    for mode in ("none", "calc", "rollout", "all"):  # the frozen eval semantics; t5 is tested in test_t5_tools.py
        for trace in traces:
            for state in states:
                for limits in ((16, 6), (12, 3)):
                    want_job, got_job = copy.deepcopy(state), copy.deepcopy(state)
                    want = eval_dispatch(
                        trace, want_job, mode, *limits, fake_rollout, fake_locate, ("I", "G")
                    )
                    got = tool_result(
                        trace,
                        got_job,
                        ("I", "G"),
                        fake_rollout,
                        fake_locate,
                        MODE_TOOLS[mode],
                        *limits,
                    )
                    assert (got, got_job) == (want, want_job), (mode, trace, state, limits)
    job = {"calls": 0, "rollouts": 0, "errors": 0, "memory": {}}
    # RL traces may end on a token such as ">\n"; the eval text never does
    assert (
        tool_result("<call>calc: x = 4</call>\n", job, (), None, None, ("calc",), 16, 6)
        == "x = 4.0000"
    )


class CharTokenizer:
    """One token per character, plus the two special tokens the loop looks for."""

    special = {"</think>": 1, "<|im_end|>": 2}

    def encode(self, text, add_special_tokens=False):
        ids, k = [], 0
        while k < len(text):
            hit = next((s for s in self.special if text.startswith(s, k)), None)
            ids.append(self.special[hit] if hit else ord(text[k]) + 10)
            k += len(hit) if hit else 1
        return ids

    def decode(self, ids):
        names = {v: k for k, v in self.special.items()}
        return "".join(names.get(i) or chr(i - 10) for i in ids)


class ScriptedClient:
    """vLLM stand-in: each request returns the next scripted round, cut to max_tokens."""

    def __init__(self, rounds):
        self.rounds, self.requests, self.tok = list(rounds), [], CharTokenizer()

    def image_features(self, images):
        return [None for _ in images]

    def generate(self, prompts, features, max_tokens, generation_kwargs, **sample):
        self.requests.append(
            {"max_tokens": max_tokens, "kwargs": generation_kwargs, "context": len(prompts[0])}
        )
        ids = self.tok.encode(self.rounds.pop(0))[:max_tokens]
        return {"completion_ids": [ids], "logprobs": [[[-0.1] for _ in ids]]}


def run(rounds, system, monkeypatch, pictures=("I", "G")):
    """One prompt through tool_rollout: two pictures make it T4, one makes it forward."""
    monkeypatch.setitem(tool_grpo._kit, "rollout", fake_rollout)
    monkeypatch.setitem(tool_grpo._kit, "locate", fake_locate)
    tok, client = CharTokenizer(), ScriptedClient(rounds)
    gen = SimpleNamespace(
        vllm_client=client,
        temperature=0.8,
        top_p=1.0,
        top_k=0,
        min_p=None,
        repetition_penalty=1.0,
        max_completion_length=40,
        generation_kwargs={"thinking_token_budget": 16},
        _place_features=lambda feature, ids: feature,
    )
    trainer = SimpleNamespace(
        accelerator=SimpleNamespace(wait_for_everyone=lambda: None),
        vllm_generation=gen,
        processing_class=SimpleNamespace(tokenizer=tok),
        _tokenize_prompts=lambda prompts: (
            [tok.encode("PROMPT")] * len(prompts),
            [list(pictures)] * len(prompts),
            {},
        ),
        args=SimpleNamespace(vllm_server_base_url="http://unused"),
    )
    prompt = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": "q"},
    ]
    out = tool_grpo.tool_rollout([prompt], trainer)
    ids, mask, logps = out["completion_ids"][0], out["env_mask"][0], out["logprobs"][0]
    assert len(ids) == len(mask) == len(logps)
    assert all((lp == 0.0) == (m == 0) for lp, m in zip(logps, mask, strict=True))
    env = "".join(tok.decode([t]) if m == 0 else "|" for t, m in zip(ids, mask, strict=True))
    return tok.decode(ids), [part for part in env.split("|") if part], out, client.requests


def test_tool_results_are_env_tokens_at_the_eval_positions(monkeypatch):
    text, env, out, requests = run(
        [
            "1. Locate: <call>locate: initial</call>\n",  # the stop landed inside a ">\n" token
            " a: <call>calc: a = 2 + 3</call>",
            " shot: <call>rollout: az = 1; v = 2; side = 0; vert = 0</call>",
            " done.</think>\n<answer>ok</answer><|im_end|>",
        ],
        "SYS" + tool_grpo.tool_tag(),
        monkeypatch,
    )
    results = [
        "<result>located I</result>",
        "\n<result>a = 5.0000</result>",
        "\n<result>rolled az = 1; v = 2; side = 0; vert = 0 after 3 calls</result>",
    ]
    assert env == results
    assert text == (
        "1. Locate: <call>locate: initial</call>\n"
        + results[0]
        + " a: <call>calc: a = 2 + 3</call>"
        + results[1]
        + " shot: <call>rollout: az = 1; v = 2; side = 0; vert = 0</call>"
        + results[2]
        + " done.</think>\n<answer>ok</answer><|im_end|>"
    )
    assert {k: v[0] for k, v in out.items() if k.startswith("tool_")} == {
        "tool_mode": "all",
        "tool_calls": 3,
        "tool_rollouts": 1,
        "tool_errors": 0,
        "tool_over": 0,
        "tool_forced": 0,
    }
    assert requests[0]["kwargs"] == {"stop": ["</call>"], "include_stop_str_in_output": True}
    assert requests[0]["max_tokens"] == tool_grpo.THINK_BUDGET
    assert requests[1]["max_tokens"] == tool_grpo.THINK_BUDGET - len(
        "1. Locate: <call>locate: initial</call>\n"
    )


def test_spent_think_budget_closes_the_think_as_env_tokens(monkeypatch):
    monkeypatch.setattr(tool_grpo, "THINK_BUDGET", 10)
    text, env, out, requests = run(
        ["x" * 50, "<answer>ok</answer><|im_end|>"], "SYS" + tool_grpo.tool_tag(), monkeypatch
    )
    assert text == "x" * 10 + tool_grpo.CLOSE + "<answer>ok</answer><|im_end|>"
    assert env == [tool_grpo.CLOSE] and out["tool_forced"] == [1]
    assert [r["max_tokens"] for r in requests] == [10, tool_grpo.ANSWER_ROOM]


def test_forward_prompts_generate_once_without_tools(monkeypatch):
    text, env, out, requests = run(
        ["<call>calc: a = 1</call> more text", "unused"], "SYS", monkeypatch, pictures=("F",)
    )
    assert text == "<call>calc: a = 1</call> more text" and env == []
    assert out["tool_mode"] == ["forward"] and out["tool_calls"] == [0]
    assert requests == [{"max_tokens": 40, "kwargs": {"thinking_token_budget": 16}, "context": 6}]


def test_t4_without_the_tag_runs_the_eval_no_tool_mode(monkeypatch):
    text, env, out, requests = run(
        [" cue (1, 2) <call>calc: a = 1</call>", " ok</think>\n<answer>x</answer><|im_end|>"],
        "SYS",
        monkeypatch,
    )
    assert env == [tool_grpo.NONE_PREFIX, "\n<result>error: calc is not available</result>"]
    assert text.startswith(tool_grpo.NONE_PREFIX + " cue (1, 2) <call>calc: a = 1</call>\n")
    assert out["tool_mode"] == ["none"] and out["tool_errors"] == [1] and out["tool_over"] == [0]
    assert requests[0]["max_tokens"] == tool_grpo.NONE_THINK
    assert requests[0]["context"] == len("PROMPT" + tool_grpo.NONE_PREFIX)
    assert requests[1]["max_tokens"] == tool_grpo.NONE_THINK - len(
        " cue (1, 2) <call>calc: a = 1</call>"
    )


def test_tool_cost_and_schedule():
    logged = {}
    batch = dict(
        tool_mode=["all", "all", "forward", "all", "none"],
        tool_calls=[4, 10, 0, 40, 2],
        tool_rollouts=[1, 6, 0, 6, 0],
        tool_errors=[0, 2, 0, 24, 2],
        tool_over=[0, 1, 0, 24, 0],
        tool_forced=[0, 1, 0, 1, 0],
    )
    v2 = tool_grpo.make_tool_cost(over_budget_cost=0.2, max_cost=1.0)
    costs = v2([[1], [2], [3], [4], [5]], **batch, log_metric=logged.__setitem__)
    # 0.03 per rollout, 0.05 per other failed call, 0.2 per over-budget call, at most 1.0 in total
    assert costs == pytest.approx([-0.03, -0.43, 0.0, -1.0, -0.1])
    # the defaults are v1's cost (the outcome-arm control is compared against v1)
    v1 = [-(0.03 * r + 0.05 * e) for r, e in zip(batch["tool_rollouts"], batch["tool_errors"])]
    assert tool_grpo.make_tool_cost()([[1]] * 5, **batch) == pytest.approx(v1)
    assert tool_grpo.make_tool_cost().__name__ == "tool_cost"  # TRL logs rewards/tool_cost/*
    assert logged == pytest.approx(
        {
            "tools/calls_per_completion": 54 / 3,
            "tools/rollouts_per_completion": 13 / 3,
            "tools/error_rate": 26 / 54,
            "tools/over_budget_per_completion": 25 / 3,
            "tools/forced_close_rate": 2 / 3,
            "notools/calls_per_completion": 2.0,
            "notools/rollouts_per_completion": 0.0,
            "notools/error_rate": 1.0,
            "notools/over_budget_per_completion": 0.0,
            "notools/forced_close_rate": 0.0,
        }
    )
    assert [tool_grpo.without_tools(f"scene-{k}", 0.5) for k in range(2000)].count(True) in range(
        900, 1100
    )
    assert not any(tool_grpo.without_tools(f"scene-{k}", 0.0) for k in range(200))
    assert tool_grpo.forward_t4_schedule((2, 2, 3)) == [
        (1, "forward"),
        (3, "T4"),
        (2, "forward"),
        (3, "T4"),
        (3, "forward"),
        (3, "T4"),
        (3, "forward"),
    ]
    with pytest.raises(ValueError):
        tool_grpo.forward_t4_schedule((1, 2, 3))


def test_pair_resampling_is_bounded_and_keeps_the_most_informative_draw():
    flat, varied = [1.0] * 8, [1.0] * 7 + [0.0]
    for draws, kept, rejected in (
        ([flat + flat, varied + flat, varied + varied], 2, 2),  # accepted on the third draw
        ([flat + flat, flat + varied, flat + flat, varied + varied], 1, 3),  # 4th never drawn
        ([flat + flat] * 3, 0, 3),
    ):
        queue = list(enumerate(draws))
        stats = Counter()
        scored = tool_grpo.resample_pair(lambda: queue.pop(0), stats)
        assert scored == next(i for i, d in enumerate(draws) if varied_count(d) == kept)
        assert stats["rejected_zero_variance_pair_groups"] == rejected
        assert stats["accepted_pair_groups"] == (kept == 2) and len(queue) == len(draws) - 3


def varied_count(rewards):
    return (min(rewards[:8]) != max(rewards[:8])) + (min(rewards[8:]) != max(rewards[8:]))


def test_withheld_rollout_hides_results_keeps_errors_counts_and_costs():
    seen = []

    def real(src, think):
        seen.append(src)
        return "error: rollout: bad shot" if "bad" in src else "first contact red1; miss: cue 0.1r"

    job = {"calls": 0, "rollouts": 0, "errors": 0, "memory": {}}
    hidden = tool_grpo.withheld(real)
    trace = "1. Read: cue (0.5, 0.5)\n<call>rollout: az = 90; v = 1; side = 0; vert = 0</call>"
    res = tool_result(trace, job, [None, None], hidden, None, MODE_TOOLS["all"], 16, 6)
    assert res == "result withheld" and job["rollouts"] == 1 and job["errors"] == 0
    bad = trace.replace("az = 90", "bad")
    res = tool_result(bad, job, [None, None], hidden, None, MODE_TOOLS["all"], 16, 6)
    assert res.startswith("error") and job["rollouts"] == 2 and job["errors"] == 1  # priced as without hiding
    assert len(seen) == 2  # every call still ran the simulator
