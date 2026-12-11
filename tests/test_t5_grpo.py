from types import SimpleNamespace

import pytest
from PIL import Image
from test_tool_grpo import CharTokenizer, ScriptedClient

from inverser.capo import t5_grpo, tool_grpo
from inverser.schemas import BallPosition, CueAction, Layout
from inverser.study import public_physics
from inverser.vlm_suite import VLMGoalInput, format_goal_answer, forward_truth, normalize_goal_reply

SHOT = CueAction(azimuth_deg=90, cue_speed_mps=0.8, tip_side=0, tip_vertical=0)


class FakeRollout:
    sims: dict = {}

    def __call__(self, src, trace):
        return f"rolled {src}"

    def replay(self, src, trace, attempts):
        return f"replayed {src} on {[type(a).__name__ for a, _ in attempts]}"


def rollout(rows, rounds, monkeypatch, tmp_path):
    """Each row through t5_rollout with the scripted client; the prompt images are stand-ins."""
    monkeypatch.setitem(tool_grpo._kit, "rollout", FakeRollout())
    monkeypatch.setitem(tool_grpo._kit, "locate", lambda image: f"located {getattr(image, 'size', image)}")
    monkeypatch.setattr(t5_grpo, "ROWS", {row["key"]: row for row in rows})
    tok, client = CharTokenizer(), ScriptedClient(rounds)
    gen = SimpleNamespace(vllm_client=client, temperature=0.8, top_p=1.0, top_k=0, min_p=None,
                          repetition_penalty=1.0, _place_features=lambda feature, ids: feature)
    trainer = SimpleNamespace(
        accelerator=SimpleNamespace(wait_for_everyone=lambda: None),
        vllm_generation=gen,
        processing_class=SimpleNamespace(tokenizer=tok),
        _tokenize_prompts=lambda prompts: ([tok.encode("PROMPT")] * len(prompts), [["I", "G"]] * len(prompts), {}),
        args=SimpleNamespace(vllm_server_base_url="http://unused"),
        t5_keys=[row["key"] for row in rows],
    )
    out = t5_grpo.t5_rollout([[{"role": "user", "content": "q"}]] * len(rows), trainer)
    ids, mask = out["completion_ids"][0], out["env_mask"][0]
    env = "".join(tok.decode([t]) if m == 0 else "|" for t, m in zip(ids, mask, strict=True))
    return tok.decode(ids), [part for part in env.split("|") if part], out, client.requests


def test_t5_rows_run_the_eval_t5_mode(monkeypatch, tmp_path):
    for name, size in (("init", (4, 4)), ("pair", (9, 4)), ("goal", (6, 4))):
        Image.new("RGB", size).save(tmp_path / f"{name}.png")
    row = {"key": "s-turn2", "images": [str(tmp_path / "init.png"), str(tmp_path / "pair.png")],
           "goal_image": str(tmp_path / "goal.png"), "attempts": [[SHOT.model_dump(mode="json"), [["cue", 0.1, 0.2]]]],
           "outcome": "cue (0.1000, 0.2000)", "replies": ["{}"]}
    text, env, out, requests = rollout(
        [row],
        [" cue (1, 2) <call>locate: goal</call>", " <call>locate: outcome</call>",
         " <call>replay: attempt = 1; friction = 0.5</call>", " done.</think>\n<answer>ok</answer><|im_end|>"],
        monkeypatch, tmp_path,
    )
    assert env == [t5_grpo.T5_PREFIX, "\n<result>located (6, 4)</result>", "\n<result>cue (0.1000, 0.2000)</result>",
                   "\n<result>replayed attempt = 1; friction = 0.5 on ['CueAction']</result>"]
    assert text.startswith(t5_grpo.T5_PREFIX + " cue (1, 2)") and text.endswith("<answer>ok</answer><|im_end|>")
    assert {k: v[0] for k, v in out.items() if k.startswith("tool_")} == {
        "tool_mode": "t5", "tool_calls": 3, "tool_rollouts": 0, "tool_replays": 1, "tool_errors": 0, "tool_over": 0,
        "tool_forced": 0}
    assert requests[0]["max_tokens"] == t5_grpo.T5_THINK


def test_t4_rows_run_the_all_tools_mode(monkeypatch, tmp_path):
    text, env, out, requests = rollout(
        [{"key": "t4", "images": [], "replies": []}],
        [" <call>locate: goal</call>", " <call>replay: attempt = 1</call>", " ok</think>\n<answer>x</answer>"],
        monkeypatch, tmp_path,
    )
    assert env == ["\n<result>located G</result>", "\n<result>error: replay is not available</result>"]
    assert text.startswith(" <call>locate: goal</call>")  # no forced prefix outside T5
    assert out["tool_mode"] == ["all"] and out["tool_errors"] == [1]
    assert requests[0]["max_tokens"] == tool_grpo.THINK_BUDGET


class Tok:
    """decode_completion's view of a tokenizer: one id per character, </think> = 2."""

    def convert_tokens_to_ids(self, token):
        return {"<think>": 1, "</think>": 2}[token]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i > 2)


def test_reward_plays_the_row_on_its_own_table():
    true = t5_grpo.table(0.5, 0.65)
    initial = Layout(balls=(BallPosition(ball_id="cue", kind="cue", xy_m=(0.6, 0.8)),
                            BallPosition(ball_id="red_0", kind="red", xy_m=(0.6, 1.2))))
    end = true.replay(initial, SHOT)
    withheld = ("sliding_friction", "rolling_friction", "cushion_restitution")  # the unknown table of every T5 row
    physics = public_physics(true, withheld_parameters=withheld)
    task = VLMGoalInput(task_id="T5_interactive_adaptation", episode_id="case", initial_image="i", goal_image="g",
                        ball_count=2, table_metres=(physics.table.width_m, physics.table.length_m),
                        ball_radius_m=physics.table.ball_radius_m, parameters=physics.parameters,
                        withheld_parameters=withheld, max_attempts=3)
    answer = format_goal_answer(SHOT, forward_truth(initial, end, true.config, physics.table))
    first = normalize_goal_reply(format_goal_answer(SHOT.model_copy(update={"cue_speed_mps": 1.6}), None))
    row = {"task": task.model_dump(mode="json"), "initial": initial.model_dump(mode="json"),
           "goal": end.goal.model_dump(mode="json"), "physics": [0.5, 0.65], "replies": [first]}
    t5_grpo.ROWS.update({"right": row, "fresh": row | {"replies": []}, "fast": row | {"physics": [2.0, 0.97]}})
    ids = [ord(c) for c in "plan"] + [2] + [ord(c) for c in answer]
    logged = {}
    reward = t5_grpo.make_reward(Tok())
    got = reward([ids] * 3, ["right", "fresh", "fast"], ["t5"] * 3, [0] * 3, [0] * 3, [0] * 3, log_metric=logged.__setitem__)
    assert got[0] > got[1] > 1 and got[2] < got[1]  # the earlier miss adds improvement credit; wrong table
    assert logged["t5/success"] == pytest.approx(2 / 3)
