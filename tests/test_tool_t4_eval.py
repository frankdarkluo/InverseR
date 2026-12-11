"""CPU checks of scripts/tool_t4_eval.py: the T5 feedback loop (fake vLLM) and oracle locate."""

import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
VALID = ROOT / "data/research/inverser/valid"
pytestmark = pytest.mark.skipif(not VALID.exists(), reason="needs data/research/inverser/valid")

MISS = (  # a valid shot that leaves the table nearly unchanged, so every attempt misses
    "1. Read: guess\n</think>\n\n<answer>\n<collisions>none</collisions>\n<first_contact>none</first_contact>\n"
    "<cushions>none</cushions>\n<azimuth_deg>0.0</azimuth_deg>\n<cue_speed_mps>0.05</cue_speed_mps>\n"
    "<tip_side>0</tip_side>\n<tip_vertical>0</tip_vertical>\n</answer>"
)


def load_script():
    spec = importlib.util.spec_from_file_location("tool_t4_eval", ROOT / "scripts/tool_t4_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_t5_feedback_turns(tmp_path, monkeypatch):
    script = load_script()
    seen = []

    class FakeLLM:
        def __init__(self, **kwargs):
            pass

        def generate(self, requests, params, use_tqdm=False):
            seen.extend(requests)
            out = types.SimpleNamespace(text=MISS, token_ids=[0] * 40, finish_reason="stop")
            return [types.SimpleNamespace(outputs=[out]) for _ in requests]

    class FakeProcessor:
        tokenizer = staticmethod(lambda text: {"input_ids": [0] * (len(text) // 4)})

        def apply_chat_template(self, messages, **kwargs):
            return messages[1]["content"][-1]["text"] + "<|im_start|>assistant\n<think>\n"

    import transformers

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=FakeLLM, SamplingParams=lambda **kw: kw))
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **k: FakeProcessor())
    out = tmp_path / "run"
    argv = ["x", "--model", "fake", "--mode", "none", "--name", "t", "--split", str(VALID), "--count", "2"]
    argv += ["--t5", "--attempts", "3", "--output", str(out), "--tsv", str(tmp_path / "rows.tsv")]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()

    rows = [json.loads(line) for line in (out / "jobs.jsonl").open()]
    assert [r["attempt_success"] for r in rows] == [[False] * 3] * 2
    assert [len(r["history"]) for r in rows] == [2, 2]
    first = [r for r in seen if "Attempt observations in order:" not in r["prompt"]]
    later = [r for r in seen if "Attempt observations in order:" in r["prompt"]]
    assert len(first) == 2 and len(later) == 4  # turns 2 and 3 of both scenes
    assert all("Yellow rings = GOAL" in r["prompt"] for r in later)
    goal_width = first[0]["multi_modal_data"]["image"][1].width
    assert all(r["multi_modal_data"]["image"][1].width > goal_width for r in later)  # GOAL | outcome
    initial_size = first[0]["multi_modal_data"]["image"][0].size
    assert all(r["multi_modal_data"]["image"][0].size == initial_size for r in later)  # INITIAL unchanged


def test_oracle_locate_agrees_with_locate_on_renders():
    script = load_script()
    from inverser.capo.skills import Locate
    from inverser.physics import SnookerSimulator
    from inverser.schemas import Layout, PhysicsConfig

    sim = SnookerSimulator(PhysicsConfig())
    locate, radius = Locate(sim), sim.config.ball_radius_m
    with (VALID / "public/scenes.jsonl").open() as f, (VALID / "private/labels.jsonl").open() as g:
        pairs = [(json.loads(a), json.loads(b)) for _, a, b in zip(range(12), f, g)]
    for scene, label in pairs:
        goal = next(x for x in scene["goals"] if x["task_id"].startswith("T4_"))
        for image, key in ((goal["initial_image"], "initial"), (goal["goal_image"], "goal")):
            measured = locate(Image.open(VALID / "public" / image).convert("RGB"))
            exact = script.oracle_locate(Layout.model_validate(label[key]))
            m, e = (re.findall(r"(\w+) \((-?[\d.]+), (-?[\d.]+)\)", s) for s in (measured, exact))
            assert [k for k, *_ in m] == [k for k, *_ in e], (scene["scene_id"], key)
            worst = max(max(abs(float(a) - float(c)), abs(float(b) - float(d))) for (_, a, b), (_, c, d) in zip(m, e))
            assert worst < 0.25 * radius, (scene["scene_id"], key, worst / radius)


ANSWER = MISS.split("1. Read: guess\n", 1)[1]  # the </think> and the answer of a shot that misses


def test_t5_mode_outcome_and_replay(tmp_path, monkeypatch):
    """t5 tools in the feedback loop: locate: outcome reads the last outcome and replay re-simulates attempt 1."""
    script = load_script()

    def step(prompt: str) -> str:
        gen = prompt.split("<think>\n", 1)[1]
        later = "Attempt observations in order:" in prompt
        if "<call>locate: initial</call>" not in gen:
            return "1. Locate: <call>locate: initial</call>"
        if "Read:" not in gen:
            found = re.findall(r"(cue|red) \((-?[\d.]+), (-?[\d.]+)\)", gen.split("<result>", 1)[1].split("</result>")[0])
            reds = [f"ball {n} ({x}, {y})" for n, (_, x, y) in enumerate((f for f in found if f[0] == "red"), start=1)]
            cue = next(f"cue ({x}, {y})" for k, x, y in found if k == "cue")
            return f"\n2. Read: {'; '.join([cue] + reds)}.\n" + ("<call>locate: outcome</call>" if later else ANSWER)
        if later and "<call>replay" not in gen:
            return "\n<call>replay: attempt = 1; friction = 0.5</call>"
        return "\n" + ANSWER

    class FakeLLM:
        def __init__(self, **kwargs):
            pass

        def generate(self, requests, params, use_tqdm=False):
            outs = [types.SimpleNamespace(text=step(r["prompt"]), token_ids=[0] * 40, finish_reason="stop") for r in requests]
            return [types.SimpleNamespace(outputs=[o]) for o in outs]

    class FakeProcessor:
        tokenizer = staticmethod(lambda text: {"input_ids": [0] * (len(text) // 4)})

        def apply_chat_template(self, messages, **kwargs):
            return messages[1]["content"][-1]["text"] + "<|im_start|>assistant\n<think>\n"

    import transformers

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=FakeLLM, SamplingParams=lambda **kw: kw))
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **k: FakeProcessor())
    out = tmp_path / "run"
    argv = ["x", "--model", "fake", "--mode", "t5", "--name", "t", "--split", str(VALID), "--count", "2"]
    argv += ["--t5", "--attempts", "3", "--output", str(out), "--tsv", str(tmp_path / "rows.tsv")]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()

    rows = [json.loads(line) for line in (out / "jobs.jsonl").open()]
    for r in rows:
        first, second = r["texts"][0], r["texts"][1]
        assert "<call>locate: initial</call>\n<result>cue (" in first and "locate: outcome" not in first
        assert "<call>locate: outcome</call>\n<result>cue (" in second
        assert "<call>replay: attempt = 1; friction = 0.5</call>\n<result>vs outcome 1: miss: cue " in second
