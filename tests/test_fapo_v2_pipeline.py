"""End-to-end tests for FAPO-v2 forward tools, SFT builder, error recovery, and RL rewards."""

import math
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest
import torch

from inverser.benchmark.vlm_suite import VLMForwardOutput
from inverser.capo.capo_trainer import mask_tool_results
from inverser.capo.fwd_tools import (
    FwdLocate,
    ffpo_token_advantages,
    forward_reward_v2,
    fwd_tool_result,
    group_length_scales,
    pair_shaped_rewards_v2,
    trig_text,
)
from inverser.physics import SnookerSimulator
from inverser.schemas import PhysicsConfig

DATA_ROOT = Path("data/research/inverser/valid")


def test_trig_text_precision():
    for deg in (0.0, 33.4, 90.0, 143.7, 270.0, 359.9):
        txt, cv, sv = trig_text("ux", "uy", deg)
        assert "ux =" in txt and "uy =" in txt
        assert abs(cv - math.cos(math.radians(deg))) < 6e-4
        assert abs(sv - math.sin(math.radians(deg))) < 6e-4


@pytest.mark.skipif(not DATA_ROOT.exists(), reason="validation split not present")
def test_fwd_locate_handles_cyan_ray():
    sim = SnookerSimulator(PhysicsConfig())
    loc = FwdLocate(sim)
    pub = DATA_ROOT / "public"
    with (pub / "scenes.jsonl").open() as f:
        scenes = [json.loads(next(f)) for _ in range(25)]
    for sc in scenes:
        with Image.open(pub / sc["forward"]["image"]) as im:
            blobs = loc.positions(im)
        assert len(blobs) == sc["forward"]["ball_count"]
        assert sum(1 for k, _, _ in blobs if k == "cue") == 1


def _make_out(seq: tuple[str, ...], xy: tuple[float, float]) -> VLMForwardOutput:
    return VLMForwardOutput(
        object_collisions=(False,),
        first_contact=None,
        cushion_set=tuple(sorted(set(seq))),
        cushion_sequence=seq,
        frames=tuple((xy, (1.0, 1.0)) for _ in range(5)),
        resting_state=(xy, (1.0, 1.0)),
    )


def test_forward_reward_v2_orders_cushions_and_sharpens_1r():
    truth = _make_out(("LEFT", "TOP"), (0.5, 0.5))
    swapped = _make_out(("TOP", "LEFT"), (0.5, 0.5))
    r_good = forward_reward_v2(truth, truth, 0.02625)
    r_swap = forward_reward_v2(swapped, truth, 0.02625)
    assert r_good.event == pytest.approx(1.0)
    assert r_swap.event == pytest.approx(0.75)
    assert r_good.gated - r_swap.gated > 0.30

    # Shifting cue ball from 0.5r (inside 1r) to 1.5r (outside 1r) creates a steep coordinate drop
    inside = _make_out(("LEFT", "TOP"), (0.513, 0.5))
    outside = _make_out(("LEFT", "TOP"), (0.540, 0.5))
    r_in = forward_reward_v2(inside, truth, 0.02625)
    r_out = forward_reward_v2(outside, truth, 0.02625)
    assert r_in.gated - r_out.gated > 0.45


def test_pair_shaped_rewards_v2_is_permutation_invariant():
    ta = _make_out(("LEFT",), (0.4, 0.5))
    tb = _make_out(("RIGHT",), (0.9, 0.5))
    pa1 = _make_out(("LEFT",), (0.41, 0.5))
    pa2 = _make_out(("RIGHT",), (0.85, 0.5))
    pb1 = _make_out(("RIGHT",), (0.89, 0.5))
    pb2 = _make_out(("LEFT",), (0.42, 0.5))
    a = [(0.8, pa1), (0.2, pa2), (0.0, None)]
    b1 = [(0.9, pb1), (0.1, pb2), (0.0, None)]
    b2 = [(0.0, None), (0.1, pb2), (0.9, pb1)]
    ra1, _ = pair_shaped_rewards_v2(a, b1, (ta, tb), 0.02625)
    ra2, _ = pair_shaped_rewards_v2(a, b2, (ta, tb), 0.02625)
    assert ra1 == pytest.approx(ra2)


def test_group_length_scales_balances_short_and_long_groups():
    lens = [400] * 8 + [4000] * 8
    scales = group_length_scales(lens, 8)
    total_n = sum(lens)
    eff_short = sum(scales[i] * lens[i] / total_n for i in range(8))
    eff_long = sum(scales[i] * lens[i] / total_n for i in range(8, 16))
    assert eff_short == pytest.approx(0.5)
    assert eff_long == pytest.approx(0.5)
    assert scales[0] / scales[8] == pytest.approx(10.0)


@pytest.mark.skipif(
    not (Path("data/research/inverser/sft").exists() and Path("data/research/inverser-sft-tools-C2/sft.jsonl").exists()),
    reason="SFT source splits not present",
)
def test_build_forward_tools_and_error_recovery_masking(tmp_path: Path):
    fwd_out = tmp_path / "fwd_sft"
    subprocess.run(
        [
            sys.executable,
            "scripts/build_sft_forward_tools.py",
            "--output",
            str(fwd_out),
            "--count",
            "12",
            "--workers",
            "2",
        ],
        check=True,
        env={**dict(__import__("os").environ), "PYTHONPATH": "src"},
    )
    rec_out = tmp_path / "recover_sft"
    subprocess.run(
        [
            sys.executable,
            "scripts/build_inverser_recover.py",
            "--input",
            str(fwd_out),
            "--output",
            str(rec_out),
            "--share",
            "1.0",
            "--workers",
            "2",
        ],
        check=True,
        env={**dict(__import__("os").environ), "PYTHONPATH": "src"},
    )
    rows = [json.loads(l) for l in (rec_out / "sft.jsonl").read_text().splitlines() if l.strip()]
    rec_fwd = [
        r for r in rows
        if len(r["image_paths"]) == 1 and "<result>error:" in r["completion"][0]["content"]
    ]
    assert len(rec_fwd) >= 4

    sim = SnookerSimulator(PhysicsConfig())
    loc = FwdLocate(sim)
    for r in rec_fwd:
        txt = r["completion"][0]["content"].split("</think>", 1)[0][len("<think>\n") :]
        job = {"calls": 0, "errors": 0, "memory": {}}
        pos = 0
        with Image.open(rec_out / r["image_paths"][0]) as im:
            while True:
                cs = txt.find("<call>", pos)
                if cs < 0:
                    break
                ce = txt.index("</call>", cs) + len("</call>")
                rs = txt.index("<result>", ce) + len("<result>")
                re_ = txt.index("</result>", rs)
                expected = txt[rs:re_]
                got = fwd_tool_result(txt[:ce], job, im, loc, max_calls=8)
                assert got == expected
                pos = re_ + len("</result>")

    pieces = [
        "<p>",
        "1. Locate: ",
        "<call>",
        "calc: _bad = cos(0.5)",
        "</call>",
        "\n<result>",
        "error: unknown function",
        "</result>\n",
        "<call>",
        "locate: initial",
        "</call>",
        "\n<result>",
        "cue (0.5, 0.5)",
        "</result>\n",
        "<answer>ok</answer>",
    ]
    ids = torch.arange(len(pieces)).unsqueeze(0)
    labels = ids.clone()
    labels[0, :1] = -100
    mask_tool_results(labels, ids, lambda xs: [pieces[i] for i in xs], failed_calls=True)
    unmasked = [p for p, lab in zip(pieces, labels[0].tolist()) if lab != -100]
    assert unmasked == ["1. Locate: ", "<call>", "locate: initial", "</call>", "<answer>ok</answer>"]


def test_ffpo_token_advantages_vs_shared_ablation():
    vocab = [
        "1. Plan</think>\n<answer>\n",
        "<collisions>1:true</collisions>\n",
        "<first_contact>1</first_contact>\n",
        "<cushion_set>none</cushion_set>\n",
        "<azimuth_deg>45.0</azimuth_deg>\n",
        "<cue_speed_mps>1.2</cue_speed_mps>\n</answer>",
    ]
    comp_ids = [list(range(len(vocab))) for _ in range(4)]
    # Row 0: Know-but-Miss (A_g = -0.8, E = 1.0); Row 1: Fluke (A_g = +0.5, E = 0.0)
    base_adv = [-0.8, 0.5, 1.2, -0.9]
    events = [1.0, 0.0, 1.0, 0.0]
    kinds = ["t4_none"] * 4

    ffpo = ffpo_token_advantages(
        base_adv, events, kinds, comp_ids, lambda xs: [vocab[i] for i in xs], lam=0.5, shared=False, group_size=4
    )
    shared = ffpo_token_advantages(
        base_adv, events, kinds, comp_ids, lambda xs: [vocab[i] for i in xs], lam=0.5, shared=True, group_size=4
    )
    # Know-but-Miss (row 0): forecast tokens (0..3) get boosted > A_act, while action tokens (4..5) stay A_act = -0.8
    assert ffpo[0][0] == pytest.approx(ffpo[0][3]) and ffpo[0][0] > -0.8
    assert ffpo[0][4] == pytest.approx(-0.8) and ffpo[0][5] == pytest.approx(-0.8)
    # Fluke (row 1): forecast tokens get penalized < A_act, while action tokens stay A_act = +0.5
    assert ffpo[1][0] < 0.5 and ffpo[1][4] == pytest.approx(0.5)
    # Shared-Advantage ablation: action tokens also receive the forecast bonus/penalty
    assert shared[0][4] == pytest.approx(ffpo[0][0])
    assert shared[1][4] == pytest.approx(ffpo[1][0])


def test_wrap_reward_with_events_zeros_trivial_zero_contact():
    from inverser.benchmark.vlm_suite import VLMGoalInput
    from inverser.capo import capo_grpo
    from inverser.capo.capo_env import GoalEpisode
    from inverser.capo.ffpo_grpo import wrap_reward_with_events
    from inverser.schemas import Layout

    sim = SnookerSimulator(PhysicsConfig())
    pub = DATA_ROOT / "public"
    if pub.exists():
        sc = json.loads(next((pub / "scenes.jsonl").open()))
        lab = json.loads(next((DATA_ROOT / "private/labels.jsonl").open()))
        real_ep = GoalEpisode(
            VLMGoalInput.model_validate(sc["goals"][0]),
            Layout.model_validate(lab["initial"]),
            Layout.model_validate(lab["goal"]),
            sim,
        )
    else:
        pytest.skip("validation split not present")

    def fake_base(completion_ids, key, kind):
        for kd in kind:
            if kd != "forward":
                capo_grpo.score_goal_completion("ans", real_ep, mode="capo", beta_e=0.0)
        return [0.5] * len(kind)

    holder = {}
    from unittest import mock

    # Force target to require an object-ball move (pocketed red_1)
    init_lay = Layout.model_validate(
        {
            "balls": [
                {"ball_id": "cue", "kind": "cue", "status": "on_table", "xy_m": [0.5, 0.5]},
                {"ball_id": "red_1", "kind": "red", "status": "on_table", "xy_m": [0.8, 0.8]},
            ]
        }
    )
    goal_move = Layout.model_validate(
        {
            "balls": [
                {"ball_id": "cue", "kind": "cue", "status": "on_table", "xy_m": [0.5, 0.5]},
                {"ball_id": "red_1", "kind": "red", "status": "pocketed", "xy_m": None},
            ]
        }
    )
    real_ep.initial, real_ep.target = init_lay, goal_move

    shots = [
        (0.2, {"event": 1.0, "zero_contact": 1.0, "success": 0.0}),
        (0.8, {"event": 1.0, "zero_contact": 0.0, "success": 1.0}),
    ]
    with mock.patch.object(capo_grpo, "score_goal_completion", side_effect=shots):
        wrapped = wrap_reward_with_events(fake_base, holder)
        res = wrapped([[1], [2], [3]], ["k0", "k1", "k2"], ["forward", "t4_none", "t4_tools"])
    assert res == [0.5, 0.5, 0.5]
    assert holder["ffpo_events"] == [None, 0.0, 1.0]


