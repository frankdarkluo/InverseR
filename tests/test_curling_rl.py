"""Live FCV1 physics & token-advantage unit tests for Curling RL (`curling_grpo.py`)."""

import sys
from pathlib import Path

import pytest

CURLING_SCRIPTS = Path(__file__).resolve().parents[1] / "curling" / "scripts"
LIB_SO = Path(__file__).resolve().parents[1] / "curling" / "bin" / "libfcv1p.so"

pytestmark = pytest.mark.skipif(not LIB_SO.is_file(), reason="curling/bin/libfcv1p.so not compiled")


def _load_modules():
    if str(CURLING_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(CURLING_SCRIPTS))
    import bench_score as B
    import curling_grpo as CG
    import curling_quadrant_attribution as QA

    return B, CG, QA


def test_curling_goal_rewards_and_zero_contact_guard() -> None:
    B, CG, QA = _load_modules()
    # Real championship take-out geometry (cw curls +x ~1.9 m over 38.4 m sheet)
    action = {"speed_mps": 2.6995, "aim_x_m": -2.7378, "turn": "cw"}
    prm = (1.0, 1.0, 1.0, 0.2)
    base_label = {
        "scene_id": "test_takeout",
        "family": "contact",
        "initial": [{"team": 2, "xy_m": [-1.2192, -0.1524]}],
        "parameters": {
            "friction_scale": 1.0,
            "curl_scale": 1.0,
            "restitution": 1.0,
            "stone_friction": 0.2,
        },
    }
    goal_layout, first = B.replay(base_label, action, prm)
    assert first == 1
    label = {**base_label, "goal": goal_layout, "action": action}
    assert QA.needs_stone_contact(label)

    exact_reply = (
        "<think>\n1. Plan\n</think>\n<answer>\n"
        "<collisions>1:true</collisions>\n<first_contact>1</first_contact>\n"
        "<speed_mps>2.6995</speed_mps>\n<aim_x_m>-2.7378</aim_x_m>\n<turn>cw</turn>\n</answer>"
    )
    r_bin, m_bin = CG.score_curling_goal(exact_reply, label, reward_mode="binary_outcome")
    assert r_bin == 1.0 and m_bin is not None and m_bin["event"] == pytest.approx(1.0)

    r_fapo, m_fapo = CG.score_curling_goal(exact_reply, label, reward_mode="scalar_fapo")
    # Wrong contact forecast on the same winning delivery receives strictly lower FAPO reward!
    fluke_reply = exact_reply.replace("1:true", "1:false").replace(
        "<first_contact>1</first_contact>", "<first_contact>none</first_contact>"
    )
    r_fluke, m_fluke = CG.score_curling_goal(fluke_reply, label, reward_mode="scalar_fapo")
    assert m_fluke is not None and m_fluke["success"] == 1.0 and m_fluke["event"] == 0.0
    assert r_fapo > r_fluke + 0.5

    # Trivial wide miss that hits nothing: raw forecast "none" matches simulated zero-contact,
    # and `needs_stone_contact` + `zero_contact > 0.5` triggers the FFPO zero-contact guard!
    wide_miss = (
        "<think>\n1. Miss\n</think>\n<answer>\n"
        "<collisions>1:false</collisions>\n<first_contact>none</first_contact>\n"
        "<speed_mps>2.3000</speed_mps>\n<aim_x_m>1.8000</aim_x_m>\n<turn>cw</turn>\n</answer>"
    )
    r_miss_bin, m_miss = CG.score_curling_goal(wide_miss, label, reward_mode="binary_outcome")
    assert r_miss_bin == 0.0 and m_miss is not None and m_miss["zero_contact"] == 1.0


def test_curling_events_span_isolates_think_and_delivery_tokens() -> None:
    _, CG, _ = _load_modules()
    pieces = [
        "<think>",
        "\n<call>rollout: speed = 2.65; aim_x = 0.05; turn = cw</call>\n",
        "</think>\n<answer>\n",
        "<collisions>1:true</collisions>\n",
        "<first_contact>1</first_contact>\n",
        "<speed_mps>2.6500</speed_mps>\n",
        "<aim_x_m>0.0500</aim_x_m>\n",
        "<turn>cw</turn>\n</answer>",
    ]
    ids = list(range(len(pieces)))
    out = CG.curling_token_advantages(
        base_adv=[-0.6, 0.6],
        events=[1.0, 0.0],
        kinds=["t4_tools", "t4_tools"],
        completion_ids=[ids, ids],
        pieces_of=lambda seq: [pieces[i] for i in seq],
        lam=0.5,
        pred_span="events",
        group_size=2,
    )
    for idx in (0, 1, 2, 5, 6, 7):
        assert out[0][idx] == pytest.approx(-0.6)
    for idx in (3, 4):
        assert out[0][idx] == pytest.approx(-0.1)
