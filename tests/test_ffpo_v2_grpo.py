"""Unit tests for `ffpo_v2_grpo.py` (`binary_outcome` verifier and `<events>`-only `ffpo_v2`)."""

from inverser.benchmark.vlm_suite import (
    DYNAMIC_PARAMETERS,
    VLMForwardInput,
    VLMForwardOutput,
    VLMGoalInput,
    format_forward_answer,
)
from inverser.capo.capo_env import GoalEpisode
from inverser.capo.ffpo_v2_grpo import (
    exact_span_token_advantages,
    score_binary_forward,
    score_binary_goal,
)
from inverser.physics import SnookerSimulator
from inverser.schemas import Layout, PhysicsConfig


def test_events_span_isolates_think_and_cue_tokens() -> None:
    pieces = [
        "<think>",
        "\n<call>rollout: speed=1.2</call>\n",
        "</think>\n",
        "<answer>\n",
        "<collisions>1:true</collisions>\n",
        "<first_contact>1</first_contact>\n",
        "<cushions>TOP</cushions>\n",
        "<azimuth_deg>45.0</azimuth_deg>\n",
        "<cue_speed_mps>1.5</cue_speed_mps>\n",
        "</answer>",
    ]
    ids = list(range(len(pieces)))
    out = exact_span_token_advantages(
        base_adv=[-0.5, 0.5],
        events=[1.0, 0.0],
        kinds=["t4_tools", "t4_tools"],
        completion_ids=[ids, ids],
        pieces_of=lambda seq: [pieces[i] for i in seq],
        lam=0.5,
        pred_span="events",
        group_size=2,
    )
    # Row 0 has base_adv = -0.5, AE = +1.0 -> A_pred = 0.0, A_act = -0.5
    # <think> (idx 0..2), <answer>\n (idx 3), and <azimuth_deg>.. (idx 7..9) get A_act = -0.5!
    for idx in (0, 1, 2, 3, 7, 8, 9):
        assert abs(out[0][idx] - (-0.5)) < 1e-6, (idx, pieces[idx], out[0][idx])
    # ONLY <collisions>..<cushions> (idx 4, 5, 6) receive A_pred = -0.5 + 0.5 * 1.0 = 0.0!
    for idx in (4, 5, 6):
        assert abs(out[0][idx] - 0.0) < 1e-6, (idx, pieces[idx], out[0][idx])


def test_binary_outcome_goal_gives_strict_zero_on_near_miss_and_one_on_hit() -> None:
    sim = SnookerSimulator(PhysicsConfig())
    initial = Layout.model_validate(
        {
            "balls": [
                {"ball_id": "cue", "kind": "cue", "status": "on_table", "xy_m": [0.9, 0.9]},
                {"ball_id": "red_1", "kind": "red", "status": "on_table", "xy_m": [0.9, 1.5]},
            ]
        }
    )
    from inverser.schemas import CueAction

    true_shot = CueAction(azimuth_deg=90.0, cue_speed_mps=1.2, tip_side=0.0, tip_vertical=0.0)
    goal = sim.replay(initial, true_shot).goal
    cfg = sim.config.model_dump()
    task = VLMGoalInput(
        task_id="T4_visual_inverse",
        episode_id="ep_test",
        initial_image="init.png",
        goal_image="goal.png",
        ball_count=2,
        table_metres=(1.778, 3.569),
        ball_radius_m=sim.config.ball_radius_m,
        parameters={k: float(cfg[k]) for k in DYNAMIC_PARAMETERS},
        max_attempts=1,
    )

    ep_hit = GoalEpisode(task, initial, goal, sim)
    hit_reply = (
        "<answer>\n<collisions>1:true</collisions>\n<first_contact>1</first_contact>\n"
        "<cushions>none</cushions>\n<azimuth_deg>90.0</azimuth_deg>\n"
        "<cue_speed_mps>1.2</cue_speed_mps>\n<tip_side>0.0</tip_side>\n"
        "<tip_vertical>0.0</tip_vertical>\n</answer>"
    )
    r_hit, meta_hit = score_binary_goal(hit_reply, ep_hit)
    assert r_hit == 1.0 and meta_hit is not None and meta_hit["success"] == 1.0

    # Near miss (~2-4r away): dense shaping would give > 0.7, binary_outcome MUST give exact 0.0!
    ep_miss = GoalEpisode(task, initial, goal, sim)
    miss_reply = hit_reply.replace(
        "<cue_speed_mps>1.2</cue_speed_mps>", "<cue_speed_mps>0.85</cue_speed_mps>"
    )
    r_miss, meta_miss = score_binary_goal(miss_reply, ep_miss)
    assert r_miss == 0.0 and meta_miss is not None and meta_miss["success"] == 0.0

    ep_bad = GoalEpisode(task, initial, goal, sim)
    r_bad, meta_bad = score_binary_goal("not a valid answer", ep_bad)
    assert r_bad == -1.0 and meta_bad is None


def test_binary_outcome_forward_scores_exact_s_total() -> None:
    truth = VLMForwardOutput(
        object_collisions=(True,),
        first_contact=1,
        cushion_set=("TOP",),
        cushion_sequence=("TOP",),
        frames=(((0.5, 0.5), (0.6, 0.6)),) * 5,
        resting_state=((0.5, 0.8), (0.6, 1.2)),
    )
    exact_text = format_forward_answer(truth)
    r_ok, pred_ok = score_binary_forward(exact_text, truth, radius=0.02625)
    assert pred_ok is not None and abs(r_ok - 1.0) < 1e-9

    wrong_truth = VLMForwardOutput(
        object_collisions=(False,),
        first_contact=None,
        cushion_set=(),
        cushion_sequence=(),
        frames=(((0.1, 0.1), (0.1, 0.2)),) * 5,
        resting_state=((0.1, 0.1), (0.1, 0.2)),
    )
    r_zero, _ = score_binary_forward(format_forward_answer(wrong_truth), truth, radius=0.02625)
    assert abs(r_zero - 0.0) < 1e-9


def test_make_v2_reward_end_to_end_all_kinds() -> None:
    from types import SimpleNamespace

    from inverser.capo.ffpo_v2_grpo import GROUP, make_v2_reward

    sim = SnookerSimulator(PhysicsConfig())
    cfg = sim.config.model_dump()
    initial = Layout.model_validate(
        {
            "balls": [
                {"ball_id": "cue", "kind": "cue", "status": "on_table", "xy_m": [0.9, 0.9]},
                {"ball_id": "red_1", "kind": "red", "status": "on_table", "xy_m": [0.9, 1.5]},
            ]
        }
    )
    from inverser.schemas import CueAction

    shot = CueAction(azimuth_deg=90.0, cue_speed_mps=1.2, tip_side=0.0, tip_vertical=0.0)
    goal = sim.replay(initial, shot).goal
    truth = VLMForwardOutput(
        object_collisions=(True,),
        first_contact=1,
        cushion_set=("TOP",),
        cushion_sequence=("TOP",),
        frames=(((0.9, 1.0), (0.9, 1.6)),) * 5,
        resting_state=((0.9, 1.2), (0.9, 2.0)),
    )
    goal_task = VLMGoalInput(
        task_id="T4_visual_inverse",
        episode_id="ep1",
        initial_image="i.png",
        goal_image="g.png",
        ball_count=2,
        table_metres=(1.778, 3.569),
        ball_radius_m=sim.config.ball_radius_m,
        parameters={k: float(cfg[k]) for k in DYNAMIC_PARAMETERS},
        max_attempts=1,
    ).model_dump(mode="json")

    fwd_in = VLMForwardInput(
        scene_id="sc1",
        image="f.png",
        ball_count=2,
        table_metres=(1.778, 3.569),
        ball_radius_m=0.02625,
        parameters={k: float(cfg[k]) for k in DYNAMIC_PARAMETERS},
        action=shot,
    ).model_dump(mode="json")

    pool = {
        "forward": {
            "fa": {"scene": {"forward": fwd_in}, "label": {"truth": truth.model_dump(mode="json")}},
            "fb": {"scene": {"forward": fwd_in}, "label": {"truth": truth.model_dump(mode="json")}},
        },
        "t4": {
            "g1": {
                "scene": {"goals": [goal_task]},
                "label": {
                    "initial": initial.model_dump(mode="json"),
                    "goal": goal.model_dump(mode="json"),
                },
            }
        },
        "t5": {
            "t5_1": {
                "task": goal_task,
                "initial": initial.model_dump(mode="json"),
                "goal": goal.model_dump(mode="json"),
                "physics": None,
                "replies": [],
            }
        },
    }
    fwd_txt = f"<think>ok</think>\n{format_forward_answer(truth)}"
    goal_txt = (
        "<think>ok</think>\n<answer>\n<collisions>1:true</collisions>\n<first_contact>1</first_contact>\n"
        "<cushions>none</cushions>\n<azimuth_deg>90.0</azimuth_deg>\n<cue_speed_mps>1.2</cue_speed_mps>\n"
        "<tip_side>0.0</tip_side>\n<tip_vertical>0.0</tip_vertical>\n</answer>"
    )
    texts = [fwd_txt] * (2 * GROUP) + [goal_txt] * (4 * GROUP)

    class DummyTok:
        def convert_tokens_to_ids(self, t: str) -> int:
            return 1 if t == "<think>" else 2

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return texts[ids[0] - 1000].split("</think>\n", 1)[1] if ids[0] >= 1000 else "ok"

    comp_ids = [[100, 2, 1000 + i] for i in range(len(texts))]
    keys = ["fa"] * GROUP + ["fb"] * GROUP + ["g1"] * (2 * GROUP) + ["t5_1"] * (2 * GROUP)
    kinds = (
        ["forward"] * (2 * GROUP)
        + ["t4_tools"] * GROUP
        + ["t4_none"] * GROUP
        + ["t5"] * (2 * GROUP)
    )
    zeros = [0] * len(texts)

    for mode in ("ffpo_v2", "binary_outcome"):
        holder = [SimpleNamespace()]
        logged: dict[str, float] = {}
        fn = make_v2_reward(DummyTok(), pool, holder, reward_mode=mode)
        rews = fn(
            comp_ids,
            keys,
            kinds,
            ["none"] * len(texts),
            zeros,
            zeros,
            zeros,
            zeros,
            zeros,
            zeros,
            log_metric=lambda k, v: logged.setdefault(k, float(v)),
        )
        assert len(rews) == 6 * GROUP and all(isinstance(r, float) and r > 0.5 for r in rews)
        assert (
            "forward/reward_mean" in logged
            and "t4_tools/success" in logged
            and "t5/success" in logged
        )
