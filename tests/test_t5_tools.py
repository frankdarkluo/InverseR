from inverser.capo.skills import MODE_TOOLS, Rollout, tool_result
from inverser.physics import SnookerSimulator
from inverser.schemas import CueAction, PhysicsConfig

CFG = PhysicsConfig()
SIM = SnookerSimulator(CFG)
X, Y = CFG.table_width_m / 2, CFG.table_length_m / 2
THINK = f"1. Read: cue ({X:.4f}, {Y - 0.5:.4f}); ball 1 ({X:.4f}, {Y:.4f}).\n2. Goal: cue ({X:.4f}, {Y - 0.2:.4f}); ball 1 ({X:.4f}, {Y + 0.6:.4f})."
SHOT = "az = 90; v = 1.2; side = 0.00; vert = 0.00"
ACTION = CueAction(azimuth_deg=90, cue_speed_mps=1.2, tip_side=0, tip_vertical=0)


def seen_after(scale: float, restitution: float):
    """Where the balls stop on a table with this physics, as locate would report them."""
    sim = Rollout(SIM)._sim(str(scale), str(restitution))
    end = sim.replay(Rollout._layout({"cue": (X, Y - 0.5), "ball 1": (X, Y)}), ACTION).goal
    return [("cue" if b.ball_id == "cue" else "red", *b.xy_m) for b in end.balls]


def test_rollout_physics_args():
    rollout = Rollout(SIM, signed=True)
    plain = rollout(SHOT, THINK)
    assert plain == rollout(f"{SHOT}; friction = 1; restitution = {CFG.cushion_restitution}", THINK)
    assert rollout(f"{SHOT}; friction = 0.5", THINK) != plain
    assert rollout(f"{SHOT}; friction = 0", THINK).startswith("error:")


def test_replay_matches_the_true_physics():
    rollout = Rollout(SIM, signed=True)
    attempts = [(ACTION, seen_after(0.5, 0.65))]
    right = rollout.replay("attempt = 1; friction = 0.5; restitution = 0.65", THINK, attempts)
    nominal = rollout.replay("attempt = 1", THINK, attempts)
    assert right.startswith("vs outcome 1: miss: cue 0.0r") and "ball 1 0.0r" in right
    assert nominal != right and "0.0r" not in nominal.split("ball 1")[1][:6]
    assert rollout.replay("attempt = 1", THINK, []) == "error: no earlier attempt to replay"
    assert rollout.replay("attempt = 2", THINK, attempts) == "error: replay needs attempt = 1..1"


def test_t5_dispatch_outcome_and_budgets():
    rollout = Rollout(SIM, signed=True)
    job = {"calls": 0, "rollouts": 0, "errors": 0, "memory": {}, "outcome": "cue (0.1, 0.2)",
           "attempts": [(ACTION, seen_after(0.5, 0.65))]}
    call = lambda body, mode="t5", j=job: tool_result(f"{THINK}\n<call>{body}</call>", j, ("I", "G"), rollout, None, MODE_TOOLS[mode], 30, 6)
    assert call("locate: outcome") == "cue (0.1, 0.2)"
    for _ in range(4):
        assert call("replay: attempt = 1; friction = 0.5").startswith("vs outcome 1")
    assert call("replay: attempt = 1") == "error: call budget used up; answer now"
    assert call("replay: attempt = 1", "all", dict(job, replays=0)) == "error: replay is not available"
    t4 = {"calls": 0, "rollouts": 0, "errors": 0, "memory": {}}
    assert call("locate: outcome", "all", t4) == "error: locate: initial or goal"  # T4 unchanged
