"""Think-time tools for T4 (paper Sec. 3.4): `calc` executes solve_ghost_geometry's arithmetic,
`rollout` is verify_causal_rollout and `locate` measures ball centres on an input image. None of them
sees scene files or labels: calc takes numbers only, rollout simulates the layout the model itself wrote
on its `Read:` line under nominal physics, and locate reads pixels of the INITIAL or GOAL image.

Trace syntax inside <think>:
  <call>calc: dx = 1.024; dy = 0.487; h = heading(dx, dy); d = hypot(dx, dy)</call>
  <result>dx = 1.0240; dy = 0.4870; h = 25.43; d = 1.1339</result>
  <call>rollout: az = 341.48; v = 0.870; side = 0.00; vert = 0.42</call>
  <result>rest: cue (1.602, 0.341); ball 1 (0.832, 0.668); first contact ball 1; cushions RIGHT;
  miss: cue 0.4r, ball 1 2.3r</result>
  <call>locate: initial</call>
  <result>cue (0.7691, 0.1102); red (0.2558, 2.2571); red (0.4069, 2.7003)</result>
"""

import ast
import math
import operator
import re

import numpy as np
from PIL import Image
from scipy import ndimage

from inverser.benchmark.vlm_suite import _boundary_map
from inverser.core.preview import render_layout
from inverser.physics import SimulationFailure, SnookerSimulator
from inverser.schemas import CueAction, Layout, PhysicsConfig
from inverser.study import public_physics

FUNCS = {
    "sqrt": math.sqrt,
    "hypot": math.hypot,
    "heading": lambda dx, dy: math.degrees(math.atan2(dy, dx)) % 360,  # x-right, y-up, 0-360
    "cosd": lambda deg: math.cos(math.radians(deg)),
    "sind": lambda deg: math.sin(math.radians(deg)),
    "wrap": lambda deg: (deg + 180) % 360 - 180,
    "abs": abs,
    "min": min,
    "max": max,
}
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
NAME = r"(cue|ball \d+)"
NUM = r"(-?\d+(?:\.\d+)?)"


def fmt(x: float) -> str:
    return f"{x:.2f}" if abs(x) >= 100 else f"{x:.4f}"


def _eval(node: ast.AST, env: dict[str, float]) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _eval(node.operand, env)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        left, right = _eval(node.left, env), _eval(node.right, env)
        if isinstance(node.op, ast.Pow) and abs(right) > 4:
            raise ValueError("exponent too large")
        return OPS[type(node.op)](left, right)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in FUNCS
        and not node.keywords
    ):
        return float(FUNCS[node.func.id](*(_eval(arg, env) for arg in node.args)))
    raise ValueError(f"unsupported expression: {ast.unparse(node)}")


def calc(src: str, memory: dict[str, float] | None = None) -> str:
    """`a = expr; b = expr` (later lines may use earlier names) -> `a = 1.2340; b = 5.6780`.
    With `memory`, names persist across calls of one trace, like a calculator's memory."""
    env: dict[str, float] = {} if memory is None else memory
    out = []
    try:
        for stmt in filter(None, (part.strip() for part in src.split(";"))):
            name, eq, expr = stmt.partition("=")
            name = name.strip()
            if not eq or not name.isidentifier() or name in FUNCS:
                raise ValueError(f"expected 'name = expression', got {stmt!r}")
            env[name] = _eval(ast.parse(expr.strip(), mode="eval").body, env)
            out.append(f"{name} = {fmt(env[name])}")
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError) as error:
        return f"error: {error}"
    return "; ".join(out) if out else "error: empty"


def read_balls(line: str) -> dict[str, tuple[float, float]]:
    return {
        name: (float(x), float(y))
        for name, x, y in re.findall(NAME + r" \(" + NUM + ", " + NUM + r"\)", line)
    }


class Rollout:
    """verify_causal_rollout: one nominal Pooltool replay of the model's own Read: layout."""

    def __init__(self, simulator: SnookerSimulator, signed: bool = False):
        self.sim, self.signed = simulator, signed  # signed: also report each miss as (dx, dy) in r
        self.side = _boundary_map(public_physics(simulator).table)
        self.sims: dict[tuple[float, float], SnookerSimulator] = {}

    def _sim(self, friction: str | None, restitution: str | None) -> SnookerSimulator:
        """The nominal simulator, or one whose cloth friction is scaled by `friction` and whose cushion
        restitution is `restitution` (T5: the agent's own guess at an unknown table)."""
        if friction is None and restitution is None:
            return self.sim
        c = self.sim.config
        key = (float(friction) if friction is not None else 1.0, float(restitution) if restitution is not None else c.cushion_restitution)
        if not (0.05 <= key[0] <= 10 and 0.05 <= key[1] <= 1):
            raise ValueError("friction must be 0.05-10 (x standard) and restitution 0.05-1")
        if key not in self.sims:
            self.sims[key] = SnookerSimulator(PhysicsConfig.model_validate(c.model_dump() | {
                "sliding_friction": c.sliding_friction * key[0],
                "rolling_friction": c.rolling_friction * key[0],
                "cushion_restitution": key[1],
            }))
        return self.sims[key]

    @staticmethod
    def _layout(balls: dict[str, tuple[float, float]]) -> Layout:
        return Layout.model_validate(
            {
                "balls": [
                    {
                        "ball_id": name.replace(" ", "_"),
                        "kind": "cue" if name == "cue" else "red",
                        "status": "on_table",
                        "xy_m": xy,
                    }
                    for name, xy in balls.items()
                ]
            }
        )

    def replay(self, src: str, think: str, attempts: list) -> str:
        """Re-simulate earlier attempt k on the Read: line with the given physics and report each ball's miss
        from where that attempt's balls were seen to stop, as (dx, dy) in ball radii. `attempts` holds one
        (action, seen) per attempt; seen = [(kind, x, y)] from locate on that attempt's outcome."""
        reads = re.findall(r"Read: ([^\n]*)", think)
        balls = read_balls(reads[-1]) if reads else {}
        if "cue" not in balls:
            return "error: write the Read: line (cue first) before calling replay"
        if not attempts:
            return "error: no earlier attempt to replay"
        args = dict(re.findall(r"(attempt|friction|restitution) = " + NUM, src))
        try:
            k = int(float(args["attempt"]))
            if not 1 <= k <= len(attempts):
                raise IndexError
        except (KeyError, IndexError):
            return f"error: replay needs attempt = 1..{len(attempts)}"
        if attempts[k - 1] is None:
            return f"error: attempt {k} has no outcome to replay"
        action, seen = attempts[k - 1]
        try:
            replay = self._sim(args.get("friction"), args.get("restitution")).replay(self._layout(balls), action)
        except (ValueError, SimulationFailure) as error:
            return f"error: {str(error)[:120]}"
        radius, free, miss = self.sim.config.ball_radius_m, list(seen), []
        for b in replay.goal.balls:  # each simulated ball against the nearest seen ball of its colour
            name, end = b.ball_id.replace("_", " "), b.xy_m
            near = [c for c in free if c[0] == ("cue" if name == "cue" else "red")]
            if end is None or not near:
                miss.append(f"{name} {'pocketed' if end is None else 'not seen'}")
                continue
            c = min(near, key=lambda c: math.dist(end, c[1:]))
            free.remove(c)
            miss.append(f"{name} {math.dist(end, c[1:]) / radius:.1f}r ({(end[0] - c[1]) / radius:+.2f}, {(end[1] - c[2]) / radius:+.2f})")
        return f"vs outcome {k}: miss: " + ", ".join(miss)

    def __call__(self, src: str, think: str) -> str:
        reads = re.findall(r"Read: ([^\n]*)", think)
        goals = re.findall(r"Goal: ([^\n]*)", think)
        balls = read_balls(reads[-1]) if reads else {}
        if "cue" not in balls:
            return "error: write the Read: line (cue first) before calling rollout"
        try:
            args = dict(re.findall(r"(az|v|side|vert|friction|restitution) = " + NUM, src))
            action = CueAction(
                azimuth_deg=float(args["az"]) % 360,
                cue_speed_mps=float(args["v"]),
                tip_side=float(args["side"]),
                tip_vertical=float(args["vert"]),
            )
            replay = self._sim(args.get("friction"), args.get("restitution")).replay(self._layout(balls), action)
        except KeyError:
            return "error: rollout needs az, v, side, vert"
        except (ValueError, SimulationFailure) as error:
            return f"error: {str(error)[:120]}"
        rest = {b.ball_id.replace("_", " "): b.xy_m for b in replay.goal.balls}
        hits = [e.agents for e in replay.events if e.event_type == "ball_ball" and "cue" in e.agents]
        first = next((a for a in (hits[0] if hits else ()) if a != "cue"), None)
        rails = [
            self.side[e.agents[1]]
            for e in replay.events
            if e.event_type in ("ball_linear_cushion", "ball_circular_cushion")
        ]
        parts = [
            f"first contact {first.replace('_', ' ') if first else 'none'}",
            f"cushions {', '.join(rails) if rails else 'none'}",
        ]
        if not self.signed:  # the signed form's (dx, dy) misses already say where each ball stopped
            parts.insert(
                0,
                "rest: "
                + "; ".join(
                    f"{name} pocketed" if xy is None else f"{name} ({xy[0]:.3f}, {xy[1]:.3f})"
                    for name, xy in rest.items()
                ),
            )
        goal = read_balls(goals[-1]) if goals else {}
        if goal:
            radius = self.sim.config.ball_radius_m
            miss = []
            for name, xy in balls.items():
                end, target = rest[name], goal.get(name, xy)
                if end is None:
                    miss.append(f"{name} pocketed")
                    continue
                text = f"{name} {math.dist(end, target) / radius:.1f}r"
                if self.signed:
                    text += f" ({(end[0] - target[0]) / radius:+.2f}, {(end[1] - target[1]) / radius:+.2f})"
                miss.append(text)
            parts.append("miss: " + ", ".join(miss))
        return "; ".join(parts)


class Locate:
    """Ball centres on one input render: non-felt blobs inside the table, centroid, the renderer's
    fixed pixel-to-metre projection for that render size. Median error about 0.03r on valid INITIAL
    images at 1024 px and 0.022r at 2048 px, the renders' own resolution limits. Reports `cue`
    (white blob) and `red` blobs sorted by x, then y."""

    def __init__(self, simulator: SnookerSimulator):
        self.geometry = public_physics(simulator).table
        self.frames: dict[tuple[int, int], tuple] = {}

    def _frame(self, size: tuple[int, int]) -> tuple:
        """Projection, table corners, pockets and scale vs 1024 px for renders of this size. Edge
        insets and the blob-area window scale with it, so 1024-px renders read as before."""
        if size not in self.frames:
            g = self.geometry
            cue = {"ball_id": "cue", "kind": "cue", "status": "on_table", "xy_m": [0.5, 0.5]}
            probe = Layout.model_validate({"balls": [cue]})
            image, proj = render_layout(probe, g, long_edge_px=max(size))
            if image.size != size:
                raise ValueError(f"locate: {size} is not the size of a table render")
            scale = proj.pixels_per_m / render_layout(probe, g)[1].pixels_per_m
            corners = proj.point((0, g.length_m)), proj.point((g.width_m, 0))
            pockets = [(*proj.point(p.xy_m), p.radius_m * proj.pixels_per_m) for p in g.pockets]
            self.frames[size] = (proj, scale, *corners, pockets)
        return self.frames[size]

    def positions(self, image: Image.Image) -> list[tuple[str, float, float]]:
        pixels = np.asarray(image.convert("RGB")).astype(int)
        h, w, _ = pixels.shape
        proj, s, lower, upper, pockets = self._frame((w, h))
        yy, xx = np.mgrid[0:h, 0:w]
        inside = (xx >= lower[0] + 2 * s) & (xx <= upper[0] - 2 * s)
        inside &= (yy >= lower[1] + 2 * s) & (yy <= upper[1] - 2 * s)
        for px, py, pr in pockets:
            inside &= (xx - px) ** 2 + (yy - py) ** 2 > (pr + 3 * s) ** 2
        felt = np.array([0x22, 0x6B, 0x47])
        mask = ndimage.binary_fill_holes(inside & (np.abs(pixels - felt).sum(-1) > 90))
        labels, count = ndimage.label(mask)
        found = []
        for k in range(1, count + 1):
            blob = labels == k
            if not 60 * s * s <= blob.sum() <= 260 * s * s:
                continue
            cy, cx = ndimage.center_of_mass(blob)
            red, green, blue = pixels[blob].mean(0)
            kind = "red" if red - green > 60 else "cue"  # reds are #da3030; the cue is white
            x = (cx + 0.5 - proj.left_px) / proj.pixels_per_m
            y = proj.maximum_y_m - (cy + 0.5 - proj.top_px) / proj.pixels_per_m
            found.append((kind, x, y))
        return sorted(found, key=lambda f: (f[0] != "cue", f[1], f[2]))

    def __call__(self, image: Image.Image) -> str:
        found = self.positions(image)
        if not found:
            return "error: no balls found"
        return "; ".join(f"{kind} ({x:.4f}, {y:.4f})" for kind, x, y in found)


MODE_TOOLS = {
    "none": (),
    "calc": ("calc",),
    "rollout": ("calc", "rollout"),
    "all": ("calc", "rollout", "locate"),
    "t5": ("calc", "rollout", "locate", "replay"),  # unknown table: rollout physics, locate outcome, replay
}


def tool_result(trace, job, images, rollout, locate, tools, max_calls, max_rollouts, max_replays=4) -> str:
    """Run the latest <call> of `trace`, the think so far ending at that call's </call>, the way
    scripts/tool_t4_eval.py and tool RL both do. `job` counts calls, rollouts and errors and keeps
    calc's memory for one trace; `images` are the INITIAL and GOAL renders. In T5 with feedback, `job`
    also holds "outcome" (locate's reading of the latest outcome) and "attempts" for replay."""
    m = re.match(r"(calc|rollout|locate|replay):(.*)</call>\s*$", trace.rsplit("<call>", 1)[-1], re.S)
    tool, src = (m.group(1), m.group(2).strip()) if m else (None, "")
    job["calls"] += 1
    if tool is None:
        res = "error: write <call>calc: ...</call> or <call>rollout: ...</call>"
    elif tool not in tools:
        res = f"error: {tool} is not available"
    elif (
        job["calls"] > max_calls
        or (tool == "rollout" and job["rollouts"] >= max_rollouts)
        or (tool == "replay" and job.get("replays", 0) >= max_replays)
    ):
        res = "error: call budget used up; answer now"
    elif tool == "calc":
        res = calc(src, job["memory"])
    elif tool == "locate" and src == "outcome" and job.get("outcome"):
        res = job["outcome"]
    elif tool == "replay":
        job["replays"] = job.get("replays", 0) + 1
        res = rollout.replay(src, trace, job.get("attempts", []))
    elif tool == "locate" and src not in ("initial", "goal"):
        res = "error: locate: initial or goal"
    elif tool == "locate":
        res = locate(images[1 if src == "goal" else 0])
    else:
        job["rollouts"] += 1
        res = rollout(src, trace)
    job["errors"] += res.startswith("error")
    return res
