"""Corpora for the T4 tool pilot (arms C and D), rewritten from the derivation-trace corpus (arm A).

Forward rows, prompts, images and row order stay A's. Each inverse row becomes a closed-form plan
that keeps the witness's target ball, route and tips but computes the shot itself; the <answer> is
that computed shot (trace-faithful), never the witness action.
  calc     every number comes from <call>calc: ...</call> (inverser.capo.skills.calc)
  rollout  calc, then <= 3 verify_causal_rollout checks; each miss moves the aim point by the miss
           and scales the speed by sqrt(goal distance / reached distance)
  none     the same steps in text: hypot as squares -> sum -> sqrt; heading by octant reduction,
           a tan table every 5 deg and atan(r) = r - r^3/3 (about 0.005 deg)
Closed forms: cue roll-out d = k v^2 (exact); object roll-out 2.36 V^2 from a stun start; each
cushion multiplies the needed speed by about 1 + 0.2 n (SFT-witness medians 1.20 / 1.39 / 1.60).
Shots outside them (pocket goals, kicks, double hits, cuts over 87 deg) keep A's trace and answer.
Mix C: calc / rollout / none = 40 / 30 / 30 by scene hash (seed 42); rollout rows that do not converge
within 3 rollouts become calc rows. Mix D: every inverse row in none mode.
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_sft_think as bt  # noqa: E402

from inverser.capo.skills import FUNCS, Locate, Rollout, calc, fmt, read_balls  # noqa: E402
from inverser.metrics import score_endpoint  # noqa: E402
from inverser.physics import SimulationFailure  # noqa: E402
from inverser.schemas import CueAction, Layout  # noqa: E402
from PIL import Image  # noqa: E402

SEED = 42
PREC = 3  # decimals of printed positions; C2 uses 4 for located reads
TOOLS = (
    "<call>calc: name = expression; ...</call> (numbers, + - * / **, sqrt, hypot, "
    "heading(dx, dy) in degrees, cosd, sind, wrap, abs, min, max)"
)
TAGS = {
    "calc": f" Tools: calc. Inside <think> you may write {TOOLS}; its values come back as "
    "<result>...</result>.",
    "all": " Tools: locate, calc, rollout. Inside <think> you may write <call>locate: initial</call> or "
    f"<call>locate: goal</call> (ball centres measured on that image), {TOOLS} and <call>rollout: az = ...; "
    "v = ...; side = ...; vert = ...</call>, which simulates that shot on your Read: line and reports each "
    "ball's miss from your Goal: line, also as (dx, dy) in ball radii; results come back as "
    "<result>...</result>.",
    "t5": " Tools: locate, calc, rollout, replay. Inside <think> you may write <call>locate: initial</call>, "
    "<call>locate: goal</call> or, after an attempt, <call>locate: outcome</call> (ball centres where your latest "
    f"attempt left the balls), {TOOLS}, <call>rollout: az = ...; v = ...; side = ...; vert = ...</call>, which "
    "simulates that shot on your Read: line and reports each ball's miss from your Goal: line as (dx, dy) in ball "
    "radii, and <call>replay: attempt = ...</call>, which simulates that earlier attempt's shot on your Read: line "
    "and reports each ball's miss from where it was seen to stop. The table's friction may differ from standard: "
    "rollout and replay also take friction = ... (a multiple of the standard cloth friction) and restitution = ... "
    "(the cushions'). Results come back as <result>...</result>.",
    "rollout": f" Tools: calc, rollout. Inside <think> you may write {TOOLS} and <call>rollout: "
    "az = ...; v = ...; side = ...; vert = ...</call>, which simulates that shot on your Read: line "
    "and reports each ball's miss from your Goal: line; results come back as <result>...</result>.",
}
EDGE = {  # mirror a ball-centre coordinate across a cushion line
    "LEFT": ("x", 2 * bt.R),
    "RIGHT": ("x", 2 * (bt.W - bt.R)),
    "BOTTOM": ("y", 2 * bt.R),
    "TOP": ("y", 2 * (bt.L - bt.R)),
}
TAN = [round(math.tan(math.radians(5 * k)), 4) for k in range(10)]
IDENT = re.compile(r"\b([A-Za-z_]\w*)\b")
TRANSFER, ROLL, SLIDE, MASS = bt.TRANSFER, bt.ROLL_LOSS, bt.SLIDE_LOSS, bt.MASS_RATIO
SIM = ROLLOUT = None


def _init() -> None:
    global SIM, ROLLOUT, SIGNED, LOCATE
    bt._init()
    SIM = bt.SIM
    ROLLOUT, SIGNED, LOCATE = Rollout(SIM), Rollout(SIM, signed=True), Locate(SIM)


def sh(x: float) -> str:
    return fmt(x) if x >= 0 else f"({fmt(x)})"


def p(x: float) -> float:
    """The value as the trace prints it."""
    return float(fmt(x))


def mode_of(scene_id: str, mix: str) -> str:
    if mix == "D":
        return "none"
    u = int(hashlib.sha256(f"{SEED}:{scene_id}".encode()).hexdigest()[:8], 16) / 2**32
    if mix == "C2":
        return "all" if u < 0.7 else "none"
    return "calc" if u < 0.4 else "rollout" if u < 0.7 else "none"


class Trace:
    """Numbered reasoning lines; `step` evaluates named quantities by tool call or in text."""

    def __init__(self, mode: str):
        self.mode, self.lines, self.v = mode, [], {}

    def say(self, text: str) -> None:
        self.lines.append(text)

    def sub(self, expr: str, keep=()) -> str:
        def value(m: re.Match) -> str:
            name = m.group(1)
            if name in keep or name in FUNCS or name not in self.v:
                return name
            return fmt(self.v[name]) if self.v[name] >= 0 else f"({fmt(self.v[name])})"

        return IDENT.sub(value, expr)

    def step(self, text: str, ops: list[tuple[str, str, str]]) -> None:
        """ops: (name, kind, expr) with kind arith | sqrt | hypot | heading (hypot/heading: 'a, b')."""
        if self.mode == "none":
            parts = [self._text(name, kind, expr) for name, kind, expr in ops]
            self.say(f"{text} {'; '.join(parts)}.")
            return
        local, exprs = set(), []
        for name, kind, expr in ops:
            body = self.sub(expr, keep=local)
            exprs.append(f"{name} = {body if kind == 'arith' else f'{kind}({body})'}")
            local.add(name)
        src = "; ".join(exprs)
        res = calc(src)
        assert not res.startswith("error"), (src, res)
        for item in res.split("; "):
            name, value = item.split(" = ")
            self.v[name] = float(value)
        self.say(f"{text}\n<call>calc: {src}</call>\n<result>{res}</result>")

    def _text(self, name: str, kind: str, expr: str) -> str:
        body = self.sub(expr)
        if kind == "hypot":
            a, b = (p(float(calc(f"t = {x}").split(" = ")[1])) for x in body.split(", "))
            a2, b2 = p(a * a), p(b * b)
            s = p(a2 + b2)
            self.v[name] = p(math.sqrt(s))
            return (
                f"{name} = sqrt({fmt(abs(a))}^2 + {fmt(abs(b))}^2) = sqrt({fmt(a2)} + {fmt(b2)}) = "
                f"{fmt(self.v[name])}"
            )
        if kind == "heading":
            dx, dy = (p(float(calc(f"t = {x}").split(" = ")[1])) for x in body.split(", "))
            text, self.v[name] = heading_text(name, dx, dy)
            return text
        value = p(float(calc(f"t = {body}").split(" = ")[1]))
        bare = re.fullmatch(r"\(?-?\d+(\.\d+)?\)?", body.strip()) is not None
        if kind == "sqrt":
            self.v[name] = p(math.sqrt(value))
            inner = "" if bare else f" = sqrt({fmt(value)})"
            return f"{name} = sqrt({body}){inner} = {fmt(self.v[name])}"
        self.v[name] = value
        return f"{name} = {fmt(value)}" if bare else f"{name} = {body} = {fmt(value)}"


def heading_text(name: str, dx: float, dy: float) -> tuple[str, float]:
    """Octant reduction, tan table every 5 deg, atan(r) = r - r^3/3, then the quadrant."""
    ax, ay = abs(dx), abs(dy)
    small, big = (ay, ax) if ay <= ax else (ax, ay)
    u = p(small / big)
    k = max(i for i, t in enumerate(TAN) if t <= u)
    r = p((u - TAN[k]) / (1 + u * TAN[k]))
    a = p(5 * k + 57.2958 * (r - r**3 / 3))
    base = a if ay <= ax else p(90 - a)
    text = (
        f"{name}: u = {fmt(small)}/{fmt(big)} = {fmt(u)}, tan {5 * k} = {TAN[k]:.4f} <= u, "
        f"r = ({fmt(u)} - {TAN[k]:.4f})/(1 + {fmt(u)}*{TAN[k]:.4f}) = {fmt(r)}, "
        f"atan = {5 * k} + 57.2958*(r - r^3/3) = {fmt(a)}"
    )
    if ay > ax:
        text += f", |dy| > |dx| so 90 - {fmt(a)} = {fmt(base)}"
    if dx >= 0 and dy >= 0:
        value, how = base, "(+,+)"
    elif dx < 0 <= dy:
        value, how = p(180 - base), f"(-,+): 180 - {fmt(base)}"
    elif dx < 0 and dy < 0:
        value, how = p(180 + base), f"(-,-): 180 + {fmt(base)}"
    else:
        value, how = p(360 - base), f"(+,-): 360 - {fmt(base)}"
    return f"{text}; signs {how} -> {name} = {fmt(value)}", value


def mirror_ops(gx: str, gy: str, rails: list[str]) -> list[tuple[str, str, str]]:
    """The goal reflected across each cushion's ball-centre line, last cushion first."""
    expr = {"x": gx, "y": gy}
    for rail in reversed(rails):
        axis, edge = EDGE[rail]
        inner = expr[axis]
        expr[axis] = f"{edge:.4f} - " + (f"({inner})" if " " in inner else inner)
    return [("gx", "arith", expr["x"]), ("gy", "arith", expr["y"])]


def unfold(xy, rails):
    x, y = xy
    for rail in reversed(rails):
        axis, edge = EDGE[rail]
        x, y = (edge - x, y) if axis == "x" else (x, edge - y)
    return x, y


def shoot(t: Trace, s: bt.Shot, tips: CueAction) -> CueAction | None:
    """Cue speed from v0 (in t.v) and azimuth from T minus the squirt of the plan's tips."""
    squirt = p(s.plan_squirt)
    az = p((t.v["T"] - squirt) % 360)
    stick = t.v["stick"]
    if not 0 < stick <= 3:
        return None
    if abs(squirt) >= 0.005:
        t.say(f"Aim: English squirts the cue ball {squirt:+.2f} deg, so azimuth = {fmt(t.v['T'])} - ({squirt:+.2f}) = {fmt(az)} deg; stick {fmt(stick)} m/s.")
    else:
        t.say(f"Aim: azimuth = T = {fmt(az)} deg; stick {fmt(stick)} m/s.")
    return CueAction(
        azimuth_deg=az,
        cue_speed_mps=stick,
        tip_side=tips.tip_side,
        tip_vertical=tips.tip_vertical,
    )


def strike_ops(a: CueAction) -> list[tuple[str, str, str]]:
    # Negative tips go in brackets: a bare -0.42**2 is -(0.42**2) in calc (and Python).
    b, side = (f"({x:.2f})" if x < 0 else f"{x:.2f}" for x in (a.tip_vertical, a.tip_side))
    return [
        ("q", "arith", f"5/7*(1 + {b})"),
        ("f", "arith", f"2/(1 + {MASS:.3f} + 2.5*({side}**2 + {b}**2))"),
    ]


def contact_ops(obj, cue) -> list[tuple[str, str, str]]:
    """Ghost ball from ux, uy; cue line; cut cosine; arrival speed; launch if rolling by impact."""
    return [
        ("px", "arith", f"{obj[0]:.{PREC}f} - {2 * bt.R:.4f}*ux"),
        ("py", "arith", f"{obj[1]:.{PREC}f} - {2 * bt.R:.4f}*uy"),
        ("ex", "arith", f"px - {cue[0]:.{PREC}f}"),
        ("ey", "arith", f"py - {cue[1]:.{PREC}f}"),
        ("Dc", "hypot", "ex, ey"),
        ("T", "heading", "ex, ey"),
        ("c", "arith", "(ex*ux + ey*uy)/Dc"),
        ("U", "arith", f"V/({TRANSFER:.3f}*c)"),
        ("v0", "sqrt", f"(U**2 + {ROLL:.3f}*Dc)/(q**2 + {ROLL / SLIDE:.2f}*abs(1 - q**2))"),
        ("s1", "arith", f"v0**2*abs(1 - q**2)/{SLIDE:.2f}"),
        ("stick", "arith", "v0/f"),
    ]


CONTACT = (
    "ghost = {t} - 2r*(ux, uy); c = cos cut; U = V/({tr:.3f}*c); rolling by impact "
    "(Dc >= s1) gives v0 = sqrt((U^2 + {rl:.3f}*Dc)/(q^2 + {k:.2f}*|1 - q^2|))"
)


def cut_ok(obj, cue, ux: float, uy: float) -> bool:
    """A cut under about 87 deg: the cue line to the ghost ball runs along the departure line."""
    ex, ey = obj[0] - 2 * bt.R * ux - cue[0], obj[1] - 2 * bt.R * uy - cue[1]
    return (ex * ux + ey * uy) / math.hypot(ex, ey) >= 0.05


def sliding(t: Trace) -> None:
    if "s1" in t.v and t.v["Dc"] < t.v["s1"]:  # still sliding at impact: v^2 changes by 2 mu_s g per metre
        sign = "+" if t.v["q"] < 1 else "-"
        t.step(
            f"Dc < s1, still sliding at impact: v0 = sqrt(U^2 {sign} {SLIDE:.2f}*Dc);",
            [("v0", "sqrt", f"U**2 {sign} {SLIDE:.2f}*Dc"), ("stick", "arith", "v0/f")],
        )


def plan(s: bt.Shot, mode: str):
    """Closed-form trace lines and its own action, or None when the shot is outside the forms."""
    a, t = s.plan_action, Trace(mode)
    names = {b: s.name(b) for b in s.start}
    if any(s.goal[b] is None for b in s.start) or any(k == "pot" for k, _ in s.events):
        return None
    S, G = getattr(s, "read_start", s.start), getattr(s, "read_goal", s.goal)  # located in C2
    xy = lambda v: f"({v[0]:.{PREC}f}, {v[1]:.{PREC}f})"
    moved = [b for b in s.start if math.dist(S[b], G[b]) > bt.R]
    stay = [names[b] for b in s.start if b not in moved]
    if getattr(s, "located", None):
        t.say(s.located)
    t.say("Read: " + "; ".join(f"{names[b]} {xy(S[b])}" for b in s.start) + ".")
    t.say(
        "Goal: "
        + ("; ".join(f"{names[b]} {xy(G[b])}" for b in moved) or "nothing moves")
        + (f"; {', '.join(stay)} stays." if stay else ".")
    )
    hits = [e for k, e in s.events if k == "hit"]
    if not hits:
        rails, cue = s.rails("cue"), S["cue"]
        n = len(rails)
        route = f"via {', '.join(rails)} cushion" if rails else "on a direct line"
        check = s.launch_line()[0] if len(s.start) > 1 else "no other ball"
        t.say(f"Plan: the cue ball rolls alone {route} to its goal ({check}); {bt.tip(a)}.")
        t.step(
            f"Roll ({bt.K_TEXT}"
            + (f"; goal mirrored across {', '.join(rails)}, speed x(1 + 0.2 per cushion)" if n else "")
            + "):",
            mirror_ops(f"{G['cue'][0]:.{PREC}f}", f"{G['cue'][1]:.{PREC}f}", rails)
            + [
                ("dx", "arith", f"gx - {cue[0]:.{PREC}f}"),
                ("dy", "arith", f"gy - {cue[1]:.{PREC}f}"),
                ("d", "hypot", "dx, dy"),
                ("T", "heading", "dx, dy"),
            ]
            + strike_ops(a)
            + [("k", "arith", f"abs(1 - q**2)/{SLIDE:.2f} + q**2/{ROLL:.3f}")]
            + (
                [("v1", "sqrt", "d/k"), ("v0", "arith", f"v1*(1 + 0.2*{n})")]
                if n
                else [("v0", "sqrt", "d/k")]
            )
            + [("stick", "arith", "v0/f")],
        )
        state = dict(key="cue", origin=cue, rails=rails)
    else:
        first = hits[0]
        if "cue" not in first.agents:
            return None
        target = [b for b in first.agents if b != "cue"][0]
        kick = [1 for k, e in s.events if k == "rail" and e.agents[0] == "cue" and e.time_s < first.time_s]
        if kick or any(target in e.agents for e in hits[1:]):
            return None
        rails, obj, cue = s.rails(target), S[target], S["cue"]
        n, g = len(rails), unfold(G[target], rails)
        D = math.dist(obj, g)
        if D < 2 * bt.R or not cut_ok(obj, cue, (g[0] - obj[0]) / D, (g[1] - obj[1]) / D):
            return None  # a nudge with no departure line, or a cut over 87 deg
        route = f"via {', '.join(rails)} cushion" if rails else "on a direct line"
        after = re.search(r"Cue after contact: ([^\n]*)", bt.inverse_trace(s))
        t.say(
            f"Plan: the cue ball hits {names[target]} first; {names[target]} goes {route} to its "
            f"goal; cue after contact: {after.group(1) if after else bt.tip(a)}"
        )
        t.step(
            f"{names[target]} departure (stun-start roll-out 2.36*V^2"
            + (f"; goal mirrored across {', '.join(rails)}, speed x(1 + 0.2 per cushion)" if n else "")
            + "):",
            mirror_ops(f"{G[target][0]:.{PREC}f}", f"{G[target][1]:.{PREC}f}", rails)
            + [
                ("dx", "arith", f"gx - {obj[0]:.{PREC}f}"),
                ("dy", "arith", f"gy - {obj[1]:.{PREC}f}"),
                ("D", "hypot", "dx, dy"),
                ("ux", "arith", "dx/D"),
                ("uy", "arith", "dy/D"),
            ]
            + ([("V0", "sqrt", "D/2.36"), ("V", "arith", f"V0*(1 + 0.2*{n})")] if n else [("V", "sqrt", "D/2.36")]),
        )
        rule = CONTACT.format(t=names[target], tr=TRANSFER, rl=ROLL, k=ROLL / SLIDE)
        t.step(f"Contact and pace ({rule}):", strike_ops(a) + contact_ops(obj, cue))
        sliding(t)
        state = dict(key=target, origin=obj, rails=rails)
    action = shoot(t, s, a)
    if action is None:
        return None
    state["goal"] = (t.v["gx"], t.v["gy"])
    t.v["ax"], t.v["ay"] = state["goal"]
    return t, action, state


def refine(t: Trace, s: bt.Shot, action: CueAction, state: dict) -> CueAction | None:
    """Up to 3 rollouts on the trace's own Read line; None unless the last one is within 1r."""
    name = s.name(state["key"])
    ox, oy = state["origin"]
    goal_x, goal_y = state["goal"]  # the (mirrored) goal of the key ball
    for attempt in range(3):
        src = (
            f"az = {fmt(action.azimuth_deg)}; v = {fmt(action.cue_speed_mps)}; "
            f"side = {action.tip_side:.2f}; vert = {action.tip_vertical:.2f}"
        )
        res = ROLLOUT(src, "\n".join(t.lines))
        t.say(f"Check: <call>rollout: {src}</call>\n<result>{res}</result>")
        tail = res.split("miss: ")[-1]
        miss = dict(re.findall(r"(cue|ball \d+) (\d+\.\d)r", tail))
        if res.startswith("error") or "pocketed" in tail or not miss:
            return None
        if max(float(x) for x in miss.values()) <= 1.0:
            t.say("Every ball is within 1r of its goal: this is the shot.")
            return action
        rest = re.search(re.escape(name) + r" \((-?[\d.]+), (-?[\d.]+)\)", res)
        if attempt == 2 or not rest:
            return None
        rx, ry = unfold((float(rest.group(1)), float(rest.group(2))), state["rails"])
        if math.dist((rx, ry), (ox, oy)) < 0.01:
            return None
        mirror = f", mirrored across {', '.join(state['rails'])}" if state["rails"] else ""
        ops = [
            ("rx", "arith", fmt(rx)),
            ("ry", "arith", fmt(ry)),
            ("ax", "arith", f"ax + {sh(goal_x)} - rx"),
            ("ay", "arith", f"ay + {sh(goal_y)} - ry"),
            ("dx", "arith", f"ax - {ox:.{PREC}f}"),
            ("dy", "arith", f"ay - {oy:.{PREC}f}"),
            ("Da", "hypot", "dx, dy"),
            ("Dg", "hypot", f"{sh(goal_x)} - {ox:.{PREC}f}, {sh(goal_y)} - {oy:.{PREC}f}"),
            ("Ds", "hypot", f"rx - {ox:.{PREC}f}, ry - {oy:.{PREC}f}"),
        ]
        if state["key"] == "cue":
            ops += [
                ("T", "heading", "dx, dy"),
                ("v0", "arith", "v0*sqrt(Dg/Ds)"),
                ("stick", "arith", "v0/f"),
            ]
        else:
            Da = math.hypot(t.v["ax"] + goal_x - rx - ox, t.v["ay"] + goal_y - ry - oy)
            ux, uy = (t.v["ax"] + goal_x - rx - ox) / Da, (t.v["ay"] + goal_y - ry - oy) / Da
            if not cut_ok((ox, oy), s.start["cue"], ux, uy):
                return None
            ops += [
                ("ux", "arith", "dx/Da"),
                ("uy", "arith", "dy/Da"),
                ("V", "arith", "V*sqrt(Dg/Ds)"),
            ] + contact_ops((ox, oy), s.start["cue"])
        t.step(
            f"Correct: {name} misses by {miss[name]}r; rest {bt.xy((rx, ry))}{mirror}; shift the aim "
            "point by goal - rest and scale the speed by sqrt(Dg/Ds):",
            ops,
        )
        sliding(t)
        action = shoot(t, s, action)
        if action is None:
            return None
    return None


def misses(res: str) -> dict[str, tuple[float, float, float]] | None:
    """Signed rollout misses: name -> (distance r, dx r, dy r), as printed."""
    tail = res.split("miss: ")[-1]
    if res.startswith("error") or "pocketed" in tail:
        return None
    found = re.findall(r"(cue|ball \d+) (\d+\.\d)r \(([+-]\d+\.\d+), ([+-]\d+\.\d+)\)", tail)
    return {n: (float(m), float(x), float(y)) for n, m, x, y in found} or None


def refine_gn(t: Trace, action: CueAction, physics: str = "") -> CueAction | None:
    """All-ball Gauss-Newton on (azimuth, speed), <= 6 rollouts on the trace's own Read/Goal lines:
    base, probe azimuth, probe speed, then up to 3 steps reusing that Jacobian. Weights
    w = max(0.5, (miss/0.7)^2) per ball, damping 0.1, steps clipped to 2 deg and 0.3 m/s. Balls the
    shot never moves are left out. calc keeps its memory within the trace, so later steps reuse names.
    Stops once every ball is within 0.5r; answers with the best tested action."""
    side, vert = f"{action.tip_side:.2f}", f"{action.tip_vertical:.2f}"
    memory: dict[str, float] = {}
    num = lambda x: f"{x:.2f}" if x >= 0 else f"({x:.2f})"

    def roll(text: str, az: float, v: float):
        if not 0 < v <= 3:
            return None
        src = f"az = {fmt(az % 360)}; v = {fmt(v)}; side = {side}; vert = {vert}{physics}"  # physics: T5 guess
        res = SIGNED(src, "\n".join(t.lines))
        t.say(f"{text} <call>rollout: {src}</call>\n<result>{res}</result>")
        return misses(res)

    def solve(head: str, ops: list[str]) -> dict[str, float]:
        src = "; ".join(ops)
        res = calc(src, memory)
        assert not res.startswith("error"), (src, res)
        t.say(f"{head}\n<call>calc: {src}</call>\n<result>{res}</result>")
        return {k: float(v) for k, v in (item.split(" = ") for item in res.split("; "))}

    az, v = action.azimuth_deg, action.cue_speed_mps
    base = roll("Check:", az, v)
    if base is None:
        return None
    tried = [(max(m for m, _, _ in base.values()), az, v)]
    if tried[0][0] > 0.5:
        dv = p(max(0.03, 0.03 * v))
        pa = roll("Probe azimuth +0.2:", az + 0.2, v)
        pv = roll(f"Probe speed +{fmt(dv)}:", az, v + dv)
        if pa is None or pv is None or set(pa) != set(base) or set(pv) != set(base):
            return None
        moving = [n for n in base if max(abs(x[i]) for x in (base[n], pa[n], pv[n]) for i in (1, 2)) > 0.05]
        comps = [(n, i) for n in moving for i in (1, 2)]
        if not comps:
            return None
        ball = {n: j for j, n in enumerate(moving, start=1)}
        jac = [f"ja{k} = ({num(pa[n][i])} - {num(base[n][i])})/0.2" for k, (n, i) in enumerate(comps, start=1)]
        jac += [f"jv{k} = ({num(pv[n][i])} - {num(base[n][i])})/{fmt(dv)}" for k, (n, i) in enumerate(comps, start=1)]
        w = lambda k: f"w{ball[comps[k - 1][0]]}"
        total = lambda f: " + ".join(f"{w(k)}*{f(k)}" for k in range(1, len(comps) + 1))
        cur, cur_az, cur_v = base, az, v
        for step in range(3):
            e = {k: num(cur[n][i]) for k, (n, i) in enumerate(comps, start=1)}
            ops = (jac if step == 0 else []) + [f"w{ball[n]} = max(0.5, ({cur[n][0]}/0.7)**2)" for n in moving] + [
                f"a11 = {total(lambda k: f'ja{k}**2')} + 0.1",
                f"a12 = {total(lambda k: f'ja{k}*jv{k}')}",
                f"a22 = {total(lambda k: f'jv{k}**2')} + 0.1",
                f"g1 = -({total(lambda k: f'ja{k}*{e[k]}')})",
                f"g2 = -({total(lambda k: f'jv{k}*{e[k]}')})",
                "det = a11*a22 - a12**2",
                "da = max(-2, min(2, (a22*g1 - a12*g2)/det))",
                "dv = max(-0.3, min(0.3, (a11*g2 - a12*g1)/det))",
                f"az = {fmt(cur_az)} + da",
                f"v = {fmt(cur_v)} + dv",
            ]
            head = (
                f"Gauss-Newton on azimuth and speed over the balls that move ({', '.join(moving)}); "
                "w = max(0.5, (miss/0.7)^2), damping 0.1, steps clipped to 2 deg and 0.3 m/s:"
                if step == 0 else "Next step, same Jacobian (ja, jv in memory):"
            )
            vals = solve(head, ops)
            cur_az, cur_v = vals["az"], vals["v"]
            nxt = roll("Trial:", cur_az, cur_v)
            if nxt is None or set(nxt) != set(base):
                break
            tried.append((max(m for m, _, _ in nxt.values()), cur_az, cur_v))
            cur = nxt
            if tried[-1][0] <= 0.5:
                break
    best = min(tried, key=lambda x: x[0])
    t.say(f"Best tested (worst miss {best[0]}r): azimuth = {fmt(best[1] % 360)} deg; stick {fmt(best[2])} m/s.")
    return CueAction(
        azimuth_deg=p(best[1] % 360),
        cue_speed_mps=p(best[2]),
        tip_side=action.tip_side,
        tip_vertical=action.tip_vertical,
    )


def locate_reads(s: bt.Shot, images: tuple[str, str]) -> bool:
    """C2: replace the Read/Goal positions by `locate` on the row's own INITIAL and GOAL renders. Each
    slot takes the nearest blob of its colour (the student matches blobs to the numbered balls it sees)."""
    found = []
    for path in images:
        with Image.open(path) as image:
            found.append((LOCATE.positions(image), LOCATE(image)))
    (init, init_text), (goal, goal_text) = found
    if len(init) != len(s.start) or len(goal) != len(s.start):
        return False
    pick = lambda blobs, b, xy: min(
        (f for f in blobs if (f[0] == "cue") == (b == "cue")), key=lambda f: math.dist(f[1:], xy), default=None
    )
    start = {b: pick(init, b, xy) for b, xy in s.start.items()}
    target = {b: pick(goal, b, s.goal[b]) for b in s.start}
    if any(v is None for v in (*start.values(), *target.values())):
        return False
    s.read_start = {b: v[1:] for b, v in start.items()}
    s.read_goal = {b: v[1:] for b, v in target.items()}
    s.located = (
        f"Locate: <call>locate: initial</call>\n<result>{init_text}</result>\n"
        f"<call>locate: goal</call>\n<result>{goal_text}</result>"
    )
    return True


def build(item):
    global PREC
    label, mix, images = item
    PREC = 3
    s = bt.Shot(label)
    # The plan uses the witness tips at the 2 decimals the trace prints, and their own squirt.
    tips = [round(x, 2) for x in (s.action.tip_side, s.action.tip_vertical)]
    if math.hypot(*tips) > 0.5:
        tips = [math.trunc(x * 100) / 100 for x in (s.action.tip_side, s.action.tip_vertical)]
    s.plan_action = s.action.model_copy(update={"tip_side": tips[0], "tip_vertical": tips[1]})
    s.plan_squirt = s.squirt
    if tips[0] != s.action.tip_side:
        try:  # squirt depends on the side tip only; keep the witness value if this replay fails
            shot = SIM.replay(Layout.model_validate(label["initial"]), s.plan_action)
            s.plan_squirt = bt.turn(bt.heading(shot.cue_velocity), s.plan_action.azimuth_deg)
        except (SimulationFailure, ValueError):
            pass
    mode = mode_of(label["scene_id"], mix)
    if mode == "all":
        built = build_all(s, label, images)
        if built is not None:
            return built
        mode = "none_fallback"  # the all-tools teacher failed on truth: keep a no-tool row instead
        PREC = 3
        for attr in ("read_start", "read_goal", "located"):
            if hasattr(s, attr):
                delattr(s, attr)
    try:
        out = plan(s, "calc" if mode == "rollout" else "none" if mode == "none_fallback" else mode)
        if out is None:
            return "legacy", None, None, None
        t, action, state = out
        if mode == "rollout":
            refined = refine(t, s, action, state)
            if refined is None:  # route to calc: rebuild without the failed checks
                mode = "calc"
                t, action, state = plan(s, "calc")
            else:
                action = refined
    except AssertionError:  # a closed-form step the tool rejects (e.g. sqrt of a negative): keep A's row
        return "legacy_error", None, None, None
    init, goal = Layout.model_validate(label["initial"]), Layout.model_validate(label["goal"])
    try:
        ok = bool(score_endpoint(SIM.replay(init, action).goal, goal, bt.R).success)
    except (SimulationFailure, ValueError):
        ok = False
    think = "\n".join(f"{n}. {line}" for n, line in enumerate(t.lines, start=1))
    return mode, think, action, ok


def build_all(s: bt.Shot, label: dict, images: tuple[str, str]):
    """C2 all-tools row: locate -> closed form with calc -> Gauss-Newton rollouts -> best tested action.
    None only when the forms or tools cannot run (the scene then gets a no-tool row)."""
    global PREC
    PREC = 4
    try:
        if not locate_reads(s, images):
            return None
        out = plan(s, "calc")
        if out is None:
            return None
        t, action, _ = out
        action = refine_gn(t, action)
    except AssertionError:
        return None
    if action is None:
        return None
    init, goal = Layout.model_validate(label["initial"]), Layout.model_validate(label["goal"])
    try:
        ok = bool(score_endpoint(SIM.replay(init, action).goal, goal, bt.R).success)
    except (SimulationFailure, ValueError):
        ok = False
    # Kept whether or not truth agrees: the label is the trace's own best tested action. Misses on
    # truth are mostly read error below the render's resolution (the trace had converged on its reads).
    think = "\n".join(f"{n}. {line}" for n, line in enumerate(t.lines, start=1))
    return "all", think, action, ok


def answer_block(old: str, action: CueAction) -> str:
    for key, value in (
        ("azimuth_deg", fmt(action.azimuth_deg)),
        ("cue_speed_mps", fmt(action.cue_speed_mps)),
        ("tip_side", f"{action.tip_side:.4f}"),
        ("tip_vertical", f"{action.tip_vertical:.4f}"),
    ):
        old, n = re.subn(f"<{key}>[^<]*</{key}>", f"<{key}>{value}</{key}>", old)
        assert n == 1, key
    return old


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/research/inverser-sft-think"))
    parser.add_argument("--split", type=Path, default=Path("data/research/inverser/sft"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mix", choices=("C", "D", "C2"), required=True)
    parser.add_argument("--count", type=int, help="first N scenes only (smoke runs)")
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()
    with (args.split / "private/labels.jsonl").open() as f:
        labels = [json.loads(line) for _, line in zip(range(args.count or 10**9), f)]
    args.output.mkdir(parents=True)  # never overwrite an existing corpus
    src = args.source.resolve()
    images = []
    with (args.source / "sft.jsonl").open() as fin:
        for n, line in zip(range(2 * len(labels)), fin):
            if n % 2:
                images.append(tuple(str(src / rel) for rel in json.loads(line)["image_paths"]))
    with ProcessPoolExecutor(args.workers, initializer=_init) as pool:
        items = [(label, args.mix, paths) for label, paths in zip(labels, images, strict=True)]
        built = list(pool.map(build, items, chunksize=16))
    stats, ok = Counter(), Counter()
    with (args.source / "sft.jsonl").open() as fin, (args.output / "sft.jsonl").open("w") as fout:
        for n, line in zip(range(2 * len(labels)), fin):
            row = json.loads(line)
            if n % 2:
                mode, think, action, success = built[n // 2]
                stats[mode] += 1
                if not mode.startswith("legacy"):
                    ok[mode] += success
                    old = row["completion"][0]["content"]
                    answer = answer_block(old.split("\n</think>\n", 1)[1], action)
                    row["completion"][0]["content"] = f"<think>\n{think}\n</think>\n{answer}"
                    if mode in TAGS:
                        row["prompt"][0]["content"] += TAGS[mode]
            for rel in row["image_paths"]:
                (args.output / rel).parent.mkdir(parents=True, exist_ok=True)
                if not (args.output / rel).exists():
                    os.link(src / rel, args.output / rel)
            fout.write(json.dumps(row) + "\n")
    summary = {m: {"rows": c, "true_layout_success": None if m.startswith("legacy") else ok[m] / c} for m, c in stats.items()}
    manifest = {
        "dataset": f"inverser-sft-tools-{args.mix}",
        "schema_version": "inverser-sft-v2",
        "split": "train",
        "source": {
            "corpus": str(args.source),
            "corpus_sha256": bt.file_sha256(args.source / "sft.jsonl"),
            "labels": str(args.split),
        },
        "builder_sha256": bt.file_sha256(Path(__file__)),
        "seed": SEED,
        "inverse_modes": summary,
        "sft_examples": {"total": 2 * len(labels), "forward": len(labels), "inverse": len(labels)},
        "artifact_sha256": {"sft.jsonl": bt.file_sha256(args.output / "sft.jsonl")},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary), args.output)


if __name__ == "__main__":
    main()
