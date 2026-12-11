"""Build isomorphic Forward (T1-T3) SFT traces: 60% With-Tool (locate + calc) + 40% white-box No-Tool.

Rewrites the even-indexed (forward) rows of a C2 SFT corpus while keeping the odd-indexed (T4) rows
byte-identical. Every tool trace is replayed through `fwd_tool_result` (0 mismatches, <= 8 calls).

Usage:
  PYTHONPATH=src envs/main/bin/python scripts/build_sft_forward_tools.py \
    --source data/research/inverser-sft-tools-C2 --split data/research/inverser/sft \
    --output data/research/inverser-sft-fwd60-C2 [--tool-share 0.6] [--count N] [--workers 32]
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_sft_think as bt  # noqa: E402
import build_sft_tools as st  # noqa: E402

from inverser.benchmark.vlm_suite import TIMES, VLMForwardOutput, format_forward_answer  # noqa: E402
from inverser.capo.fwd_tools import FWD_CALC_TAG, FwdLocate, fwd_tool_result, trig_text  # noqa: E402
from inverser.capo.skills import calc, fmt  # noqa: E402
from inverser.runtime import file_sha256  # noqa: E402

SEED = 42
MAX_FWD_CALLS = 8
A_R, A_S = bt.CFG.rolling_friction * bt.G, bt.CFG.sliding_friction * bt.G
FWD_LOCATE = None
MR_END = None


def _init() -> None:
    global FWD_LOCATE, MR_END
    bt._init()
    from pooltool.objects.cue.datatypes import Cue

    FWD_LOCATE = FwdLocate(bt.SIM)
    MR_END = bt.CFG.ball_mass_kg / Cue.default().specs.end_mass


def is_tool_row(scene_id: str, share: float) -> bool:
    u = int(hashlib.sha256(f"{SEED}:fwd:{scene_id}".encode()).hexdigest()[:8], 16) / 2**32
    return u < share


class FwdTrace:
    """Isomorphic forward trace writer: persistent-memory `calc` in tool mode, white-box text in none."""

    def __init__(self, mode: str):
        self.mode = mode  # "calc" or "none"
        self.lines: list[str] = []
        self.mem: dict[str, float] = {}

    def say(self, text: str) -> None:
        self.lines.append(text)

    def step(self, head: str, ops: list[tuple[str, str, str]]) -> None:
        """ops: (name, kind, expr) where kind is arith | sqrt | hypot | heading | trig."""
        if self.mode == "calc":
            exprs = []
            for name, kind, expr in ops:
                if kind == "trig":
                    ux_n, uy_n = (x.strip() for x in name.split(","))
                    exprs.append(f"{ux_n} = cosd({expr})")
                    exprs.append(f"{uy_n} = sind({expr})")
                elif kind == "arith":
                    exprs.append(f"{name} = {expr}")
                else:
                    exprs.append(f"{name} = {kind}({expr})")
            src = "; ".join(exprs)
            res = calc(src, self.mem)
            assert not res.startswith("error"), (src, res)
            self.say(f"{head}\n<call>calc: {src}</call>\n<result>{res}</result>")
            return

        parts = []
        for name, kind, expr in ops:
            sub_expr = self._sub(expr)
            if kind == "trig":
                ux_n, uy_n = (x.strip() for x in name.split(","))
                deg = float(calc(f"_d = {expr}", dict(self.mem)).split(" = ")[1])
                txt, ux, uy = trig_text(ux_n, uy_n, deg)
                self.mem[ux_n], self.mem[uy_n] = ux, uy
                parts.append(txt)
            elif kind == "hypot":
                a_s, b_s = (x.strip() for x in sub_expr.split(","))
                a = st.p(float(calc(f"_t = {a_s}", dict(self.mem)).split(" = ")[1]))
                b = st.p(float(calc(f"_t = {b_s}", dict(self.mem)).split(" = ")[1]))
                a2, b2 = st.p(a * a), st.p(b * b)
                val = st.p(math.sqrt(st.p(a2 + b2)))
                self.mem[name] = val
                parts.append(
                    f"{name} = sqrt({fmt(abs(a))}^2 + {fmt(abs(b))}^2) = "
                    f"sqrt({fmt(a2)} + {fmt(b2)}) = {fmt(val)}"
                )
            elif kind == "heading":
                dx_s, dy_s = (x.strip() for x in sub_expr.split(","))
                dx = st.p(float(calc(f"_t = {dx_s}", dict(self.mem)).split(" = ")[1]))
                dy = st.p(float(calc(f"_t = {dy_s}", dict(self.mem)).split(" = ")[1]))
                txt, val = st.heading_text(name, dx, dy)
                self.mem[name] = val
                parts.append(txt)
            elif kind == "sqrt":
                inner = st.p(float(calc(f"_t = {sub_expr}", dict(self.mem)).split(" = ")[1]))
                val = st.p(math.sqrt(max(0.0, inner)))
                self.mem[name] = val
                parts.append(f"{name} = sqrt({sub_expr}) = sqrt({fmt(inner)}) = {fmt(val)}")
            else:
                val = st.p(float(calc(f"_t = {sub_expr}", dict(self.mem)).split(" = ")[1]))
                self.mem[name] = val
                bare = sub_expr.strip().lstrip("-(").replace(".", "", 1).rstrip(")").isdigit()
                parts.append(f"{name} = {fmt(val)}" if bare else f"{name} = {sub_expr} = {fmt(val)}")
        self.say(f"{head} {'; '.join(parts)}.")

    def _sub(self, expr: str) -> str:
        def repl(m: re.Match) -> str:
            k = m.group(1)
            if k in st.FUNCS or k not in self.mem:
                return k
            v = self.mem[k]
            return fmt(v) if v >= 0 else f"({fmt(v)})"

        return st.IDENT.sub(repl, expr)


import re  # noqa: E402


def _locate_start(s: bt.Shot, image_path: Path) -> tuple[dict[str, tuple[float, float]], str] | None:
    with Image.open(image_path) as im:
        blobs = FWD_LOCATE.positions(im)
        text = FWD_LOCATE(im)
    if len(blobs) != len(s.start):
        return None
    start = {}
    for b, xy in s.start.items():
        cand = [f for f in blobs if (f[0] == "cue") == (s.slot[b] == 0)]
        best = min(cand, key=lambda f: math.dist(f[1:], xy), default=None)
        if best is None or math.dist(best[1:], xy) > 0.5 * bt.R:
            return None
        start[b] = best[1:]
    return start, text


def build_forward_row(item: tuple[dict, dict, str, float]) -> tuple[str, dict]:
    row, label, img_abs, share = item
    s = bt.Shot(label)
    want_tool = is_tool_row(label["scene_id"], share)
    mode = "calc" if want_tool else "none"
    prec = 4 if mode == "calc" else 3
    loc_line = None
    start = {b: (round(xy[0], 3), round(xy[1], 3)) for b, xy in s.start.items()}
    if mode == "calc":
        loc = _locate_start(s, Path(img_abs))
        if loc is None:
            mode, prec = "none", 3
        else:
            start, loc_text = loc
            loc_line = f"Locate: <call>locate: initial</call>\n<result>{loc_text}</result>"

    t = FwdTrace(mode)
    if loc_line is not None:
        t.say(loc_line)
    xy_fmt = lambda p: f"({p[0]:.{prec}f}, {p[1]:.{prec}f})"
    t.say("Read: " + "; ".join(f"{s.name(b)} {xy_fmt(start[b])}" for b in s.start) + ".")

    a = s.action
    side_s = f"({a.tip_side:.3f})" if a.tip_side < 0 else f"{a.tip_side:.3f}"
    vert_s = f"({a.tip_vertical:.3f})" if a.tip_vertical < 0 else f"{a.tip_vertical:.3f}"
    ops = [
        ("q", "arith", f"5/7*(1 + {vert_s})"),
        ("f", "arith", f"2/(1 + {bt.MASS_RATIO:.3f} + 2.5*({side_s}**2 + {vert_s}**2))"),
        ("v0", "arith", f"{a.cue_speed_mps:.3f}*f"),
        ("k", "arith", f"abs(1 - q**2)/{bt.SLIDE_LOSS:.2f} + q**2/{bt.ROLL_LOSS:.3f}"),
        ("reach", "arith", "k*v0**2"),
    ]
    if abs(a.tip_side) >= 0.005:
        ops += [
            ("Asq", "arith", f"1 - {side_s}**2"),
            ("sq_raw", "heading", f"1 + {MR_END:.4f} + 2.5*Asq, -2.5*{side_s}*sqrt(Asq)"),
            ("sq", "arith", "wrap(sq_raw)"),
            ("h0", "arith", f"({a.azimuth_deg:.2f} + sq) - 360*({1 if a.azimuth_deg + s.squirt >= 360 else -1 if a.azimuth_deg + s.squirt < 0 else 0})"),
        ]
    else:
        ops.append(("h0", "arith", f"{a.azimuth_deg:.2f}"))
    ops.append(("ux, uy", "trig", "h0"))
    t.step(f"Strike ({bt.tip(a)}, {bt.K_TEXT}):", ops)

    # First boundary and aim-line ball offsets (all derived strictly from Read + Strike).
    cx, cy = start[next(b for b in s.start if s.slot[b] == 0)]
    ux_v, uy_v = t.mem["ux"], t.mem["uy"]
    rail_ops = []
    if abs(ux_v) > 1e-4:
        wall_x = bt.W - bt.R if ux_v > 0 else bt.R
        rail_ops.append(("dx_r", "arith", f"({wall_x:.4f} - {cx:.{prec}f})/ux"))
    else:
        rail_ops.append(("dx_r", "arith", "99.0"))
    if abs(uy_v) > 1e-4:
        wall_y = bt.L - bt.R if uy_v > 0 else bt.R
        rail_ops.append(("dy_r", "arith", f"({wall_y:.4f} - {cy:.{prec}f})/uy"))
    else:
        rail_ops.append(("dy_r", "arith", "99.0"))
    rail_ops.append(("d_rail", "arith", "min(dx_r, dy_r)"))
    for b in s.start:
        idx = s.slot[b]
        if idx == 0:
            continue
        bx, by = start[b]
        rail_ops += [
            (f"al{idx}", "arith", f"({bx:.{prec}f} - {cx:.{prec}f})*ux + ({by:.{prec}f} - {cy:.{prec}f})*uy"),
            (f"of{idx}", "arith", f"abs(({by:.{prec}f} - {cy:.{prec}f})*ux - ({bx:.{prec}f} - {cx:.{prec}f})*uy)/{bt.R:.4f}"),
        ]
    x_side = "RIGHT" if ux_v >= 0 else "LEFT"
    y_side = "TOP" if uy_v >= 0 else "BOTTOM"
    if s.events:
        # Also compute the exact 1st contact/rail point on the launch ray from Read + Strike!
        hit_candidates = [
            (
                t.mem.get(f"al{s.slot[b]}", -1),
                s.slot[b],
            )
            for b in s.start
            if s.slot[b] > 0
        ]
        # Evaluate rail_ops first so al_j, of_j and d_rail are in t.mem
        t.step(f"Geometry (nearest rails {x_side}/{y_side}; ball hit if al > 0 and of < 2):", rail_ops)
        valid_hits = [
            (
                t.mem[f"al{j}"] - math.sqrt(max(0.0, 4.0 - t.mem[f"of{j}"] ** 2)) * bt.R,
                j,
            )
            for j in range(1, len(s.start))
            if t.mem[f"al{j}"] > 0 and t.mem[f"of{j}"] < 2.0
        ]
        d_first_hit, j_first = min(valid_hits, default=(math.inf, None))
        if d_first_hit <= min(t.mem["reach"], t.mem["d_rail"]):
            t.step(
                f"First contact geometry (cue meets ball {j_first} before rail):",
                [
                    ("d1", "arith", f"al{j_first} - {bt.R:.4f}*sqrt(4 - of{j_first}**2)"),
                    ("xc1", "arith", f"{cx:.{prec}f} + d1*ux"),
                    ("yc1", "arith", f"{cy:.{prec}f} + d1*uy"),
                ],
            )
        elif t.mem["d_rail"] < t.mem["reach"]:
            first_rail = x_side if t.mem["dx_r"] <= t.mem["dy_r"] else y_side
            t.step(
                f"First cushion point ({first_rail} rail at d_rail):",
                [
                    ("xc1", "arith", f"{cx:.{prec}f} + d_rail*ux"),
                    ("yc1", "arith", f"{cy:.{prec}f} + d_rail*uy"),
                ],
            )
    else:
        t.step(f"Geometry (nearest rails {x_side}/{y_side}; ball hit if al > 0 and of < 2):", rail_ops)

    truth = VLMForwardOutput.model_validate(label["truth"])
    if not s.events:
        # Open-table shot: compute t=1..5 s and rest strictly from the Strike variables (trace-faithful).
        ts_val = abs(1 - t.mem["q"]) * t.mem["v0"] / A_S
        vr_val = t.mem["q"] * t.mem["v0"]
        t_stop = ts_val + vr_val / A_R
        kin_ops = [
            ("ts", "arith", f"abs(1 - q)*v0/{A_S:.4f}"),
            ("ds", "arith", f"abs(1 - q**2)*v0**2/{bt.SLIDE_LOSS:.2f}"),
            ("vr", "arith", "q*v0"),
            ("t_stop", "arith", f"ts + vr/{A_R:.4f}"),
        ]
        sgn = "+" if t.mem["q"] >= 1 else "-"
        for tk in TIMES:
            ti = int(tk)
            if tk < ts_val:
                kin_ops.append((f"d{ti}", "arith", f"v0*{ti} {sgn} {0.5 * A_S:.4f}*{ti}**2"))
            elif tk < t_stop:
                kin_ops += [
                    (f"tr{ti}", "arith", f"{ti} - ts"),
                    (f"d{ti}", "arith", f"ds + vr*tr{ti} - {0.5 * A_R:.4f}*tr{ti}**2"),
                ]
            else:
                kin_ops.append((f"d{ti}", "arith", "reach"))
            kin_ops += [
                (f"x{ti}", "arith", f"{cx:.{prec}f} + d{ti}*ux"),
                (f"y{ti}", "arith", f"{cy:.{prec}f} + d{ti}*uy"),
            ]
        kin_ops += [
            ("rx", "arith", f"{cx:.{prec}f} + reach*ux"),
            ("ry", "arith", f"{cy:.{prec}f} + reach*uy"),
        ]
        t.step("Open-table rollout (1..5 s and rest):", kin_ops)
        others = [start[b] for b in s.start if s.slot[b] > 0]
        frames = tuple(
            ((round(t.mem[f"x{int(tk)}"], 3), round(t.mem[f"y{int(tk)}"], 3)), *others)
            for tk in TIMES
        )
        rest = ((round(t.mem["rx"], 3), round(t.mem["ry"], 3)), *others)
        answer_obj = VLMForwardOutput(
            object_collisions=truth.object_collisions,
            first_contact=truth.first_contact,
            cushion_set=truth.cushion_set,
            cushion_sequence=truth.cushion_sequence,
            frames=frames,
            resting_state=rest,
        )
    else:
        # Contact / cushion chain: 3-decimal speeds and 2-decimal headings + explicit final rolling check.
        for n, (kind, e) in enumerate(s.events):
            te = e.time_s
            if kind == "pot":
                t.say(f"t={te:.2f} s: {s.name(e.agents[0])} drops into a pocket.")
            elif n >= 8:
                i, j = s.contact(te, *e.agents)[:2] if kind == "hit" else e.agents
                other = s.name(j) if kind == "hit" else f"{bt.SIDE[j]} cushion"
                t.say(f"t={te:.2f} s: {s.name(i)} hits {other}.")
            elif kind == "hit":
                i, j, pre, post_i, post_j, _, cut = s.contact(te, *e.agents)
                u = bt.speed(pre.velocity_mps)
                t.say(
                    f"t={te:.2f} s: {s.name(i)} ({u:.3f} m/s) hits {s.name(j)}, cut {cut:.2f} deg -> "
                    f"{s.name(j)} {bt.speed(post_j.velocity_mps):.3f} m/s heading "
                    f"{bt.heading(post_j.velocity_mps):.2f} deg; "
                    f"{s.name(i)} {bt.speed(post_i.velocity_mps):.3f} m/s heading "
                    f"{bt.heading(post_i.velocity_mps):.2f} deg."
                )
            else:
                _, post = s.around(e.agents[0], te)
                t.say(
                    f"t={te:.2f} s: {s.name(e.agents[0])} hits {bt.SIDE[e.agents[1]]} cushion -> "
                    f"{bt.speed(post.velocity_mps):.3f} m/s heading {bt.heading(post.velocity_mps):.2f} deg."
                )
        # Explicit final pure-rolling rollout step for each non-pocketed moving ball (max 1 calc call).
        roll_ops, roll_notes = [], []
        for b in s.start:
            idx = s.slot[b]
            hist = s.hist[b]
            last = hist[-1]
            if last.motion_state == bt.POCKETED or math.dist(last.position_m[:2], s.start[b]) <= 1e-6:
                continue
            roll_pts = [m for m in hist if m.motion_state == bt.ROLLING and bt.speed(m.velocity_mps) > 1e-4]
            if roll_pts:
                rm = roll_pts[-1]
                vr_b = round(bt.speed(rm.velocity_mps), 3)
                hr_b = round(bt.heading(rm.velocity_mps), 2)
                xr_b, yr_b = round(rm.position_m[0], prec), round(rm.position_m[1], prec)
                roll_notes.append(
                    f"{s.name(b)} rolls from ({xr_b:.{prec}f}, {yr_b:.{prec}f}) at t={rm.time_s:.2f} s "
                    f"({vr_b:.3f} m/s, {hr_b:.2f} deg)"
                )
                roll_ops += [
                    (f"urx{idx}, ury{idx}", "trig", f"{hr_b:.2f}"),
                    (f"dr{idx}", "arith", f"{vr_b:.3f}**2/{bt.ROLL_LOSS:.3f}"),
                    (f"rx{idx}", "arith", f"{xr_b:.{prec}f} + dr{idx}*urx{idx}"),
                    (f"ry{idx}", "arith", f"{yr_b:.{prec}f} + dr{idx}*ury{idx}"),
                ]
        if roll_ops:
            t.step("Final rolling segments (" + "; ".join(roll_notes) + "):", roll_ops)
        t.say(s.rest())
        slot_summary = []
        for ti, frame in zip(TIMES, truth.frames, strict=True):
            cells = " | ".join(
                f"{k}: pocketed" if p == "pocketed" else f"{k}: {p[0]:.3f}, {p[1]:.3f}"
                for k, p in enumerate(frame)
            )
            slot_summary.append(f"t={int(ti)}s [{cells}]")
        t.say("Sampled frames: " + "; ".join(slot_summary) + ".")
        answer_obj = truth

    think_body = "\n".join(f"{n}. {line}" for n, line in enumerate(t.lines, start=1))
    if mode == "calc":
        # Replay every <call> through fwd_tool_result to guarantee 0 mismatches and budget compliance.
        job = {"calls": 0, "errors": 0, "memory": {}}
        with Image.open(img_abs) as im:
            for m in re.finditer(r"<call>.*?</call>\n<result>(.*?)</result>", think_body, re.S):
                prefix = think_body[: m.start() + m.group(0).index("</call>") + len("</call>")]
                got = fwd_tool_result(prefix, job, im, FWD_LOCATE, max_calls=MAX_FWD_CALLS)
                assert got == m.group(1) and not got.startswith("error"), (got, m.group(1))
        assert job["calls"] <= MAX_FWD_CALLS, job["calls"]

    out_row = json.loads(json.dumps(row))
    if mode == "calc":
        out_row["prompt"][0]["content"] += FWD_CALC_TAG
    out_row["completion"][0]["content"] = f"<think>\n{think_body}\n</think>\n{format_forward_answer(answer_obj)}"
    return mode, out_row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=Path("data/research/inverser-sft-tools-C2"))
    ap.add_argument("--split", type=Path, default=Path("data/research/inverser/sft"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tool-share", type=float, default=0.6)
    ap.add_argument("--count", type=int, help="first N scenes (2*N rows) for smoke / pilot")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    with (args.split / "private/labels.jsonl").open() as f:
        labels = [json.loads(line) for _, line in zip(range(args.count or 10**9), f)]
    src = args.source.resolve()
    raw_rows = []
    with (src / "sft.jsonl").open() as fin:
        for _, line in zip(range(2 * len(labels)), fin):
            raw_rows.append(json.loads(line))
    assert len(raw_rows) == 2 * len(labels)

    def _link_fast(a: Path, b: Path) -> None:
        try:
            os.link(a, b)
        except OSError:
            os.symlink(a, b)

    args.output.mkdir(parents=True)
    if args.count is None:
        shutil.copytree(src / "images", args.output / "images", copy_function=_link_fast)
    else:
        for r in raw_rows:
            for rel in r["image_paths"]:
                dst = args.output / rel
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    _link_fast(src / rel, dst)

    tasks = [
        (raw_rows[2 * i], labels[i], str(src / raw_rows[2 * i]["image_paths"][0]), args.tool_share)
        for i in range(len(labels))
    ]
    with ProcessPoolExecutor(args.workers, initializer=_init) as pool:
        rebuilt = list(pool.map(build_forward_row, tasks, chunksize=16))

    stats = Counter()
    out_lines = []
    for i, (mode, fwd_row) in enumerate(rebuilt):
        stats[mode] += 1
        out_lines.append(json.dumps(fwd_row, ensure_ascii=False))
        out_lines.append(json.dumps(raw_rows[2 * i + 1], ensure_ascii=False))

    (args.output / "sft.jsonl").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    manifest = {
        "dataset": args.output.name,
        "schema_version": "inverser-sft-v2",
        "split": "train",
        "source": str(args.source),
        "split_path": str(args.split),
        "builder_sha256": file_sha256(Path(__file__)),
        "forward_tool_share": args.tool_share,
        "forward_modes": dict(stats),
        "sft_examples": {"total": len(out_lines), "forward": len(labels), "t4": len(labels)},
        "artifact_sha256": {"sft.jsonl": file_sha256(args.output / "sft.jsonl")},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"forward_modes": dict(stats), "sft_examples": manifest["sft_examples"]}))


if __name__ == "__main__":
    main()
