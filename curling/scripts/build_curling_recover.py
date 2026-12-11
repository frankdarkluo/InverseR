"""Error-recovery variant of a curling SFT corpus (design agreed with the user 12-08): the same rows, with one
"failed call -> the tool's real error -> a short correction -> the original call" segment inserted into a
hash-chosen share of the tool rows (T4 all tools and T5). Train with --mask-tool-results --mask-failed-calls:
the failed call stays in context but is not imitated; the correction and the original call are.

Error mix = C2@900 on curling : base-start curling student = 50 : 50, call-budget errors excluded:
  T4 rows: rollout arguments 39%, calc unsupported 33% (division by zero folded in), value out of range 15%,
           calc syntax 13%;
  T5 rows: calc unsupported 41%, rollout arguments 19%, calc syntax 16%, value out of range 14%,
           replay / locate before any attempt 9% (attempt-1 rows only).
Wrong calls are made from the teacher's own call at that point; error texts come from the eval's dispatch
(curling_tools_eval.tool_result), and the whole corpus is replayed through it (0 mismatches, budgets included).
A failed rollout uses a rollout slot and every failed call a call slot, so rows without room keep their trace.
Slope-update calcs are never broken (a half-run update would apply twice).

Usage: python -I build_curling_recover.py <corpus dir> <out dir under InverseR/data> [--share 0.15] [--procs N]
"""
import argparse
import hashlib
import json
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_score as B          # noqa: E402
import build_curling_sft as S    # noqa: E402
import curling_tools_eval as T   # noqa: E402

SEED = 42
MIX = {"fwd_calc": {"unsupported": 45, "syntax": 35, "bad_locate": 12, "no_rollout": 8},
       "t4_all": {"args": 39, "unsupported": 33, "range": 15, "syntax": 13},
       "t5": {"unsupported": 41, "args": 19, "syntax": 16, "range": 14, "early": 9}}
FIX = {"args": "Rollout takes speed, aim_x and turn (cw or ccw):",
       "range": "Speed is m/s at the hack, in (0, 4]; aim_x is the broom's x on the tee line in metres:",
       "syntax": "Calc takes name = expression only, with no results written in:",
       "unsupported": "Calc only knows numbers, + - * / **, sqrt, hypot, heading, cosd, sind, wrap, abs, min, max:",
       "bad_locate": "Forward has one image; write locate: initial:",
       "no_rollout": "Rollout is not available on forward tasks; compute with calc:",
       "early": "No attempt yet, so nothing to replay or locate:"}
LABELS, PRM, TOK = {}, None, None


def draw(key, salt, n):
    return int(hashlib.sha256(f"{SEED}:{salt}:{key}".encode()).hexdigest()[:8], 16) % n


def wrong_call(kind, tool, src, result, key, turn):
    """The faulty version of one teacher call (tool, src) or None if it does not apply."""
    if kind == "bad_locate" and tool == "locate":
        return "locate", "goal"
    if kind == "no_rollout" and tool == "calc":
        return "rollout", f"speed = 2.4500; aim_x = 0.0000; turn = {turn}"
    if kind == "args" and tool == "rollout":
        if draw(key, "args", 10) < 7:                                    # C2's usual slip: the turn left out
            return "rollout", re.sub(r";\s*turn\s*=\s*(cw|ccw)", "", src)
        v, aim = (float(re.search(rf"{k}\s*=\s*(-?[\d.]+)", src).group(1)) for k in ("speed", "aim_x"))
        return "rollout", f"az = {np.degrees(np.arctan2(S.TEE, aim)):.2f}; v = {v:.4f}; side = 0; vert = 0"   # billiards names
    if kind == "range" and tool == "rollout":
        v = float(re.search(r"speed\s*=\s*(-?[\d.]+)", src).group(1))
        aim = float(re.search(r"aim_x\s*=\s*(-?[\d.]+)", src).group(1))
        pick = draw(key, "range", 20)
        if pick < 9:
            return "rollout", re.sub(r"speed\s*=\s*[\d.]+", f"speed = {10 * v:.4f}", src)
        if pick < 13:
            return "rollout", re.sub(r"speed\s*=\s*[\d.]+", f"speed = {3.6 * v:.4f}", src)           # km/h
        if pick < 17:
            return "rollout", re.sub(r"speed\s*=\s*[\d.]+", "speed = 0.0000", src)
        return "rollout", re.sub(r"aim_x\s*=\s*-?[\d.]+", f"aim_x = {np.degrees(np.arctan2(S.TEE, aim)):.2f}", src)  # degrees
    if kind == "syntax" and tool == "calc":                              # a result written into the expression
        values = {}
        for name, value in re.findall(r"(\w+) = (-?[\d.]+)", result):
            values.setdefault(name, value)                                # the first assignment's value
        parts = src.split("; ")
        for i, part in enumerate(parts):
            name, _, expr = part.partition(" = ")
            if expr and not re.fullmatch(r"-?[\d.]+", expr.strip()) and name in values:
                parts[i] = f"{part} = {values[name]}"
                return "calc", "; ".join(parts)
        return None
    if kind == "unsupported" and tool == "calc":
        pick = draw(key, "unsupported", 10)
        if pick < 4:
            return "calc", f"turn = {turn}; " + src                                              # a word, not a number
        if pick < 7 and "cosd(" in src:
            return "calc", src.replace("cosd(", "cos(", 1)                                    # radian function
        name = re.match(r"\s*(\w+)\s*=", src).group(1)
        return "calc", f"{name} += 0; " + src                                                  # a statement
    return None


def parse(row, kind_row, state):
    """The row's think, its calls and which error types fit (call / rollout / replay budgets)."""
    content = row["completion"][0]["content"]
    think = content.split("</think>")[0][len("<think>\n"):]
    mode = "fwd_calc" if kind_row == "fwd_calc" else ("t5" if kind_row == "t5" else "all")
    max_calls, max_rollouts, _ = T.BUDGETS[mode]
    calls = list(S.CALL.finditer(think))
    fits = set()
    if len(calls) + 1 <= max_calls:
        if any(m.group(1) == "rollout" for m in calls) and sum(m.group(1) == "rollout" for m in calls) + 1 <= max_rollouts:
            fits |= {"args", "range"}
        if any(m.group(1) == "calc" and not think[: m.start()].rstrip().endswith("Update the slopes along that step:") for m in calls):
            fits |= {"syntax", "unsupported"}
            if kind_row == "fwd_calc":
                fits.add("no_rollout")
        if kind_row == "fwd_calc" and any(m.group(1) == "locate" for m in calls):
            fits.add("bad_locate")
        if kind_row == "t5" and len(row["image_paths"]) > 1 and not (state or "images/t5/" in row["image_paths"][1]):
            fits.add("early")
    return content, think, calls, fits & set(MIX[kind_row])


def inject(args):
    """(row, kind): one recovery segment of the assigned kind (else another that fits), or (row, None)."""
    row, kind_row, state, out, assigned = args
    content, think, calls, fits = parse(row, kind_row, state)
    key = kind_row + "|" + "|".join(row["image_paths"])
    label = LABELS[S.sid_of_img(row["image_paths"][0])]
    mode = "fwd_calc" if kind_row == "fwd_calc" else ("t5" if kind_row == "t5" else "all")
    for kind in [assigned] + sorted(fits - {assigned}, key=lambda k: -MIX[kind_row][k]):
        if kind not in fits:
            continue
        if kind == "early":
            locate = not draw(key, "early", 2)
            after = think.find("Read:")                                 # replay needs the Read: line before it
            spots = [calls[0]] if locate else [m for m in calls if m.start() > after][:1]
            faulty = ("locate", "outcome") if locate else ("replay", "attempt = 1; friction = 1.000; curl = 1.000")
        else:
            tool = "locate" if kind == "bad_locate" else ("rollout" if kind in ("args", "range") else "calc")
            spots = [m for m in calls if m.group(1) == tool and not think[: m.start()].rstrip().endswith("Update the slopes along that step:")]
            faulty = None
        for m in [spots[draw(key, "spot", len(spots))]] if spots else []:
            faulty = faulty or wrong_call(kind, m.group(1), m.group(2), m.group(3), key, label["action"]["turn"])
            if not faulty:
                continue
            located_paths = ([out / row["image_paths"][0]] if kind_row == "fwd_calc"
                             else [out / row["image_paths"][0], out / (state["goal"] if state else row["image_paths"][1])])
            j = dict(gen="", lab={"initial": label["initial"]}, calls=0, rollouts=0, replays=0, errors=0, memory={},
                     located=located_paths,
                     outcome=state and T.locate(out / state["outcome"]),
                     attempts=[(a, T.seen_of(seen)) for a, seen in state["attempts"]] if state else [])
            for earlier in calls:                                       # replay the trace up to the chosen call
                if earlier.start() >= m.start():
                    break
                j["gen"] = think[: earlier.end(2) + len("</call>")]
                T.tool_result(j, mode, PRM)
            bad = f"<call>{faulty[0]}: {faulty[1]}</call>"
            j["gen"] = think[: m.start()] + bad
            err = T.tool_result(j, mode, PRM)
            if not err.startswith("error") or "budget" in err:
                continue
            new = think[: m.start()] + f"{bad}\n<result>{err}</result>\n{FIX[kind]} " + think[m.start():]
            # Verify all subsequent calc calls still evaluate identically (syntax error must not half-mutate memory).
            mem_chk = {}
            if any(cm.group(1) == "calc" and not cm.group(3).startswith("error") and calc_chk(cm.group(2), mem_chk) != cm.group(3)
                   for cm in S.CALL.finditer(new)):
                continue
            if len(TOK(re.sub(r"<result>.*?</result>", "", "<think>\n" + new, flags=re.S))["input_ids"]) > T.THINK[mode]:
                continue                                                # the think budget holds for the new trace too
            out_row = json.loads(json.dumps(row))
            out_row["completion"][0]["content"] = "<think>\n" + new + content[len("<think>\n") + len(think):]
            return out_row, kind
    return row, None


def calc_chk(src, mem):
    return S.calc(src, mem)


def assign(info, mix):
    """Error kind per chosen row so the totals follow the mix where budgets allow: the scarce kinds first
    (attempt-1 only, then rollout room), leftovers take the most common kind that fits."""
    target = {k: round(w / sum(mix.values()) * len(info)) for k, w in mix.items()}
    out = {}
    for kind in sorted(mix, key=lambda k: (k != "early", k not in ("args", "range"), -mix[k])):
        free = sorted((i for i, fits, key in info if kind in fits and i not in out), key=lambda i: draw(i, kind, 10 ** 9))
        out.update({i: kind for i in free[: target[kind]]})
    for i, fits, _ in info:
        if i not in out and fits:
            out[i] = max(fits, key=lambda k: mix[k])
    return out


def _init(labels, prm):
    global LABELS, PRM, TOK
    from transformers import AutoTokenizer
    LABELS, PRM, TOK = labels, prm, AutoTokenizer.from_pretrained(S.TOKENIZER)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--bench", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "bench")
    ap.add_argument("--share", type=float, default=0.15)
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()
    src_manifest = json.loads((a.corpus / "manifest.json").read_text())
    rows = [json.loads(x) for x in (a.corpus / "sft.jsonl").read_text().splitlines()]
    states = {json.loads(x)["pair"]: json.loads(x) for x in (a.corpus / "t5_state.jsonl").read_text().splitlines()}
    labels = {json.loads(x)["scene_id"]: json.loads(x) for x in (a.bench / "train" / "private" / "labels.jsonl").read_text().splitlines()}
    for path in (a.corpus / "images").rglob("*"):                    # images: hard links, as the trainer requires
        dst = a.out / path.relative_to(a.corpus)
        if path.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        elif not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(path, dst)
    kinds = [S.kind_of(r) for r in rows]
    chosen = [i for i, (r, k) in enumerate(zip(rows, kinds)) if k in ("fwd_calc", "t4_all", "t5")
              and draw(f"{i}:{k}|" + "|".join(r["image_paths"]), "pick", 10000) < a.share * 10000]
    prm = B.physics(next(iter(labels.values())))
    plan = {}
    for kind_row in MIX:                                              # which error goes into which chosen row
        info = [(i, parse(rows[i], kinds[i], states.get(rows[i]["image_paths"][1]) if len(rows[i]["image_paths"]) > 1 else None)[3], None)
                for i in chosen if kinds[i] == kind_row]
        plan.update(assign(info, MIX[kind_row]))
    with Pool(a.procs, initializer=_init, initargs=(labels, prm)) as pool:
        done = pool.map(inject, [(rows[i], kinds[i], states.get(rows[i]["image_paths"][1]) if len(rows[i]["image_paths"]) > 1 else None,
                                  a.out, plan.get(i)) for i in chosen], chunksize=8)
    by_type = {}
    for i, (r, kind) in zip(chosen, done):
        rows[i] = r
        by_type[kind or "no room"] = by_type.get(kind or "no room", 0) + 1
    (a.out / "sft.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (a.out / "t5_state.jsonl").write_bytes((a.corpus / "t5_state.jsonl").read_bytes())
    teams = {sid: [s["team"] for s in lab["initial"]] for sid, lab in labels.items()}
    tool_rows = [r for r in rows if "<call>" in r["completion"][0]["content"]]
    with Pool(a.procs) as pool:
        checked = pool.map(S.replay, [(r, teams[S.sid_of_img(r["image_paths"][0])], a.out, prm,
                                       states.get(r["image_paths"][1]) if len(r["image_paths"]) > 1 else None)
                                      for r in tool_rows], chunksize=8)
    tools = sorted({t for n, _ in checked for t in n})
    manifest = {**{k: v for k, v in src_manifest.items() if k not in ("dataset", "builder_sha256", "checks", "artifact_sha256")},
                "dataset": a.out.name, "source_corpus": str(a.corpus), "source_sha256": src_manifest["artifact_sha256"],
                "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "recover": {"share": a.share, "rows_chosen": len(chosen), "inserted": {k: v for k, v in by_type.items() if k != "no room"},
                            "no_room": by_type.get("no room", 0), "train_with": "--mask-tool-results --mask-failed-calls"},
                "checks": {"replay": {t: f"{sum(b.get(t, 0) for _, b in checked)}/{sum(n.get(t, 0) for n, _ in checked)} mismatched" for t in tools},
                           "tokens": S.lengths(rows)},
                "artifact_sha256": {name: hashlib.sha256((a.out / name).read_bytes()).hexdigest() for name in ("sft.jsonl", "t5_state.jsonl")}}
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: manifest[k] for k in ("recover", "checks")}, indent=1))


if __name__ == "__main__":
    main()
