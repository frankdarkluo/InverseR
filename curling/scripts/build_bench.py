"""Build the curling T4/T5 benchmark from real CSAS layouts.

Each group is a real pre-shot state (the position before one throw in Stones.csv). Its hidden
delivery is the recorded shot refitted in the reference physics (draws: exact stop; contact shots:
best fit to all recorded positions), and the GOAL is that delivery simulated in the reference
physics, so every goal is reachable. Episodes per group, as in InverseR:
  T4         one attempt, physics given;
  T5         three attempts, physics given;
  T5-hidden  three attempts, friction and curl multipliers withheld and drawn from the CSAS
             venue ranges; its goal is the hidden delivery simulated with the hidden values.
Splits are by game (80/10/10, seed 42); 60-70% of groups need contact (a stone other than the
delivered one moves more than one radius or leaves play).

Usage: python -I build_bench.py <csas2026_dir> <out_dir> --ref F,K,E,MU --t5-fric LO,HI --t5-curl LO,HI
"""
import argparse
import os
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collision_check as K  # noqa: E402
import csas_inspect as C     # noqa: E402
import curlsim as cs         # noqa: E402
import render                # noqa: E402

SEED = 42
SPLITS = {"train": 3500, "valid": 500, "test": 1000}
CONTACT_SHARE = 0.65
MOTION_LAW = ("1 ms steps. Speed v drops by friction_scale*9.80665*(0.00200985/(v+0.06385782)+0.00626286)*dt. "
              "A spinning stone's heading turns by curl_scale*0.0082*v^-0.8*dt rad toward its turn "
              "(cw: right, ccw: left); the delivered stone starts with 1.5708 rad/s of spin, which decays "
              "by 0.025/max(v,0.001)*dt per step, and curl stops at zero spin. Stones are rigid discs "
              "(19.96 kg, radius 0.145 m) colliding with the given restitution and friction.")
SHEET = {"half_width_m": cs.HALF_W, "hog_line_y_m": round(cs.HOG_Y - cs.TEE_Y, 3),
         "back_line_y_m": round(cs.BACK_Y - cs.TEE_Y, 3), "hack_xy_m": [0.0, -cs.TEE_Y]}
REF, T5_FRIC, T5_CURL = None, None, None


def candidates(S, xy):
    idx, prev, first, _ = C.thrown_index(S, xy)
    game = S[C.KEY].astype(str).agg("-".join, axis=1).values
    out = []
    for r in np.where((idx >= 0) & ~first & S.Handle.isin([0, 1]).values)[0]:
        i = idx[r]
        live = [k for k in range(12) if k != i and C.in_play(prev[r, k])]
        changed = [n for n, k in enumerate(live, 1) if not np.array_equal(prev[r, k], xy[r, k])]
        if not changed and not C.in_play(xy[r, i]):
            continue                              # nothing to aim for
        start = cs.from_csas(prev[r, live])
        out.append(dict(row=int(r), game=game[r], venue=int(S.CompetitionID[r]), turn=int(S.Handle[r]),
                        task=int(S.Task[r]), teams=[1 if (k < 6) == (i < 6) else 2 for k in live],
                        start=start.tolist(), after=cs.from_csas(xy[r, [i] + live]).tolist(),
                        changed=changed,
                        target=min(changed, key=lambda n: start[n - 1][1]) if changed else 0))
    return out


def to_bench(p):
    """Engine frame to bench frame, full precision so replays are exact."""
    return [float(p[0]), float(p[1] - cs.TEE_Y)] if np.isfinite(p[0]) else None


def family(stones, final):
    """contact / come_around / draw, judged on the simulated goal."""
    moved = ~np.isfinite(final[1:, 0]) | (np.linalg.norm(final[1:] - stones[1:], axis=1) > cs.R)
    if moved.any():
        return "contact"
    if not np.isfinite(final[0, 0]):
        return None                               # delivered stone lost, nothing else changed
    front = (stones[1:, 1] < final[0, 1]) & (np.abs(stones[1:, 0] - final[0, 0]) < 2 * cs.R)
    return "come_around" if front.any() else "draw"


def build_group(c):
    w = cs.spin(c["turn"])
    stones = np.r_[[[0.0, 0.0]], K.relax(np.asarray(c["start"]))]
    if c["changed"]:
        ev = dict(c, start=stones[1:].tolist())
        starts = K.grid_starts(ev, REF, keep=1)
        if not starts:
            return {"error": "no reachable aim at the first moved stone", "row": c["row"]}
        fit = K.fit(ev, REF, starts)
        v0, angle = fit["v0"], fit["angle"]
    else:
        v0, angle = cs.draw_shot(np.asarray(c["after"][0]), w, REF)
    if v0 > 4.0:
        return {"error": "reference speed above the 4 m/s answer cap", "row": c["row"]}
    final = cs.simulate(stones, v0, angle, w, REF)[0]
    fam = family(stones, final)
    if fam is None:
        return None
    rec = np.asarray(c["after"])
    both = np.isfinite(final[:, 0]) & np.isfinite(rec[:, 0])
    rng = np.random.default_rng(int(hashlib.sha256(str(c["row"]).encode()).hexdigest()[:8], 16))
    hidden = None
    for _ in range(5):
        prm = (round(rng.uniform(*T5_FRIC), 4), round(rng.uniform(*T5_CURL), 4)) + REF[2:]
        hfinal = cs.simulate(stones, v0, angle, w, prm)[0]
        if family(stones, hfinal) is not None:
            hidden = {"friction_scale": prm[0], "curl_scale": prm[1], "final": hfinal}
            break
    return dict(c, stones=stones, v0=float(v0), angle=float(angle), final=final, family=fam, hidden=hidden,
                fit_err_m=float(np.max(np.linalg.norm(final[both] - rec[both], axis=1))) if both.any() else 0.0,
                fit_status_ok=bool(np.all(np.isfinite(final[:, 0]) == np.isfinite(rec[:, 0]))))


def mirror_group(g):
    """x -> -x with the turn flipped; goals are re-simulated so they are exact in the engine."""
    flip = np.array([-1.0, 1.0])
    st, turn, angle = g["stones"] * flip, 1 - g["turn"], float(np.pi - g["angle"])
    w = cs.spin(turn)
    final = cs.simulate(st, g["v0"], angle, w, REF)[0]
    fam = family(st, final)
    if fam is None:
        return None
    hidden = None
    if g["hidden"]:
        h = g["hidden"]
        hf = cs.simulate(st, g["v0"], angle, w, (h["friction_scale"], h["curl_scale"]) + REF[2:])[0]
        if family(st, hf) is not None:
            hidden = dict(h, final=hf)
    dev = float(np.nanmax(np.abs(final - g["final"] * flip))) if np.isfinite(final).any() else 0.0
    return dict(g, stones=st, turn=turn, angle=angle, final=final, family=fam, hidden=hidden,
                after=(np.asarray(g["after"]) * flip).tolist(), mirror_dev_m=dev, mirror=True)


def select(built, target):
    """Groups for one split with 60-70% needing contact; target None keeps as many as possible."""
    contact = [g for g in built if g["family"] == "contact"]
    quiet = [g for g in built if g["family"] != "contact"]
    quiet = [quiet[i] for i in np.random.default_rng(SEED).permutation(len(quiet))]
    if target is not None:
        n_contact = min(len(contact), round(CONTACT_SHARE * target))
        return contact[:n_contact] + quiet[: target - n_contact]
    if len(contact) > 0.7 / 0.3 * len(quiet):
        contact = contact[: int(0.7 / 0.3 * len(quiet))]
    elif len(contact) < 0.6 / 0.4 * len(quiet):
        quiet = quiet[: int(len(contact) * 0.4 / 0.6)]
    return contact + quiet


def safe_build(c):
    try:
        return build_group(c)
    except Exception as e:  # reported in the manifest, never silently dropped
        return {"error": repr(e), "row": c["row"]}


def layout(teams, xy, delivered=True):
    """Stones of a layout in the bench frame; stone 0 (delivering team) is the delivered one."""
    team = ([1] if delivered else []) + list(teams)
    return [{"team": t, "status": "in_play" if p is not None else "out", "xy_m": p}
            for t, p in zip(team, (to_bench(q) for q in xy))]


def local_labels(stones):
    """Number stones in play 1..m, team 1 first, each team from the back line toward the hog line."""
    live = [s for s in stones if s["xy_m"] is not None]
    live.sort(key=lambda s: (s["team"], -s["xy_m"][1], s["xy_m"][0]))
    return [(n, s["team"], *s["xy_m"]) for n, s in enumerate(live, 1)]


def prompt(n, params, withheld, attempts):
    head = (
        "Propose one delivery from the INITIAL image to reach the GOAL image. Coordinates are metres: "
        "x right, y up toward the back line, button at (0, 0). The delivered stone (stone 0, delivering "
        "team, red) starts at the hack (0, -38.405) and moves toward the broom at (aim_x_m, 0) with "
        "speed_mps (0 < speed_mps <= 4, -4 <= aim_x_m <= 4); turn cw curls right, ccw curls left. A stone "
        "that touches a side line or fully crosses the back line leaves play, and a delivered stone that "
        "stops short of the hog line without touching a stone is removed. Goal stone numbers are local; "
        "same-colour stones are exchangeable. For T5 each attempted delivery starts again from INITIAL; "
        "use the outcome feedback to refine the next one. Also forecast the contacts: <collisions> marks "
        "for each INITIAL stone 1..n whether your delivery moves it, and <first_contact> is the first "
        "stone that stone 0 touches, or none. Return only the <answer> block:\n<answer>\n")
    cols = "none" if n == 0 else " | ".join(f"{k}:{'true' if k == 1 else 'false'}" for k in range(1, n + 1))
    body = (f"<collisions>{cols}</collisions>\n<first_contact>{'1' if n else 'none'}</first_contact>\n"
            "<speed_mps>2.40</speed_mps>\n<aim_x_m>-0.85</aim_x_m>\n<turn>cw</turn>\n</answer>\n")
    meta = {"stone_count": n + 1, "sheet": SHEET, "stone_radius_m": cs.R, "parameters": params,
            "withheld_parameters": withheld, "max_attempts": attempts}
    return head + body + json.dumps(meta, separators=(",", ":"))


def export(g, split, sid, root):
    img = root / split / "public" / "images" / g["family"]
    img.mkdir(parents=True, exist_ok=True)
    init = layout(g["teams"], g["stones"][1:], delivered=False)
    goal = layout(g["teams"], g["final"])
    render.render([(n, s["team"], *s["xy_m"]) for n, s in enumerate(init, 1)], img / f"{sid}-init.png",
                  "INITIAL | red = delivering team; stone 0 comes from the hack")
    render.render(local_labels(goal), img / f"{sid}-goal.png",
                  "GOAL | numbers are local; same-colour stones are exchangeable")
    rel = lambda name: f"images/{g['family']}/{sid}-{name}.png"  # noqa: E731
    params = {"friction_scale": REF[0], "curl_scale": REF[1], "restitution": REF[2], "stone_friction": REF[3],
              "motion_law": MOTION_LAW}
    n = len(init)
    goals = [{"task_id": t, "episode_id": sid, "initial_image": rel("init"), "goal_image": rel("goal"),
              "parameters": params, "withheld_parameters": [], "max_attempts": a,
              "prompt": prompt(n, params, [], a)} for t, a in (("T4_visual_inverse", 1), ("T5_interactive_adaptation", 3))]
    label = {"scene_id": sid, "family": g["family"], "requires_contact": g["family"] == "contact",
             "game": g["game"], "venue": g["venue"], "csas_row": g["row"], "csas_task": g["task"],
             "initial": init, "goal": goal,
             "action": {"speed_mps": g["v0"], "aim_x_m": float(cs.TEE_Y / np.tan(g["angle"])),
                        "angle_rad": g["angle"], "turn": "cw" if g["turn"] == 0 else "ccw"},
             "record_after": layout(g["teams"], g["after"]), "fit_err_m": round(g["fit_err_m"], 4),
             "fit_status_ok": g["fit_status_ok"], "parameters": params, "pool": g.get("pool"),
             "mirror_of": g.get("mirror_of")}
    if g["hidden"]:
        h = g["hidden"]
        hgoal = layout(g["teams"], h["final"])
        render.render(local_labels(hgoal), img / f"{sid}-hidden-goal.png",
                      "GOAL | numbers are local; same-colour stones are exchangeable")
        visible = {k: v for k, v in params.items() if k not in ("friction_scale", "curl_scale")}
        withheld = ["friction_scale", "curl_scale"]
        goals.append({"task_id": "T5_hidden_ice", "episode_id": f"{sid}-hidden", "initial_image": rel("init"),
                      "goal_image": rel("hidden-goal"), "parameters": visible, "withheld_parameters": withheld,
                      "max_attempts": 3, "prompt": prompt(n, visible, withheld, 3)})
        label["hidden"] = {"friction_scale": h["friction_scale"], "curl_scale": h["curl_scale"], "goal": hgoal}
    return {"scene_id": sid, "goals": goals}, label


def _export(args):
    return export(*args)


def _init(ref, fric, curl):
    global REF, T5_FRIC, T5_CURL
    REF, T5_FRIC, T5_CURL = ref, fric, curl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csas", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--t5-fric", required=True)
    ap.add_argument("--t5-curl", required=True)
    ap.add_argument("--sizes", default="all", help="'all' (every candidate under the contact-share band) or "
                    "train=N,valid=N,test=N")
    ap.add_argument("--mirror", action="store_true", help="add x-mirrored copies of the train groups")
    ap.add_argument("--scale", type=float, default=1.0, help="use this fraction of the candidates (smoke tests)")
    a = ap.parse_args()
    sizes = dict.fromkeys(SPLITS) if a.sizes == "all" else {k: int(v) for k, v in (x.split("=") for x in a.sizes.split(","))}
    ref = tuple(map(float, a.ref.split(",")))
    fric, curl = tuple(map(float, a.t5_fric.split(","))), tuple(map(float, a.t5_curl.split(",")))
    _init(ref, fric, curl)
    S, _, _, xy = C.load(a.csas)
    cands = pd.DataFrame(candidates(S, xy))
    rng = np.random.default_rng(SEED)
    games = rng.permutation(sorted(cands.game.unique()))
    cut = np.cumsum([int(0.8 * len(games)), int(0.1 * len(games))])
    split_of = {gm: s for s, part in zip(SPLITS, np.split(games, cut)) for gm in part}
    cands["split"] = cands.game.map(split_of)
    train_games = np.random.default_rng(SEED + 1).permutation(sorted(cands.game[cands.split == "train"].unique()))
    pool_of = {gm: ("sft" if i < int(0.8 * len(train_games)) else "rl") for i, gm in enumerate(train_games)}
    manifest = {"seed": SEED, "eval_prefix": "first 500 groups of numpy default_rng(42).permutation(n) over the file order",
                "reference_physics": dict(zip(("friction_scale", "curl_scale", "restitution",
                                                             "stone_friction"), ref)),
                "t5_hidden_ranges": {"friction_scale": fric, "curl_scale": curl}, "splits": {}}
    with Pool(int(os.environ.get("CURL_PROCS", 32)), initializer=_init, initargs=(ref, fric, curl)) as pool:
        for split, target in sizes.items():
            pool_c = cands[cands.split == split].sample(frac=a.scale, random_state=SEED)
            if target is not None:
                contact = pool_c[pool_c.changed.map(len) > 0].head(int(1.2 * CONTACT_SHARE * target))
                quiet = pool_c[pool_c.changed.map(len) == 0].head(int(1.4 * (1 - CONTACT_SHARE) * target))
                pool_c = pd.concat([contact, quiet])
            built = [g for g in pool.map(safe_build, pool_c.to_dict("records"), chunksize=4) if g]
            errors = [g for g in built if "error" in g]
            chosen = select([g for g in built if "error" not in g], target)
            jobs, counters = [], {}
            for g in chosen:
                counters[g["family"]] = counters.get(g["family"], 0) + 1
                g["sid"] = f"{split}-{g['family']}-{counters[g['family']]:05d}"
                g["pool"] = pool_of.get(g["game"]) if split == "train" else None
            mirrors = []
            if a.mirror and split == "train":
                for g, m in zip(chosen, pool.map(mirror_group, chosen, chunksize=8)):
                    if m is not None:
                        m.update(sid=g["sid"] + "-mirror", mirror_of=g["sid"])
                        mirrors.append(m)
            chosen += mirrors
            jobs = [(g, split, g["sid"], a.out) for g in chosen]
            rows = pool.map(_export, jobs, chunksize=4)
            for sub, k in (("public/scenes.jsonl", 0), ("private/labels.jsonl", 1)):
                p = a.out / split / sub
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("".join(json.dumps(r[k], separators=(",", ":")) + "\n" for r in rows))
            fams = pd.Series([g["family"] for g in chosen]).value_counts().to_dict()
            manifest["splits"][split] = {
                "groups": len(chosen), "games": int(pd.Series([g["game"] for g in chosen]).nunique()),
                "families": fams, "contact_share": round(fams.get("contact", 0) / max(len(chosen), 1), 3),
                "t5_hidden": sum(1 for g in chosen if g["hidden"]),
                "fit_err_cm_p50": round(100 * float(np.median([g["fit_err_m"] for g in chosen])), 1),
                "skipped_candidates": len(errors), "skip_reasons": sorted({e["error"] for e in errors})[:5],
                "mirrors": len(mirrors), "mirror_max_dev_m": max([m["mirror_dev_m"] for m in mirrors], default=0.0),
                "pools": pd.Series([g.get("pool") for g in chosen]).value_counts().to_dict()}
            print(split, manifest["splits"][split], flush=True)
    for f in sorted(a.out.rglob("*.jsonl")):
        manifest.setdefault("sha256", {})[str(f.relative_to(a.out))] = hashlib.sha256(f.read_bytes()).hexdigest()
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
