"""Inspect the CSAS 2026 curling data: codes, coordinate frame, precision, end-score check.

Usage: python -I csas_inspect.py <csas2026_dir> <out_dir>
Coordinates are hundredths of a foot (button (750, 800), back line y=200, hog line y=2900).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

UNIT_M = 0.3048 / 100          # one coordinate unit = 0.01 ft
R = 0.1455 / UNIT_M            # stone radius (max 914 mm circumference) in units
BUTTON = np.array([750.0, 800.0])
HOUSE = 600.0                  # 12-ft circle radius in units
TASKS = {-1: "missing", 0: "Draw", 1: "Front", 2: "Guard", 3: "Raise/Tap-back", 4: "Wick/Soft peel",
         5: "Freeze", 6: "Take-out", 7: "Hit and roll", 8: "Clearing", 9: "Double take-out",
         10: "Promotion take-out", 11: "Through", 13: "No statistics"}
KEY = ["CompetitionID", "SessionID", "GameID"]


def load(d):
    S = pd.read_csv(d / "Stones.csv")
    G = pd.read_csv(d / "Games.csv")
    S = S.merge(G[KEY + ["TeamID1", "TeamID2"]], on=KEY, how="left")
    S = S.sort_values(KEY + ["EndID", "ShotID"]).reset_index(drop=True)
    xy = np.stack([S[[f"stone_{i}_{a}" for i in range(1, 13)]].values for a in "xy"], -1).astype(float)
    return S, G, pd.read_csv(d / "Ends.csv"), xy


def in_play(p):
    return (p[..., 0] > 0) & (p[..., 0] < 4095)


def thrown_index(S, xy):
    """Index of the stone newly thrown on each row (-1 if not exactly one), plus previous-row positions."""
    end = S[KEY + ["EndID"]].astype(str).agg("-".join, axis=1).values
    first = np.r_[True, end[1:] != end[:-1]]
    prev = np.zeros_like(xy)
    prev[~first] = xy[np.where(~first)[0] - 1]
    new = (prev[..., 0] == 0) & (xy[..., 0] != 0)
    new[first, 0] = new[first, 6] = False          # pre-placed stones 1 and 7
    idx = np.where(new.sum(1) == 1, new.argmax(1), -1)
    return idx, prev, first, end


def end_score(p):
    """(team 1 points, team 2 points) from one end's final positions; teams = stones 1-6 / 7-12."""
    ok = in_play(p)
    dist = np.where(ok, np.linalg.norm(p - BUTTON, axis=1), np.inf)
    dist[dist > HOUSE + R] = np.inf
    d1, d2 = dist[:6], dist[6:]
    if np.isinf(d1.min()) and np.isinf(d2.min()):
        return 0, 0
    if d1.min() < d2.min():
        return int((d1 < d2.min()).sum()), 0
    return 0, int((d2 < d1.min()).sum())


def main(d, out):
    out.mkdir(parents=True, exist_ok=True)
    S, G, E, xy = load(d)
    idx, prev, first, end = thrown_index(S, xy)
    rep = {"rows": len(S), "ends": int(first.sum()), "games": len(G),
           "competitions": pd.read_csv(d / "Competition.csv").CompetitionName.tolist()}
    rep["task"] = {TASKS.get(k, str(k)): int(v) for k, v in S.Task.value_counts().sort_index().items()}
    rep["handle"] = {{0: "clockwise", 1: "counterclockwise"}.get(k, str(k)): int(v)
                     for k, v in S.Handle.value_counts().sort_index().items()}
    rep["points"] = {str(k): int(v) for k, v in S.Points.value_counts().sort_index().items()}
    rep["rows_not_one_new_stone"] = int((idx < 0).sum())
    blk_team1 = idx < 6
    rep["team_block_mismatch"] = int(((idx >= 0) & (blk_team1 != (S.TeamID == S.TeamID1).values)).sum())

    # Execution score by task (valid scores 0-4 only).
    v = S[S.Points.between(0, 4) & (S.Task >= 0)]
    rep["mean_points_by_task"] = {TASKS[t]: round(g.Points.mean(), 2) for t, g in v.groupby("Task")}
    rep["handle_by_task"] = {TASKS[t]: round(float((g.Handle == 0).mean()), 2)
                             for t, g in S[S.Handle >= 0].groupby("Task") if t >= 0}

    # Precision 1: displacement of stones in play before and after a shot, excluding the thrown stone.
    both = in_play(prev) & in_play(xy)
    rows = np.arange(len(S))
    both[rows[idx >= 0], idx[idx >= 0]] = False
    disp = np.linalg.norm(xy - prev, axis=-1)[both]
    rep["unthrown_stone_displacement_units"] = {
        "n": int(disp.size), "exact_zero_frac": round(float((disp == 0).mean()), 3),
        "nonzero_percentiles_p10_p50_p90": [round(float(x), 1) for x in np.percentile(disp[disp > 0], [10, 50, 90])],
        "frac_0_to_5": round(float(((disp > 0) & (disp <= 5)).mean()), 3),
        "frac_5_to_20": round(float(((disp > 5) & (disp <= 20)).mean()), 3)}

    # Precision 2: overlapping stones (centres closer than one diameter).
    p = np.where(in_play(xy)[..., None], xy, np.nan)
    dd = np.linalg.norm(p[:, :, None] - p[:, None], axis=-1)
    iu = np.triu_indices(12, 1)
    pair = dd[:, iu[0], iu[1]]
    pair = pair[~np.isnan(pair)]
    rep["stone_pairs"] = {"n": int(pair.size), "overlap_lt_2r": int((pair < 2 * R).sum()),
                          "overlap_lt_2r_minus_10": int((pair < 2 * R - 10).sum())}

    # Precision 3: recompute each end's score from final positions; compare with Ends.Result.
    last = np.r_[end[1:] != end[:-1], True]
    res = E.pivot_table(index=KEY + ["EndID"], columns="TeamID", values="Result", aggfunc="first")
    agree, n, wrong = 0, 0, []
    for r in np.where(last)[0]:
        k = tuple(S.loc[r, KEY + ["EndID"]])
        if k not in res.index:
            continue
        t1, t2 = S.loc[r, "TeamID1"], S.loc[r, "TeamID2"]
        off = (res.loc[k].get(t1), res.loc[k].get(t2))
        if any(pd.isna(o) for o in off):
            continue
        mine = end_score(xy[r])
        n += 1
        agree += mine == (int(off[0]), int(off[1]))
        if mine != (int(off[0]), int(off[1])):
            wrong.append((mine, (int(off[0]), int(off[1]))))
    rep["end_score_check"] = {"ends": n, "agree": agree, "agree_frac": round(agree / n, 3),
                              "examples_mine_vs_official": [list(map(list, w)) for w in wrong[:8]]}

    # Rest positions of thrown stones by task (for the figure and the draw selection).
    t = idx >= 0
    rest = xy[rows[t], idx[t]]
    S2 = S[t].assign(rest_x=rest[:, 0], rest_y=rest[:, 1], stone=idx[t])
    S2.to_csv(out / "thrown_stones.csv", index=False)
    (out / "summary.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(rep, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
