"""Do recorded single-contact shots fit FCV1 collisions, and does a lower restitution or no
stone-stone friction fit better?

Events: exactly one stone besides the thrown one changed (moved or knocked out); first throws of
an end are skipped. Sample (seed 42): take-outs and hit-and-rolls whose target left play while the
shooter stayed, raises/tap-backs whose target moved >= 30 cm, and draws that nudged a stone >= 10 cm.
For each event and physics variant, fit (speed, angle) with the recorded handle to all recorded
positions after the shot, then report the remaining error.

Usage: python -I collision_check.py <csas2026_dir> <out_dir> ['{"name": [curl, e, mu], ...}']
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csas_inspect as C  # noqa: E402
import curlsim as cs      # noqa: E402

SEED = 42
VARIANTS = {"FCV1 (e=1, mu=0.2)": (1.0, 1.0, 0.2), "e=0.9": (1.0, 0.9, 0.2), "e=0.8": (1.0, 0.8, 0.2),
            "e=0.7": (1.0, 0.7, 0.2), "mu=0": (1.0, 1.0, 0.0), "e=0.8, mu=0": (1.0, 0.8, 0.0)}  # curl, e, mu
SAMPLE = {"take-out / hit-and-roll, target out": 300, "raise / tap-back, both stay": 200,
          "draw nudging a stone": 100}


def events(S, xy):
    idx, prev, first, _ = C.thrown_index(S, xy)
    out = []
    for r in np.where((idx >= 0) & ~first & S.Handle.isin([0, 1]).values)[0]:
        i = idx[r]
        ch = [j for j in range(12) if j != i and not np.array_equal(prev[r, j], xy[r, j])]
        if len(ch) != 1 or not C.in_play(prev[r, ch[0]]) or not C.in_play(xy[r, i]):
            continue
        j, task = ch[0], S.Task[r]
        moved = np.linalg.norm(xy[r, j] - prev[r, j]) * C.UNIT_M if C.in_play(xy[r, j]) else np.inf
        if task in (6, 7) and np.isinf(moved):
            kind = "take-out / hit-and-roll, target out"
        elif task == 3 and 0.30 <= moved < np.inf:
            kind = "raise / tap-back, both stay"
        elif task == 0 and 0.10 <= moved < np.inf:
            kind = "draw nudging a stone"
        else:
            continue
        live = [k for k in range(12) if k != i and C.in_play(prev[r, k])]
        out.append(dict(row=r, kind=kind, task=int(task), venue=int(S.CompetitionID[r]),
                        turn=int(S.Handle[r]), points=int(S.Points[r]), target=live.index(j) + 1,
                        start=cs.from_csas(prev[r, live]).tolist(),
                        after=cs.from_csas(xy[r, [i] + live]).tolist()))
    return pd.DataFrame(out)


def relax(p, gap=2 * cs.R + 1e-3):
    """Push apart stones drawn closer than one diameter (the diagrams draw touching stones too close)."""
    p = np.asarray(p, float).reshape(-1, 2).copy()
    if len(p) < 2:
        return p
    for _ in range(50):
        d = p[:, None] - p[None]
        dist = np.linalg.norm(d, axis=-1) + np.eye(len(p)) * 9
        if dist.min() >= gap - 1e-6:
            break
        i, j = np.unravel_index(dist.argmin(), dist.shape)
        u = d[i, j] / dist[i, j]
        p[i] += u * (gap - dist[i, j]) / 2
        p[j] -= u * (gap - dist[i, j]) / 2
    return p


def loss(final, rec):
    """Squared position error (m^2) plus penalties when the in/out-of-play status differs."""
    fi, ri = np.isfinite(final[:, 0]), np.isfinite(rec[:, 0])
    total = float(np.sum((final[fi & ri] - rec[fi & ri]) ** 2)) + 1.0 * np.sum(ri & ~fi)
    stay = fi & ~ri
    if stay.any():
        p = final[stay]
        room = np.minimum(cs.HALF_W - cs.R - np.abs(p[:, 0]), cs.BACK_Y + cs.R - p[:, 1])
        total += float(np.sum(np.clip(room, 0, None) ** 2)) + 0.01 * stay.sum()
    return total


def fit(ev, prm, starts):
    stones = np.r_[[[0.0, 0.0]], relax(np.asarray(ev["start"]))]
    rec, w = np.asarray(ev["after"]), cs.spin(ev["turn"])

    def f(x):
        return loss(cs.simulate(stones, x[0], x[1], w, prm)[0], rec)

    best = None
    for x0 in starts:
        simplex = [x0, x0 + [0.02, 0], x0 + [0, 0.0015]]
        res = minimize(f, x0, method="Nelder-Mead",
                       options={"initial_simplex": simplex, "xatol": 1e-5, "fatol": 1e-9, "maxfev": 80})
        if best is None or res.fun < best.fun:
            best = res
    final = cs.simulate(stones, best.x[0], best.x[1], w, prm)[0]
    both = np.isfinite(final[:, 0]) & np.isfinite(rec[:, 0])
    err = np.linalg.norm(final - rec, axis=1)
    return {"loss": best.fun, "status_ok": bool(np.all(np.isfinite(final[:, 0]) == np.isfinite(rec[:, 0]))),
            "max_err_m": float(np.nanmax(err[both])) if both.any() else 0.0,
            "shooter_err_m": float(err[0]), "target_err_m": float(err[ev["target"]]),
            "v0": float(best.x[0]), "angle": float(best.x[1])}


def grid_starts(ev, prm, keep=3):
    """Coarse search over speed and impact offset at the target, aiming via rotation invariance."""
    stones = np.r_[[[0.0, 0.0]], relax(np.asarray(ev["start"]))]
    rec, w = np.asarray(ev["after"]), cs.spin(ev["turn"])
    tgt = stones[ev["target"]]
    r = np.hypot(*tgt)
    v_draw = cs.draw_shot(tgt, w, prm)[0]
    cands = []
    for dv in (-0.005, 0.01, 0.03, 0.06, 0.1, 0.18, 0.3, 0.45, 0.65, 0.9, 1.2):
        v0 = v_draw + dv
        path = cs.simulate(np.zeros((1, 2)), v0, np.pi / 2, w, prm, bounds=(0, 0), every=10, cap=20000)[2][:, 0]
        reach = np.hypot(path[:, 0], path[:, 1])
        k = np.searchsorted(reach, r)
        if k == 0 or k >= len(reach):
            continue
        p = path[k - 1] + (path[k] - path[k - 1]) * (r - reach[k - 1]) / (reach[k] - reach[k - 1])
        centre = np.pi / 2 + np.arctan2(tgt[1], tgt[0]) - np.arctan2(p[1], p[0])
        for b in np.linspace(-0.27, 0.27, 13):
            a = centre + b / r
            cands.append((loss(cs.simulate(stones, v0, a, w, prm)[0], rec), v0, a))
    cands.sort()
    return [np.array(c[1:]) for c in cands[:keep]]


def run(ev):
    """Fit every variant; a new curl value gets its own grid search, then later variants with that
    curl also start from the first fit."""
    out, starts = {"row": ev["row"]}, {}
    for name, (curl, e, mu) in VARIANTS.items():
        prm = (1.0, curl, e, mu)
        if curl not in starts:
            starts[curl] = grid_starts(ev, prm)
            res = fit(ev, prm, starts[curl])
            starts[curl] = [np.array([res["v0"], res["angle"]])] + starts[curl][:2]
        else:
            res = fit(ev, prm, starts[curl])
        out.update({f"{name}|{k}": v for k, v in res.items()})
    return out


def _set_variants(v):
    global VARIANTS
    VARIANTS = v


def main(d, out, variants=None):
    global VARIANTS
    VARIANTS = variants or VARIANTS
    out.mkdir(parents=True, exist_ok=True)
    S, _, _, xy = C.load(d)
    E = events(S, xy)
    rng = np.random.default_rng(SEED)
    pick = np.concatenate([rng.choice(g.index, min(SAMPLE[k], len(g)), replace=False)
                           for k, g in E.groupby("kind")])
    with Pool(32, initializer=_set_variants, initargs=(VARIANTS,)) as pool:
        R = pd.DataFrame(pool.map(run, E.loc[pick].to_dict("records"), chunksize=2))
    R = E.loc[pick, ["row", "kind", "task", "venue", "turn", "points"]].merge(R, on="row")
    R.to_csv(out / "collision_fits.csv", index=False)
    summ = {"events_available": E.kind.value_counts().to_dict()}
    for kind, g in R.groupby("kind"):
        summ[kind] = {}
        for name in VARIANTS:
            ok = g[f"{name}|status_ok"] & (g[f"{name}|max_err_m"] <= cs.R)
            summ[kind][name] = {
                "n": len(g), "status_ok": round(float(g[f"{name}|status_ok"].mean()), 3),
                "within_1r": round(float(ok.mean()), 3),
                "max_err_cm_p50_p90": [round(100 * float(v), 1) for v in g[f"{name}|max_err_m"].quantile([.5, .9])],
                "target_err_cm_p50": round(100 * float(g[f"{name}|target_err_m"].median()), 1),
                "shooter_err_cm_p50": round(100 * float(g[f"{name}|shooter_err_m"].median()), 1)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3]) if len(sys.argv) > 3 else None)
