"""Refit the constants of the teacher's hit closed form (build_curling_sft.first_guess) on standard FCV1 ice.

1. Free deliveries (cw, v0 2.05-4.0 m/s): along the path, from the speed v at distance r from the hack,
   - delivery speed: u = r + a v^2 + b v + c v^0.2, v0^2 = d u + e u^2 + g;
   - heading minus the hack->stone chord (deg, curl side +): 1, v0 - 2.5, r - 38, v^0.2, v;
   - curl drift off the initial line (m): 1, v0 - 2.5, (v0 - 2.5)^2, r - 38, (v0 - 2.5)(r - 38), v, v^2, v^1.2, v^0.2.
2. Reference hits (train SFT pool, contact scenes): stone-stone friction deflects the struck stone off the line
   of centres, tan(dev) = clip(p tan(cut) + q spin / vi, +-m); its own curl bends its chord by c sqrt(D) sign(dev);
   its start speed from its travel, V = sqrt(a D + b D^c).

Usage: python -I fit_hit_forms.py <bench_dir> [hits]   (prints the constants; first_guess holds them rounded)
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_score as B   # noqa: E402
import curlsim as cs      # noqa: E402

TEE = cs.TEE_Y


def ang(a, b):
    return np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))


def free_paths():
    rows = []
    for v0 in np.arange(2.05, 4.01, 0.05):
        p = cs.simulate(np.zeros((1, 2)), v0, np.pi / 2, cs.spin("cw"), cs.FCV1, bounds=(0, 0), every=10, cap=100000)[2][:, 0]
        vel = np.gradient(p, 0.01, axis=0)
        r, v = np.hypot(*p.T), np.hypot(*vel.T)
        head = np.degrees(np.arctan2(vel[:, 0], vel[:, 1]) - np.arctan2(p[:, 0], p[:, 1]))
        m = (r > 32) & (r < 41.5) & (v > 0.05)
        rows.append(np.c_[np.full(m.sum(), v0), r[m], v[m], p[m, 0], head[m]])
    return np.concatenate(rows).T


def hit(label):
    """Reference delivery's contact: impact speed and heading, line of centres, struck stone's start and rest."""
    a = label["action"]
    start = np.array([[0.0, 0.0]] + [[st["xy_m"][0], st["xy_m"][1] + TEE] for st in label["initial"]])
    final, _, path, first, at = cs.simulate(start, a["speed_mps"], a["angle_rad"], cs.spin(a["turn"]), B.physics(label),
                                            every=1, cap=400000)
    if first <= 0:
        return None
    k = first
    moved = np.isfinite(path[:, k, 0]) & (np.linalg.norm(np.nan_to_num(path[:, k]) - start[k], axis=1) > 1e-4)
    jc = int(np.argmax(moved))
    if jc < 30 or jc + 40 >= len(path) or not np.isfinite(path[jc + 21, k, 0]):
        return None
    d, u = path[jc - 2, 0] - path[jc - 12, 0], path[jc + 21, k] - path[jc + 11, k]
    others = [j for j in range(1, len(start)) if j != k]
    clean = all(np.isfinite(final[j, 0]) and np.hypot(*(final[j] - start[j])) < 1e-4 for j in others)
    return (1 if a["turn"] == "cw" else -1, np.hypot(*d) / 0.01, *(d / np.hypot(*d)), *(start[k] - at) / np.hypot(*(start[k] - at)),
            np.hypot(*u) / 0.01, *(u / np.hypot(*u)), *start[k], *final[k], clean)


def main(bench, count):
    v0, r, v, X, head = free_paths()
    p = least_squares(lambda p: np.sqrt(np.maximum(p[3] * (r + p[0] * v ** 2 + p[1] * v + p[2] * v ** 0.2)
                                                   + p[4] * (r + p[0] * v ** 2 + p[1] * v + p[2] * v ** 0.2) ** 2 + p[5], 1e-6)) / v0 - 1,
                      [8.14, -6.27, 0.0, 0.1236, 0.0, 0.0]).x
    print("delivery speed (a, b, c, d, e, g):", np.round(p, 6).tolist())
    a, b = v0 - 2.5, r - 38
    print("heading offset coef:", np.round(np.linalg.lstsq(np.c_[np.ones_like(a), a, b, v ** 0.2, v], head, rcond=None)[0], 4).tolist())
    print("curl drift coef:", np.round(np.linalg.lstsq(np.c_[np.ones_like(a), a, a * a, b, a * b, v, v * v, v ** 1.2, v ** 0.2], X,
                                                       rcond=None)[0], 5).tolist())
    labels = [json.loads(x) for x in (Path(bench) / "train/private/labels.jsonl").read_text().splitlines()]
    labs = [lab for lab in labels if lab["pool"] == "sft" and lab["family"] == "contact"]
    labs = [labs[i] for i in np.random.default_rng(1).permutation(len(labs))[:count]]
    with Pool(24) as pool:
        h = np.array([x for x in pool.map(hit, labs, chunksize=4) if x is not None], float)
    s, vi, d, n, V, u, S, T, clean = h[:, 0], h[:, 1], h[:, 2:4], h[:, 4:6], h[:, 6], h[:, 7:9], h[:, 9:11], h[:, 11:13], h[:, 13] > 0
    th, dev = ang(d, n), ang(n, u)
    ok = (np.abs(th) < 85) & np.isfinite(dev) & (vi > 0.02)
    q = least_squares(lambda q: np.degrees(np.arctan(np.clip(q[0] * np.tan(np.radians(th[ok])) - q[1] * s[ok] / vi[ok], -q[2], q[2])))
                      - dev[ok], [-1 / 6, 0.03, 0.2]).x
    print(f"deflection: tan(dev) = clip({q[0]:.4f} tan(cut) - {q[1]:.4f} s/vi, +-{q[2]:.4f})  (s = +1 for cw)")
    inp = np.isfinite(T[:, 0]) & clean & ok
    D = np.hypot(*(T - S).T)
    bend = np.linalg.lstsq(np.c_[np.sqrt(D[inp]) * np.sign(dev[inp])], ang(u[inp], (T - S)[inp] / D[inp, None]), rcond=None)[0][0]
    print(f"struck stone's chord = start direction {bend:+.4f} sqrt(D) sign(dev) deg")
    w = least_squares(lambda w: np.sqrt(w[0] * D[inp] + w[1] * D[inp] ** w[2]) / V[inp] - 1, [0.1, 0.1, 0.6]).x
    print("struck speed from travel V = sqrt(a D + b D^c):", np.round(w, 4).tolist(), f"({inp.sum()} clean in-play hits)")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3000)
