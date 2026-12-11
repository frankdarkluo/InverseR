"""Curling sheet geometry and the parameterised FCV1 engine (bin/libfcv1p.so).

Engine frame: metres, hack at the origin, +y toward the far house, tee at (0, TEE_Y).
CSAS frame: hundredths of a foot, button (750, 800), y grows toward the hog line.
Bench frame: metres, button at (0, 0), y grows toward the back line (engine y - TEE_Y).
"""
import ctypes
from pathlib import Path

import numpy as np

R = 0.145                      # stone radius (m)
TEE_Y, HOG_Y, BACK_Y = 38.405, 32.004, 40.234
HALF_W = 2.286                 # CSAS diagrams are 15 ft wide
UNIT_M = 0.3048 / 100          # CSAS unit
FCV1 = (1.0, 1.0, 1.0, 0.2)    # fric, curl, restitution, stone friction
SPIN = np.pi / 2               # FCV1 shot angular velocity, ccw positive

_lib = ctypes.CDLL(str(Path(__file__).resolve().parents[1] / "bin" / "libfcv1p.so"))
_P = ctypes.POINTER(ctypes.c_double)
_lib.fcv1p_sim.restype = ctypes.c_long
_lib.fcv1p_sim.argtypes = [ctypes.c_int, _P, _P, _P, _P, _P, ctypes.c_int, ctypes.c_int, _P,
                           ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), _P]


def _ptr(a):
    return a.ctypes.data_as(_P)


def spin(turn):
    """Angular velocity for 'cw' / 'ccw' (CSAS Handle 0 / 1)."""
    return -SPIN if turn in ("cw", 0) else SPIN


def from_csas(xy):
    """CSAS coordinates (..., 2) to the engine frame; stones not in play become NaN."""
    xy = np.asarray(xy, float)
    out = np.stack([(xy[..., 0] - 750.0) * UNIT_M, TEE_Y - (xy[..., 1] - 800.0) * UNIT_M], -1)
    out[(xy[..., 0] <= 0) | (xy[..., 0] >= 4095)] = np.nan
    return out


def simulate(stones, v0, angle, w, prm=FCV1, bounds=(HALF_W, BACK_Y), every=0, cap=0):
    """Throw stone 0 of stones (n, 2) with speed v0 at angle (rad from +x) and spin w.

    Returns (final positions (n, 2) with NaN for stones out of play, contact steps,
    sampled path (T, n, 2) or None, index of the first stone touched by stone 0 or -1,
    stone 0's centre at that contact (engine frame) or None).
    A thrown stone that stops short of the far hog line without touching a stone is removed,
    as in the rules.
    """
    xy = np.ascontiguousarray(stones, dtype=float).reshape(-1, 2)
    out = np.empty_like(xy)
    path = np.empty((cap, len(xy), 2)) if every > 0 else None
    n, first, at = ctypes.c_int(0), ctypes.c_int(-1), np.zeros(2)
    contacts = _lib.fcv1p_sim(len(xy), _ptr(xy), _ptr(np.array([v0, angle, w], float)),
                              _ptr(np.array(prm, float)), _ptr(np.array(bounds, float)), _ptr(out),
                              every, cap, None if path is None else _ptr(path), ctypes.byref(n),
                              ctypes.byref(first), _ptr(at))
    if contacts == 0 and out[0, 1] < HOG_Y + R:
        out[0] = np.nan
    return out, contacts, None if path is None else path[: n.value], first.value, (at if first.value > 0 else None)


def draw_shot(target, w, prm=FCV1):
    """(v0, angle) that stops a lone stone at target (engine frame). Free motion is rotation
    invariant, so only the speed needs a 1-D search."""
    r = float(np.hypot(*target))

    def end(v):
        return simulate(np.zeros((1, 2)), v, np.pi / 2, w, prm, bounds=(0, 0))[0][0]

    v1 = np.sqrt(2 * 0.0745 * prm[0] * r)
    v2 = v1 * 1.01
    f1, f2 = np.hypot(*end(v1)) - r, np.hypot(*end(v2)) - r
    for _ in range(30):
        if abs(f2) < 2e-4 or f2 == f1:
            break
        v1, f1, v2 = v2, f2, v2 - f2 * (v2 - v1) / (f2 - f1)
        f2 = np.hypot(*end(v2)) - r
    e = end(v2)
    return v2, np.pi / 2 + np.arctan2(target[1], target[0]) - np.arctan2(e[1], e[0])
