"""Domino chain, worked out as real physics.

Stone 1 is 5 mm tall and every next one is 1.5 times taller; number 29 is a tower
of 426 m. Each stone turns about its front bottom edge; the only forces are its
weight and the push of the stone behind it. Lengths are in units of stone 1.
"""

from pathlib import Path

import numpy as np

COUNT = 29
GROW = 1.5
FIRST = 0.005                           # metres
THICK, WIDE, GAP = 0.12, 0.52, 0.65     # of a stone's own height
BEND = np.radians(5.0)                  # the row curves a little at every stone
HEIGHT = GROW ** np.arange(COUNT)
CACHE = Path(__file__).parent / "cikti" / "domino_physics.npz"


# ── the row on the ground, as complex numbers ──
def _row():
    q, a, qs, angles = 0j, 0.0, [], []
    for n in range(COUNT):
        qs.append(q)                    # the edge stone n turns about
        angles.append(a)
        q = q + GAP * HEIGHT[n] * np.exp(1j * (a + BEND / 2))
        a += BEND
        if n + 1 < COUNT:
            q = q + THICK * HEIGHT[n + 1] * np.exp(1j * a)
    return np.array(qs), np.array(angles)


EDGE, ANGLE = _row()
_m = GROW * np.exp(1j * BEND)           # the row is a spiral: one step = one turn and stretch
_o = (EDGE[1] - _m * EDGE[0]) / (1 - _m)


def path(i):                            # the same spiral between the stones; i may be 4.5
    return _o + (EDGE[0] - _o) * np.exp(np.asarray(i) * np.log(_m))


# ── physics ──
def simulate(COUNT=COUNT, dt=0.0025, limit=6000):
    h = HEIGHT[:COUNT]
    t, g = THICK * h, GAP * h - 0.012 * h
    m = h ** 3
    inertia = m * (h ** 2 + t ** 2) / 3
    r, lean = np.hypot(h, t) / 2, np.arctan2(t, h)
    k = 2500 * m[:-1] / h[:-1]
    c = 1.2 * np.sqrt(k * m[:-1])
    a, w = np.zeros(COUNT), np.zeros(COUNT)
    a[0] = lean[0] * 1.02               # the first one has just lost its balance
    x0 = np.concatenate([[0], np.cumsum(g[:-1] + t[1:])])
    now, times, poses = 0.0, [], []
    hit = np.full(COUNT, np.nan)
    hit[0] = 0
    nxt = 0.0
    while True:
        if now >= nxt:
            times.append(now)
            poses.append(a.copy())
            nxt = max(now * 1.0025, now + 0.01)
        s, co = np.sin(a), np.cos(a)
        torque = m * r * np.sin(a - lean)
        torque = np.where((a <= 0) & (torque < 0), 0, torque)
        cx, cy = x0[:-1] + h[:-1] * s[:-1], h[:-1] * co[:-1]
        bx, by = x0[1:] - t[1:] * co[1:], t[1:] * s[1:]
        nx, ny = co[1:], -s[1:]
        d = (cx - bx) * nx + (cy - by) * ny
        ry, rx = cy, cx - x0[1:]
        arm_n = h[:-1] * (co[:-1] * nx - s[:-1] * ny)       # how fast each side closes the contact
        arm_m = ry * nx - rx * ny
        rate = arm_n * w[:-1] - arm_m * w[1:]
        f = np.where(d > 0, np.maximum(k * d + c * rate, 0), 0)
        new = np.isnan(hit[1:]) & (d > 0)
        hit[1:][new] = now
        torque[:-1] -= f * arm_n
        torque[1:] += f * arm_m
        w = w + dt * torque / inertia
        a = a + dt * w
        low, flat = a < 0, a > np.pi / 2
        a, w = np.clip(a, 0, np.pi / 2), np.where((low & (w < 0)) | (flat & (w > 0)), 0, w)
        now += dt
        if a[-1] >= np.pi / 2 - 1e-6:
            times.append(now)
            poses.append(a.copy())
            break
        assert now < limit, "the row stopped"
    return np.array(times), np.array(poses), hit, now


def load():
    if not CACHE.exists():
        times, poses, hit, end = simulate()
        np.savez(CACHE, times=times, poses=poses, hit=hit, end=end)
    z = np.load(CACHE)
    return z["times"], z["poses"], z["hit"], float(z["end"])


if __name__ == "__main__":
    import time
    CACHE.unlink(missing_ok=True)
    a = time.time()
    times, poses, hit, end = load()
    print(f"{time.time() - a:.0f} s, {len(times)} poses")
    print("hit", np.round(hit, 1))
    print("steps", np.round(hit[1:] / hit[:-1], 3)[1:])
    print("end", round(end, 1), "final", np.round(np.degrees(poses[-1]), 1))
    print("real seconds", end * np.sqrt(FIRST / 9.81))
    print("last height", HEIGHT[-1] * FIRST, "m")
