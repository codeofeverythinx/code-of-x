"""The tower hits the ground and breaks: every piece is a rigid body that falls, bounces and rolls.

Lengths are tower heights, seconds are video seconds since the landing. The tower lies along x,
y is up, z is sideways. Pieces keep the windows they had, so nothing jumps at the first crack.
"""
import numpy as np

STEP, LONG = 1 / 240, 2.6                # simulated finely, for this long
PULL = 0.50                             # gravity: a building this big comes down slowly
STILL = 0.12                            # this much of the foot stays where it is, under the last stone


def split(box, r):                      # cut the longest side, again and again
    size = box[:, 1] - box[:, 0]
    want = np.array([0.075, 0.055, 0.085]) * r.uniform(0.60, 1.90)
    a = int(np.argmax(size / want))
    if size[a] < want[a] * 1.35:
        return [box]
    c = box[a, 0] + size[a] * r.uniform(0.34, 0.66)
    left, right = box.copy(), box.copy()
    left[a, 1] = right[a, 0] = c
    return split(left, r) + split(right, r)


def pieces(shaft, thick):
    """→ list of (middle, half size, parts); a part is (box number, middle, half size, middle of its box)"""
    r = np.random.default_rng(29)
    solid = [np.array([[lo, hi], [(thick - d) / 2, (thick + d) / 2], [-w / 2, w / 2]]) for lo, hi, w, d, _ in shaft]
    cells = [np.array([[0, STILL], [0, thick], [-0.3, 0.3]])]
    for a, b in ((STILL, 0.62), (0.62, 0.94), (0.94, 1.10)):
        w = max(s[2, 1] for s in solid if s[0, 0] < b and s[0, 1] > a + 1e-9)
        cells += split(np.array([[a, b], [0, thick], [-w, w]]), r)
    out = []
    for c in cells:
        parts = []
        for j, s in enumerate(solid):
            lo, hi = np.maximum(c[:, 0], s[:, 0]), np.minimum(c[:, 1], s[:, 1])
            if (hi - lo > 1e-5).all():
                parts.append((j, (lo + hi) / 2, (hi - lo) / 2, s.mean(1)))
        if parts:
            lo = np.min([m - h for _, m, h, _ in parts], 0)
            hi = np.max([m + h for _, m, h, _ in parts], 0)
            out.append(((lo + hi) / 2, (hi - lo) / 2, parts))
    for _ in range(300):                # small rubble, hidden inside until it breaks loose
        x = r.uniform(STILL, 0.93)
        w = max(s[2, 1] for s in solid if s[0, 0] <= x <= s[0, 1])
        m = np.array([x, r.uniform(0.03, 0.09), r.uniform(-0.8, 0.8) * w])
        out.append((m, 0.0016 + 0.0085 * r.random(3) ** 2.5, None))
    return out


def turn(w):                            # rotation matrices of small turns
    a = np.linalg.norm(w, axis=1)[:, None, None] + 1e-12
    k = np.zeros((len(w), 3, 3))
    x, y, z = (w / a[:, 0]).T
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 0], k[:, 1, 2], k[:, 2, 0], k[:, 2, 1] = -z, y, z, -x, -y, x
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * (k @ k)


def simulate(P):
    r = np.random.default_rng(7)
    n = len(P)
    c, half = np.array([p[0] for p in P]), np.array([p[1] for p in P])
    small = np.array([p[2] is None for p in P])
    fixed = np.zeros(n, bool)
    fixed[0] = True
    x = c[:, 0]
    v = np.stack([0.05 * r.normal(size=n) + 0.09 * x,
                  (0.05 + 0.24 * x) * r.uniform(0.35, 1.35, n) * (0.5 + 0.9 * c[:, 1] / 0.12),
                  c[:, 2] * r.uniform(0.7, 2.2, n) + 0.05 * r.normal(size=n)], 1)
    w = r.normal(size=(n, 3)) * (0.35 + 1.0 * x)[:, None]
    v[small] = v[small] * 1.6 + r.normal(size=(small.sum(), 3)) * [0.10, 0.06, 0.13]
    w[small] *= 5
    v[fixed], w[fixed] = 0, 0
    start = 0.02 + 0.14 * r.random(n) + 0.05 * small
    inv = 3 / (np.stack([half[:, 1] ** 2 + half[:, 2] ** 2, half[:, 0] ** 2 + half[:, 2] ** 2, half[:, 0] ** 2 + half[:, 1] ** 2], 1))
    corner = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)], float)
    Q = np.tile(np.eye(3), (n, 1, 1))
    C, R, hits = [c.copy()], [Q.copy()], []
    for k in range(int(LONG / STEP)):
        on = (k * STEP >= start) & ~fixed
        v[on, 1] -= PULL * STEP
        low = np.zeros(n)
        for q in corner:                # every corner that is in the ground gets pushed out
            arm = np.einsum("nij,nj->ni", Q, q * half)
            y = c[:, 1] + arm[:, 1]
            low = np.minimum(low, y)
            u = v + np.cross(w, arm)
            hit = on & (y < 0) & (u[:, 1] < 0)
            if not hit.any():
                continue
            i = np.nonzero(hit)[0]
            up = np.array([0, 1.0, 0])
            I = lambda t: np.einsum("nij,nj->ni", Q[i], inv[i] * np.einsum("nji,nj->ni", Q[i], t))
            ra = np.cross(arm[i], up)
            j = -(1.0 + 0.28 * (u[i, 1] < -0.05)) * u[i, 1] / (1 + (ra * I(ra)).sum(1))
            slide = u[i] * [1, 0, 1]
            s = np.linalg.norm(slide, axis=1) + 1e-9
            d = -slide / s[:, None]
            rd = np.cross(arm[i], d)
            f = np.minimum(0.55 * j, s / (1 + (rd * I(rd)).sum(1)))
            v[i] += j[:, None] * up + f[:, None] * d
            w[i] += I(j[:, None] * ra + f[:, None] * rd)
            hits += [(k * STEP, float(half[m].prod() * 8), float(-u[m, 1]), m) for m in i if u[m, 1] < -0.06 and not small[m]]
        v[on] *= 1 - 0.25 * STEP
        w[on] *= 1 - 0.9 * STEP
        c[on] += v[on] * STEP
        c[:, 1] -= np.where(on, low, 0) * 0.35
        Q[on] = turn(w[on] * STEP) @ Q[on]
        if k % 40 == 0:                 # keep the matrices clean
            U, _, V = np.linalg.svd(Q)
            Q = U @ V
        if k % 4 == 3:
            C.append(c.copy()), R.append(Q.copy())
    return np.array(C), np.array(R), start, hits
