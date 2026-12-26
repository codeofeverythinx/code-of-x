"""The child's body as one distance field, carved like clay, at any age.

Every part is an ellipsoid or a tapered rod, melted into the rest with a
softness k (or cut away). The field is negative inside the skin, zero on
it, positive outside. x points where the face looks, y up, z to the side;
z < 0 is the near side.
"""

import numpy as np


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def lerp(a, b, g):
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * g


def scaled(field, p, c, k):             # a field drawn k times its size around c
    return field(c + (p - c) / k) * k


def ellipsoid(p, c, r):                 # p: (n, 3) in the part's own frame
    q = (p - c) / r
    k0 = np.linalg.norm(q, axis=1)
    k1 = np.linalg.norm(q / r, axis=1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def rod(p, a, b, ra, rb):               # a rod from a to b, radius ra -> rb
    a, b = np.asarray(a, float), np.asarray(b, float)
    ba = b - a
    h = np.clip(((p - a) @ ba) / (ba @ ba + 1e-12), 0, 1)
    return np.linalg.norm(p - a - h[:, None] * ba, axis=1) - (ra + (rb - ra) * h)


def melt(a, b, k):                      # soft union
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def carve(a, b, k):                     # soft cut: remove b from a
    return -melt(-a, b, k)


def oriented(p, c, axes, r):            # an ellipsoid lying along three axes
    return ellipsoid((p - c) @ np.asarray(axes, float).T, 0.0, np.asarray(r, float))


def tube(p, pts, r):                    # a bent tube through the points
    r = np.broadcast_to(np.asarray(r, float), (len(pts),))
    d = np.full(len(p), np.inf)
    for i in range(len(pts) - 1):
        d = np.minimum(d, rod(p, pts[i], pts[i + 1], r[i], r[i + 1]))
    return d


def patch(d, p, c, reach, work):        # small details: only worked out near c
    m = np.linalg.norm(p - np.asarray(c, float), axis=1) < reach
    if m.any():
        d = d.copy()
        d[m] = work(d[m], p[m])
    return d


# ── the head, in its own frame: x ahead, y up, z across ──
def head(q, eyes=0.0, g=1.0):
    fat = 0.55 + 0.45 * g                   # the cheeks fill out last
    young = 1 - g                           # the young brow bulges over a small face
    d = ellipsoid(q, (-0.04, 0.10 + 0.015 * young, 0), (0.55, 0.47 + 0.02 * young, 0.44))
    d = melt(d, ellipsoid(q, (-0.20, 0.00, 0), (0.40, 0.40, 0.37)), 0.12)   # back
    d = melt(d, ellipsoid(q, (0.22, 0.18 + 0.01 * young, 0),
                          (0.30 + 0.02 * young, 0.30 + 0.02 * young, 0.38)), 0.10)   # brow
    d = melt(d, ellipsoid(q, (0.24 - 0.04 * young, -0.24, 0),
                          (0.26, 0.22 - 0.03 * young, 0.30)), 0.12)                  # midface
    d = melt(d, ellipsoid(q, (0.27 - 0.06 * young, -0.44 + 0.05 * young, 0),
                          np.array([0.15, 0.11, 0.17]) * (0.7 + 0.3 * g)), 0.07)     # jaw
    for s in (-1, 1):
        d = melt(d, ellipsoid(q, (0.27 - 0.05 * young, -0.26, 0.19 * s),
                              np.array([0.17, 0.15, 0.13]) * fat), 0.07)            # cheek
        d = melt(d, ellipsoid(q, (0.08, -0.34, 0.22 * s),
                              np.array([0.20, 0.12, 0.12]) * fat), 0.08)            # jawline
    d = melt(d, ellipsoid(q, (0.36 - 0.07 * young, -0.45 + 0.05 * young, 0),
                          np.array([0.07, 0.06, 0.09]) * (0.6 + 0.4 * g)), 0.04)    # chin
    # the nose: a low bridge, a round tip, two soft wings; flat and broad when young
    k, root = 0.6 + 0.4 * g, np.array([0.40, -0.13, 0])
    d = melt(d, scaled(nose, q, root, k), 0.04)
    for s in (-1, 1):                       # the nostrils
        d = carve(d, ellipsoid(q, root + (np.array([0.455, -0.255, 0.025 * s]) - root) * k,
                               np.full(3, 0.012 * k)), 0.006 * k)
    # the lips and the line between them
    d = lips(d, q, g)
    for s in (-1, 1):
        d = patch(d, q, (0.38, -0.06, 0.165 * s), 0.16, lambda d, q: eye(d, q, 0.165 * s, eyes))
        # the ears start low and small and climb as the head grows
        o = np.array([-0.07 + 0.04 * young, -0.12 - 0.13 * young, (0.395 - 0.06 * young) * s])
        kk, root = 0.55 + 0.45 * g, np.array([-0.07, -0.12, 0.395 * s])
        d = patch(d, q, o, 0.17, lambda d, q: melt(d, ear(root + (q - o) / kk, s) * kk, 0.012))
    return d


def lips(d, q, g):
    k = 0.6 + 0.4 * g
    m = np.array([0.43, -0.34, 0.0]) - [0.05 * (1 - g), 0, 0]

    def at(x, y, z):                    # a point of the grown lips, moved onto this face
        return m + (np.array([x, y, z]) - [0.43, -0.34, 0.0]) * k

    r = np.array([1.0, 1.0, 1.0]) * k
    d = melt(d, ellipsoid(q, at(0.43, -0.31, 0), np.array([0.05, 0.035, 0.10]) * r), 0.025 * k)
    d = melt(d, ellipsoid(q, at(0.405, -0.37, 0), np.array([0.05, 0.03, 0.08]) * r), 0.025 * k)
    return carve(d, ellipsoid(q, at(0.445, -0.34, 0), np.array([0.05, 0.005, 0.085]) * r), 0.008)


def nose(q):
    d = rod(q, (0.405, -0.06, 0), (0.47, -0.20, 0), 0.03, 0.05)
    d = melt(d, ellipsoid(q, (0.475, -0.215, 0), (0.05, 0.05, 0.05)), 0.02)
    for s in (-1, 1):
        d = melt(d, ellipsoid(q, (0.43, -0.235, 0.045 * s), (0.038, 0.038, 0.038)), 0.02)
    return d


LID = (0.355, -0.045, 0.085, 0.06, 0.09)   # the round upper lid: centre x, y; radii
BALL = (0.350, -0.074, 0.065)               # the eyeball under it: centre x, y; radius


def slit(q, z0, eyes):
    """The opening between the lids: the upper lid lifts more than the lower
    one drops. How far outside it a point is, and where it sits across it."""
    dz = q[:, 2] - z0
    line = -0.074 + 3.6 * dz ** 2
    prof = np.sqrt(np.clip(1 - (dz / 0.075) ** 2, 0, 1))
    up, down = 0.003 + 0.036 * eyes * prof, 0.003 + 0.012 * eyes * prof
    across = q[:, 1] - line
    out = np.maximum.reduce([across - up, -down - across,
                             on_lid(line, dz) - 0.009 - 0.026 * eyes - q[:, 0],
                             np.abs(dz) - 0.075])
    return out, dz, across


def on_lid(y, dz):                      # how far ahead the lid is at height y
    x0, y0, rx, ry, rz = LID
    return x0 + rx * np.sqrt(np.clip(1 - (dz / rz) ** 2 - ((y - y0) / ry) ** 2, 0, 1))


def eye(d, q, z0, eyes):
    """A closed eye: a round upper lid, a soft lower lid
    and the lid line, which curves down in the middle like a calm smile."""
    x0, y0, rx, ry, rz = LID
    d = melt(d, ellipsoid(q, (x0, y0, z0), (rx, ry, rz)), 0.05)
    d = melt(d, ellipsoid(q, (0.385, -0.095, z0), (0.05, 0.022, 0.065)), 0.02)
    d = carve(d, slit(q, z0, eyes)[0], 0.004)
    bx, by, br = BALL                   # the round eye shows in the opening
    ball = np.linalg.norm(q - [bx, by, z0], axis=1) - br
    return np.minimum(d, ball)


def ear(q, s):
    """A small human ear: the rolled rim, the inner ridge, the deep bowl,
    the little flap in front of it and the soft lobe. It lies on the skull
    and its back edge stands out from it."""
    o = np.array([-0.07, -0.12, 0.395 * s])          # where it meets the skull
    w = unit([0.0, -0.32, 0.95 * s])                  # out of the skull
    v = unit(np.cross(w, [1.0, 0, 0]) * s)            # up along the skull
    v = v if v[1] > 0 else -v
    u = np.cross(v, w) * s                            # toward the face
    u = u if u[0] > 0 else -u
    lean = np.radians(15)                             # ears lean back a little
    u, v = u * np.cos(lean) + v * np.sin(lean), v * np.cos(lean) - u * np.sin(lean)
    L = (q - o) @ np.stack([u, v, w], 1)              # the ear's own frame

    def at(t, ru, rv, lift):
        a, b = ru * np.cos(t), rv * np.sin(t)
        return a, b, lift + 0.022 * max(0.0, -a / ru)      # the back stands out

    def P(*xyz):
        return np.array(xyz, float)

    e = ellipsoid(L, P(-0.005, 0, 0.012), (0.058, 0.098, 0.022))           # the flat shell
    rim = [P(*at(t, 0.058, 0.098, 0.022)) for t in np.radians(np.linspace(70, 262, 16))]
    e = melt(e, tube(L, rim, np.linspace(0.010, 0.0135, 16)), 0.008)     # helix
    ridge = [P(*at(t, 0.03, 0.058, 0.024)) for t in np.radians(np.linspace(80, 235, 10))]
    e = melt(e, tube(L, ridge, 0.008), 0.008)                             # antihelix
    e = melt(e, tube(L, [P(-0.004, 0.04, 0.028), P(0.02, 0.07, 0.022)], 0.006), 0.006)
    e = carve(e, ellipsoid(L, P(0.012, -0.022, 0.038), (0.024, 0.03, 0.022)), 0.008)  # bowl
    e = melt(e, ellipsoid(L, P(0.05, -0.028, 0.018), (0.012, 0.016, 0.011)), 0.006)   # tragus
    e = melt(e, ellipsoid(L, P(0.002, -0.098, 0.02), (0.026, 0.028, 0.013)), 0.01)    # lobe
    return e


def head_frame(g=1.0):
    """Where the head sits and how far it bows: the embryo's chin is on its chest."""
    tilt = np.radians(-22 - 12 * (1 - g))
    at = lerp((0.18, 0.72, 0.0), (0.14, 0.80, 0.0), g)
    F = np.array([np.cos(tilt), np.sin(tilt), 0.0])
    U = np.array([-np.sin(tilt), np.cos(tilt), 0.0])
    return at, np.stack([F, U, [0.0, 0.0, 1.0]])


def to_head(p, g=1.0):                  # world -> the head's own frame
    at, R = head_frame(g)
    return (p - at) @ R.T


def from_head(q, g=1.0):
    at, R = head_frame(g)
    return at + np.asarray(q) @ R


MOUTH = from_head([0.44, -0.34, 0.0])


def bend(d, n, angle):                  # d turned toward -n by angle
    return d * np.cos(angle) - n * np.sin(angle)


def finger(p, base, d, n, lengths, radii, bends):
    """A finger of three joints, each bending a little further."""
    pts, ang = [base], 0.0
    for L, b in zip(lengths, bends):
        ang += b
        pts.append(pts[-1] + bend(d, n, ang) * L)
    return tube(p, pts, radii)


def hand(p, W, E, side, fist=1.0, thumb_to=None, reach=1.0, thumb_w=1.0):
    """A small hand: wrist, palm, four curled fingers and a thumb."""
    a = unit(W - E)
    n = unit(np.cross(a, [0, 0, 1.0]))      # the fingers curl toward -n
    o = np.cross(n, a) * side               # toward the thumb
    h = rod(p, W - a * 0.05, W + a * 0.03, 0.072, 0.06)                     # wrist
    h = melt(h, oriented(p, W + a * 0.075, [a, o, n], (0.075, 0.06, 0.033)), 0.03)   # palm
    for off, L in zip((0.034, 0.012, -0.011, -0.032), (1.0, 1.08, 1.02, 0.84)):
        base = W + a * (0.135 - 0.01 * abs(off) / 0.03) + o * off
        h = melt(h, finger(p, base, a, n, np.array([0.042, 0.028, 0.022]) * L * reach,
                           [0.0175, 0.016, 0.015, 0.013],
                           [0.35 * fist, 1.15 * fist, 0.9 * fist]), 0.01)
    tb = W + a * 0.03 + o * 0.045
    k1 = tb + unit(a * 0.6 + o * 0.5 - n * 0.4) * 0.045
    k2 = k1 + unit(a * 0.8 - n * 0.4 + o * 0.1) * 0.035 * reach
    k3 = k2 + unit(a * 0.6 - n * 0.7) * 0.028 * reach
    if thumb_to is not None:            # the thumb reaches for the mouth
        t3 = np.asarray(thumb_to, float)
        t1, t2 = tb + (t3 - tb) * 0.42 + o * 0.012, tb + (t3 - tb) * 0.75 + o * 0.006
        k1, k2, k3 = lerp(k1, t1, thumb_w), lerp(k2, t2, thumb_w), lerp(k3, t3, thumb_w)
    return melt(h, tube(p, [tb, k1, k2, k3], [0.024, 0.021, 0.019, 0.016]), 0.012)


def foot(p, A, K, toward, side):
    """A small foot: ankle, heel, sole, the broad ball and five toes,
    the big toe on the inside."""
    t = unit(K - A)                         # up the shin
    toward = np.asarray(toward, float)
    f = unit(toward - (toward @ t) * t)     # ahead, square to the shin
    m = np.cross(t, f) * side               # toward the big toe
    s0 = A - t * 0.07                       # the middle of the sole's top
    g = rod(p, A + t * 0.07, s0, 0.078, 0.07)                               # ankle
    for k in (-1, 1):
        g = melt(g, ellipsoid(p, A + m * 0.06 * k - t * 0.01, (0.022, 0.022, 0.022)), 0.02)
    g = melt(g, oriented(p, s0 - f * 0.035, [f, m, t], (0.08, 0.062, 0.06)), 0.03)   # heel
    g = melt(g, oriented(p, s0 + f * 0.13, [f, m, t], (0.17, 0.066, 0.045)), 0.05)   # arch
    g = melt(g, oriented(p, s0 + f * 0.27 + m * 0.005, [f, m, t], (0.065, 0.088, 0.042)), 0.04)
    for i, r in enumerate((0.03, 0.022, 0.02, 0.018, 0.016)):
        pos = s0 + f * (0.36 - 0.012 * i - 0.004 * i * i) + m * (0.056 - 0.03 * i) - t * 0.008
        g = melt(g, ellipsoid(p, pos, (r * 1.3, r, r * 0.9)), 0.007)
    return g


NECK = np.array([0.0, 0.32, 0.0])       # the body grows out from here
Z = np.array([0.0, 0.0, 1.0])


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def skeleton(g=1.0, suck=0.0):
    """Joints at growth g, in the body's own units (drawn k times their size
    around the neck): the young body is short next to its head."""
    k = 0.80 + 0.20 * g
    mouth = NECK + (MOUTH - NECK) / k
    sk = {"g": g, "k": k, "fat": 0.62 + 0.38 * g, "hk": 0.7 + 0.3 * g,
          "fk": 0.65 + 0.35 * g}
    reach = suck * g                        # how far the near hand has gone to the mouth
    for s in (-1, 1):
        j = {"sh": np.array([-0.02, 0.24, 0.40 * s]),
             "elbow": lerp((0.06, -0.12, 0.42 * s), (0.14, -0.18, 0.44 * s), g),
             "wrist": lerp((0.38, 0.0, 0.26 * s), (0.36, 0.17, 0.22 * s), g),
             "thumb": None, "tw": 0.0,
             "hip": lerp((0.02, -0.64, 0.20 * s), (-0.10, -0.72, 0.22 * s), g),
             "knee": lerp((0.30, -0.42, 0.30 * s), (0.52, -0.22, 0.24 * s), g),
             "ankle": lerp((0.26, -0.78, 0.17 * s), (0.28, -0.84, 0.13 * s + 0.03), g),
             "toward": lerp((0.5, -0.3, -0.55 * s), (0.8, -0.15, -0.38 * s), g)}
        if s < 0:                           # the near hand goes up to the mouth
            j["wrist"] = lerp(lerp((0.38, 0.0, -0.26), (0.40, 0.16, -0.32), g),
                              mouth + [-0.02, -0.12, -0.075], reach)
            j["elbow"] = lerp(j["elbow"], (0.15, -0.25, -0.44), reach)
            j["thumb"], j["tw"] = mouth + [-0.02, 0, 0], float(smooth((reach - 0.3) / 0.7))
        sk[s] = j
    return sk


def body(p, suck=1.0, eyes=0.0, g=1.0):
    """The whole child, curled up. g = 0: an embryo of eight weeks, a big head
    bowed over a short body; 0.45: twelve weeks; 1: about seven months."""
    sk = skeleton(g, suck)
    d = scaled(lambda p: trunk(p, sk), p, NECK, sk["k"])
    return melt(d, head(to_head(p, g), eyes, g), 0.08)


def hand_at(p, j, s, sk):               # the hand, drawn at its size around the wrist
    W, E, hk, g = j["wrist"], j["elbow"], sk["hk"], sk["g"]
    thumb = None if j["thumb"] is None else W + (j["thumb"] - W) / hk
    return scaled(lambda p: hand(p, W, E, s, fist=0.4 + 0.6 * g, reach=0.55 + 0.45 * g,
                                 thumb_to=thumb, thumb_w=j["tw"]), p, W, hk)


def foot_at(p, j, s, sk):
    return scaled(lambda p: foot(p, j["ankle"], j["knee"], j["toward"], s), p, j["ankle"], sk["fk"])


def trunk(p, sk, parts=None):
    """The body below the head. With parts (a list), every piece is also kept
    on its own: core, then arm, forearm, hand, thigh, shin, foot of each side."""
    g, fat = sk["g"], sk["fat"]
    young = 1 - g
    d = ellipsoid(p, (-0.06, 0.08, 0), np.array([0.36, 0.38, 0.42]) * lerp(0.85, 1, g))
    d = melt(d, ellipsoid(p, (0.04, -0.36, 0), np.array([0.40, 0.40, 0.40]) * lerp(0.82, 1, g)),
             0.20)                                                          # belly
    d = melt(d, ellipsoid(p, lerp((0.02, -0.66, 0), (-0.10, -0.76, 0), g),
                          np.array([0.35, 0.28, 0.36]) * lerp(0.75, 1, g)), 0.20)  # hips
    bulge = young ** 2                      # the young belly holds a large liver and heart
    if bulge > 0.01:
        d = melt(d, ellipsoid(p, (0.22, -0.26, 0), np.array([0.27, 0.32, 0.30]) * bulge), 0.12)
    d = melt(d, rod(p, (0.05, 0.40, 0), (-0.05, 0.18, 0), 0.24, 0.24), 0.10)   # neck
    for s in (-1, 1):
        d = melt(d, ellipsoid(p, (-0.04, 0.26, 0.36 * s), np.array([0.16, 0.14, 0.14]) * fat),
                 0.10)
    if parts is not None:
        parts.append(d)
    for s in (-1, 1):
        j = sk[s]
        upper = rod(p, j["sh"], j["elbow"], 0.13 * fat, 0.105 * fat)
        fore = rod(p, j["elbow"], j["wrist"], 0.10 * fat, 0.074 * fat)
        arm = melt(upper, fore, 0.05)
        arm = patch(arm, p, j["wrist"], 0.32, lambda d, p: melt(d, hand_at(p, j, s, sk), 0.04))
        d = melt(d, arm, 0.035)
        thigh = rod(p, j["hip"], j["knee"], 0.19 * fat, 0.13 * fat)
        shin = rod(p, j["knee"], j["ankle"], 0.13 * fat, 0.078 * fat)
        leg = melt(thigh, shin, 0.07)
        leg = patch(leg, p, j["ankle"], 0.5, lambda d, p: melt(d, foot_at(p, j, s, sk), 0.04))
        d = melt(d, leg, 0.04)
        if parts is not None:
            parts += [upper, fore, hand_at(p, j, s, sk), thigh, shin, foot_at(p, j, s, sk)]
    return d


# ── grains: points of the skin that stay on their own part as the body moves ──
PARTS = ["head", "core"] + [f"{n}{s}" for s in "RL"
                            for n in ("arm", "forearm", "hand", "thigh", "shin", "foot")]


def pieces(p, suck=0.0, eyes=0.0, g=1.0):
    """Each part's own field (n, 14), in world units."""
    sk = skeleton(g, suck)
    k = sk["k"]
    parts = []
    trunk(NECK + (p - NECK) / k, sk, parts)
    return np.stack([head(to_head(p, g), eyes, g)] + [f * k for f in parts], 1)


def frames(g=1.0, suck=0.0):
    """Every part's frame: origin, three axes (rows), and the sizes that carry
    a point of that part from one age or pose to another."""
    sk = skeleton(g, suck)
    k = sk["k"]
    world = lambda x: NECK + (np.asarray(x, float) - NECK) * k
    at, R = head_frame(g)
    out = [(at, R, np.ones(3)), (NECK, np.eye(3), np.full(3, k))]
    for s in (-1, 1):
        j = sk[s]
        rs = k * sk["fat"]
        for a, b in ((j["sh"], j["elbow"]), (j["elbow"], j["wrist"])):
            A, B = world(a), world(b)
            ax = unit(B - A)
            b1 = unit(np.cross(ax, Z))
            out.append((A, np.stack([ax, b1, np.cross(ax, b1)]),
                        np.array([np.linalg.norm(B - A), rs, rs])))
        W, E = world(j["wrist"]), world(j["elbow"])
        a = unit(W - E)
        n = unit(np.cross(a, Z))
        out.append((W, np.stack([a, np.cross(n, a) * s, n]), np.full(3, k * sk["hk"])))
        for a, b in ((j["hip"], j["knee"]), (j["knee"], j["ankle"])):
            A, B = world(a), world(b)
            ax = unit(B - A)
            b1 = unit(np.cross(ax, Z))
            out.append((A, np.stack([ax, b1, np.cross(ax, b1)]),
                        np.array([np.linalg.norm(B - A), rs, rs])))
        A, K = world(j["ankle"]), world(j["knee"])
        t = unit(K - A)
        tw = np.asarray(j["toward"], float)
        f = unit(tw - (tw @ t) * t)
        out.append((A, np.stack([t, f, np.cross(t, f) * s]), np.full(3, k * sk["fk"])))
    O = np.array([f[0] for f in out])
    R = np.array([f[1] for f in out])
    S = np.array([f[2] for f in out])
    return O, R, S


def to_local(P, N, part, F):            # world points and facings -> their parts' frames
    O, R, S = F
    L = np.einsum("nij,nj->ni", R[part], P - O[part]) / S[part]
    return L, np.einsum("nij,nj->ni", R[part], N)


def to_world(L, M, part, F):
    O, R, S = F
    P = O[part] + np.einsum("nji,nj->ni", R[part], L * S[part])
    return P, unit(np.einsum("nji,nj->ni", R[part], M))


def gradient(P, fn, e=1e-3):
    d = fn(P)
    G = np.stack([fn(P + np.array(v) * e) - d for v in np.eye(3)], 1) / e
    return d, G


def project(P, fn, steps=3, chunk=150000):
    """Slide points onto the skin; return them and the skin's facing there."""
    out_P, out_N = np.empty_like(P), np.empty_like(P)
    for i in range(0, len(P), chunk):
        Q = P[i:i + chunk].copy()
        for _ in range(steps):
            d, G = gradient(Q, fn)
            Q = Q - (d / np.maximum((G * G).sum(1), 1e-6))[:, None] * G
        _, G = gradient(Q, fn)
        out_P[i:i + chunk], out_N[i:i + chunk] = Q, unit(G)
    return out_P, out_N


def sample_skin(n, state, seed=1, band=0.004):
    """n points spread evenly over the skin at state (g, suck, eyes)."""
    rng = np.random.default_rng(seed)
    g, suck, eyes = state
    fn = lambda P: body(P, suck, eyes, g)
    cell = 0.04
    lo, hi = np.array([-0.75, -1.25, -0.75]), np.array([1.0, 1.45, 0.75])
    ax = [np.arange(lo[i], hi[i], cell) + cell / 2 for i in range(3)]
    C = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    C = C[np.abs(fn(C)) < cell * 1.2]       # cells the skin passes through
    out = []
    while sum(len(o) for o in out) < n:
        Q = C[rng.integers(len(C), size=600000)] + rng.uniform(-cell / 2, cell / 2, (600000, 3))
        d, G = gradient(Q, fn)
        gl = np.sqrt((G * G).sum(1))
        keep = np.abs(d) / np.maximum(gl, 1e-6) < band
        out.append(Q[keep])
    P = np.concatenate(out)[:n]
    return project(P, fn)


GROWN = np.linspace(0, 1, 9)            # the ages the grains are worked out for


def shade(Q, N, fn, chunk=150000):
    """How open the skin is to the light around it: 1 on a free curve,
    less in a crease, a lid line, a nostril or between fingers."""
    out = np.empty(len(Q))
    for i in range(0, len(Q), chunk):
        q, n = Q[i:i + chunk], N[i:i + chunk]
        hidden = 0.0
        for j, h in enumerate((0.012, 0.025, 0.05, 0.1)):
            hidden = hidden + (h - np.clip(fn(q + n * h), 0, h)) / h * 0.5 ** j
        out[i:i + chunk] = 1 - hidden / 1.875
    return np.clip(out, 0, 1)


def eye_mark(P, g=1.0):
    """For points of the open eye: 1 inside the slit, and where they sit
    across it (along, up), both from the eye's middle."""
    q = to_head(P, g)
    inside, along, up = np.zeros(len(P)), np.zeros(len(P)), np.zeros(len(P))
    for s in (-1, 1):
        gap, dz, across = slit(q, 0.165 * s, 1.0)
        bx, by, br = BALL
        on_ball = np.abs(np.linalg.norm(q - [bx, by, 0.165 * s], axis=1) - br) < 0.006
        m = (gap < 0.004) & on_ball
        inside[m], along[m], up[m] = 1.0, dz[m] * s, across[m]
    return inside, along, up


def grain_pool(n=600000, cache=None, log=print):
    """Points spread evenly over the skin of the grown child, each tied to its
    part, then followed to every younger age, to the thumb in the mouth and to
    the eyes opening. Kept in cache (an .npz) until this file changes."""
    import hashlib
    from pathlib import Path
    key = hashlib.sha1((Path(__file__).read_bytes() + str(n).encode())).hexdigest()[:12]
    if cache is not None and Path(cache).exists():
        z = np.load(cache)
        if str(z["key"]) == key:
            return {k: z[k] for k in z.files}
    state = lambda g, suck, eyes: (lambda P: body(P, suck, eyes, g))
    log("skin: sampling")
    P, N = sample_skin(n, (1.0, 0.0, 1.0))
    part = np.argmin(np.concatenate([pieces(P[i:i + 100000], 0.0, 1.0, 1.0)
                                     for i in range(0, n, 100000)]), 1)
    inside, along, up = eye_mark(P)
    face = to_head(P)

    def move(LM, g, suck, eyes):        # -> (local points, local facings, shade)
        F = frames(g, suck)
        Q, _ = to_world(*LM[:2], part, F)
        fn = state(g, suck, eyes)
        Q, M = project(Q, fn)
        return (*to_local(Q, M, part, F), shade(Q, M, fn))

    LM = to_local(P, N, part, frames(1.0, 0.0))
    log("skin: eyes shut")
    LM = move(LM, 1.0, 0.0, 0.0)
    ages = {1.0: LM}
    for g in GROWN[::-1][1:]:
        log(f"skin: age {g:.3f}")
        ages[g] = move(ages[min(ages)], g, 0.0, 0.0)
    log("skin: thumb")
    S = move(move(LM, 1.0, 0.5, 0.0), 1.0, 1.0, 0.0)
    log("skin: eyes open")
    O = move(move(S, 1.0, 1.0, 0.5), 1.0, 1.0, 1.0)
    every = [ages[g] for g in GROWN] + [S, O]
    out = {"key": np.array(key), "part": part.astype(np.int8),
           "L": np.stack([x[0] for x in every]).astype(np.float32),
           "M": np.stack([x[1] for x in every]).astype(np.float16),
           "A": np.stack([x[2] for x in every]).astype(np.float16),
           "eye": np.stack([inside, along, up], 1).astype(np.float32),
           "face": face.astype(np.float32)}
    if cache is not None:
        np.savez(cache, **out)
    return out


def place(pool, idx, g, suck=0.0, eyes=0.0):
    """Where the chosen grains are, which way they face and how open to the
    light they are, at this age and pose."""
    L, M, part = pool["L"][:, idx], pool["M"][:, idx].astype(np.float32), pool["part"][idx]
    A = pool["A"][:, idx].astype(np.float32)
    x = np.clip(g, 0, 1) * (len(GROWN) - 1)
    i = min(int(x), len(GROWN) - 2)
    f = x - i
    l, m, a = (X[i] * (1 - f) + X[i + 1] * f for X in (L, M, A))
    if suck > 0 or eyes > 0:                # both happen only once grown
        S, O = len(GROWN), len(GROWN) + 1
        l, m, a = l + (L[S] - l) * suck, m + (M[S] - m) * suck, a + (A[S] - a) * suck
        l, m, a = (l + (L[O] - L[S]) * eyes, m + (M[O] - M[S]) * eyes,
                   a + (A[O] - A[S]) * eyes)
    return (*to_world(l, m, part, frames(g, suck)), a)
