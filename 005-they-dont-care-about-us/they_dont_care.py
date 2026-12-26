"""Code of X: They Don't Care About Us.

Everything is 180,000 particles. The verses are drawn as things: real 3D
models (a boot, a hand, a television, a revolver, scales, a gavel; sources
in modeller/BENIOKU.txt) strewn with grains, and floors, glass and wax that
crack, shatter and melt in code. The choruses are crowds of real motion
(motion capture recordings), each body a skeleton dressed in a smooth skin.

    u, v, w : fixed random numbers per particle (0..1)
    t       : seconds since the shape started to form
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import model_tanecik as mt
from cmu_mocap import Motion
from parcacik_film4 import render


N = 180_000
PI = np.pi
TEMPO = 89.93                           # beats per minute, measured
BEAT = 60 / TEMPO
BAR = 4 * BEAT
DRUMS = 4.6131                          # the drums come in: bar 0
FLOOR = -2.3                            # where the feet stand
S = 2.35                                # world units per metre


def bar(k):                             # start of bar k, in seconds
    return DRUMS + BAR * k


def rnd(a, n):                          # a new random number from the same one
    return (a * n) % 1


def gauss(a, b):                        # bell curve from two uniform numbers
    return np.sqrt(-2 * np.log(np.clip(a, 1e-9, 1))) * np.cos(2 * PI * b)


def ball(a, b):                         # a direction, uniform on the sphere
    z = 2 * a - 1
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(2 * PI * b), r * np.sin(2 * PI * b), z], -1)


def point(x, y, z, p, c=0.0):           # no surface, glows by itself
    o = 0 * np.asarray(x, float)
    return x, y, z, p, c, o, o, o


def combine(part, *shapes):             # deal particles out to their groups
    full = lambda a: np.broadcast_to(np.asarray(a, float), part.shape)
    return tuple(np.choose(part, [full(s[i]) for s in shapes]) for i in range(8))


# ── a standing skeleton: the shape every skin is measured on ──
def rot(axis, a):
    a = np.atleast_1d(np.asarray(a, float))
    c, s, o, i = np.cos(a), np.sin(a), 0 * a, 1 + 0 * a
    m = {"x": [i, o, o, o, c, -s, o, s, c],
         "y": [c, o, s, o, i, o, -s, o, c],
         "z": [c, -s, o, s, c, o, o, o, i]}[axis]
    return np.stack(m, -1).reshape(-1, 3, 3)


def skeleton(pose, n=1):
    """Frames and joints in metres; forward is -z, a positive angle bends a
    limb forward (knees backward), "out" lifts it away from the body."""
    g = lambda k: np.broadcast_to(np.asarray(pose.get(k, 0.0), float), (n,))
    R = {"hip": rot("y", g("turn")) @ rot("x", -g("lean")) @ rot("z", g("side"))}
    R["chest"] = (R["hip"] @ rot("y", g("twist")) @ rot("x", -g("bend"))
                  @ rot("z", g("tilt")))
    R["head"] = (R["chest"] @ rot("y", g("look")) @ rot("x", -g("nod"))
                 @ rot("z", g("cock")))
    J = {"pelvis": np.zeros((n, 3)) + [0, 0.98, 0]}
    J["waist"] = J["pelvis"] + R["hip"] @ [0, 0.13, 0]
    J["chest"] = J["waist"] + R["chest"] @ [0, 0.2, 0]
    J["neck"] = J["chest"] + R["chest"] @ [0, 0.18, 0]
    for s, k in ((1, "r"), (-1, "l")):
        arm = (R["chest"] @ rot("z", s * (0.08 + g("out_" + k)))
               @ rot("x", g("arm_" + k)) @ rot("y", s * g("roll_" + k)))
        R["arm_" + k], R["fore_" + k] = arm, arm @ rot("x", g("elbow_" + k))
        leg = (R["hip"] @ rot("z", s * (0.03 + g("spread_" + k)))
               @ rot("x", g("thigh_" + k)))
        R["thigh_" + k], R["shin_" + k] = leg, leg @ rot("x", -g("knee_" + k))
        R["foot_" + k] = R["shin_" + k] @ rot("x", g("ankle_" + k))
        J["shoulder_" + k] = J["chest"] + R["chest"] @ [s * 0.18, 0.11, 0.01]
        J["elbow_" + k] = J["shoulder_" + k] + arm @ [0, -0.28, 0]
        J["wrist_" + k] = J["elbow_" + k] + R["fore_" + k] @ [0, -0.25, 0]
        J["hip_" + k] = J["pelvis"] + R["hip"] @ [s * 0.085, -0.05, 0]
        J["knee_" + k] = J["hip_" + k] + leg @ [0, -0.45, 0]
        J["ankle_" + k] = J["knee_" + k] + R["shin_" + k] @ [0, -0.42, 0]
        J["toe_" + k] = J["ankle_" + k] + R["foot_" + k] @ [0, -0.05, -0.16]
        J["heel_" + k] = J["ankle_" + k] + R["foot_" + k] @ [0, -0.04, 0.05]
    J["head"] = J["neck"] + R["head"] @ [0, 0.13, -0.005]
    J["fist_r"], J["fist_l"] = g("fist_r"), g("fist_l")
    return R, J


# ── the skin: tapered capsules, each one a few numbers ──
SKIN, TOP, LEGS, SHOES, HAIR = range(5)
PLAIN = dict(torso=1.0, arm=1.0, leg=1.0, jacket=0, hair=1, glow=(0.75, 0.6,
             0.45, 0.5, 0.5))
SUIT = dict(PLAIN, torso=1.08, arm=1.15, leg=1.2, jacket=1, glow=(0.85, 0.7,
            0.55, 0.6, 0.5))
SHAVED = dict(PLAIN, torso=1.12, arm=1.12, leg=1.12, hair=0, glow=(0.85, 0.5,
              0.4, 0.6, 0.5))


def capsules(R, J, b):
    """Every capsule of one body: two ends, two radii, what it is made of."""
    C = []
    T = lambda f, j, v: J[j] + R[f] @ np.asarray(v, float)

    def cap(a, z, ra, rz, kind=SKIN):
        C.append((a, z, ra, rz, kind))
    t, ar, lg = b["torso"], b["arm"], b["leg"]
    top = TOP if b["jacket"] or b["glow"][1] > 0.9 else SKIN
    for s, k in ((1, "r"), (-1, "l")):
        cap(T("chest", "chest", [s * .065, .06, 0]), T("chest", "chest",
            [s * .06, -.11, .005]), .105 * t, .092 * t, top)           # ribs
        cap(T("chest", "chest", [s * .07, .05, -.035]), T("chest", "chest",
            [s * .06, -.02, -.04]), .075 * t, .07 * t, top)            # chest
        cap(T("chest", "chest", [0, .11, .015]), T("chest", "chest",
            [s * .15, .095, .015]), .045 * t, .04 * t, top)            # trapezius
        cap(T("hip", "pelvis", [s * .05, .2, -.01]), T("hip", "pelvis",
            [s * .055, .05, -.005]), .09 * t, .095 * t, top)           # belly
        cap(T("hip", "pelvis", [s * .065, -.04, .045]), T("hip", "pelvis",
            [s * .07, -.1, .04]), .08 * lg ** .3, .075 * lg ** .3, LEGS)
        sh, el, wr = J["shoulder_" + k], J["elbow_" + k], J["wrist_" + k]
        cap(sh, T("arm_" + k, "shoulder_" + k, [0, -.1, 0]), .056 * ar,
            .05 * ar, top)                                             # deltoid
        cap(sh, el, .045 * ar, .036 * ar, top)                         # upper arm
        cap(T("fore_" + k, "elbow_" + k, [0, -.03, 0]), wr, .042 * ar,
            .027 * ar ** .5, top)                                      # forearm
        f = J["fist_" + k][:, None]
        hand = J["wrist_" + k] + R["fore_" + k] @ [0, -.02, 0]
        tip = (J["wrist_" + k] + (R["fore_" + k] @ [0, -.16, 0]) * (1 - .55 * f)
               + (R["fore_" + k] @ [0, 0, -.03]) * f)
        cap(hand, tip, .027, .022 + .016 * f[:, 0])                    # hand
        cap(T("fore_" + k, "wrist_" + k, [0, -.04, -.02]), T("fore_" + k,
            "wrist_" + k, [0, -.09, -.045]) + (R["fore_" + k] @ [0, .03, 0])
            * f, .014, .012)                                           # thumb
        hp, kn, an = J["hip_" + k], J["knee_" + k], J["ankle_" + k]
        cap(hp, kn, .085 * lg, .055 * lg, LEGS)                        # thigh
        cap(T("thigh_" + k, "hip_" + k, [0, -.1, -.015]), T("thigh_" + k,
            "hip_" + k, [0, -.36, -.01]), .07 * lg ** .5, .055 * lg ** .5, LEGS)
        cap(kn, T("shin_" + k, "knee_" + k, [0, -.04, 0]), .05 * lg, .047 * lg,
            LEGS)                                                      # knee
        cap(T("shin_" + k, "knee_" + k, [0, -.06, .025]), T("shin_" + k,
            "knee_" + k, [0, -.25, .02]), .055 * lg ** .3, .042 * lg, LEGS)
        cap(kn, an, .045 * lg, .032 * lg ** 1.6, LEGS)                 # shin
        cap(T("foot_" + k, "ankle_" + k, [0, -.02, .03]), J["toe_" + k], .042,
            .036, SHOES)                                               # foot
        cap(an, J["heel_" + k], .038, .035, SHOES)
        if b["jacket"]:                                                # coat tail
            cap(T("hip", "pelvis", [s * .06, .05, 0]), T("hip", "pelvis",
                [s * .075, -.16, .005]), .115, .12, TOP)
    cap(T("hip", "pelvis", [-.075, 0, 0]), T("hip", "pelvis", [.075, 0, 0]),
        .11 * lg ** .3, .11 * lg ** .3, LEGS)                          # hips
    cap(T("chest", "chest", [0, .11, .005]), T("head", "neck", [0, .06, 0]),
        .058 * t ** 2, .05)                                            # neck
    cap(T("head", "neck", [0, .14, .02]), T("head", "neck", [0, .15, -.015]),
        .074, .074)                                                    # skull
    cap(T("head", "neck", [0, .11, -.04]), T("head", "neck", [0, .05, -.068]),
        .062, .038)                                                     # jaw
    cap(T("head", "neck", [0, .12, -.1]), T("head", "neck", [0, .09, -.112]),
        .013, .012)                                                    # nose
    for s in (1, -1):
        cap(T("head", "neck", [s * .08, .12, .01]), T("head", "neck",
            [s * .08, .1, .015]), .018, .016)                          # ears
    if b["hair"]:
        cap(T("head", "neck", [0, .165, .025]), T("head", "neck", [0, .16,
            -.02]), .079, .078, HAIR)
    return C


def neighbours(C, gap=0.012):
    """Which capsules touch at rest: only those melt into each other."""
    s = np.linspace(0, 1, 7)[:, None]
    pts = [a[0] + (z[0] - a[0]) * s for a, z, *_ in C]
    r = [max(np.max(ra), np.max(rz)) for _, _, ra, rz, _ in C]
    M = len(C)
    near = [[j for j in range(M) if j == i or np.min(np.linalg.norm(
        pts[i][:, None] - pts[j][None], axis=-1)) < r[i] + r[j] + gap]
        for i in range(M)]
    K = max(map(len, near))
    return np.array([n + [M] * (K - len(n)) for n in near])    # M: nobody


class Body:
    """A body type: capsule list, how many particles each capsule gets."""

    def __init__(self, build):
        self.b = build
        R, J = skeleton({})
        C = capsules(R, J, build)
        L = np.array([np.linalg.norm(z[0] - a[0]) for a, z, *_ in C])
        r = np.array([(np.mean(ra) + np.mean(rz)) / 2 for _, _, ra, rz, _ in C])
        area = 2 * PI * r * L + 4 * PI * r * r
        self.cum = np.cumsum(area) / area.sum()
        self.near = neighbours(C)
        self.count = (self.near < len(C)).sum(1)
        self.kind = np.array([c[4] for c in C])


def people(u, v, w, body, pose, n=1, at=(0, 0, 0), size=1.0, ground=True,
           k=0.018, steps=2):
    """n bodies in a recorded posture, every particle pulled onto its
    body's skin."""
    R, J = pose
    C = capsules(R, J, body.b)
    M = len(C)
    at = np.broadcast_to(np.asarray(at, float), (n, 3))
    size = np.broadcast_to(np.asarray(size, float), (n,))[:, None]
    put = lambda p: at + size * S * p + np.array([0, FLOOR, 0]) * ground
    big = lambda r: np.broadcast_to(np.asarray(r, float), (n,))
    A = np.concatenate([np.stack([put(c[0]) for c in C], 1),
                        np.full((n, 1, 3), 1e3)], 1).reshape(-1, 3)
    Z = np.concatenate([np.stack([put(c[1]) for c in C], 1),
                        np.full((n, 1, 3), 1e3)], 1).reshape(-1, 3)
    RA = np.concatenate([np.stack([big(c[2]) for c in C], 1) * size * S,
                         np.zeros((n, 1))], 1).ravel()
    RZ = np.concatenate([np.stack([big(c[3]) for c in C], 1) * size * S,
                         np.zeros((n, 1))], 1).ravel()
    A, Z, RA, RZ = (x.astype(np.float32) for x in (A, Z, RA, RZ))
    who = np.minimum((u * n).astype(int), n - 1)
    cap = np.minimum(np.searchsorted(body.cum, rnd(u * n, 1)), M - 1)
    s = rnd(v, 7).astype(np.float32)[:, None]
    me = who * (M + 1) + cap
    out = ball(rnd(v, 3), w).astype(np.float32)   # each particle looks one way
    p = A[me] + (Z[me] - A[me]) * s + out * (RA[me] + (RZ[me] - RA[me])
                                             * s[:, 0])[:, None]
    nrm = out.copy()
    kk = (k * S * size[who, 0]).astype(np.float32)
    for c in np.unique(body.count[cap]):    # capsules with c neighbours
        i = np.flatnonzero(body.count[cap] == c)
        idx = who[i, None] * (M + 1) + body.near[cap[i], :c]
        p[i], nrm[i] = melt(p[i], out[i], A[idx], Z[idx], RA[idx], RZ[idx],
                            kk[i], steps)
    kind = body.kind[cap]
    glow = 1.35 * np.array(body.b["glow"])[kind]
    grain = 0.8 + 0.2 * np.abs(np.sin(40 * rnd(w, 11))) ** 3
    Jw = {key: put(j) for key, j in J.items() if key[:4] != "fist"}
    return (*p.T, glow * grain, 0.0, *nrm.T), Jw, R


def melt(p, out, a, z, ra, rz, kk, steps):
    """March each particle out along its own direction until it meets the
    skin melted from its capsule and the touching ones, then settle."""
    za = z - a
    l2 = (za * za).sum(-1) + 1e-12
    for i in range(steps + 1):
        pa = p[:, None] - a
        h = np.clip((pa * za).sum(-1) / l2, 0, 1)
        q = pa - za * h[..., None]
        dq = np.sqrt((q * q).sum(-1)) + 1e-9
        d = dq - (ra + (rz - ra) * h)
        m = d.min(1)
        e = np.exp(-(d - m[:, None]) / kk[:, None])
        dist = m - kk * np.log(e.sum(1))
        nrm = (q * (e / dq)[..., None]).sum(1)
        nrm /= np.sqrt((nrm * nrm).sum(1, keepdims=True)) + 1e-9
        p = p - (out if i < steps else nrm) * dist[:, None]
    return p, nrm


# ── the name in the intro: two lines of solid letters ──
def letters(lines, n, width=4.4, depth=0.18, seed=13):
    font = ImageFont.truetype("bahnschrift.ttf", 300)
    font.set_variation_by_axes([700, 75])           # bold, condensed
    img = Image.new("L", (2200, 300 * len(lines) + 80))
    d = ImageDraw.Draw(img)
    for j, line in enumerate(lines):
        d.text((1100, 20 + 300 * j), line, font=font, fill=255, anchor="ma")
    a = np.asarray(img) > 127
    soft = np.asarray(img.filter(ImageFilter.GaussianBlur(3)), float)
    gy, gx = np.gradient(soft)
    edge = a & ~(np.roll(a, 3, 0) & np.roll(a, -3, 0) & np.roll(a, 3, 1)
                 & np.roll(a, -3, 1))
    r = np.random.default_rng(seed)
    face = r.random(n) < 0.72            # front and back faces, then the sides
    i = np.where(face, r.choice(np.flatnonzero(a), n),
                 r.choice(np.flatnonzero(edge), n))
    y, x = np.divmod(i, a.shape[1])
    x, y = x + r.random(n), y + r.random(n)
    z = np.where(face, np.where(r.random(n) < 0.5, -1.0, 1.0),
                 r.random(n) * 2 - 1)
    g = np.hypot(gx.ravel()[i], gy.ravel()[i]) + 1e-9
    x0, y0, x1, y1 = img.getbbox()
    s = width / (x1 - x0)
    return dict(x=(x - (x0 + x1) / 2) * s, y=((y0 + y1) / 2 - y) * s,
                z=z * depth, nx=np.where(face, 0, -gx.ravel()[i] / g),
                ny=np.where(face, 0, gy.ravel()[i] / g),
                nz=np.where(face, z, 0), row=(y - 20) // 300)


NAME = letters(["MICHAEL", "JACKSON"], N)
TITLE = letters(["THEY DON'T", "CARE ABOUT US"], N, width=4.6, depth=0.26)


# ── timing: how things and bodies move ──
def snap(x, d=0.16):                    # 0 -> 1, fast, lands with a kick
    x = np.clip(np.asarray(x, float) / d, 0, 1)
    return 1 - (1 - x) ** 3


def ease(x):                            # minimum jerk: how a limb really moves
    x = np.clip(np.asarray(x, float), 0, 1)
    return x ** 3 * (10 - 15 * x + 6 * x * x)


def glide(x, d):                        # a body moving from 0 to 1 in d seconds
    return ease(np.asarray(x, float) / d + 0.2)


# ── real people moving: motion capture recordings (mocap.cs.cmu.edu) ──
CLIPS = {}


def clip(name):                         # a recording, read once
    if name not in CLIPS:
        CLIPS[name] = Motion(name)
    return CLIPS[name]


def take(t, parts, fade=0.18):
    """Joints at t from recordings played back to back.
    parts: (recording, from s, to s, starts at, ends at[, partner]) in the
    shot's time; each part picks up where the last one stopped and blends in.
    With a partner recorded at the same time, both keep their places."""
    here, prev, off = None, None, np.zeros(3)
    for name, a, b, t0, t1, *mate in parts:
        m, like = clip(name), (clip(mate[0]) if mate else None)
        f = np.clip((t - t0) / max(t1 - t0, 1e-6), 0, 1)
        J = {k: p + off for k, p in m.posed(a + (b - a) * f, a, like).items()}
        end = m.posed(b, a, like)["root"] * [1, 0, 1] + off
        if t < t0:
            break
        prev, here = here, (J, t0)
        off = end
    if here is None:                    # before the first part: hold its start
        name, a, b, t0, t1, *mate = parts[0]
        return clip(name).posed(a, a, clip(mate[0]) if mate else None)
    J, t0 = here
    if prev is not None and t - t0 < fade:
        J = blend(prev[0], J, ease((t - t0) / fade))
    return J


def blend(A, B, k):                     # one set of joints into another
    return {j: A[j] + (B[j] - A[j]) * k for j in B}


def walk(J, go):                        # go = 0: on the spot, 1: as recorded
    d = J["root"] * [1, 0, 1] * (go - 1)
    return {k: p + d for k, p in J.items()}


def steps(name, marks, t, go=1.0):
    """A recording bent in time: its marks (seconds into it) land on the
    shot's beats 0, 1, 2 ... so every step or jump hits the drum."""
    s = np.interp(t / BEAT, np.arange(len(marks)), marks)
    return walk(clip(name).posed(s, marks[0]), go)


def loop(name, a, b, t, f=0.12, period=None):
    """a..b over and over, on the spot; the seam blends across f seconds.
    period: how long one pass takes (the recording sped up or slowed)."""
    m, L = clip(name), b - a - f
    p = (t * L / period if period else t) % L
    J = walk(m.posed(a + p, a), 0)
    if p < f:
        J = blend(walk(m.posed(a + L + p, a), 0), J, ease(p / f))
    return J


SIDED = ("clavicle", "humerus", "radius", "wrist", "hand", "fingers", "thumb",
         "hipjoint", "femur", "tibia", "foot", "toes")


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def reach(J, g, T, k=1.0):
    """One arm (g = "r" or "l") bends to put the wrist at T, k of the way;
    the elbow keeps the side it already bends to."""
    if np.all(np.asarray(k) <= 0):
        return J
    J = dict(J)
    S, E, W = J[g + "clavicle"], J[g + "humerus"], J[g + "radius"]
    a, b = np.linalg.norm(E - S), np.linalg.norm(W - E)
    T = W + (np.asarray(T) - W) * k
    d = min(np.linalg.norm(T - S), 0.999 * (a + b))
    n = unit(T - S)
    x = (a * a + d * d - b * b) / (2 * d)
    pole = unit((E - S) - n * np.dot(E - S, n) + [0, -0.01, 0])
    E2 = S + n * x + pole * np.sqrt(max(a * a - x * x, 0))
    W2 = S + n * d
    J[g + "humerus"], J[g + "radius"] = E2, W2
    for end in ("wrist", "hand"):
        J[g + end] = J[g + end] + (W2 - W)
    return J


def pointing(J, g, d, k=1.0):           # one arm straight out along d
    S = J[g + "clavicle"]
    L = np.linalg.norm(J[g + "humerus"] - S) + np.linalg.norm(
        J[g + "radius"] - J[g + "humerus"])
    return reach(J, g, S + unit(np.asarray(d, float)) * 0.97 * L, k)


def local(d, turn):                     # a direction in the world -> the body's
    c, s = np.cos(turn), np.sin(turn)
    return np.array([c * d[0] - s * d[2], d[1], s * d[0] + c * d[2]])


def where(J, turn=0.0, at=(0, 0, 0), size=1.0, joint="root"):
    """Where a recorded joint lands in the world, placed as people() does."""
    x, y, z = J[joint] * 0.87 / leg(J)
    c, s = np.cos(turn), np.sin(turn)
    return np.asarray(at, float) + size * S * np.array(
        [c * x + s * z, y, -s * x + c * z]) + [0, FLOOR, 0]


def inside(J, T, turn=0.0, at=(0, 0, 0), size=1.0):  # the world -> recording
    d = (np.asarray(T) - at - [0, FLOOR, 0]) / (size * S) * leg(J) / 0.87
    return local(d, turn)


def leg(J):                             # hip to ankle, as recorded
    return np.linalg.norm(J["rfemur"] - J["rhipjoint"], axis=-1) + \
        np.linalg.norm(J["rtibia"] - J["rfemur"], axis=-1)


MARCH = [1.66, 2.32, 2.95, 3.55, 4.19, 4.79, 5.41, 5.98, 6.58]  # 138_01 steps


def jumping(t):                         # 49_02: both feet land on every beat
    return loop("49_02", 1.87, 3.44, t, 0.08, 2 * BEAT)


def fist_up(J, g, k):                   # an arm thrown up, k of the way
    return pointing(J, g, [0.15 if g == "r" else -0.15, 1, -0.3], k)


def bound(J, k=1.0):
    """Wrists held together in front (handcuffs). k = 0: free again."""
    mid = (J["rradius"] + J["lradius"]) / 2
    front = J["root"] + unit((J["rclavicle"] - J["lclavicle"])[[2, 1, 0]]
                             * [1, 0, -1]) * 0.25 + [0, 0.05, 0]
    mid = mid + (front - mid) * 0.5
    side = unit(J["rclavicle"] - J["lclavicle"]) * 0.05
    return reach(reach(J, "r", mid + side, k), "l", mid - side, k)


def frame(x, y):                        # bone frame: y along the bone, x across
    y = unit(y)
    x = unit(x - y * (x * y).sum(-1, keepdims=True))
    return np.stack([x, y, np.cross(x, y)], -1)


def posture(takes, turn=0.0, fist=0.6):
    """Recorded joints (one dict per person) -> our skeleton: joints in
    metres over the floor, a frame for every bone, each body turned."""
    C = {k: np.stack([j[k] for j in takes]) for k in takes[0]}
    n = len(takes)
    s = (0.87 / leg(C))[:, None]                # everyone our height
    a = np.broadcast_to(np.asarray(turn, float), (n,))
    ca, sa = np.cos(a)[:, None], np.sin(a)[:, None]
    P = lambda k: np.concatenate([(C[k][:, :1] * ca + C[k][:, 2:] * sa) * s,
                                  C[k][:, 1:2] * s,
                                  (-C[k][:, :1] * sa + C[k][:, 2:] * ca) * s], 1)
    J = {"pelvis": P("root"), "waist": P("lowerback"),
         "chest": (P("upperback") + P("thorax")) / 2, "neck": P("lowerneck"),
         "head": P("head")}
    for k in "rl":
        J["shoulder_" + k] = P(k + "clavicle")
        J["elbow_" + k], J["wrist_" + k] = P(k + "humerus"), P(k + "radius")
        J["hip_" + k], J["knee_" + k] = P(k + "hipjoint"), P(k + "femur")
        J["ankle_" + k], J["toe_" + k] = P(k + "tibia"), P(k + "foot")
        J["fist_" + k] = np.broadcast_to(np.asarray(fist, float), (n,))
    side = J["shoulder_r"] - J["shoulder_l"]
    hips = J["hip_r"] - J["hip_l"]
    R = {"hip": frame(hips, J["waist"] - J["pelvis"]),
         "chest": frame(side, J["neck"] - J["chest"]),
         "head": frame(side, J["head"] - J["neck"])}
    for k in "rl":
        R["arm_" + k] = frame(side, J["shoulder_" + k] - J["elbow_" + k])
        R["fore_" + k] = frame(side, J["elbow_" + k] - J["wrist_" + k])
        R["thigh_" + k] = frame(hips, J["hip_" + k] - J["knee_" + k])
        R["shin_" + k] = frame(hips, J["knee_" + k] - J["ankle_" + k])
        ahead = J["toe_" + k] - J["ankle_" + k]
        z = unit(-ahead * [1, 0, 1])
        x = unit(np.cross(J["knee_" + k] - J["ankle_" + k], z))
        R["foot_" + k] = np.stack([x, np.cross(z, x), z], -1)
        J["heel_" + k] = J["ankle_" + k] - 0.05 * unit(ahead) - [0, 0.04, 0]
    return R, J


# ── bodies ──
MAN, BIG, SUITED = Body(PLAIN), Body(SHAVED), Body(SUIT)


# ── things: every surface is points + the direction it faces ──
def look(p, n, glow):                   # positions + facing -> film format
    return (*np.asarray(p).T, glow, 0.0, *np.asarray(n).T)


def box(u, v, w, c, half, R=None):
    """Points on the six faces of a box: centre c, half sizes, turned by R."""
    half = np.asarray(half, float)
    area = np.array([half[1] * half[2], half[0] * half[2], half[0] * half[1]])
    k = np.minimum(np.searchsorted(np.cumsum(area) / area.sum(), u), 2)
    side = np.where(rnd(u, 7) < 0.5, -1.0, 1.0)
    p, n = np.zeros((len(u), 3)), np.zeros((len(u), 3))
    for ax in range(3):
        m = k == ax
        o = [j for j in range(3) if j != ax]
        p[m, ax], n[m, ax] = side[m] * half[ax], side[m]
        p[m, o[0]] = (2 * v[m] - 1) * half[o[0]]
        p[m, o[1]] = (2 * w[m] - 1) * half[o[1]]
    R = np.eye(3) if R is None else R
    return np.asarray(c) + p @ R.T, n @ R.T


def rod(v, w, a, b, r):                 # a cylinder from a to b
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    ax = b - a
    ax = ax / (np.linalg.norm(ax, axis=1, keepdims=True) + 1e-9)
    ref = np.where(np.abs(ax[:, 1:2]) < 0.9, [[0, 1.0, 0]], [[1.0, 0, 0]])
    e1 = np.cross(ax, ref)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(ax, e1)
    f = 2 * PI * w[:, None]
    n = e1 * np.cos(f) + e2 * np.sin(f)
    return a + (b - a) * v[:, None] + n * np.asarray(r, float)[..., None], n


def ring(v, w, c, axis, R, r):          # a torus around an axis
    axis = np.atleast_2d(axis)
    axis = axis / np.linalg.norm(axis, axis=1, keepdims=True)
    ref = np.where(np.abs(axis[:, 1:2]) < 0.9, [[0, 1.0, 0]], [[1.0, 0, 0]])
    e1 = np.cross(axis, ref)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(axis, e1)
    a, b = 2 * PI * v[:, None], 2 * PI * w[:, None]
    out = e1 * np.cos(a) + e2 * np.sin(a)
    n = out * np.cos(b) + axis * np.sin(b)
    return np.atleast_2d(c) + out * R + n * r, n


def floor(u, v, w, R=3.4, glow=0.22):   # the ground: faint rings on a disc
    a, r = 2 * PI * rnd(v, 3), R * np.sqrt(u)
    rings = 0.35 + np.abs(np.sin(7 * PI * np.sqrt(u))) ** 16
    o = 0 * u
    return r * np.cos(a), FLOOR + o, r * np.sin(a) + 0.6, glow * rings * (
        1 - u), 0.0, o, 1 + o, o


def groups(u, v, w, parts):
    """parts: (share, make(u, v, w)); each part gets its own slice of u."""
    out = [np.zeros(len(u)) for _ in range(8)]
    edge = np.cumsum([0.0] + [s for s, _ in parts])
    edge /= edge[-1]
    for j, (_, make) in enumerate(parts):
        i = np.flatnonzero((u >= edge[j]) & (u < edge[j + 1]))
        q = make((u[i] - edge[j]) / (edge[j + 1] - edge[j]), v[i], w[i])
        for k in range(8):
            out[k][i] = q[k]
    return tuple(out)


def onto(J, R, joint, frame, local, size=1.0, i=0):
    """A point given in a joint's own frame (metres) -> world."""
    return J[joint][i] + (R[frame][i] @ np.asarray(local, float).T).T * S * size


def flash(u, v, w, c, t0, t, R=0.35, glow=2.5):   # a burst of light at c
    age = t - t0
    on = (age > 0) * np.exp(-np.maximum(age, 0) / 0.09)
    p = np.asarray(c) + ball(rnd(u, 5), v) * (R * w ** 2 * (0.4 + 3 * min(
        max(age, 0), 0.3)))[:, None]
    return point(*p.T, glow * on)


def streak(u, a, b, glow=1.4):          # a bright line from a to b
    p = np.asarray(a) + (np.asarray(b) - np.asarray(a)) * u[:, None]
    return point(*p.T, glow * (0.3 + 0.7 * u))


def muzzle(J, R, size=1.0):             # where the shot leaves the barrel
    return onto(J, R, "wrist_r", "fore_r", [[0, -.2, -.035]], size)[0]


# ── intro · siren: the name, calm, no beat yet ──
def name(u, v, w, t):
    i = np.minimum((u * N).astype(int), N - 1)
    P = NAME
    face = P["nz"][i] != 0
    p = np.where(face, np.where(P["nz"][i] > 0, 0.3, 0.85), 1.1)
    glide = 0.04 * np.sin(0.8 * t + 2 * P["x"][i])        # a slow breath
    return (P["x"][i], P["y"][i] + 0.35, P["z"][i] + glide, p, 0.0,
            P["nx"][i], P["ny"][i], P["nz"][i])


# ── intro: his face, drawn from a photograph ──
# hat, hair and shoulders, traced by hand around him (pixels of mj.jpg)
OUTLINE = [(25, 222), (62, 190), (116, 172), (118, 92), (136, 40), (200, 22),
           (280, 14), (346, 26), (366, 72), (376, 166), (420, 176),
           (463, 202), (463, 236), (440, 262), (398, 292), (382, 306),
           (396, 332), (404, 384), (410, 425), (424, 466), (483, 470),
           (483, 702), (0, 702), (0, 518), (42, 482), (98, 468), (94, 428),
           (90, 380), (100, 330), (114, 292), (108, 266), (60, 252),
           (30, 242)]


def portrait_points(n, height=4.5):
    img = Image.open(Path(__file__).parent / "mj.jpg").convert("L")
    m = Image.new("L", img.size)
    ImageDraw.Draw(m).polygon(OUTLINE, fill=255)
    m = np.asarray(m.filter(ImageFilter.GaussianBlur(2)), float) / 255
    a = np.asarray(img, float) / 255
    soft = np.asarray(img.filter(ImageFilter.GaussianBlur(1.0)), float) / 255
    gy, gx = np.gradient(soft)
    edge = np.clip(np.hypot(gx, gy) * 11, 0, 1) ** 1.3 * m  # creases, curls
    rim = np.clip(np.hypot(*np.gradient(m)) * 3, 0, 1)   # his outline
    fade = np.clip((690 - np.arange(a.shape[0])) / 160, 0, 1)[:, None]
    blur = np.asarray(img.filter(ImageFilter.GaussianBlur(14)), float) / 255
    tone = np.clip(a + 1.1 * (a - blur), 0, 1) ** 1.8    # features stand out
    wgt = (m * (0.05 + tone) + 0.7 * edge + 1.3 * rim) * fade
    r = np.random.default_rng(17)
    i = r.choice(wgt.size, n, p=wgt.ravel() / wgt.sum())
    y, x = np.divmod(i, a.shape[1])
    x, y = x + r.random(n), y + r.random(n)
    lum = np.clip(wgt.ravel()[i] / np.percentile(wgt, 99.5), 0, 1)
    s = height / a.shape[0]
    dx, dy = (x - 250) / 190, (y - 330) / 260           # the face bulges out
    bulge = np.sqrt(np.clip(1 - dx * dx - dy * dy, 0, 1))
    return dict(x=(x - a.shape[1] / 2) * s, y=(a.shape[0] / 2 - y) * s,
                z=-0.3 * lum - 0.25 * bulge, lum=lum)


PORTRAIT = portrait_points(N)


def portrait(u, v, w, t):
    i = np.minimum((u * N).astype(int), N - 1)
    P = PORTRAIT
    sweep = np.exp(-((P["y"][i] - 3.0 + 2.2 * t) / 0.4) ** 2)   # light passes
    p = 0.12 + 1.3 * P["lum"][i] + 0.7 * sweep
    return point(P["x"][i], P["y"][i] + 0.05, P["z"][i] + 0.015 * gauss(v, w),
                 p)


def ahead(x, z):                        # the turn that faces direction (x, z)
    return np.arctan2(-x, -z)


def lit(q, k):                          # the same shape, k times as bright
    return (*q[:3], q[3] * k, *q[4:])


def moved(q, s=1.0, d=(0, 0, 0)):       # scaled about the origin, then moved
    return (q[0] * s + d[0], q[1] * s + d[1], q[2] * s + d[2], *q[3:])


def shards(u, v, w, c, t0, t, speed=3.0, glow=1.2):
    """Bits blown out of c at t0, falling as they fly."""
    age = max(t - t0, 0)
    d = ball(rnd(u, 3), v) * (speed * (0.3 + w))[:, None]
    p = np.asarray(c) + d * age - np.array([0, 1, 0]) * 4.0 * age ** 2
    p[:, 1] = np.maximum(p[:, 1], FLOOR)
    return point(*p.T, glow * (age > 0) * np.exp(-age / 0.7))


def cuffs(u, v, w, J, R, t, snapped):
    """A ring on each wrist and a short chain between; it bursts apart."""
    left = rnd(u, 3) < 0.5
    chain = rnd(u, 5) < 0.35
    ax_r = R["fore_r"][0] @ [0, 1.0, 0]
    ax_l = R["fore_l"][0] @ [0, 1.0, 0]
    wr, wl = J["wrist_r"][0], J["wrist_l"][0]
    p1, n1 = ring(v, w, wr, ax_r, 0.05 * S, 0.012 * S)
    p2, n2 = ring(v, w, wl, ax_l, 0.05 * S, 0.012 * S)
    k = np.floor(rnd(u, 7) * 4)                 # four links of chain
    mid = wr + (wl - wr) * ((k + 0.5) / 4)[:, None]
    link_ax = np.where((k % 2 == 0)[:, None], wl - wr, [0, 0, 1.0])
    p3, n3 = ring(v, w, mid, link_ax, 0.028 * S, 0.007 * S)
    p = np.where(chain[:, None], p3, np.where(left[:, None], p2, p1))
    n = np.where(chain[:, None], n3, np.where(left[:, None], n2, n1))
    whole = look(p, n, 0.95)
    if t < snapped:
        return whole
    burst = shards(u, v, w, (wr + wl) / 2, snapped, t, speed=4.5)
    keep = np.exp(-(t - snapped) / 0.05)
    return tuple(np.asarray(burst[i]) + (np.asarray(whole[i]) - burst[i])
                 * keep for i in range(8))


I3 = np.eye(3)


def M(axis, a):                         # one rotation matrix
    return rot(axis, a)[0]


# ── real objects: scanned and modelled things (modeller/BENIOKU.txt),
#    every triangle of them strewn with grains ──
KIT = Path(__file__).parent / "modeller"


def frame_of(x, y):                     # rows: where x, y, z should point
    x = unit(np.asarray(x, float))
    z = unit(np.cross(x, y))
    return np.stack([x, np.cross(z, x), z])


def gun_frame(path):
    """The scan lies on its side: its long, middle and thin axes become
    barrel (+x, muzzle first), up, and across."""
    P = mt.load(path)[0].reshape(-1, 3)[::5]
    c = P.mean(0)
    _, V = np.linalg.eigh(np.cov((P - c).T))
    ex, ey = V[:, 2], V[:, 1]
    ex = -ex if ex[0] > 0 else ex               # muzzle sits at -x in the file
    grip = P[(P - c) @ ex < -0.08]
    ey = -ey if ((grip - c) @ ey).mean() > 0 else ey
    R = frame_of(ex, ey)
    q = (P - c) @ R.T                           # level the barrel itself
    b = q[q[:, 0] > q[:, 0].max() - 0.12]
    slope = np.polyfit(b[:, 0], b[:, 1], 1)[0]
    return M("z", -np.arctan(slope)) @ R


def hand_frame(path):
    """Fingertip at the origin, finger along +x, the back of the hand up."""
    P = mt.load(path)[0].reshape(-1, 3)
    top = P[P[:, 1] > P[:, 1].max() - 3].mean(0)          # the shoulder
    tip = P[np.linalg.norm(P - top, axis=1).argmax()]
    d = np.linalg.norm(P - tip, axis=1)
    knuckle = P[(d > 9) & (d < 13)].mean(0)
    return frame_of(tip - knuckle, [0, 1.0, 0]), tip


def tipped(s, R, tip):                  # move a fitted model: tip -> origin
    return s.moved(-((R @ tip) - s.shift) * s.scale)


BOOT = mt.Surface(KIT / "postal/source/sample.glb", size=2.7)
GUN_R = gun_frame(KIT / "revolver/colt-type_revolver.glb")
GUN = mt.Surface(KIT / "revolver/colt-type_revolver.glb", turn=GUN_R, size=2.7,
                 along=0)
DRUM = GUN.T[GUN.part == 0].reshape(-1, 3).mean(0)        # the turning drum
MUZZLE = GUN.T.reshape(-1, 3)[GUN.T.reshape(-1, 3)[:, 0] > GUN.box[1][0]
                              - 0.04].mean(0)
HAND_R, HAND_TIP = hand_frame(KIT / "el/hand_gesture_1.glb")
HAND = tipped(mt.Surface(KIT / "el/hand_gesture_1.glb", turn=HAND_R, size=2.8,
                         along=0), HAND_R, HAND_TIP)
GAVEL = mt.Surface(KIT / "tokmak/judges_gavel.glb", size=2.6, along=2)
SCALES = mt.Surface(KIT / "terazi/vintage_-__scales_of_justice.glb", size=3.7)
TV = mt.Surface(KIT / "tv_02/television_02_1k.gltf", size=2.0,
                turn=np.diag([-1.0, 1, -1]))       # screen to the camera


def model(s, u, v, w, glow=1.0, R=I3, c=(0, 0, 0), size=1.0):
    p, n = s(u, v, w)
    return look(np.asarray(c) + size * p @ R.T, n @ R.T, glow * s.shade(u, v, w))


def anchor_image(path, cache, W=330, H=300):
    """The man on the screen: the scan lit from the side and seen from the
    front, chest up, as a picture of how bright each spot is."""
    if cache.exists():
        return np.load(cache)["img"]
    s = mt.Surface(path, size=1.86)
    p, n = s.points(4_000_000)
    p, n = p * [-1, 1, -1], n * [-1, 1, -1]     # he faces the camera
    top = p[:, 1].max()
    k = H / 0.75                                # 75 cm of him, top down
    x = (p[:, 0] * k + W / 2).astype(int)
    y = ((top + 0.03 - p[:, 1]) * k).astype(int)
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    o = np.argsort(-p[ok, 2])                   # far first, near on top
    L = unit(np.array([0.45, 0.55, -0.7]))
    lam = np.clip(n[ok] @ L, 0, 1) * 0.85 + 0.15
    img = np.zeros((H, W))
    img[y[ok][o], x[ok][o]] = lam[o]
    np.savez_compressed(cache, img=img)
    return img


ANCHOR = anchor_image(
    KIT / "spiker/dennis_posed_004_-_male_standing_business_model.glb",
    Path(__file__).parent / "cikti" / "they_dont_care_anchor.npz")
SCREEN = dict(x=(-0.72, 0.72), y=(0.72, 1.66), z=-0.75)   # the glass, on TV


def broadcast(n, img=ANCHOR, seed=5):
    """Spots on the screen, more where the picture is bright, and the
    picture's own outline drawn a little brighter."""
    gy, gx = np.gradient(img)
    wgt = img ** 1.5 + 0.8 * np.clip(np.hypot(gx, gy) * 3, 0, 1) + 0.02
    r = np.random.default_rng(seed)
    i = r.choice(img.size, n, p=wgt.ravel() / wgt.sum())
    y, x = np.divmod(i, img.shape[1])
    fx = (x + r.random(n)) / img.shape[1]
    fy = (y + r.random(n)) / img.shape[0]
    return fx, fy, np.clip(wgt.ravel()[i] / np.percentile(wgt, 99), 0, 1)


PICTURE = broadcast(60000)


def lathe(v, w, prof, c, glow):
    """A turned shape: profile (height, radius) from bottom to top."""
    prof = np.asarray(prof, float)
    seg = np.diff(prof, axis=0)
    wt = np.linalg.norm(seg, axis=1) * (prof[:-1, 1] + prof[1:, 1] + 1e-3)
    k = np.minimum(np.searchsorted(np.cumsum(wt) / wt.sum(), v), len(wt) - 1)
    f = rnd(v, 3)
    y = prof[k, 0] + seg[k, 0] * f
    r = prof[k, 1] + seg[k, 1] * f
    a = 2 * PI * w
    nr, ny = seg[k, 0], -seg[k, 1]
    nl = np.hypot(nr, ny) + 1e-9
    p = np.stack([r * np.cos(a), y, r * np.sin(a)], 1) + c
    n = np.stack([nr * np.cos(a), ny, nr * np.sin(a)], 1) / nl[:, None]
    return p, n, glow


def build(u, v, w, pieces):
    """pieces: (area, make(v, w, s) -> points, facing, glow); u picks one."""
    a = np.array([x[0] for x in pieces], float)
    k = np.minimum(np.searchsorted(np.cumsum(a) / a.sum(), u), len(a) - 1)
    p, n, g = np.zeros((len(u), 3)), np.zeros((len(u), 3)), np.zeros(len(u))
    for j, (_, make) in enumerate(pieces):
        m = np.flatnonzero(k == j)
        if len(m):
            q, nn, gl = make(v[m], w[m], rnd(u[m], 9))
            p[m], n[m], g[m] = q, nn, gl
    return p, n, g


def place(q, R=I3, c=(0, 0, 0), s=1.0, glow=1.0):  # turn, size, put down
    p, n, g = q
    return look(np.asarray(c) + s * p @ R.T, n @ R.T, g * glow)


def stamp(t, hits, lift):
    """Height of something stamping down on each hit, lifted between."""
    hits = list(hits)
    prev = max([h for h in hits if h <= t], default=hits[0] - 2 * BEAT)
    nxt = min([h for h in hits if h > t], default=prev + 2 * BEAT)
    if t > nxt - 0.2:
        return lift * (1 - ((t - nxt + 0.2) / 0.2) ** 2)
    return lift * ease((t - prev - 0.12) / max(nxt - prev - 0.45, 0.1))


def crack_net(seed, n=8, reach=(2.0, 3.6)):
    """Where a slab splits: n jagged cracks out from the middle, the
    side cracks they throw off, two rough rings round the middle."""
    g = np.random.default_rng(seed)
    r = np.linspace(0, 4.5, 450)
    th = 2 * PI * (np.arange(n) + g.uniform(-0.3, 0.3, n)) / n
    side = np.cumsum(g.normal(0, 0.018, (n, len(r))), 1)   # rough at every scale
    side += 0.06 * np.sin(r * g.uniform(3, 7, (n, 1)) + g.uniform(0, 6, (n, 1)))
    ang = th[:, None] + side / np.maximum(r, 0.12)
    net = {"r": r, "ang": ang, "end": g.uniform(*reach, n)}
    segs = []                                       # side cracks: a, b, start r
    for i in range(n):
        for _ in range(g.integers(2, 5)):
            r0 = g.uniform(0.35, 0.85) * net["end"][i]
            a0 = np.interp(r0, r, ang[i])
            p = np.array([r0 * np.cos(a0), r0 * np.sin(a0)])
            d = a0 + g.choice([-1, 1]) * g.uniform(0.35, 0.9)
            run, L = 0.0, g.uniform(0.25, 1.1)
            while run < L:
                d += g.normal(0, 0.3)
                q = p + 0.05 * np.array([np.cos(d), np.sin(d)])
                segs.append((*p, *q, r0, run, L))
                p, run = q, run + 0.05
    net["segs"] = np.array(segs)
    phi = np.linspace(0, 2 * PI, 361)
    net["phi"] = phi
    net["rings"] = [0.55 + np.cumsum(g.normal(0, 0.012, 361)) - 0, 1.35 +
                    np.cumsum(g.normal(0, 0.02, 361))]
    for k in range(2):                              # close each ring up
        ring_ = net["rings"][k]
        net["rings"][k] = ring_ - (ring_[-1] - ring_[0]) * phi / (2 * PI)
    net["ring_on"] = [np.ones(361, bool),
                      np.sin(3 * phi + g.uniform(0, 6)) > -0.3]
    return net


NET = crack_net(4)
SLAB = {}


def slab(u, v, w, t, hits, c=(0.2, -0.3), size=3.4, speed=14.0):
    """A concrete floor that a blow breaks open: cracks run out from c on
    each hit, a ring caves in, the pieces settle at a slant."""
    n, R = NET["ang"].shape[0], NET["r"]
    x = c[0] + size * (2 * v - 1)
    z = c[1] + size * (2 * w - 1)
    dx, dz = x - c[0], z - c[1]
    r, phi = np.hypot(dx, dz), np.arctan2(dz, dx) % (2 * PI)
    key = (len(u), round(float(u[:7].sum()), 9))
    if key not in SLAB:                             # what never changes
        th = np.array([np.interp(r, R, NET["ang"][i]) for i in range(n)])
        gap = (phi[None] - th + PI) % (2 * PI) - PI
        k = np.argmin(np.abs(gap), 0)
        wedge = np.argmin((phi[None] - th) % (2 * PI), 0)
        s = NET["segs"]
        best = np.full(len(u), 9.0)
        bi = np.zeros(len(u), int)
        for j0 in range(0, len(s), 64):             # nearest side crack
            a, b = s[j0:j0 + 64, 0:2], s[j0:j0 + 64, 2:4]
            ab = b - a
            pt = np.stack([dx, dz], 1)[:, None]
            f = np.clip(((pt - a) * ab).sum(-1) / (ab * ab).sum(-1), 0, 1)
            d = np.linalg.norm(pt - a - f[..., None] * ab, axis=-1)
            m = d.argmin(1)
            dm = d[np.arange(len(u)), m]
            better = dm < best
            best[better], bi[better] = dm[better], m[better] + j0
        rings = [np.interp(phi, NET["phi"], q) for q in NET["rings"]]
        on = [np.interp(phi, NET["phi"], q.astype(float)) > 0.5
              for q in NET["ring_on"]]
        SLAB[key] = (np.abs(gap[k, np.arange(len(u))]) * r, np.sign(
            gap[k, np.arange(len(u))]), k, wedge, best, bi, rings, on)
    dist, sgn, k, wedge, bd, bi, rings, on = SLAB[key]
    done = [max(t - h, 0) for h in hits if t >= h]
    stage = len(done)
    grown = 0.0                                     # how far the cracks have run
    for j, age in enumerate(done):
        grown = max(grown, min(speed * age, [0.45, 0.8, 1.0][j] * 1.0))
    end = NET["end"][k] * grown
    width = (0.02 + 0.045 * stage) * np.clip(1 - r / np.maximum(end, 1e-3),
                                              0, 1) ** 0.6 + 0.004 * stage
    open_ = (dist < width) & (r < end)
    s = NET["segs"][bi]                             # side cracks follow their
    reach_r = s[:, 4] + s[:, 5]                     # parent outwards
    run = np.clip(grown * NET["end"][k] - s[:, 4], 0, None)
    w_side = 0.45 * width.max() * 0 + (0.008 + 0.012 * stage) * np.clip(
        1 - s[:, 5] / s[:, 6], 0, 1)
    open_side = (bd < w_side) & (s[:, 5] < run) & (stage > 0)
    ring_hit = np.zeros(len(u), bool)
    lip = np.zeros(len(u))
    for j, (rr, o) in enumerate(zip(rings, on)):
        if stage >= 2 + j:
            dr = np.abs(r - rr)
            wr = 0.02 + 0.015 * (stage - 1 - j)
            ring_hit |= (dr < wr) & o
            lip = np.maximum(lip, ((dr >= wr) & (dr < wr + 0.03) & o) * 1.0)
    hole = open_ | open_side | ring_hit
    edge = ((dist >= width) & (dist < width + 0.04) & (r < end)) | (
        (bd >= w_side) & (bd < w_side + 0.02) & (s[:, 5] < run) & (stage > 0))
    # the middle caves in, each wedge settles at its own slant
    tip = np.random.default_rng(9).uniform(0.4, 1.0, n)[wedge]
    sink = 0.0 + 0.05 * (stage >= 2) + 0.05 * (stage >= 3)
    inner = r < rings[0]
    drop = sink * tip * np.clip(1 - r / 1.7, 0, 1) + inner * sink * 0.8
    slope = sink * tip / 1.7 * (r < 1.7)
    nx, nz = -slope * dx / (r + 1e-6), -slope * dz / (r + 1e-6)
    tilt_in = np.random.default_rng(3).normal(0, 0.12, (16, 2))[
        (wedge * 2 + (phi % 0.8 > 0.4)) % 16] * inner[:, None] * (stage >= 2)
    nx, nz = nx + tilt_in[:, 0], nz + tilt_in[:, 1]
    y = FLOOR - drop + tilt_in[:, 0] * dx * 0.3 + tilt_in[:, 1] * dz * 0.3
    nrm = unit(np.stack([nx, 1 + 0 * nx, nz], 1))
    grain = 0.95 + 0.1 * np.sin(37 * x + 11 * np.sin(23 * z)) * np.sin(
        29 * z - 7 * x) + 0.15 * rnd(u, 13)
    fade = np.clip(1 - (np.maximum(np.abs(x - c[0]), np.abs(z - c[1])) - size
                        * 0.55) / (size * 0.45), 0, 1)
    g = grain * fade * (1 + 1.8 * edge + 1.4 * lip)
    # grains over a crack drop in and line its walls
    deep = rnd(u, 17) * (0.06 + 0.06 * stage)
    side_dir = np.stack([-np.sin(phi), np.cos(phi)], 1) * sgn[:, None]
    wall = np.where(open_[:, None], side_dir * (width - dist)[:, None], 0)
    x = np.where(hole, x + wall[:, 0], x)
    z = np.where(hole, z + wall[:, 1], z)
    y = np.where(hole, y - deep, y)
    nrm = np.where(hole[:, None], np.stack([-side_dir[:, 0], 0 * x,
                                            -side_dir[:, 1]], 1), nrm)
    g = np.where(hole, g * 0.35 * (1 - deep / 0.25), g)
    return look(np.stack([x, y, z], 1), nrm, g)


def boot(u, v, w, t):
    hits = [0.0, 2 * BEAT, 3.5 * BEAT]
    h = stamp(t, hits, 1.5)
    xs = np.arange(-3, 3.1, 1.2)
    last = max([x for x in hits if x <= t], default=0.0)

    def big(u, v, w):                       # heel comes down last
        R = M("y", 0.75) @ M("z", 0.22 * h / 1.5)
        return model(BOOT, u, v, w, 1.1, R, (-0.1, FLOOR + h, -0.3))

    def row(u, v, w):
        i = np.minimum((u * len(xs)).astype(int), len(xs) - 1)
        uu = u * len(xs) - i
        hh = np.array([stamp(t, [(k % 2) * BEAT + j * 2 * BEAT for j in
                                 range(-1, 3)], 0.7) for k in range(len(xs))])
        q = model(BOOT, uu, v, w, 0.6, M("y", 0.75), size=0.55)
        return (q[0] + xs[i], q[1] + FLOOR + hh[i], q[2] + 2.8, *q[3:])

    def cracks(u, v, w):                    # the floor splits where it lands
        k = np.floor(rnd(u, 3) * 16)
        a = 2 * PI * k / 16 + 0.3 * np.sin(7 * k)
        r = v * 3.2 * (1 - np.exp(-max(t, 0) / 0.15))
        j = 0.08 * np.sin(13 * r + k)
        c = np.array([0.2, 0, -0.3])
        x = c[0] + r * np.cos(a) - j * np.sin(a)
        z = c[2] + r * np.sin(a) + j * np.cos(a)
        wave = np.where(rnd(u, 5) < 0.3, 1.0, 0.0)
        age = t - last
        rr = 0.6 + 5 * age
        ax = 2 * PI * w
        x = np.where(wave > 0, c[0] + rr * np.cos(ax), x)
        z = np.where(wave > 0, c[2] + rr * np.sin(ax), z)
        g = np.where(wave > 0, 0.9 * np.exp(-age / 0.2), 0.9 * (1 - v) + 0.2)
        return point(x, FLOOR + 0.01 + 0 * x, z, g)
    def dust_up(u, v, w):                   # chips and dust thrown off
        q = [shards(u, v, w, (0.2, FLOOR + 0.05, -0.3), hh + 0.02, t,
                    speed=2.2, glow=0.8) for hh in hits]
        return combine(np.minimum((rnd(u, 3) * 3).astype(int), 2), *q)
    return groups(u, v, w, [
        (0.4, big),
        (0.2, row),
        (0.36, lambda u, v, w: slab(u, v, w, t, [x + 0.02 for x in hits])),
        (0.04, dust_up)])


def both_knees(J):
    """The leg that is down, mirrored onto the other side: both knees on
    the ground."""
    e = unit(J["rhipjoint"] - J["lhipjoint"])
    flip = lambda d: d - 2 * (d @ e) * e
    J = dict(J)
    for b in ("femur", "tibia", "foot", "toes"):
        J["l" + b] = J["lhipjoint"] + flip(J["r" + b] - J["rhipjoint"])
    return J


def bowed(J, a):                        # the head hangs forward by a
    e = unit(J["rhipjoint"] - J["lhipjoint"])
    o = J["lowerneck"]
    c, s = np.cos(a), np.sin(a)
    turn = lambda d: d * c + np.cross(e, d) * s + e * (e @ d) * (1 - c)
    J = dict(J)
    for k in ("upperneck", "head"):
        J[k] = o + turn(J[k] - o)
    return J


def kneeler(u, v, w, t, at, turn):
    """A man down on both knees, head low, wrists cuffed in front."""
    me = take(t, [("23_03", 2.0, 3.8, -0.6, 3.2)])
    me = bound(bowed(both_knees(me), 0.65), 1.0)
    h = {}

    def body(u, v, w):
        q, h["J"], h["R"] = people(u, v, w, MAN, posture([me], turn, 1.0),
                                   at=at)
        return q
    return groups(u, v, w, [
        (0.9, body),
        (0.1, lambda u, v, w: cuffs(u, v, w, h["J"], h["R"], t, 99.0))])


def accuse(u, v, w, t):
    target = np.array([0.0, FLOOR + 1.1, 0.4])
    head = np.array([0.0, FLOOR + 2.3, 0.4])
    n = 6
    spots = np.array([[-1.0, 0.15, -0.35], [1.0, -0.05, -0.45],    # from where
                      [-0.85, 0.75, 0.3], [0.9, 0.65, 0.2],        # each comes
                      [-0.7, -0.45, 0.45], [0.75, -0.4, 0.5]])
    come = [snap(t - (i // 2) * BEAT, 0.18) for i in range(n)]
    jab = snap(t - 3 * BEAT, 0.1) - 0.6 * snap(t - 3 * BEAT - 0.2, 0.3)

    def hands(u, v, w):                     # each fingertip aimed at his head
        i = np.minimum((u * n).astype(int), n - 1)
        p, f = HAND(u * n - i, v, w)
        fade = np.clip(1 + p[:, 0] / 2.4, 0, 1) ** 0.8   # the arm melts away
        out = [np.zeros(len(u)) for _ in range(8)]
        for k in range(n):
            m = i == k
            r = 4.6 - 2.9 * come[k] - 0.35 * jab
            c = head + unit(spots[k]) * r
            R = frame_of(head - c, [0, 1.0, 0]).T @ M("x", 0.3 * np.sin(3 * k))
            q = look(c + p[m] @ R.T, f[m] @ R.T, fade[m] * come[k] * 1.1)
            for j in range(8):
                out[j][m] = q[j]
        return tuple(out)

    def light(u, v, w):                     # a cone from above, a ring below
        f = rnd(u, 3)
        a = 2 * PI * v
        rim = rnd(w, 5) < 0.5
        r = 0.3 + 1.2 * f
        y = FLOOR + 5.0 * (1 - f)
        cone = point(target[0] + r * np.cos(a), y, target[2] + r * np.sin(a),
                     np.where(rim, 0.3, 0.1) * (0.4 + f))
        rr = np.where(rim, 1.5, 1.5 * np.sqrt(w))
        disc = point(target[0] + rr * np.cos(a), FLOOR + 0.01 + 0 * a,
                     target[2] + rr * np.sin(a), np.where(rim, 1.2, 0.25))
        return combine((rnd(u, 7) < 0.45).astype(int), cone, disc)
    return groups(u, v, w, [(0.5, hands), (0.27, lambda u, v, w: kneeler(
        u, v, w, t, (0, 0, 0.4), 0.0)), (0.18, light), (0.05, floor)])


# ── verse 1 · line 3: an old television, a man in a suit talking on it;
#    it splits into a wall of the same screen ──
def tv_shape(u, v, w, talk):
    """The set (a scanned old television), and on its glass the man in the
    suit, a dim glow and the lines of the tube."""
    pic = rnd(u, 3) < 0.45
    p, n = TV(u, v, w)
    sx, sy, sz = SCREEN["x"], SCREEN["y"], SCREEN["z"]
    glass = ((np.abs(p[:, 0]) < sx[1]) & (p[:, 1] > sy[0]) & (p[:, 1] < sy[1])
             & (p[:, 2] > -0.82))
    g = np.where(glass, 0.1, 0.55)
    i = np.minimum((rnd(u, 7) * len(PICTURE[0])).astype(int), len(PICTURE[0]) - 1)
    fx, fy, lum = PICTURE[0][i], PICTURE[1][i], PICTURE[2][i]
    hgt = sy[1] - sy[0]
    wid = hgt * ANCHOR.shape[1] / ANCHOR.shape[0]
    bob = 0.012 * talk * (fy < 0.42)            # his head moves as he talks
    x = -wid / 2 + fx * wid
    y = sy[1] - fy * hgt + bob
    back = rnd(u, 11) < 0.25                    # the empty, lit glass
    x = np.where(back, sx[0] + (sx[1] - sx[0]) * v, x)
    y = np.where(back, sy[0] + hgt * w, y)
    lines = 0.7 + 0.3 * np.cos(2 * PI * (y - sy[0]) * 38)
    gp = np.where(back, 0.14, 0.25 + 1.35 * lum) * lines
    bulge = np.clip(1 - (x / sx[1]) ** 2 - ((y - (sy[0] + sy[1]) / 2)
                                            / (hgt / 2)) ** 2, 0, 1)
    z = sz - 0.05 * bulge
    q = np.stack([x, y, z], 1)
    p = np.where(pic[:, None], q, p)
    n = np.where(pic[:, None], [0, 0, -1.0], n)
    g = np.where(pic, gp, g)
    return p - [0, 1.0, 0], n, g

def news(u, v, w, t):
    talk = 0.5 + 0.5 * np.sin(2 * PI * t / (0.5 * BEAT))
    wall = snap(t - 2 * BEAT, 0.3)
    i = np.minimum((u * 9).astype(int), 8)
    uu = u * 9 - i
    q = place(tv_shape(uu, v, w, talk), I3, (0, 0, 0), 1.25)
    gx, gy = i % 3 - 1, i // 3 - 1
    s = 1 - 0.6 * wall
    c = np.stack([gx * 2.0, gy * 1.75 + 0.3, 0 * gx], 1) * wall
    flick = 1 + 0.25 * np.exp(-((t / BEAT) % 1) / 0.1)
    return (q[0] * s + c[:, 0], q[1] * s + c[:, 1] + 0.2 * (1 - wall),
            q[2] * s + c[:, 2], q[3] * flick, *q[4:])


def glass_net(seed, holes):
    """Bullet holes in a pane: straight runs of crack out of each with
    sharp turns, and short bridges between them in rough rings."""
    g = np.random.default_rng(seed)
    r = np.linspace(0, 3.0, 300)
    out = []
    for c, big in holes:
        n = int(g.integers(11, 15))
        th = 2 * PI * (np.arange(n) + g.uniform(-0.35, 0.35, n)) / n
        bend = np.repeat(g.normal(0, 0.22, (n, 10)), 30, 1)
        ang = th[:, None] + np.cumsum(bend * 0.01, 1) / np.maximum(r, 0.05)
        rho = big * np.array([0.13, 0.3, 0.55, 0.9]) * g.uniform(
            0.8, 1.2, (n, 4))
        on = g.random((n, 4)) < [0.9, 0.8, 0.6, 0.4]
        out.append(dict(c=np.array(c), n=n, ang=ang, r=r, rho=rho, on=on,
                        end=big * g.uniform(0.8, 2.6, n)))
    return out


PANE_C = np.array([2.0, 0.1, 0.0])               # the pane: centre, across, up
PANE_A = np.array([-0.565, 0.0, 0.825])
PANE_N = np.cross(PANE_A, [0, 1.0, 0])
HOLES = [((-0.3, 0.35), 1.0), ((0.4, -0.25), 0.75)]
GLASS = glass_net(12, HOLES)
PIECES = {}


def on_pane(a, b, depth=0.0):
    return (PANE_C + a[:, None] * PANE_A + b[:, None] * [0, 1.0, 0]
            + np.asarray(depth)[..., None] * PANE_N)


def pane(u, v, w, t, shots, burst, half=(1.5, 1.6)):
    """A pane of glass shot twice: a hole, a crushed ring, a web of cracks
    that catch the light; then it bursts and every piece tumbles."""
    grown = [np.clip(28 * (t - s - 0.03), 0, 1) for s in shots]
    part = np.minimum((rnd(u, 3) * 10).astype(int), 9)
    a = (2 * v - 1) * half[0]                   # the glass itself
    b = (2 * w - 1) * half[1]
    depth = np.where(rnd(u, 5) < 0.5, -0.015, 0.015)
    glow = 0.06 + 0.12 * np.exp(-((a + b - 0.6) / 0.35) ** 2)
    edge = (np.abs(a) > half[0] - 0.03) | (np.abs(b) > half[1] - 0.03)
    glow = np.where(edge, 0.7, glow)
    for k, net in enumerate(GLASS):             # lines of the web
        m = (part >= 3 + 3 * k) & (part < 6 + 3 * k)
        if not m.any():
            continue
        s = rnd(u[m], 7)
        ring_ = s < 0.35
        i = np.minimum((rnd(u[m], 11) * net["n"]).astype(int), net["n"] - 1)
        rr = v[m] * net["end"][i] * grown[k]
        ri = np.minimum((rr / 0.01).astype(int), 299)
        th = net["ang"][i, ri]
        j = np.minimum((rnd(u[m], 13) * 4).astype(int), 3)
        rho = net["rho"][i, j]
        i2 = (i + 1) % net["n"]
        r_i = np.minimum((rho / 0.01).astype(int), 299)
        a0, a1 = net["ang"][i, r_i], net["ang"][i2, r_i]
        a1 = a0 + (a1 - a0) % (2 * PI)
        f = v[m]
        tha = a0 + (a1 - a0) * f
        rha = rho * (1 - 0.1 * np.sin(PI * f))
        reach = np.minimum(net["end"][i], net["end"][i2]) * grown[k]
        live = np.where(ring_, net["on"][i, j] & (rho < reach)
                        & (t > shots[k] + 0.05 + 0.03 * j), rr > 0.02)
        th = np.where(ring_, tha, th)
        rr = np.where(ring_, rha, rr)
        c = net["c"]
        a[m] = c[0] + rr * np.cos(th)
        b[m] = c[1] + rr * np.sin(th)
        glint = 0.9 + 0.9 * np.abs(np.cos(2 * (th - 0.7))) ** 3
        glow[m] = np.where(live, glint * (1.1 - 0.4 * v[m]), 0.0)
        depth[m] = (2 * rnd(u[m], 17) - 1) * 0.015
    crush = part == 2                           # powder round each hole
    k = (rnd(u, 19) < 0.55).astype(int)
    cx = np.array([h[0][0] for h in HOLES])[k]
    cy = np.array([h[0][1] for h in HOLES])[k]
    rc = (0.035 + 0.13 * np.sqrt(w)) * np.array([1, 0.8])[k]
    ac = 2 * PI * rnd(v, 3)
    hit = np.array([t > s for s in shots])[k]
    a = np.where(crush, cx + rc * np.cos(ac), a)
    b = np.where(crush, cy + rc * np.sin(ac), b)
    glow = np.where(crush, hit * (1.8 - 6 * (rc - 0.035)) * (0.5 + rnd(u, 23)),
                    glow)
    for (c, big), s in zip(HOLES, shots):       # the holes themselves
        glow = np.where((np.hypot(a - c[0], b - c[1]) < 0.035 * big) & (t > s),
                        0.0, glow)
    p = on_pane(a, b, depth)
    n = np.broadcast_to(-PANE_N, p.shape).copy()
    if t > burst:
        p, n, glow = tumble(u, a, b, p, n, glow, t - burst)
    return look(p, n, glow)


def tumble(u, a, b, p, n, glow, age):
    """Each piece of the pane flies off on its own, turning as it goes."""
    key = (len(u), round(float(u[:7].sum()), 9))
    if key not in PIECES:
        d = [np.hypot(a - h[0][0], b - h[0][1]) / h[1] for h in HOLES]
        k = (d[1] < d[0]).astype(int)
        cell = np.zeros(len(a), int)
        mid = np.zeros((len(a), 2))
        for j, net in enumerate(GLASS):
            m = k == j
            c = net["c"]
            r = np.hypot(a[m] - c[0], b[m] - c[1])
            phi = np.arctan2(b[m] - c[1], a[m] - c[0])
            ri = np.minimum((r / 0.01).astype(int), 299)
            gap = (phi[None] - net["ang"][:, ri]) % (2 * PI)
            sec = gap.argmin(0)
            rho = net["rho"][sec]
            ring_ = (r[:, None] > rho).sum(1)
            lo = np.where(ring_ > 0, rho[np.arange(len(sec)),
                                         np.maximum(ring_ - 1, 0)], 0)
            hi = np.where(ring_ < 4, rho[np.arange(len(sec)),
                                         np.minimum(ring_, 3)], lo + 0.8)
            rm = (lo + hi) / 2
            am = net["ang"][sec, np.minimum((rm / 0.01).astype(int), 299)] + (
                PI / net["n"])
            cell[m] = j * 1000 + sec * 10 + ring_
            mid[m] = np.stack([c[0] + rm * np.cos(am), c[1] + rm * np.sin(am)],
                              1)
        PIECES[key] = cell, mid
    cell, mid = PIECES[key]
    rs =np.random.default_rng(1).random((2000, 6))[cell % 2000]
    axis = unit(rs[:, :3] - 0.5)
    spin = (4 + 10 * rs[:, 3]) * age
    c0 = on_pane(mid[:, 0], mid[:, 1])
    out = unit(np.stack([mid[:, 0] + 0.01, mid[:, 1]], 1) - [0.05, 0.05])
    vel = (np.array([1.0, 0, 0]) * (2 + 3 * rs[:, 4:5]) + PANE_A * out[:, :1]
           * 1.2 + [0, 1.0, 0] * (out[:, 1:2] * 1.2 + 0.6))
    q = p - c0
    cs, sn = np.cos(spin)[:, None], np.sin(spin)[:, None]

    def turn(x):                                # Rodrigues, one axis a piece
        return (x * cs + np.cross(axis, x) * sn
                + axis * (axis * x).sum(1, keepdims=True) * (1 - cs))
    p = c0 + turn(q) + vel * age - np.array([0, 1, 0]) * 4.5 * age ** 2
    n = turn(n)
    L = unit(np.array([-0.4, 0.8, -0.5]))
    flash_ = np.abs(n @ L) ** 12
    glow = (glow + 0.15 + 1.4 * flash_) * np.exp(-age / 0.9)
    return p, n, glow


def revolver(u, v, w, t):
    shots = [0.0, 0.5 * BEAT]
    hits = [on_pane(np.array([h[0][0]]), np.array([h[0][1]]))[0]
            for h in HOLES]
    fired = sum(t >= s for s in shots)
    kick = sum(0.35 * np.exp(-max(t - s, 0) / 0.09) * (t >= s) for s in shots)
    drum = PI / 3 * sum(snap(t - s - 0.1, 0.12) for s in shots)
    cock = 1 - sum(np.exp(-max(t - s, 0) / 0.05) * (t >= s) for s in shots)
    R = M("y", 0.25) @ M("z", kick)
    gc = np.array([-2.3, -0.85, -0.2])
    muzzle = gc + R @ MUZZLE
    burst = 2 * BEAT

    def gun(u, v, w):                       # the drum turns a chamber a shot
        p, n = GUN(u, v, w)
        on = (GUN.part[GUN.which(u)] == 0)[:, None]
        T = M("x", drum)
        p = np.where(on, DRUM + (p - DRUM) @ T.T, p)
        n = np.where(on, n @ T.T, n)
        return look(gc + p @ R.T, n @ R.T, 0.9 * GUN.shade(u, v, w))

    def glass(u, v, w):                     # the pane, its web, its pieces
        return pane(u, v, w, t, [s + 0.06 for s in shots], burst)

    def fire(u, v, w):
        line = [streak(u, muzzle, h, 1.6 * ((t > s) & (t < s + 0.07)))
                for s, h in zip(shots, hits)]
        q = [flash(u, v, w, muzzle, s, t, R=0.5) for s in shots]
        part = np.minimum((rnd(u, 3) * 4).astype(int), 3)
        return combine(part, *q, *line)
    return groups(u, v, w, [
        (0.5, gun),
        (0.42, glass),
        (0.08, fire)])


def crowd(u, v, w, t, move, cols=9, rows=8, size=0.3, gap=0.85, deep=1.0,
          z0=-0.4, body=MAN, seed=11, fist=0.9):
    """Rows of people on the ground; move(row, me, at, turn) gives each one
    its own recorded body (me: 0..1, a little different for everyone)."""
    n = cols * rows
    i = np.arange(n)
    c, r = i % cols, i // cols
    g = np.random.default_rng(seed)
    x = (c - (cols - 1) / 2) * gap * (1 + 0.08 * r) + g.normal(0, 0.22, n)
    x += 0.5 * gap * (r % 2)
    z = z0 + r * deep + g.normal(0, 0.25, n)
    at = np.stack([x, 0 * x, z], 1)
    me, turn = g.random(n), g.normal(0, 0.12, n)
    go = [move(r[k], me[k], at[k], turn[k]) for k in range(n)]
    q = people(u, v, w, body, posture(go, turn, fist), n, at, size)[0]
    who = np.minimum((u * n).astype(int), n - 1)
    fade = 2.6 - 1.6 * r[who] / rows            # the far rows sink in the dark
    return lit(q, fade)


def beat_in(t):                         # beat index and how far into it
    k = np.floor(t / BEAT)
    return k, t / BEAT - k


# ── chorus 1: a crowd stamps and claps together, step by step closer ──
def stomp(u, v, w, t):
    return crowd(u, v, w, t, lambda r, me, at, turn: steps(
        "138_01", MARCH, t - 0.06 * me, 0.3), z0=-0.3)


# ── chorus 1, second half: fists go up row by row and punch the air ──
def fists(u, v, w, t):
    k, f = beat_in(t)
    punch = np.exp(-f / 0.15)

    def move(r, me, at, turn):
        up = ease((t - 0.07 * r - 0.05 * me) / 0.45)
        return fist_up(jumping(t - 0.04 * me), "r", up * (0.7 + 0.3 * punch))
    return crowd(u, v, w, t, move, z0=-1.5)


# ── verse 2 · line 1: giant handcuffs jerked apart beat by beat until the
#    chain between them snaps ──
def cuff_shape(u, v, w):
    return build(u, v, w, [
        (3.0, lambda v, w, s: (*ring(v, w, [0, 0, 0], [0, 0, 1], 0.72, 0.11),
                               0.9)),
        (1.4, lambda v, w, s: ring_arc(v, w, s)),
        (0.7, lambda v, w, s: (*box(s, v, w, (0.0, 0.85, 0), (0.2, 0.16, 0.13)),
                               0.8)),
        (0.4, lambda v, w, s: (*ring(v, w, [0.0, 1.12, 0], [1, 0, 0], 0.14,
                                     0.04), 1.0))])


def ring_arc(v, w, s):                  # the toothed arm over the ring
    a = PI * (1.15 + 0.7 * v)
    c = np.stack([0.86 * np.cos(a), 0.86 * np.sin(a), 0 * a], 1)
    p, n = ring(rnd(v, 3), w, c, np.stack([-np.sin(a), np.cos(a), 0 * a], 1),
                0.0, 0.07)
    teeth = np.cos(60 * a) > 0.6
    return p, n, np.where(teeth, 1.4, 0.85)


def shackles(u, v, w, t):
    pulls = [0.0, BEAT, 2 * BEAT]
    snapped = 3 * BEAT
    gap = 1.7 + sum(0.35 * snap(t - p, 0.08) for p in pulls)
    taut = min(1.0, (gap - 1.7) / 1.05)
    shiver = 0.03 * taut * np.sin(90 * t) * (t < snapped)
    gone = max(t - snapped, 0)
    n_links = 5

    def cuffs(u, v, w):
        side = np.where(u < 0.5, -1.0, 1.0)
        uu = np.where(u < 0.5, 2 * u, 2 * u - 1)
        q = cuff_shape(uu, v, w)
        out = place(q, I3, (0, 0, 0), 1.0, 1 + 0.4 * taut)
        x0 = side * (gap + 0.72) + side * 4.5 * gone
        spin = side * 5 * gone
        c, s = np.cos(spin), np.sin(spin)
        x = out[0] * side
        y = out[1] - 1.12
        return (x * c - y * s + x0, x * s + y * c + 0.4 - 3 * gone ** 2,
                out[2], out[3], out[4], out[5] * side, out[6], out[7])

    def chain(u, v, w):                     # links hang, then pull straight
        k = np.minimum((u * n_links).astype(int), n_links - 1)
        f = (k + 0.5) / n_links
        x = -gap + 2 * gap * f
        sag = 0.9 * (1 - taut) ** 1.5
        y = 0.4 - sag * (1 - (2 * f - 1) ** 2) + shiver * np.sin(9 * k)
        flat = k % 2 == 0
        axis = np.where(flat[:, None], [0, 0, 1.0], [0, 1.0, 0])
        c = np.stack([x, y, 0 * x], 1)
        p, n = ring(v, w, c, axis, 0.2, 0.055)
        p[:, 0] = c[:, 0] + (p[:, 0] - c[:, 0]) * 1.8 * gap / 2.75
        side = np.sign(x)
        p = p + np.stack([side * 4.5 * gone, -3 * gone ** 2 + 0 * x, 0 * x], 1)
        q = look(p, n, 0.9 + 0.6 * taut)
        if t < snapped:
            return q
        mid = k == n_links // 2
        b = shards(u, v, w, (0, 0.4, 0), snapped, t, speed=4.0, glow=1.6)
        return tuple(np.where(mid, b[i], q[i]) for i in range(8))
    return moved(groups(u, v, w, [
        (0.66, cuffs),
        (0.27, chain),
        (0.07, lambda u, v, w: flash(u, v, w, (0, 0.4, 0), snapped, t, R=0.9,
                                     glow=2.5))]), 0.62, (0, 0.1, 0))


# ── a candle burnt low: a soft pool on top, the rim sagging where wax
#    spills, runs of wax down the side that end in beads, a puddle below ──
CR, CTOP = 0.5, -0.1


def drip_set(n=11):
    g = np.random.default_rng(21)
    a = 2 * PI * (np.arange(n) + g.uniform(-0.3, 0.3, n)) / n
    L = g.uniform(0.25, 1.9, n) ** 1.2
    L[g.random(n) < 0.25] = 2.15                # a few reach the floor
    return a, L, g.uniform(0.07, 0.11, n), g.uniform(0, 6, n)


DRIP_A, DRIP_L, DRIP_R, DRIP_K = drip_set()
NEW_A = np.array([-1.75, -1.45, -1.62])        # runs that start on screen
NEW_L = np.array([1.1, 0.8, 1.5])


def rim(a):
    """How high the wall stands all round; it sags where wax spills."""
    y = CTOP + 0.05 * np.sin(3 * a + 1) + 0.03 * np.sin(7 * a + 2)
    for s in list(DRIP_A) + list(NEW_A):
        y = y - 0.07 * np.exp(-(((a - s + PI) % (2 * PI) - PI) / 0.12) ** 2)
    return y


def wax(u, v, w, run):
    def wall(v, w, s):                      # the side, softly uneven
        a = 2 * PI * w
        top = rim(a)
        y = FLOOR + (top - FLOOR) * v
        r = CR + 0.012 * np.sin(9 * a + 3 * y) + 0.008 * np.sin(23 * y)
        p = np.stack([r * np.cos(a), y, r * np.sin(a)], 1)
        n = np.stack([np.cos(a), 0 * a, np.sin(a)], 1)
        warm = 0.4 + 0.7 * np.exp(-(top - y) / 0.35)    # lit from inside
        return p, n, warm

    def pool(v, w, s):                      # the melted dish on top
        a = 2 * PI * w
        r = (CR - 0.05) * np.sqrt(v)
        y = rim(a) - 0.03 - 0.1 * (1 - (r / (CR - 0.05)) ** 2)
        p = np.stack([r * np.cos(a), y, r * np.sin(a)], 1)
        tilt = 0.4 * r / CR
        n = unit(np.stack([-tilt * np.cos(a), 1 + 0 * a, -tilt * np.sin(a)], 1))
        return p, n, 1.25

    def lip(v, w, s):                       # the soft rolled edge
        a = 2 * PI * v
        b = PI * (w - 0.25)
        c = np.stack([(CR - 0.02) * np.cos(a), rim(a), (CR - 0.02) * np.sin(a)], 1)
        out = np.stack([np.cos(a), 0 * a, np.sin(a)], 1)
        n = out * np.cos(b)[:, None] + [0, 1.0, 0] * np.sin(b)[:, None]
        return c + 0.035 * n, n, 1.1

    def runs(v, w, s):                      # every run of wax, bead at the end
        n0 = len(DRIP_A)
        k = np.minimum((rnd(s, 3) * (n0 + len(NEW_A))).astype(int),
                       n0 + len(NEW_A) - 1)
        new = k >= n0
        kk = np.minimum(k, n0 - 1)
        j =np.clip(k - n0, 0, len(NEW_A) - 1)
        a0 = np.where(new, NEW_A[j], DRIP_A[kk])
        L = np.where(new, NEW_L[j] * np.asarray(run)[j], DRIP_L[kk])
        r0 = np.where(new, 0.09, DRIP_R[kk])
        ph = np.where(new, 1.0 + j, DRIP_K[kk])
        top = rim(a0)
        L = np.minimum(L, top - FLOOR - 0.02)
        bead = r0 * 1.35
        f = v * (1 + bead / np.maximum(L, 1e-3))  # past 1: the bead's far side
        s_ = np.minimum(f, 1)
        r = r0 * (0.75 + 0.6 * np.exp(-s_ / 0.12)) * (
            1 + 0.25 * np.exp(-((s_ - 0.4 - 0.2 * np.sin(ph)) / 0.06) ** 2))
        e = bead / np.maximum(L, 1e-3)
        d = (f - (1 - 0.0)) / np.maximum(e, 1e-3)
        cap = bead * np.sqrt(np.clip(1 - (np.clip(d, -1, 1)) ** 2, 0, 1))
        r = np.where(f > 1 - e, np.maximum(r * (f <= 1), cap), r)
        a = a0 + 0.06 * np.sin(4 * s_ * L + ph) * s_
        y = top - L * f
        th = PI * (w - 0.5) * 1.1              # the outer half of the run
        out = np.stack([np.cos(a), 0 * a, np.sin(a)], 1)
        side = np.stack([-np.sin(a), 0 * a, np.cos(a)], 1)
        n = out * np.cos(th)[:, None] + side * np.sin(th)[:, None]
        c = out * (CR + 0.55 * r)[:, None] + np.stack([0 * a, y, 0 * a], 1)
        p = c + n * r[:, None]
        live = (L > 0.02)
        return p, n, np.where(live, 1.35 + 0.5 * (f > 1 - e), 0.0)

    def puddle(v, w, s):                    # what ran down, spread out below
        a = 2 * PI * w
        lobes = sum(0.22 * np.exp(-(((a - q + PI) % (2 * PI) - PI) / 0.25) ** 2)
                    for q, L in zip(DRIP_A, DRIP_L) if L > 2)
        R = CR + 0.16 + 0.05 * np.sin(5 * a + 1) + lobes
        r = CR + (R - CR) * np.sqrt(v)
        h = 0.07 * (1 - ((r - CR) / (R - CR)) ** 2) ** 0.5
        p = np.stack([r * np.cos(a), FLOOR + h, r * np.sin(a)], 1)
        slope = 0.6 * (r - CR) / (R - CR)
        n = unit(np.stack([slope * np.cos(a), 1 + 0 * a, slope * np.sin(a)], 1))
        return p, n, 0.85

    def wick(v, w, s):
        y0 = rim(np.array([0.0]))[0] - 0.12
        bend = np.stack([0.06 * v ** 2, 0 * v, 0 * v], 1)
        p, n = rod(v, w, [0, y0, 0], [0, y0 + 0.24, 0], 0.018)
        return p + bend, n, np.where(v > 0.75, 1.6, 0.7)
    return build(u, v, w, [(5.4, wall), (0.75, pool), (0.6, lip), (3.6, runs),
                           (1.6, puddle), (0.06, wick)])


# ── verse 2 · line 2: a candle flame; shots tear through it, it bends
#    almost out, then flares up taller than before ──
def candle(u, v, w, t):
    shots = [BEAT, 2 * BEAT]
    gust = sum(np.exp(-max(t - s, 0) / 0.3) * (t > s) for s in shots)
    flare = snap(t - 3 * BEAT, 0.25)
    H = (1.0 - 0.55 * min(gust, 1)) * (1 + 0.7 * flare)
    lean = 0.9 * min(gust, 1.2)

    def body(u, v, w):
        run = [snap(t - s - 0.15, 0.9) for s in shots] + [
            snap(t - 3 * BEAT - 0.1, 0.8)]
        return place(wax(u, v, w, run))

    def flame(u, v, w):                     # a teardrop of light
        h = u ** 0.8
        rr = 0.62 * np.sqrt(h) * (1 - h) ** 0.9 * (0.8 + 0.4 * flare)
        r = rr * np.sqrt(w)
        a = 2 * PI * v
        sway = 0.05 * np.sin(13 * t + 6 * h) * h + lean * h ** 1.6
        y = 0.12 + 1.3 * H * h
        core = 1 - r / (rr + 1e-6)
        g = (0.5 + 1.6 * core) * (1.2 - 0.6 * h) * (1 + 0.6 * flare)
        return point(sway + r * np.cos(a), y, r * np.sin(a), g)

    def sparks(u, v, w):
        q = [shards(u, v, w, (0.1, 0.7, 0), s + 0.04, t, speed=2.5, glow=1.3)
             for s in shots]
        q.append(shards(u, v, w, (0, 1.4, 0), 3 * BEAT, t, speed=2.0,
                        glow=1.0))
        part = np.minimum((rnd(u, 3) * 3).astype(int), 2)
        lines = [streak(u, (-4.5, 0.7, -0.1), (4.5, 0.7, 0.1),
                        1.6 * ((t > s - 0.05) & (t < s + 0.05))) for s in shots]
        return combine(np.minimum((rnd(u, 5) * 5).astype(int), 4), *q, *lines)

    def glow(u, v, w):                      # faint light around it
        p = np.array([0, 0.7 * H + 0.2, 0]) + ball(v, w) * (
            (0.5 + 1.4 * u) * H)[:, None]
        return point(*p.T, 0.06 * (1 + flare))
    return groups(u, v, w, [(0.42, body), (0.38, flame), (0.08, sparks),
                            (0.08, glow), (0.04, floor)])


# ── verse 2 · line 3: a judge's gavel slams on its block; the scales
#    beside it tip further with every blow ──
def court(u, v, w, t):
    hits = [BEAT, 3 * BEAT]
    up = stamp(t, hits, 1.0)
    tilt = 0.12 + 0.18 * sum(snap(t - h, 0.1) for h in hits)
    wob = sum(0.08 * np.exp(-max(t - h, 0) / 0.3) * np.sin(14 * (t - h))
              * (t > h) for h in hits)
    tilt += wob
    block = np.array([1.3, FLOOR, -0.4])
    last = max([h for h in hits if h <= t], default=-9.0)
    G = M("y", -0.6)                            # both seen from the corner
    S = M("y", 0.45)

    def gavel(u, v, w):                     # the head swings up off its block
        p, n = GAVEL(u, v, w)
        on = (GAVEL.part[GAVEL.which(u)] == 0)[:, None]
        T = M("x", -0.9 * up)
        piv = np.array([0, 0.12, GAVEL.box[0][2]])
        p = np.where(on, piv + (p - piv) @ T.T, p)
        n = np.where(on, n @ T.T, n)
        return look(block + p @ G.T, n @ G.T, 0.9 * GAVEL.shade(u, v, w))

    def scales(u, v, w):                    # the beam tips, the pans hang on
        p, n = SCALES(u, v, w)
        k = SCALES.part[SCALES.which(u)]
        lo, hi = SCALES.box
        piv = np.array([0, 2.75, 0])
        T = M("z", -tilt)
        beam = np.isin(k, (1, 4))[:, None]
        p2 = np.where(beam, piv + (p - piv) @ T.T, p)
        n = np.where(beam, n @ T.T, n)
        tip = np.stack([np.sign(p[:, 0]) * 2.2, 2.65 + 0 * p[:, 0], 0 * p[:, 0]], 1)
        drop = piv + (tip - piv) @ T.T - tip
        hang = np.isin(k, (0, 2, 3))[:, None]
        p2 = np.where(hang, p + drop, p2)
        return look(np.array([-1.3, FLOOR, 0.7]) + p2 @ S.T, n @ S.T,
                    0.95 * SCALES.shade(u, v, w))
    def hit(u, v, w):
        age = t - last
        a = 2 * PI * v
        r = 0.8 + 5 * age
        q = point(block[0] + r * np.cos(a), FLOOR + 0.01 + 0 * a,
                  block[2] + r * np.sin(a), 1.0 * np.exp(-age / 0.2) * (age > 0))
        b = shards(u, v, w, block + [0, 0.4, 0], last, t, speed=3.0, glow=1.0)
        return combine((rnd(u, 3) < 0.5).astype(int), q, b)
    return groups(u, v, w, [(0.36, gavel), (0.46, scales), (0.1, hit),
                            (0.08, floor)])


# ── verse 2 · line 4: a chessboard cracks down the middle; the halves
#    pull apart, one all light, one all dark; one pawn stands in between ──
def chess(u, v, w, t):
    crack_t, part_t = BEAT, 2 * BEAT
    lit_crack = snap(t - crack_t, 0.08)
    apart = snap(t - part_t, 0.35)
    sort = snap(t - part_t - 0.2, 0.4)
    beam_on = snap(t - 3 * BEAT, 0.2)
    top = FLOOR + 0.15
    sq = 0.6

    def board(u, v, w):
        i, j = np.floor(u * 8), np.floor(rnd(u, 3) * 8)
        x = (i - 4 + v) * sq
        z = (j - 4 + w) * sq
        cut = 0.12 * np.sin(5 * z) + 0.06 * np.sign(np.sin(11 * z))
        left = x < cut
        light = (i + j) % 2 == 0
        g = np.where(light, 1.0, 0.32)
        g = g + (np.where(left, 1.0, 0.32) - g) * sort
        edge = (np.abs(v - 0.5) > 0.46) | (np.abs(w - 0.5) > 0.46)
        g = g * np.where(edge, 1.4, 1.0)
        side = np.where(left, -1.0, 1.0)
        a = side * 0.22 * apart
        dx = side * 1.1 * apart
        y = top + 0 * x
        pivot = side * 2.4
        xr = pivot + (x - pivot) * np.cos(a)
        yr = y + (x - pivot) * np.sin(a) * -1
        n = np.stack([np.sin(a) * 1, np.cos(a), 0 * a], 1)
        return look(np.stack([xr + dx, yr, z], 1), n, g)

    def crack(u, v, w):
        z = -2.4 + 4.8 * u
        x = 0.12 * np.sin(5 * z) + 0.06 * np.sign(np.sin(11 * z))
        return point(x, top + 0.02 + 0 * z, z, 1.6 * lit_crack * (1 - apart))

    def pawn(u, v, w):
        q = build(u, v, w, [(1.0, lambda v, w, s: lathe(
            v, w, [(0, 0.0), (0, 0.42), (0.1, 0.42), (0.16, 0.32), (0.22, 0.3),
                   (0.3, 0.22), (0.75, 0.13), (0.82, 0.24), (0.88, 0.12),
                   (0.95, 0.15), (1.1, 0.21), (1.3, 0.15), (1.38, 0.0)],
            (0, 0, 0), 1.0))])
        lift = 0.3 * beam_on
        return place(q, I3, (0, top + lift, 0), 1.25, 1 + 0.5 * beam_on)

    def beam(u, v, w):
        f = rnd(u, 3)
        r = (0.25 + 0.5 * f) * np.sqrt(w)
        a = 2 * PI * v
        return point(r * np.cos(a), top + 5.5 * (1 - f), r * np.sin(a),
                     0.18 * beam_on * (0.4 + f))
    return groups(u, v, w, [(0.62, board), (0.06, crack), (0.22, pawn),
                            (0.1, beam)])


def fence(u, v, w, t, broke, z=-1.7):
    """Iron bars in front of the crowd; they fly off when it breaks."""
    k = np.floor(rnd(u, 3) * 20)
    rail = rnd(u, 5) < 0.25
    x = -3.8 + 0.4 * k
    p1, n1 = rod(v, w, np.stack([x, FLOOR + 0 * x, z + 0 * x], 1),
                 np.stack([x, FLOOR + 2.7 + 0 * x, z + 0 * x], 1), 0.04)
    hy = np.where(rnd(u, 7) < 0.5, FLOOR + 2.55, FLOOR + 1.3)
    p2, n2 = rod(v, w, np.stack([-3.9 + 0 * x, hy, z + 0 * x], 1),
                 np.stack([3.9 + 0 * x, hy, z + 0 * x], 1), 0.045)
    p = np.where(rail[:, None], p2, p1)
    n = np.where(rail[:, None], n2, n1)
    age = max(t - broke, 0)
    piece = np.where(rail, 20 + np.floor(rnd(u, 7) * 2), k)
    g = np.random.default_rng(3).normal(size=(22, 3))
    fly = g[piece.astype(int)] * [1.2, 0.8, 0] + [0, 1.6, -3.5]
    p = p + fly * age - np.array([0, 1, 0]) * 3.5 * age ** 2
    return look(p, n, 0.75 * np.exp(-age / 1.2))


# ── chorus 2: the crowd leans on an iron fence until it gives way ──
def surge(u, v, w, t):
    broke = BAR
    go = glide(t - broke, 0.8)
    k, f = beat_in(t)
    punch = np.exp(-f / 0.15)

    def move(r, me, at, turn):
        run = loop("141_01", 0.0, 0.62, 0.8 * t + me, 0.1)
        if r == 0:                          # the front row grips the bars
            J = loop("56_02", 13.0, 17.5, t + 4 * me)
            for g, dx in (("r", 0.15), ("l", -0.15)):
                bar_x = -3.8 + 0.4 * np.round((at[0] + dx + 3.8) / 0.4)
                T = [bar_x, FLOOR + 0.95 + 0.04 * np.sin(9 * t + 7 * me),
                     -1.68]
                J = reach(J, g, inside(J, T, turn, at, 0.3))
        else:                               # the rest jump, fists up
            J = fist_up(jumping(t - 0.04 * me), "r", 0.7 + 0.3 * punch)
        return blend(J, run, go)
    q = crowd(u, v, w, t, move, cols=10, rows=7, z0=-1.3 - 1.6 * go,
              gap=0.85, deep=1.05)
    return combine((rnd(u, 41) < 0.12).astype(int), q,
                   fence(u, v, w, t, broke))


# ── chorus 2, the end: a sea of people, every fist up, seen from above ──
def sea(u, v, w, t):
    k, f = beat_in(t)
    punch = 0.7 + 0.3 * np.exp(-f / 0.15)

    def move(r, me, at, turn):
        J = fist_up(jumping(t - 0.04 * me), "r", punch)
        return fist_up(J, "l", punch * (me < 0.35))
    return crowd(u, v, w, t, move, cols=11, rows=10, size=0.27, gap=0.72,
                 deep=0.85, z0=-0.6 + 0.3 * t / BAR)


# ── the end: the song's name, slammed in, flaring on the last hits ──
def title(u, v, w, t):
    i = np.minimum((u * N).astype(int), N - 1)
    P = TITLE
    k, f = beat_in(t)
    hit = np.exp(-f / 0.12) * (1.6 if k >= 4 else 0.7)
    face = P["nz"][i] != 0
    p = np.where(face, np.where(P["nz"][i] > 0, 0.4, 1.2), 1.5) * (1 + hit)
    return (P["x"][i], P["y"][i] + 0.3, P["z"][i], p, 0.0, P["nx"][i],
            P["ny"][i], P["nz"][i])


# how each kind of shape is lit
name.steady = portrait.steady = title.steady = 1.0
for shape in (boot, accuse, news, revolver, shackles, candle, court, chess):
    shape.solid, shape.halo_scale, shape.shake = True, 0.18, 0.5
    shape.even, shape.rim = 0.6, 1.3
for shape in (stomp, fists, surge, sea):     # small people: crisp, steady
    shape.halo_scale, shape.shake, shape.even, shape.rim = 0.1, 0.2, 0.7, 1.3
portrait.halo_scale = 0.3

# seconds into the song: (shape, start, form time, transition)
# "flow": particles stream into the next shape · "slam": burst, then snap in
TIMELINE = [
    (name, 0.0, 0.9, "flow"),           # the siren
    (portrait, 1.9, 0.9, "flow"),
    (boot, bar(0), 0.3, "slam"),        # verse 1: one bar per line
    (accuse, bar(1), 0.3, "slam"),
    (news, bar(2), 0.3, "slam"),
    (revolver, bar(3), 0.3, "slam"),
    (stomp, bar(4), 0.45, "slam"),      # chorus 1: two bars a line
    (fists, bar(6), 0.4, "slam"),
    (shackles, bar(8), 0.3, "slam"),    # verse 2
    (candle, bar(9), 0.3, "slam"),
    (court, bar(10), 0.3, "slam"),
    (chess, bar(11), 0.3, "slam"),
    (surge, bar(12), 0.45, "slam"),     # chorus 2
    (sea, bar(14), 0.45, "slam"),
    (title, bar(16), 0.3, "slam"),      # the last hits
]

# the camera cuts hard, twice a bar, every shot from its own side:
# (start, yaw, drift per second, pitch, distance, aim); pitch < 0 looks down
SHOTS = [
    (0.0, 0, 0, 0, 6.2, (0, 0, 0)),
    (1.9, 0, 0, 0, 6.0, (0, 0, 0)),
    (bar(0), 0.2, 0.05, -0.55, 7.6, (0.3, -1.6, 0.2)),        # boot
    (bar(0.5), -0.35, -0.05, -0.6, 8.0, (0.3, -1.6, 0.2)),
    (bar(1), 0, 0.05, -0.4, 7.6, (0, -0.7, 0.4)),             # accuse
    (bar(1.5), 0.45, 0.06, -0.2, 6.6, (0, -0.7, 0.4)),
    (bar(2), 0, 0.03, 0.0, 5.6, (0, 0.2, 0)),                 # news
    (bar(2.5), 0.25, -0.03, 0.05, 7.6, (0, 0.3, 0)),
    (bar(3), 0.1, 0.04, 0.02, 8.0, (-0.15, -0.2, 0)),         # revolver
    (bar(3.5), 0.7, 0.05, -0.1, 6.4, (1.2, 0, 0)),
    (bar(4), 0, 0.03, -0.5, 7.5, (0, -1.6, 2.3)),             # stomp
    (bar(4.5), 0.2, 0, -0.22, 8.0, (0, -1.2, 2.0)),
    (bar(5), -0.2, 0.05, -0.4, 7.8, (0, -1.6, 2.0)),
    (bar(5.5), 0.1, -0.05, -0.75, 8.5, (0, -2.0, 2.8)),
    (bar(6), 0, 0.03, -0.45, 7.5, (0, -1.2, 2.3)),            # fists
    (bar(6.5), 0.22, -0.04, -0.22, 8.0, (0, -0.9, 2.0)),
    (bar(7), -0.2, 0.05, -0.35, 7.8, (0, -1.2, 2.0)),
    (bar(7.5), 0.08, 0, -0.7, 8.5, (0, -1.6, 2.8)),
    (bar(8), 0, 0.04, 0.02, 7.0, (0, 0.2, 0)),                # shackles
    (bar(8.5), 0.4, 0.05, -0.12, 6.4, (0, 0.2, 0)),
    (bar(8) + 2.9 * BEAT, -0.25, 0.03, 0.05, 8.0, (0, 0.2, 0)),
    (bar(9), 0, 0.05, 0.0, 5.8, (0, 0.0, 0)),                 # candle
    (bar(9.5), 0.6, 0.05, -0.1, 5.0, (0, 0.4, 0)),
    (bar(10), 0.55, 0.04, -0.22, 8.6, (0, -0.6, 0.2)),        # court
    (bar(10.5), -0.55, 0.05, -0.3, 9.0, (-0.1, -0.5, 0.3)),
    (bar(11), 0.3, 0.05, -0.55, 8.2, (0, -1.8, 0)),           # chess
    (bar(11.5), -0.2, 0.04, -0.35, 7.0, (0, -1.6, 0)),
    (bar(12), 0, 0.03, -0.35, 7.5, (0, -1.0, 1.0)),           # surge
    (bar(12.5), 0.2, 0, -0.2, 7.0, (0, -0.8, 0.5)),
    (bar(13), -0.15, 0.05, -0.3, 7.5, (0, -1.2, 1.0)),
    (bar(13.5), 0.12, 0, -0.25, 7.5, (0, -1.2, 0.0)),
    (bar(14), 0, 0.03, -0.55, 8.0, (0, -1.6, 2.8)),           # sea
    (bar(14.5), 0.2, 0.05, -0.25, 8.5, (0, -1.2, 2.5)),
    (bar(15), -0.2, 0.06, -0.4, 8.0, (0, -1.6, 2.2)),
    (bar(15.5), 0, 0.04, -0.9, 9.0, (0, -2.0, 3.2)),
    (bar(16), 0, 0, 0, 6.2, (0, 0, 0)),                       # title
]


def camera(t):
    s0, yaw, drift, pitch, d, aim = [s for s in SHOTS if s[0] <= t + 1e-6][-1]
    e = t - s0
    return yaw + drift * e, pitch, d * (1 - 0.03 * e), aim       # slow push in


def main():
    render(__file__, N, "they_dont_care_music.wav", "they_dont_care_beats.json",
           "they_dont_care.mp4", TIMELINE, seed=7, shake=True, halo=0.2,
           sizes=True, mono=True, clean_morph=True, sharp=True,
           final_note=f"tempo {TEMPO:.0f}", hud_color="blue_white", fps=60,
           backface=0.3, camera=camera)


if __name__ == "__main__":
    main()
