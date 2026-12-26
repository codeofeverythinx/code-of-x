"""Code of X: a dancer.

Everything is 180,000 particles. The dance is read from a video: a pose model finds
the joints in every frame, a network trained on motion capture lifts them to 3D
(dance_lift.py) and the hidden moments are filled from the same beat of another bar
(dance_clean.py). Hands, feet, head and long hair swing after the bones. The body is
dressed in a smooth skin of melted capsules; every particle is a tiny mirror, like
the tiles of a disco ball.

    u, v, w : fixed random numbers per particle (0..1)
    t       : seconds since the shape started to form
"""

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

import dance_model

from parcacik_film4 import render


N = 180_000
PI = np.pi
TEMPO = 106.0                           # beats per minute, measured
BEAT = 60 / TEMPO
PHASE = 0.495                           # the first beat, seconds into the song
FLOOR = -2.3                            # where the feet stand
S = 2.35                                # world units per metre
SKIN = 0.86                             # share of the particles that dress the body
START = 2 * 60 / TEMPO                 # the dancer appears on the second beat
MOVES = np.load(Path(__file__).parent / "cikti/dance_clean.npz")
JOINTS = list(MOVES["names"])


def rnd(a, n):                          # a new random number from the same one
    return (a * n) % 1


def ball(a, b):                         # a direction, uniform on the sphere
    z = 2 * a - 1
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(2 * PI * b), r * np.sin(2 * PI * b), z], -1)


def rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


# ── the dance: one set of joints per video frame (30 a second) ──
def pose_at(t):
    f = np.clip(t * MOVES["fps"], 0, len(MOVES["joints"]) - 1.001)
    i, k = int(f), f - int(f)
    p = MOVES["joints"][i] * (1 - k) + MOVES["joints"][i + 1] * k
    root = MOVES["root"][i] * (1 - k) + MOVES["root"][i + 1] * k
    return dict(zip(JOINTS, p)), root, t


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def frame(y, x):
    """A turn whose y follows y, whose x leans toward x; forward is -z."""
    y = unit(y)
    x = unit(x - y * (x @ y))
    return np.stack([x, y, np.cross(x, y)], 1)


def bones(P, root):
    """The big bones: joints in metres, every limb hanging along its own -y."""
    J = {k: np.asarray(v, float) + root for k, v in P.items()}
    R = {"hip": frame(J["waist"] - J["pelvis"], J["hip_r"] - J["hip_l"])}
    R["chest"] = frame(J["neck"] - J["chest"], J["shoulder_r"] - J["shoulder_l"])
    for k in "rl":
        bone = lambda a, b, x: frame(J[a + k] - J[b + k], x[:, 0])
        R["arm_" + k] = bone("shoulder_", "elbow_", R["chest"])
        R["fore_" + k] = bone("elbow_", "wrist_", R["arm_" + k])
        R["thigh_" + k] = bone("hip_", "knee_", R["hip"])
        R["shin_" + k] = bone("knee_", "ankle_", R["thigh_" + k])
    return R, J


def spring(target, k, damping, dt=1 / 60, swing=False):
    """A thing that follows its target late and overshoots a little; a
    swinging one (hair) only falls behind when its target speeds up."""
    x, v = target[0].copy(), 0 * target[0]
    out = np.empty_like(target)
    pace = np.gradient(target, dt, axis=0) if swing else 0 * target
    for i, g in enumerate(target):
        v += (k * (g - x) - 2 * damping * np.sqrt(k) * (v - pace[i])) * dt
        x = x + v * dt
        out[i] = x
    return out


# ── what follows the bones: hands, feet and head swing after them ──
F60 = int(len(MOVES["joints"]) / MOVES["fps"] * 60) + 2
FRAMES = [bones(*pose_at(f / 60)[:2]) for f in range(F60)]
beats = (np.arange(F60) / 60 - PHASE) % BEAT      # seconds since the beat
LATE = {}
for k in "rl":
    fore = np.array([-R["fore_" + k][:, 1] for R, _ in FRAMES])
    ahead = np.array([-R["fore_" + k][:, 2] for R, _ in FRAMES])
    flick = 0.35 * np.exp(-beats / 0.15)[:, None]      # a snap on every beat
    LATE["hand_" + k] = unit(spring(fore - flick * ahead, 260, 0.35))
    lift = np.array([J["ankle_" + k][1] for _, J in FRAMES]) - 0.1
    LATE["point_" + k] = spring(1.1 * np.clip(lift / 0.18, 0, 1), 220, 0.45)
    back = np.array([R["thigh_" + k][:, 2] for R, _ in FRAMES]) * [1, 0, 1]
    LATE["heel_" + k] = unit(spring(unit(back), 120, 0.7))
up = np.array([0.55 * R["chest"][:, 1] + [0, 0.45, 0] for R, _ in FRAMES])
LATE["head"] = unit(spring(unit(up), 160, 0.4))


def late(name, t):
    f = np.clip(t * 60, 0, F60 - 1.001)
    i, k = int(f), f - int(f)
    return LATE[name][i] * (1 - k) + LATE[name][i + 1] * k


def skeleton(P, root, t):
    """Big bones from the clip, then the hands, feet and head that follow."""
    R, J = bones(P, root)
    nod = 0.04 + 0.07 * max(0.0, np.cos(2 * PI * (t - PHASE) / BEAT)) ** 3
    R["head"] = frame(late("head", t), R["chest"][:, 0]) @ rot("x", -nod)
    for k in "rl":
        hand = late("hand_" + k, t)
        bent = hand @ -R["fore_" + k][:, 1]            # a wrist bends so far
        hand = unit(hand + max(0, 0.45 - bent) * -R["fore_" + k][:, 1])
        R["hand_" + k] = frame(-hand, R["fore_" + k][:, 0])
        up = np.array([0, 1.0, 0])
        R["foot_" + k] = (frame(up, np.cross(up, late("heel_" + k, t)))
                          @ rot("x", -late("point_" + k, t)))     # toes reach down
    return R, J


# ── the body: a rigged model, its bones turned to follow the dance ──
MODEL = dance_model.load()
NAMES, HEAD0, PARENT = MODEL["NAMES"], MODEL["HEAD"], MODEL["PARENT"]
B = {n: i for i, n in enumerate(NAMES)}
d0 = lambda a, b: unit(HEAD0[B[b]] - HEAD0[B[a]])      # a bone's way at rest
UP = np.array([0, 1.0, 0])
REST = {"hip": frame(d0("Hips", "Spine"), d0("LeftUpLeg", "RightUpLeg")),
        "chest": frame(d0("Spine2", "Neck"), d0("LeftArm", "RightArm"))}
REST["head"] = frame(d0("Head", "HeadTop_End"), REST["chest"][:, 0])
for k, side in (("l", "Left"), ("r", "Right")):
    back = -d0(side + "Foot", side + "ToeBase") * [1, 0, 1]
    REST["foot_" + k] = frame(UP, np.cross(UP, back))


def swing(a, b):
    """The smallest turn that takes direction a onto direction b."""
    v, c = np.cross(a, b), a @ b
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c + 1e-9)


def blend(A, Bm, s):
    """A turn part of the way from A to Bm (one turn or a stack)."""
    r = Rotation.from_matrix(np.swapaxes(A, -1, -2) @ Bm).as_rotvec()
    return A @ Rotation.from_rotvec(s * r).as_matrix()


def limit(A, Bm, most):
    """Bm, but turned at most this far (radians) from A: a spine bends only so.
    Works on one turn or on a stack of them."""
    r = Rotation.from_matrix(np.swapaxes(A, -1, -2) @ Bm).as_rotvec()
    r *= np.minimum(1, most / (np.linalg.norm(r, axis=-1, keepdims=True) + 1e-9))
    return A @ Rotation.from_rotvec(r).as_matrix()


def pose_model(t):
    """Every bone's turn and start for the moment t of the song."""
    R, J = skeleton(*pose_at(t))
    turn = {k: R[k] @ REST[k].T for k in ("hip", "chest", "head")}
    turn["chest"] = limit(turn["hip"], turn["chest"], 0.8)
    turn["head"] = limit(turn["chest"], turn["head"], 0.9)
    G = np.zeros((len(NAMES), 3, 3))
    for i, n in enumerate(NAMES):
        k = "l" if n.startswith("Left") else "r"
        part = n.replace("Left", "").replace("Right", "")
        up = G[PARENT[i]] if PARENT[i] >= 0 else None
        aim = lambda a, b, way: swing(up @ d0(a, b), unit(way)) @ up
        if n in ("", "Hips"):
            G[i] = turn["hip"]
        elif part.startswith("Spine"):
            G[i] = blend(turn["hip"], turn["chest"], (int(part[5:] or 0) + 1) / 3)
        elif n == "Neck":
            G[i] = blend(turn["chest"], turn["head"], 0.5)
        elif n.startswith("Head"):
            G[i] = turn["head"]
        elif part == "Arm":
            G[i] = aim(n, "ForeArm".join(n.rsplit("Arm", 1)),
                       J["elbow_" + k] - J["shoulder_" + k])
        elif part == "ForeArm":
            G[i] = aim(n, n.replace("ForeArm", "Hand"),
                       J["wrist_" + k] - J["elbow_" + k])
        elif part == "Hand":
            G[i] = aim(n, n + "Middle1", -R["hand_" + k][:, 1])
        elif part == "UpLeg":
            G[i] = aim(n, n.replace("UpLeg", "Leg"), J["knee_" + k] - J["hip_" + k])
        elif part == "Leg":
            G[i] = aim(n, n.replace("Leg", "Foot"),
                       J["ankle_" + k] - J["knee_" + k])
        elif part in ("Foot", "ToeBase", "Toe_End"):
            G[i] = R["foot_" + k] @ REST["foot_" + k].T
        else:                                           # shoulders and fingers
            G[i] = up
    return G


def fk(G):
    """Where every bone starts, from the hips out, with the model's own lengths."""
    P = np.zeros((len(NAMES), 3))
    P[B["Hips"]] = HEAD0[B["Hips"]]
    for i in range(len(NAMES)):
        if PARENT[i] >= 0 and NAMES[i] != "Hips":
            P[i] = P[PARENT[i]] + G[PARENT[i]] @ (HEAD0[i] - HEAD0[PARENT[i]])
    return P


def steady(GS, most=0.35):
    """No bone turns faster than a body can: a jump in the reading becomes
    a quick turn spread over a few frames (both ways in time, then halved)."""
    out = []
    for order in (1, -1):
        g = GS[::order].copy()
        for f in range(1, len(g)):
            g[f] = limit(g[f - 1], g[f], most)
        out.append(g[::order])
    n = GS.shape
    return blend(out[0].reshape(-1, 3, 3), out[1].reshape(-1, 3, 3), 0.5).reshape(n)


def plant(Ps):
    """Feet on the floor: the lower foot stays where it stands."""
    soles = [B[s + p] for s in ("Left", "Right") for p in ("Foot", "ToeBase")]
    lift = Ps[:, soles, 1] - HEAD0[soles, 1]
    shift = np.zeros((len(Ps), 3))
    shift[:, 1] = -gaussian_filter1d(lift.min(1), 1.5)
    heel = Ps[:, [B["LeftFoot"], B["RightFoot"]]]
    for f in range(1, len(Ps)):
        a = int(heel[f, 1, 1] < heel[f, 0, 1])
        step = heel[f, a] - heel[f - 1, a]
        shift[f, [0, 2]] = shift[f - 1, [0, 2]] - step[[0, 2]]
    drift = gaussian_filter1d(shift[:, [0, 2]], 90, axis=0, mode="nearest")
    shift[:, [0, 2]] -= drift
    return shift


GS = steady(np.array([pose_model((f + 0.5) / 60) for f in range(F60)]))
PS = np.array([fk(g) for g in GS])
PS += plant(PS)[:, None]
TS = PS - np.einsum("fbij,bj->fbi", GS, HEAD0)          # bone turn and shift


# the hair is late: it trails the head like a weight on a spring
_head = PS[:, B["Head"]]
SWAY = (spring(_head, 60, 0.45, swing=True) - _head) * [1, 0.4, 1]
SWAY *= np.minimum(1, 0.15 / (np.linalg.norm(SWAY, axis=1, keepdims=True) + 1e-9))


def rig_at(t):
    f = np.clip(t * 60 - 0.5, 0, F60 - 1.001)
    i, k = int(f), f - int(f)
    mix = lambda X: X[i] * (1 - k) + X[i + 1] * k
    return mix(GS), mix(TS), mix(SWAY)


# grains on the skin: each sits on a triangle and carries its three corners' bones
V, Fc = MODEL["V"], MODEL["F"]
_cr = np.cross(V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]])
CUMA = np.cumsum(np.linalg.norm(_cr, axis=1))
CUMA /= CUMA[-1]
VN = np.zeros_like(V)
for c in range(3):
    np.add.at(VN, Fc[:, c], _cr)
VN = unit(VN)


def skin_grains(u, v, w):
    tri = Fc[np.minimum(np.searchsorted(CUMA, u), len(Fc) - 1)]
    s = np.sqrt(v)
    bc = np.stack([1 - s, s * (1 - w), s * w], 1)
    p0 = np.einsum("nc,nci->ni", bc, V[tri])
    n0 = np.einsum("nc,nci->ni", bc, VN[tri])
    uv = np.einsum("nc,nci->ni", bc, MODEL["UV"][tri])
    wt = (MODEL["JW"][tri] * bc[..., None]).reshape(len(u), 12)
    bone = MODEL["JI"][tri].reshape(len(u), 12)
    tex = MODEL["TEX"]
    h, wd = tex.shape
    lum = tex[np.clip((uv[:, 1] % 1) * h, 0, h - 1).astype(int),
              np.clip((uv[:, 0] % 1) * wd, 0, wd - 1).astype(int)]
    hair = (lum < 0.16) & (p0[:, 1] > 1.0)          # hair: dark, above the waist
    loose = hair * np.clip((1.62 - p0[:, 1]) / 0.5, 0, 1) ** 1.5
    return p0, n0, wt, bone, lum, loose


# ── every particle a mirror: tiles of colour that turn with the beat ──
NEON = np.array([[1.0, 0.15, 0.75], [0.1, 0.85, 1.0], [1.0, 0.85, 0.1],
                 [0.3, 1.0, 0.35], [1.0, 0.45, 0.1], [0.45, 0.3, 1.0]])


def beat_of(t):                         # beats so far, and time since the last one
    b = (t - PHASE) / BEAT
    return int(np.floor(b)), (b % 1) * BEAT


def neon(hue):
    """A colour from the six, blended between neighbours (hue 0..6)."""
    i = hue.astype(int) % 6
    f = (hue % 1)[:, None]
    return NEON[i] * (1 - f) + NEON[(i + 1) % 6] * f


def catches(nrm, t, rgb, glint):
    """A mirror flares white when it turns toward the moving light."""
    spin = np.array([np.cos(1.7 * t), 0.35, np.sin(1.7 * t)])
    catch = np.clip(nrm @ (spin / np.linalg.norm(spin)), 0, 1) ** 24
    rgb = rgb * (1 - 0.45 * catch[:, None]) + 0.45 * catch[:, None]
    return glint * 1.6 * catch, rgb


def mirrors(tile, nrm, p, t, glint=1.0):
    """Every tile its own colour, stepping on with every beat; on the
    beat the whole body flashes."""
    k, since = beat_of(t)
    flare, rgb = catches(nrm, t, neon(rnd(tile, 7) * 6 + k + 0.35 * t), glint)
    shine = 0.42 + 0.12 * np.sin(9 * t + 40 * rnd(tile, 13))
    return shine + flare + glint * 0.25 * np.exp(-since / 0.12), rgb


def rainbow_light(tile, nrm, p, t):
    """Bands of colour rising up the body, one band a beat."""
    k, since = beat_of(t)
    hue = 2.4 * p[:, 1] - (t - PHASE) / BEAT + 0.4 * rnd(tile, 7)
    flare, rgb = catches(nrm, t, neon(hue), 1)
    return 0.5 + flare + 0.2 * np.exp(-since / 0.15), rgb


def one_colour(tile, nrm, p, t):
    """The whole body one colour, a new one on every beat."""
    k, since = beat_of(t)
    flare, rgb = catches(nrm, t, neon(k * 2.0 + 0.3 * rnd(tile, 7)), 1)
    hit = np.exp(-since / 0.15)
    return 0.38 + 0.55 * hit + flare + 0.1 * np.sin(9 * t + 40 * rnd(tile, 13)), rgb


def spot_light(tile, nrm, p, t):
    """A dark body crossed by three coloured spots from the turning ball."""
    k, since = beat_of(t)
    rgb, lit = np.zeros((len(tile), 3)), np.zeros(len(tile))
    for i in range(3):
        a = 2 * PI * i / 3 + 1.3 * t
        way = np.array([np.cos(a), 0.4 * np.sin(2.1 * t + i), np.sin(a)])
        spot = np.clip(nrm @ (way / np.linalg.norm(way)), 0, 1) ** 10
        rgb += spot[:, None] * NEON[(2 * i + k) % 6]
        lit += spot
    rgb = rgb / (lit[:, None] + 1e-6)
    sparkle = (rnd(tile, 13) > 0.97) * np.exp(-since / 0.2)
    dark = lit[:, None] <= 0.02                     # unlit: a dim grey
    return 0.16 + 1.7 * lit + 1.5 * sparkle, np.where(dark, 0.6, rgb)


def body(u, v, w, t, paint):
    """The dancer, frame by frame: every grain carried by its bones."""
    p0, n0, wt, bone, lum, loose = skin_grains(u, v, w)
    G, T, sway = rig_at(t)
    p = np.einsum("nk,nkij,nj->ni", wt, G[bone], p0)
    p += np.einsum("nk,nki->ni", wt, T[bone]) + loose[:, None] * sway
    nrm = unit(np.einsum("nk,nkij,nj->ni", wt, G[bone], n0))
    cell = np.floor(p0 * 13)                         # small square mirrors
    tile = rnd((cell @ [73.0, 19.0, 7.0]) / 977.0, 1)
    bright, rgb = paint(tile, nrm, p, t)
    p = p * S + [0, FLOOR, 0]
    return (*p.T, bright * (0.3 + 0.8 * lum), rgb, *nrm.T)


# ── the dance floor: square tiles that light up in turn ──
def dance_floor(u, v, w, t, n=7, size=0.62):
    i, j = np.floor(u * n), np.floor(v * n)
    x = (i - (n - 1) / 2 + 0.92 * (rnd(u * n, 1) - 0.5)) * size
    z = (j - (n - 1) / 2 + 0.92 * (rnd(v * n, 1) - 0.5)) * size
    k, since = beat_of(t)
    lit = rnd((i * 7 + j * 3 + k * 5) / 49, 1) < 0.35   # a new pattern each beat
    edge = np.hypot(x, z) / (n * size / 2)
    glow = np.where(lit, 0.9 + 0.8 * np.exp(-since / 0.25), 0.12)
    glow = glow * (1.1 - 0.6 * edge)
    rgb = NEON[((i + 2 * j + k) % 6).astype(int)]
    o = 0 * x
    return x, FLOOR + o - 0.02, z, glow, rgb, o, 1 + o, o


def dressed(u, v, w, t, paint):
    """The dancer and the floor under her, at song time t."""
    on = u < SKIN
    out = [np.empty(len(u)) for _ in range(8)]
    out[4] = np.empty((len(u), 3))
    skin = lambda *a: body(*a, paint)
    for part, m, a, b in ((skin, on, 0, SKIN), (dance_floor, ~on, SKIN, 1)):
        for q, x in zip(out, part((u[m] - a) / (b - a), v[m], w[m], t)):
            q[m] = x
    return tuple(out)


# each part of the song lights her its own way (t counts from the part's start)
BAR = 4 * BEAT
VERSE_2 = PHASE + 4 * BAR                # 9.55 s
CHORUS = VERSE_2 + 4 * BAR              # 18.61 s, the music lifts
BRIDGE = CHORUS + 4 * BAR
OUTRO = BRIDGE + 4 * BAR
END = 42.6                              # she pours back into the ball


def dancer(u, v, w, t):
    return dressed(u, v, w, t + START, mirrors)


def rainbow(u, v, w, t):
    return dressed(u, v, w, t + VERSE_2, rainbow_light)


def beat_colours(u, v, w, t):
    return dressed(u, v, w, t + CHORUS, one_colour)


def spotlights(u, v, w, t):
    return dressed(u, v, w, t + BRIDGE, spot_light)


def mirrors_again(u, v, w, t):
    return dressed(u, v, w, t + OUTRO, mirrors)


# ── a disco ball: a sphere of small square mirrors, turning ──
def disco_ball(u, v, w, t, r=1.5):
    lat = np.floor(v * 18)
    ring = np.maximum(1, np.round(36 * np.sin(PI * (lat + 0.5) / 18)))
    lon = np.floor(u * ring)
    th = PI * (lat + 0.12 + 0.76 * rnd(v * 18, 1)) / 18
    ph = 2 * PI * (lon + 0.12 + 0.76 * rnd(u * ring, 1)) / ring + 0.9 * t
    n = np.stack([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)], -1)
    p = n * r + [0, 0.6, 0]
    tile = (lat * 61 + lon) / 997.0
    bright, rgb = mirrors(tile, n, p, t, glint=1.6)
    return (*p.T, bright, rgb, *n.T)


def last_ball(u, v, w, t):
    return disco_ball(u, v, w, t + END)


# how each shape is lit
SHAPES = (dancer, rainbow, beat_colours, spotlights, mirrors_again)
for shape in SHAPES + (disco_ball, last_ball):
    shape.halo_scale, shape.shake, shape.even, shape.rim = 0.1, 0.2, 0.7, 1.3
for shape in SHAPES[1:]:
    shape.carry = True                  # the same grains, only the light changes
disco_ball.steady = last_ball.steady = 0.6

# seconds into the song: (shape, start, form time, transition)
TIMELINE = [
    (disco_ball, 0.0, 0.4, "flow"),     # the ball turns
    (dancer, START, 1.1, "flow"),       # it pours into the dancer
    (rainbow, VERSE_2, 0.3, "flow"),
    (beat_colours, CHORUS, 0.3, "flow"),
    (spotlights, BRIDGE, 0.3, "flow"),
    (mirrors_again, OUTRO, 0.3, "flow"),
    (last_ball, END, 0.8, "pull"),      # and back into the ball
]


def camera(t):
    """Around the dancer, left and right, a little above and below."""
    f = np.clip((t + np.linspace(-0.4, 0.4, 9)) * 60, 0, F60 - 1).astype(int)
    root = PS[f, B["Hips"]].mean(0) * S
    yaw = 0.9 * np.sin(2 * PI * t / 17) + 0.25 * np.sin(2 * PI * t / 6.5)
    pitch = -0.12 + 0.2 * np.sin(2 * PI * t / 11 + 1)
    aim = (root[0], 0.25, root[2])
    return yaw, pitch, 8.4, aim


def main():
    render(__file__, N, "dance_music.wav", "dance_beats.json", "dance.mp4",
           TIMELINE, seed=7, shake=True, halo=0.12, sizes=True, mono=True,
           clean_morph=True, sharp=True, final_note=f"tempo {TEMPO:.0f}",
           hud_color="white", fps=60, camera=camera, handle_color="white",
           backface=0.35, glow=0.6)


if __name__ == "__main__":
    main()
