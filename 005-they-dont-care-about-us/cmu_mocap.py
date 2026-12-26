"""Real human motion from the CMU motion capture database (mocap.cs.cmu.edu).

An .asf file is one person's skeleton: every bone's direction and length.
An .amc file is a recording of that person: joint angles, 120 times a second.
Forward kinematics turns the angles into joint positions, frame by frame.
"""

from pathlib import Path

import numpy as np

HERE = Path(__file__).parent / "mocap" / "cmu"
METRE = 0.0254 / 0.45                   # asf length unit -> metres
FPS = 120


def euler(a):                           # degrees (F, 3) -> Rz @ Ry @ Rx
    a = np.deg2rad(np.atleast_2d(a))
    c, s = np.cos(a), np.sin(a)
    o, i = np.zeros(len(a)), np.ones(len(a))
    rx = np.stack([i, o, o, o, c[:, 0], -s[:, 0], o, s[:, 0], c[:, 0]], -1)
    ry = np.stack([c[:, 1], o, s[:, 1], o, i, o, -s[:, 1], o, c[:, 1]], -1)
    rz = np.stack([c[:, 2], -s[:, 2], o, s[:, 2], c[:, 2], o, o, o, i], -1)
    m = lambda r: r.reshape(-1, 3, 3)
    return m(rz) @ m(ry) @ m(rx)


def skeleton(subject):
    """Bones of one person: direction, length, axis, degrees of freedom."""
    text = (HERE / f"{subject}.asf").read_text()
    bones, parent = {}, {}
    data = text.split(":bonedata")[1].split(":hierarchy")
    for block in data[0].split("begin")[1:]:
        b, dof = {}, []
        for line in block.split("\n"):
            w = line.split()
            if not w:
                continue
            if w[0] == "name":
                b["name"] = w[1]
            elif w[0] == "direction":
                b["dir"] = np.array(w[1:4], float)
            elif w[0] == "length":
                b["len"] = float(w[1]) * METRE
            elif w[0] == "axis":
                b["axis"] = np.array(w[1:4], float)
            elif w[0] == "dof":
                dof = w[1:]
        b["dof"] = dof
        bones[b["name"]] = b
    order = []
    for line in data[1].split("\n"):
        w = line.split()
        if w and w[0] not in ("begin", "end"):
            for child in w[1:]:
                parent[child] = w[0]
                order.append(child)
    return bones, parent, order


def recording(name):
    """Every frame's angles: {bone: (F, k) array}."""
    rows = {}
    for line in (HERE / f"{name}.amc").read_text().split("\n"):
        w = line.split()
        if not w or w[0][0] in "#:" or w[0].isdigit():
            continue
        rows.setdefault(w[0], []).append([float(x) for x in w[1:]])
    F = min(len(v) for v in rows.values())  # a cut-off last frame is dropped
    return {k: np.array(v[:F]) for k, v in rows.items()}


class Motion:
    """One recording turned into joint positions (metres) and bone frames."""

    def __init__(self, name):
        bones, parent, order = skeleton(name.split("_")[0])
        rec = recording(name)
        F = len(rec["root"])
        G = {"root": euler(rec["root"][:, 3:6])}
        P = {"root": rec["root"][:, :3] * METRE}
        E = {}                                  # where each bone ends
        for b in order:
            B = bones[b]
            C = euler(B["axis"])[0]
            a = np.zeros((F, 3))
            if b in rec:
                for j, d in enumerate(B["dof"]):
                    a[:, "xyz".index(d[1])] = rec[b][:, j]
            G[b] = G[parent[b]] @ (C @ euler(a) @ C.T)
            start = E.get(parent[b], P["root"])
            E[b] = start + G[b] @ (B["dir"] * B["len"])
        self.F, self.E, self.root = F, E, P["root"]
        self.name = name
        self.memo = {}
        feet = [E[k][:, 1] for k in ("lfoot", "rfoot", "ltoes", "rtoes")]
        self.floor = float(np.percentile(np.min(feet, 0), 2))  # the ground

    def at(self, frame):
        """Joint positions at a (fractional) frame, blended between frames."""
        f = np.clip(frame, 0, self.F - 1.001)
        k = int(f)
        a = f - k
        pick = lambda x: x[k] * (1 - a) + x[k + 1] * a
        J = {b: pick(e) for b, e in self.E.items()}
        J["root"] = pick(self.root)
        return J

    def facing(self, frame):
        """Where the body looks (x, z) at a frame: away from its back."""
        J = self.at(frame)
        right = J["rclavicle"] - J["lclavicle"] + J["rhipjoint"] - J["lhipjoint"]
        f = np.array([right[2], -right[0]])          # up x right, on the ground
        return f / (np.linalg.norm(f) + 1e-9)

    def posed(self, sec, ref, like=None):
        """Joints at sec, turned so that at ref the body faces -z and stands
        over the origin; the floor is y = 0. like: another recording made at
        the same time, whose turn and place are used, so two people keep
        where they stood to each other."""
        J = self.at(sec * FPS)
        key = (ref, like.name if like else None)
        if key not in self.memo:
            src = like or self
            fx, fz = src.facing(ref * FPS)
            self.memo[key] = (np.pi - np.arctan2(fx, fz),     # brings f to -z
                              src.at(ref * FPS)["root"])
        a, o = self.memo[key]
        c, s = np.cos(a), np.sin(a)
        out = {}
        for k, p in J.items():
            x, z = p[0] - o[0], p[2] - o[2]
            out[k] = np.array([c * x + s * z, p[1] - self.floor, -s * x + c * z])
        return out
