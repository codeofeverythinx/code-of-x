"""The dancer's body: a rigged 3D model (modeller/dansci, CC BY 4.0, florah) read
with its skin weights, so every grain on it can follow the bones.

load() -> dict with
    V        rest vertices (n, 3), metres, y up, facing -z, feet on y = 0
    F        triangles (t, 3)
    UV       texture coordinates (n, 2) and TEX the base colour picture
    JW, JI   four skin weights and bone numbers per vertex
    HEAD     every bone's start at rest (b, 3), PARENT (b,), NAMES
"""
from pathlib import Path

import numpy as np

import model_tanecik as mt

PATH = Path(__file__).parent / "modeller/dansci/casual_woman_in_brown_dress_rigged_idle.glb"


def _world(doc):
    """Each node's transform at rest, world space, and each node's parent."""
    parent = {c: i for i, n in enumerate(doc["nodes"]) for c in n.get("children", [])}
    G = {}

    def get(i):
        if i not in G:
            m = mt._local(doc["nodes"][i])
            G[i] = get(parent[i]) @ m if i in parent else m
        return G[i]
    for i in range(len(doc["nodes"])):
        get(i)
    return G, parent


def load():
    doc, bufs = mt._read(str(PATH))
    G, parent = _world(doc)
    skin = doc["skins"][0]
    joints = skin["joints"]
    IB = mt._accessor(doc, bufs, skin["inverseBindMatrices"]).reshape(-1, 4, 4)
    IB = IB.transpose(0, 2, 1)                       # column-major in the file
    S = np.array([G[j] @ IB[k] for k, j in enumerate(joints)])
    Vs, Fs, UVs, Ws, Is = [], [], [], [], []
    tex = None
    for i, node in enumerate(doc["nodes"]):
        if "mesh" not in node:
            continue
        for pr in doc["meshes"][node["mesh"]]["primitives"]:
            a = pr["attributes"]
            p = mt._accessor(doc, bufs, a["POSITION"]).reshape(-1, 3)
            w = mt._accessor(doc, bufs, a["WEIGHTS_0"]).reshape(-1, 4).astype(float)
            j = mt._accessor(doc, bufs, a["JOINTS_0"]).reshape(-1, 4).astype(int)
            w /= w.sum(1, keepdims=True) + 1e-12
            ph = np.c_[p, np.ones(len(p))]
            q = np.einsum("nk,nkij,nj->ni", w, S[j], ph)[:, :3]   # skinned at rest
            f = mt._accessor(doc, bufs, pr["indices"]).reshape(-1, 3)
            Fs.append(f + sum(len(v) for v in Vs))
            Vs.append(q)
            UVs.append(mt._accessor(doc, bufs, a["TEXCOORD_0"]).reshape(-1, 2))
            Ws.append(w)
            Is.append(j)
            mat = doc["materials"][pr["material"]]
            t = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture")
            if t is not None and tex is None:
                tex = mt._image(doc, bufs, str(PATH), doc["textures"][t["index"]]["source"],
                                side=2048)
    V = np.concatenate(Vs)
    HEAD = np.array([G[j][:3, 3] for j in joints])
    PARENT = np.array([joints.index(parent[j]) if parent.get(j) in joints else -1
                       for j in joints])
    NAMES = [doc["nodes"][j]["name"].split(":")[-1].rsplit("_", 1)[0] for j in joints]
    # metres, feet on the floor, facing -z
    lo, hi = V[:, 1].min(), V[:, 1].max()
    k = 1.68 / (hi - lo)
    off = np.array([V[:, 0].mean(), lo, V[:, 2].mean()])
    V, HEAD = (V - off) * k, (HEAD - off) * k
    toe = HEAD[NAMES.index("LeftToe_End")] - HEAD[NAMES.index("LeftFoot")]
    if toe[2] > 0:                                   # it faces +z: turn it round
        V, HEAD = V * [-1, 1, -1], HEAD * [-1, 1, -1]
    return dict(V=V, F=np.concatenate(Fs), UV=np.concatenate(UVs), TEX=tex,
                JW=np.concatenate(Ws), JI=np.concatenate(Is), HEAD=HEAD,
                PARENT=PARENT, NAMES=NAMES, scale=k)


if __name__ == "__main__":
    m = load()
    print("verts", m["V"].shape, "tris", m["F"].shape, "bones", len(m["NAMES"]))
    print("tex", None if m["TEX"] is None else m["TEX"].shape)
    for n in ("Hips", "Spine", "Neck", "Head", "LeftArm", "LeftForeArm", "LeftHand",
              "RightHand", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase"):
        print(f"{n:12s}", np.round(m["HEAD"][m["NAMES"].index(n)], 3))
