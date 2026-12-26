"""A 3D model file (glTF / GLB) turned into a surface to scatter grains on.

load(path)  -> triangles (T,3,3) and their corner normals (T,3,3), in the
               model's own units with every node's transform applied.
Surface(path, up=..., size=...) -> callable s(u, v, w) giving points and
               the way each faces, spread evenly over the area.
"""
import json
import os
import struct

import numpy as np

KINDS = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
         5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _read(path):
    raw = open(path, "rb").read()
    if raw[:4] == b"glTF":                      # binary: json chunk + bin chunk
        n = struct.unpack("<I", raw[12:16])[0]
        doc = json.loads(raw[20:20 + n])
        rest = raw[20 + n:]
        blob = rest[8:8 + struct.unpack("<I", rest[:4])[0]] if rest else b""
        return doc, [blob]
    doc = json.loads(raw)
    here = os.path.dirname(path)
    bufs = [open(os.path.join(here, b["uri"]), "rb").read()
            for b in doc.get("buffers", [])]
    return doc, bufs


def _accessor(doc, bufs, i):
    a = doc["accessors"][i]
    bv = doc["bufferViews"][a["bufferView"]]
    kind, k = KINDS[a["componentType"]], WIDTH[a["type"]]
    size = np.dtype(kind).itemsize
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride", size * k)
    data = bufs[bv["buffer"]]
    rows = np.ndarray((a["count"], k), kind, data, start, (stride, size))
    out = rows.astype(np.float64 if kind == np.float32 else np.int64)
    if a.get("normalized") and kind != np.float32:
        out = out / np.iinfo(kind).max
    return out


def _local(node):
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R * np.array(node.get("scale", [1, 1, 1]))
    M[:3, 3] = node.get("translation", [0, 0, 0])
    return M


def _image(doc, bufs, path, i, side=1024):
    """A texture as brightness 0..1 (embedded in the file or beside it)."""
    from PIL import Image
    import io
    im = doc["images"][i]
    if "bufferView" in im:
        bv = doc["bufferViews"][im["bufferView"]]
        o = bv.get("byteOffset", 0)
        raw = bufs[bv["buffer"]][o:o + bv["byteLength"]]
        pic = Image.open(io.BytesIO(raw))
    else:
        pic = Image.open(os.path.join(os.path.dirname(path), im["uri"]))
    pic = pic.convert("L")
    pic.thumbnail((side, side))
    return np.asarray(pic, np.float32) / 255


def _gather(path, skip=(), pick=None):
    doc, bufs = _read(path)
    out = dict(T=[], N=[], owner=[], uv=[], tex=[])
    seen = [0]
    images = {}

    def texture(pr):                            # base colour picture, if any
        m = pr.get("material")
        if m is None:
            return -1
        pbr = doc["materials"][m].get("pbrMetallicRoughness", {})
        t = pbr.get("baseColorTexture")
        if t is None:
            return -1
        src = doc["textures"][t["index"]].get("source")
        if src is None:
            return -1
        if src not in images:
            try:
                images[src] = _image(doc, bufs, path, src)
            except Exception:
                return -1
        return src

    def walk(i, parent):
        node = doc["nodes"][i]
        M = parent @ _local(node)
        if "mesh" in node:
            mesh = doc["meshes"][node["mesh"]]
            label = (mesh.get("name", "") + " " + node.get("name", "")).lower()
            nth = seen[0]
            seen[0] += 1
            wanted = (pick is None or nth in pick) and not any(
                s in label for s in skip)
            for pr in mesh["primitives"] if wanted else []:
                if pr.get("mode", 4) != 4:
                    continue
                at = pr["attributes"]
                P = _accessor(doc, bufs, at["POSITION"])
                idx = (_accessor(doc, bufs, pr["indices"]).ravel()
                       if "indices" in pr else np.arange(len(P))).reshape(-1, 3)
                P = P @ M[:3, :3].T + M[:3, 3]
                t = P[idx]
                if "NORMAL" in at:
                    N = _accessor(doc, bufs, at["NORMAL"]) @ np.linalg.inv(M[:3, :3])
                    n = N[idx]
                else:
                    f = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                    n = np.repeat(f[:, None], 3, 1)
                src = texture(pr) if "TEXCOORD_0" in at else -1
                uv = (_accessor(doc, bufs, at["TEXCOORD_0"])[idx] if src >= 0
                      else np.zeros((len(t), 3, 2)))
                out["T"].append(t)
                out["N"].append(n)
                out["owner"].append(np.full(len(t), nth))
                out["uv"].append(uv)
                out["tex"].append(np.full(len(t), src))
        for c in node.get("children", []):
            walk(c, M)

    scene = doc["scenes"][doc.get("scene", 0)]
    for r in scene["nodes"]:
        walk(r, np.eye(4))
    g = {k: np.concatenate(v) for k, v in out.items()}
    g["N"] = g["N"] / (np.linalg.norm(g["N"], axis=-1, keepdims=True) + 1e-12)
    g["images"] = images
    return g


def load(path, skip=(), pick=None, parts=False):
    """Every triangle of the default scene; meshes whose name holds a word
    from skip are left out, or only the meshes numbered in pick (in the
    order they are met). parts=True: one (triangles, normals) per mesh."""
    g = _gather(path, skip, pick)
    T, N = g["T"], g["N"]
    if parts:
        o = g["owner"]
        return [(T[o == k], N[o == k]) for k in np.unique(o)]
    return T, N

class Surface:
    """Grains spread evenly by area over a model, fitted to a size.

    up: which model axis points up ('y' or 'z'); turn: a 3x3 turn applied
    after that; size: length along axis `along` (1 = height) after fitting.
    The model's base sits at y = 0, centred on x and z. Every triangle keeps
    the number of the mesh it came from (self.part), so pieces can move."""

    def __init__(self, path, up="y", size=1.0, skip=(), turn=None, along=1,
                 pick=None):
        g = _gather(path, skip, pick)
        T, N = g["T"], g["N"]
        part = np.unique(g["owner"], return_inverse=True)[1]
        uv, tex, self.images = g["uv"], g["tex"], g["images"]
        if up == "z":                           # z-up files: turn to y-up
            R = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
            T, N = T @ R.T, N @ R.T
        if turn is not None:
            T, N = T @ np.asarray(turn).T, N @ np.asarray(turn).T
        lo, hi = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0)
        k = size / (hi[along] - lo[along])
        self.scale = k
        self.shift = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
        T = (T - self.shift) * k
        area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0],
                                             T[:, 2] - T[:, 0]), axis=1)
        keep = area > 0
        self.T, self.N, self.part = T[keep], N[keep], part[keep]
        self.uv, self.tex = uv[keep], tex[keep]
        self.area = area[keep]
        self.cdf = np.cumsum(self.area) / self.area.sum()
        self.box = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0)

    def moved(self, d):                         # the whole model shifted by d
        self.T = self.T + np.asarray(d, float)
        self.box = self.box[0] + d, self.box[1] + d
        return self

    def which(self, u):                         # the triangle each u lands on
        return np.minimum(np.searchsorted(self.cdf, u), len(self.cdf) - 1)

    def __call__(self, u, v, w):
        k = self.which(u)
        r = np.sqrt(v)
        a, b = 1 - r, r * (1 - w)               # even spread inside a triangle
        c = r * w
        t, n = self.T[k], self.N[k]
        p = a[:, None] * t[:, 0] + b[:, None] * t[:, 1] + c[:, None] * t[:, 2]
        f = a[:, None] * n[:, 0] + b[:, None] * n[:, 1] + c[:, None] * n[:, 2]
        return p, f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)

    def tone(self, u, v, w):
        """How light the model's own colouring is under each grain (0..1;
        0.6 where it has no picture)."""
        k = self.which(u)
        r = np.sqrt(v)
        a, b, c = 1 - r, r * (1 - w), r * w
        t = self.uv[k]
        st = a[:, None] * t[:, 0] + b[:, None] * t[:, 1] + c[:, None] * t[:, 2]
        out = np.full(len(u), 0.6, np.float32)
        for src, img in self.images.items():
            m = self.tex[k] == src
            if m.any():
                h, wd = img.shape
                x = (st[m, 0] % 1) * (wd - 1)
                y = (st[m, 1] % 1) * (h - 1)
                out[m] = img[y.astype(int), x.astype(int)]
        return out

    def shade(self, u, v, w, lo=0.35, hi=1.4):
        """tone stretched so the model's darkest paint gives lo, its
        lightest hi: leather, laces, engraving and wood grain show."""
        if not hasattr(self, "_range"):
            g = np.random.default_rng(0)
            t = self.tone(*g.random((3, 40000)))
            self._range = np.percentile(t, [3, 97])
        a, b = self._range
        f = np.clip((self.tone(u, v, w) - a) / max(b - a, 1e-6), 0, 1)
        return lo + (hi - lo) * f

    def points(self, n, seed=1):                # n grains, for measuring
        g = np.random.default_rng(seed)
        return self(g.random(n), g.random(n), g.random(n))