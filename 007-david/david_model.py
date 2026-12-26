"""The statue as points: the full scan, and a finer scan of the head laid
exactly over it (for the close-ups of the face and the eye).

statue_pool(n) -> points, normals on the whole statue (base at y = 0,
                  facing -z, HEIGHT units tall)
head_pool(n)   -> points, normals on the fine head, in the same place
Both are cached in cikti/ and rebuilt only when this file changes.
"""
from pathlib import Path

import numpy as np

import model_tanecik as mt

HERE = Path(__file__).parent
MODELS = HERE / "modeller" / "david"
CACHE = HERE / "cikti"
HEIGHT = 4.4                            # world units, base to the top of the curls
# the scan faces +z; flip z so it faces us (-z). The flip also undoes the
# mirror between the file's right-handed axes and the screen's.
FACE_BACK = np.diag([1.0, 1.0, -1.0])


def _stamp():
    return int(Path(__file__).stat().st_mtime)


def statue_surface():
    return mt.Surface(str(MODELS / "david_stw.glb"), size=HEIGHT, turn=FACE_BACK)


def _umeyama(A, B):
    """Scale, turn and shift that carry points A onto B (least squares)."""
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A))
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, 1, d])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum(1).mean()
    return s, R, mb - s * R @ ma


def _turn_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def register(log=print):
    """Lay the fine head scan over the statue's head: try every start turn,
    then trimmed ICP with scale. Returns (s, R, t) for the head file."""
    from scipy.spatial import cKDTree
    g = np.random.default_rng(3)
    S = statue_surface()
    P, _ = S(*g.random((3, 1_500_000)))
    top = P[:, 1].max()
    target = P[P[:, 1] > top - 0.75]
    tree = cKDTree(target)
    Hs = mt.Surface(str(MODELS / "david_bas_smk.glb"), size=1.0, turn=FACE_BACK)
    Q, _ = Hs(*g.random((3, 300_000)))
    # the head (not the bust): the top part of the fine scan
    qtop = Q[:, 1].max()
    Q = Q[Q[:, 1] > qtop - 0.62]
    tc = target[target[:, 1] > top - 0.5]
    best = None
    for a0 in np.radians(np.arange(0, 360, 30)):
        R = _turn_y(a0)
        q = Q @ R.T
        cap_q = q[q[:, 1] > q[:, 1].max() - 0.38]
        s = (np.ptp(tc[:, 0]) + np.ptp(tc[:, 2])) / (np.ptp(cap_q[:, 0]) + np.ptp(cap_q[:, 2]))
        t = np.array([tc[:, 0].mean(), top, tc[:, 2].mean()]) - s * np.array(
            [cap_q[:, 0].mean(), q[:, 1].max(), cap_q[:, 2].mean()])
        s_, R_, t_ = s, R, t
        for it in range(60):
            cur = s_ * Q @ R_.T + t_
            d, j = tree.query(cur, workers=-1)
            keep = d < np.quantile(d, 0.7 if it < 30 else 0.8)
            s_, R_, t_ = _umeyama(Q[keep], target[j[keep]])
        cur = s_ * Q @ R_.T + t_
        d, _ = tree.query(cur, workers=-1)
        err = np.sqrt(np.mean(np.sort(d)[: int(0.8 * len(d))] ** 2))
        log(f"start {np.degrees(a0):5.0f}  err {err:.4f}  scale {s_:.3f}")
        if best is None or err < best[0]:
            best = (err, s_, R_, t_)
    return best[1:]


def _cached(name, build):
    f = CACHE / name
    if f.exists():
        z = np.load(f)
        if int(z["stamp"]) == _stamp():
            return {k: z[k] for k in z.files}
    out = build()
    np.savez_compressed(f, stamp=_stamp(), **out)
    return out


def head_fit():
    def build():
        s, R, t = register()
        return dict(s=np.float64(s), R=R, t=t)
    return _cached("david_head_fit.npz", build)


def head_surface():
    f = head_fit()
    Hs = mt.Surface(str(MODELS / "david_bas_smk.glb"), size=1.0, turn=FACE_BACK)
    M = f["s"] * f["R"]
    Hs.T = Hs.T @ M.T + f["t"]
    Hs.N = Hs.N @ f["R"].T
    Hs.area = Hs.area * f["s"] ** 2
    return Hs


def patch(surface, centre, radius, n, seed=0):
    """n points spread evenly over the part of a surface near centre."""
    m = np.linalg.norm(surface.T.mean(1) - centre, axis=1) < radius
    T, Nn, A = surface.T[m], surface.N[m], surface.area[m]
    cdf = np.cumsum(A) / A.sum()
    u, v, w = np.random.default_rng(seed).random((3, n))
    k = np.minimum(np.searchsorted(cdf, u), len(cdf) - 1)
    r = np.sqrt(v)
    a, b, c = 1 - r, r * (1 - w), r * w
    t, nn = T[k], Nn[k]
    P = a[:, None] * t[:, 0] + b[:, None] * t[:, 1] + c[:, None] * t[:, 2]
    N = a[:, None] * nn[:, 0] + b[:, None] * nn[:, 1] + c[:, None] * nn[:, 2]
    return P, N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


if __name__ == "__main__":
    print(head_fit())
