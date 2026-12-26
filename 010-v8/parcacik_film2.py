"""Müziğe oturan parçacık filmi: zaman çizelgesi, renk, ritim ve kod paneli.

parcacik_film.py'nin devamı. Farkları:
  - şekiller saniye cinsinden bir zaman çizelgesiyle (müziğin cümlelerine göre) değişir
  - her parçacığın bir rengi var (mavi, açık camgöbeği, mor, altın)
  - şekillerin etrafına savrulan bir toz halesi eklenir; parçacıklar sürekli süzülür
  - müzik kare kare analiz edilir: her vuruşta nabız, parlama, kamera itişi;
    bas gücüyle titreşim
Video, müziğin ilk anı = videonun ilk karesi olacak şekilde sesle birleştirilir.
"""

from __future__ import annotations

import json
import math
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image

from kaos_film import FPS, H_TOP, HEIGHT, OUT, W, box_blur
from parcacik_film import ARKA, CY, DIST, FPX, GECIKME, VINYET, YON, SekilPanel, toz

PAL_T = np.array([0.0, 0.33, 0.66, 1.0])
PAL = np.array([[0.22, 0.52, 1.0], [0.55, 0.86, 1.0], [0.62, 0.40, 1.0], [1.0, 0.68, 0.28]], np.float32)


def renk_rgb(c):
    return np.stack([np.interp(c, PAL_T, PAL[:, k]) for k in range(3)], 1).astype(np.float32)


class Sekil:
    def __init__(self, fn, n, rng):
        self.fn, self.ad = fn, fn.__name__
        u, v, w = rng.random((3, n))
        x, y, z = fn(u, v, w, 0.0)[:3]
        sira = np.argsort(x * YON[0] + y * YON[1] + z * YON[2])
        self.u, self.v, self.w = u[sira], v[sira], w[sira]

    def __call__(self, t):
        r = self.fn(self.u, self.v, self.w, t)
        x, y, z, p = r[:4]
        c = r[4] if len(r) > 4 else 0.0
        P = np.stack([x, y, z], 1).astype(np.float32)
        return P, np.broadcast_to(p, x.shape).astype(np.float32), np.broadcast_to(c, x.shape).astype(np.float32)


def muzik_analiz(yol, nf):
    with wave.open(str(yol)) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, w.getnchannels()).mean(1) / 32768
    hop, n = sr // FPS, 2048
    x = np.pad(x, (n, n + hop * nf))
    pen = np.lib.stride_tricks.sliding_window_view(x, n)[n // 2::hop][: nf + 1] * np.hanning(n)
    S = np.abs(np.fft.rfft(pen, axis=1))
    frek = np.fft.rfftfreq(n, 1 / sr)
    L = np.log1p(20 * S)
    aki = np.r_[0, np.maximum(np.diff(L, axis=0), 0).sum(1)][:nf]
    bas = S[:, (frek > 35) & (frek < 160)].sum(1)[:nf]
    return aki / np.percentile(aki, 95), bas / np.percentile(bas, 95)


class Film:
    def __init__(self, kaynak, n, muzik, vurus_json, ad, seed=7):
        kaynak = Path(kaynak)
        self.panel = SekilPanel(kaynak.read_text(encoding="utf-8").splitlines(), kaynak.name)
        self.n, self.rng, self.muzik = n, np.random.default_rng(seed), Path(muzik)
        with wave.open(str(self.muzik)) as w:
            self.sure = w.getnframes() / w.getframerate()
        self.nf = int(self.sure * FPS)
        self.aki, self.bas = muzik_analiz(self.muzik, self.nf)
        self.vurus = np.array(json.loads(Path(vurus_json).read_text(encoding="utf-8"))["vuruslar"])
        r = self.rng
        self.sapma = (r.normal(size=(n, 3)) * (0.25 + 0.5 * r.random((n, 1)))).astype(np.float32)
        self.sira = np.arange(n, dtype=np.float32) / n
        self.o1 = r.normal(size=(n, 3)).astype(np.float32)
        self.o2 = r.normal(size=(n, 3)).astype(np.float32)
        hale = r.random(n) < 0.2                # şeklin etrafına savrulan toz
        self.dag = np.where(hale, 0.22 + 0.45 * r.random(n), 0.016).astype(np.float32)[:, None]
        self.dag_p = np.where(hale, 0.35, 1.0).astype(np.float32)
        self.faz = (r.random(n) * 2 * np.pi).astype(np.float32)
        self.bokeh = r.random(n) < 0.025
        self.parilti = (0.45 + 1.1 * r.random(n) ** 2).astype(np.float32)
        nd = 9000
        self.toz_p = (r.random((nd, 3)) * [9, 9, 8] - [4.5, 4.5, 3]).astype(np.float32)
        self.toz_v = (r.normal(size=(nd, 3)) * 0.02).astype(np.float32)
        self.toz_b = (0.1 + 0.25 * r.random(nd)).astype(np.float32)
        self.toz_c = renk_rgb(np.where(r.random(nd) < 0.15, 0.66, 0.0))
        self.f = 0
        OUT.mkdir(exist_ok=True)
        self.sessiz = OUT / ("_" + ad)
        self.yol = OUT / ad
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
             "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", str(self.sessiz)], stdin=subprocess.PIPE)

    # ── ritim ──
    def nabiz(self, t):
        once = self.vurus[self.vurus <= t + 1e-6]
        if len(once) == 0:
            return 0.0
        k = len(once) - 1
        fk = min(int(round(once[-1] * FPS)), self.nf - 1)
        vurgu = 0.55 + 0.45 * min(1.5, self.aki[max(0, fk - 1):fk + 2].max())
        return math.exp(-(t - once[-1]) / 0.12) * vurgu * (1.4 if k % 4 == 0 else 1.0)

    # ── çizim ──
    def kamera(self, P, t):
        yaw, pitch = 0.32 * math.sin(2 * math.pi * t / 22), 0.12 * math.sin(2 * math.pi * t / 17) + 0.05
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        x = P[:, 0] * cy + P[:, 2] * sy
        z = -P[:, 0] * sy + P[:, 2] * cy
        return x, P[:, 1] * cp - z * sp, P[:, 1] * sp + z * cp

    def ciz(self, P, B, C, t, itis):
        tp = (self.toz_p + self.toz_v * t + [4.5, 4.5, 3]) % [9, 9, 8] - [4.5, 4.5, 3]
        P = np.concatenate([P, tp.astype(np.float32)])
        B = np.concatenate([B, self.toz_b * (1 + 0.5 * itis)])
        C = np.concatenate([C, self.toz_c])
        bok = np.concatenate([self.bokeh, np.zeros(len(tp), bool)])
        x, y, z = self.kamera(P, t)
        zc = z + DIST
        on = zc > 0.5
        s = FPX * (1 + 0.03 * itis) / np.where(on, zc, 1)
        sx = (W / 2 + x * s).astype(np.int64)
        sy = (CY - y * s).astype(np.int64)
        m = on & (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H_TOP)
        isik = (B * np.clip((DIST / np.where(on, zc, DIST)) ** 2, 0.2, 2.5))[m]
        idx = sy[m] * W + sx[m]
        Cm, bm = C[m], bok[m]
        acc = np.empty((H_TOP, W, 3), np.float32)
        for k in range(3):
            I = np.bincount(idx, isik * Cm[:, k] * 0.42, H_TOP * W).reshape(H_TOP, W).astype(np.float32)
            Ib = np.bincount(idx[bm], isik[bm] * Cm[bm, k] * 2.2, H_TOP * W).reshape(H_TOP, W).astype(np.float32)
            acc[..., k] = I + 0.35 * box_blur(I, 1) + box_blur(box_blur(Ib, 3), 3) * 4
        kucuk = acc.reshape(H_TOP // 4, 4, W // 4, 4, 3).sum((1, 3))
        hale = np.repeat(np.repeat(box_blur(box_blur(kucuk, 4), 4), 4, 0), 4, 1) * 0.05
        tt = 1 - np.exp(-acc * 1.7)
        top = (1 - np.exp(-acc.mean(-1) * 1.7))[..., None]
        rgb = tt * 0.9 + top**4 * 0.45 + (1 - np.exp(-hale)) * 0.8
        return (np.clip((ARKA + rgb) * VINYET, 0, 1) * 255).astype(np.uint8)

    # ── akış ──
    def calis(self, cizelge):
        bolum = [(Sekil(fn, self.n, self.rng), bas, sure) for fn, bas, sure in cizelge]
        once, hedef_i = Sekil(toz, self.n, self.rng), -1
        once_t0 = 0.0
        for f in range(self.nf):
            t = f / FPS
            i = max([j for j, (_, bas, _) in enumerate(bolum) if bas <= t], default=-1)
            if i != hedef_i:
                if hedef_i >= 0:
                    once, once_t0 = bolum[hedef_i][0], bolum[hedef_i][1]
                hedef_i = i
                if i >= 0:
                    self.panel.term.append((f"› {t:5.2f} sn  {bolum[i][0].ad}()", f + 3))
            if i < 0:
                P, B, C = once(t)
                etiket = "ileri"
            else:
                sekil, bas, sure = bolum[i]
                PB, BB, CB = sekil(t - bas)
                ilerleme = (t - bas) / sure
                etiket = sekil.ad
                if ilerleme < 1:
                    PA, BA, CA = once(t - once_t0)
                    s = np.clip((ilerleme - GECIKME * self.sira) / (1 - GECIKME), 0, 1)
                    e = (s * s * (3 - 2 * s))[:, None]
                    tepe = np.sin(np.pi * e)
                    P = PA * (1 - e) + PB * e + self.sapma * tepe
                    aci = 1.1 * tepe[:, 0]
                    ca, sa = np.cos(aci), np.sin(aci)
                    P[:, 0], P[:, 2] = P[:, 0] * ca - P[:, 2] * sa, P[:, 0] * sa + P[:, 2] * ca
                    B = (BA * (1 - e[:, 0]) + BB * e[:, 0]) * (1 + 0.7 * tepe[:, 0])
                    C = CA * (1 - e[:, 0]) + CB * e[:, 0]
                else:
                    P, B, C = PB, BB, CB
            # dağınıklık: her parçacık kendi etrafında süzülür; hale parçacıkları uzağa savrulur
            a = 0.35 * t + self.faz[:, None]
            P = P + (self.o1 * np.cos(a) + self.o2 * np.sin(a)) * self.dag
            B = B * self.dag_p * self.parilti
            # ritim: vuruşta nabız ve parlama, basla titreşim
            itis = self.nabiz(t)
            bas = float(self.bas[f])
            merkez = P.mean(0)
            P = merkez + (P - merkez) * (1 + 0.07 * itis)
            P = P + self.o2 * ((0.006 + 0.02 * bas) * np.sin(self.faz * 7 + 31 * t))[:, None]
            B = B * (1 + 0.9 * itis)
            ust = self.ciz(P, B, renk_rgb(C), t, itis)
            self.p.stdin.write(np.vstack([ust, self.panel.ciz(f, etiket)]).tobytes())
            if f % 60 == 0:
                print(f"{t:5.1f}/{self.sure:.1f} sn  {etiket}", flush=True)
        self.p.stdin.close()
        self.p.wait()
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(self.sessiz), "-i", str(self.muzik),
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
                        str(self.yol)], check=True)
        print(f"video: {self.nf} kare, {self.sure:.1f} sn -> {self.yol} (sessizi: {self.sessiz})")
