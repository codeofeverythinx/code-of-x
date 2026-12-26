"""Metinden şekle: parçacık geçişleri, kamera, çizim ve kod paneli.

Hikâye dosyasındaki şekil fonksiyonlarını çağırır. Her şekildeki parçacıklar bir
yön boyunca sıralanır; böylece geçişte her parçacık, öbür şekilde aynı sıradaki
yere akar ve şekiller dağılıp akan şeritler hâlinde yeniden toplanır.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from kaos_film import FPS, H_TOP, HEIGHT, INFO_Y, OUT, F_INFO, W, box_blur, ease
from schrodinger_film import KodPanel, sar, yazi

DIST, FPX, CY = 6.2, 1250.0, 520.0
YON = np.array([0.35, 0.85, 0.4]) / np.linalg.norm([0.35, 0.85, 0.4])
T_GECIS, T_TUT = 78, 108
GECIKME = 0.4
MAVI = np.array([0.22, 0.52, 1.0], np.float32)
ACIK = np.array([0.35, 0.38, 0.12], np.float32)
BEYAZ = np.array([0.40, 0.30, 0.0], np.float32)
HALE = np.array([0.04, 0.17, 0.55], np.float32)
ARKA = np.array([2, 4, 10], np.float32) / 255
_y = np.linspace(-1, 1, H_TOP)[:, None]
_x = np.linspace(-1, 1, W)[None, :]
VINYET = np.clip(1.15 - 0.35 * (_x**2 + _y**2), 0.5, 1).astype(np.float32)[..., None]


def toz(u, v, w, t):
    r = 3.3 * u ** (1 / 3)
    th, cz = 2 * np.pi * v + 0.03 * t, 2 * w - 1
    sz = np.sqrt(1 - cz**2)
    return sz * np.cos(th) * r, cz * r * 0.8, sz * np.sin(th) * r, 0.22 + 0 * u


class Sekil:
    def __init__(self, fn, n, rng):
        self.fn = fn
        u, v, w = rng.random((3, n))
        x, y, z, _ = fn(u, v, w, 0.0)
        sira = np.argsort(x * YON[0] + y * YON[1] + z * YON[2])
        self.u, self.v, self.w = u[sira], v[sira], w[sira]
        self.t0 = None

    def __call__(self, t):                      # şeklin zamanı, oluşmaya başladığı anda 0
        if self.t0 is None:
            self.t0 = t
        x, y, z, p = self.fn(self.u, self.v, self.w, t - self.t0)
        return np.stack([x, y, z], 1).astype(np.float32), np.broadcast_to(p, x.shape).astype(np.float32)


class SekilPanel(KodPanel):
    def bul(self, etiket):
        hedefler = (["METIN = [", "SIRA = ["] if etiket == "ileri" else [etiket] if etiket.startswith("#")
                    else [f"def {etiket}("])
        for i, s in enumerate(self.src):
            if any(h in s for h in hedefler):
                return i
        raise ValueError(etiket)


class Film:
    def __init__(self, kaynak, n, seed=7, ad="metin_sekil_v1.mp4", adet=None, gecis=T_GECIS, tut=T_TUT,
                 sayac=True):
        self.T_GECIS, self.T_TUT, self.sayac = gecis, tut, sayac
        kaynak = Path(kaynak)
        self.panel = SekilPanel(kaynak.read_text(encoding="utf-8").splitlines(), kaynak.name)
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.simdi = Sekil(toz, n, self.rng)
        self.sapma = (self.rng.normal(size=(n, 3)) * (0.25 + 0.5 * self.rng.random((n, 1)))).astype(np.float32)
        self.sira = np.arange(n, dtype=np.float32) / n
        self.bokeh = self.rng.random(n) < 0.025
        self.parilti = (0.45 + 1.1 * self.rng.random(n) ** 2).astype(np.float32)
        nd = 9000
        self.toz_p = (self.rng.random((nd, 3)) * [9, 9, 8] - [4.5, 4.5, 3]).astype(np.float32)
        self.toz_v = (self.rng.normal(size=(nd, 3)) * 0.02).astype(np.float32)
        self.toz_b = (0.1 + 0.25 * self.rng.random(nd)).astype(np.float32)
        self.f, self.no = 0, 0
        self.satir_sayisi = adet or sum(1 for s in self.panel.src if s.startswith("    (\""))
        OUT.mkdir(exist_ok=True)
        self.yol = OUT / ad
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
             "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(self.yol)], stdin=subprocess.PIPE)

    # ── çizim ──
    def kamera(self, P, t):
        yaw, pitch = 0.32 * math.sin(2 * math.pi * t / 22), 0.12 * math.sin(2 * math.pi * t / 17) + 0.05
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        x = P[:, 0] * cy + P[:, 2] * sy
        z = -P[:, 0] * sy + P[:, 2] * cy
        y = P[:, 1] * cp - z * sp
        z = P[:, 1] * sp + z * cp
        return x, y, z

    def ciz(self, P, B, t):
        tp = self.toz_p + self.toz_v * t
        tp = (tp + [4.5, 4.5, 3]) % [9, 9, 8] - [4.5, 4.5, 3]
        P = np.concatenate([P, tp.astype(np.float32)])
        B = np.concatenate([B * self.parilti, self.toz_b])
        bok = np.concatenate([self.bokeh, np.zeros(len(tp), bool)])
        x, y, z = self.kamera(P, t)
        zc = z + DIST
        on = zc > 0.5
        s = FPX / np.where(on, zc, 1)
        sx = (W / 2 + x * s).astype(np.int64)
        sy = (CY - y * s).astype(np.int64)
        m = on & (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H_TOP)
        isik = B * np.clip((DIST / np.where(on, zc, DIST)) ** 2, 0.2, 2.5)
        idx = sy[m] * W + sx[m]
        I = np.bincount(idx, isik[m] * 0.42, H_TOP * W).reshape(H_TOP, W).astype(np.float32)
        Ib = np.bincount(idx, (isik * bok)[m] * 2.2, H_TOP * W).reshape(H_TOP, W).astype(np.float32)
        I = I + 0.35 * box_blur(I, 1)
        I = I + box_blur(box_blur(Ib, 3), 3) * 4
        kucuk = I.reshape(H_TOP // 4, 4, W // 4, 4).sum((1, 3))
        hale = np.repeat(np.repeat(box_blur(box_blur(kucuk, 4), 4), 4, 0), 4, 1) * 0.06
        tt = (1 - np.exp(-I * 1.7))[..., None]
        rgb = tt * MAVI + tt**2.5 * ACIK + tt**5 * BEYAZ + (1 - np.exp(-hale))[..., None] * HALE
        out = np.clip((ARKA + rgb) * VINYET, 0, 1)
        return (out * 255).astype(np.uint8)

    def ust(self, arr, satir, a):
        img = Image.fromarray(arr)
        d = ImageDraw.Draw(img, "RGBA")
        if self.no and self.sayac:
            d.text((W / 2, INFO_Y), f"{self.no} / {self.satir_sayisi}", font=F_INFO, fill=(160, 185, 230, 200),
                   anchor="mm")
        if satir and a > 0.01:
            f = yazi("segoeuib.ttf", 54)
            satirlar = sar(d, satir, f, 940)
            y0 = 1062 - (len(satirlar) - 1) * 33
            for j, s in enumerate(satirlar):
                yy = y0 + j * 66
                d.text((W / 2 + 2, yy + 3), s, font=f, fill=(0, 0, 0, int(190 * a)), anchor="mm")
                d.text((W / 2, yy), s, font=f, fill=(240, 246, 255, int(255 * a)), anchor="mm")
        return np.asarray(img)

    def kare(self, P, B, satir, a, etiket):
        t = self.f / FPS
        ust = self.ust(self.ciz(P, B, t), satir, a)
        self.p.stdin.write(np.vstack([ust, self.panel.ciz(self.f, etiket)]).tobytes())
        self.f += 1

    # ── geçişler ──
    def akis(self, hedef, n, satir, etiket, yazi_a):
        for k in range(n):
            t = self.f / FPS
            PA, BA = self.simdi(t)
            PB, BB = hedef(t)
            s = np.clip((k / (n - 1) - GECIKME * self.sira) / (1 - GECIKME), 0, 1)
            e = (s * s * (3 - 2 * s))[:, None]
            tepe = np.sin(np.pi * e)
            P = PA * (1 - e) + PB * e + self.sapma * tepe
            aci = 1.1 * tepe[:, 0]
            ca, sa = np.cos(aci), np.sin(aci)
            P[:, 0], P[:, 2] = P[:, 0] * ca - P[:, 2] * sa, P[:, 0] * sa + P[:, 2] * ca
            B = (BA * (1 - e[:, 0]) + BB * e[:, 0]) * (1 + 0.7 * tepe[:, 0])
            self.kare(P, B, satir, yazi_a(k), etiket)
        self.simdi = hedef

    def tut(self, n, satir, etiket, yazi_a):
        for k in range(n):
            P, B = self.simdi(self.f / FPS)
            self.kare(P, B, satir, yazi_a(k), etiket)

    def gecis(self, satir, fn):
        if self.no == 0:
            self.tut(20, None, "ileri", lambda k: 0)
        self.no += 1
        self.panel.term.append((f"› şekil {self.no}/{self.satir_sayisi}: {fn.__name__}()", self.f + 4))
        hedef = Sekil(fn, self.n, self.rng)
        tg, tt = self.T_GECIS, self.T_TUT
        self.akis(hedef, tg, satir, fn.__name__, lambda k: ease((k - 30) / 16))
        self.tut(tt, satir, fn.__name__, lambda k: 1 - ease((k - tt + 14) / 12))
        print(f"{self.no}: {fn.__name__} tamam ({self.f} kare)")

    def dagil(self):
        self.no = 0
        self.panel.term.append(("› yeniden toza", self.f + 4))
        self.akis(Sekil(toz, self.n, self.rng), 70, None, "# yeniden toza", lambda k: 0)
        self.tut(24, None, "# yeniden toza", lambda k: 0)
        self.p.stdin.close()
        self.p.wait()
        print(f"video: {self.f} kare, {self.f / FPS:.1f} sn -> {self.yol}")
