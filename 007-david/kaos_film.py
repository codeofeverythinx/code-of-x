"""Kaostan Düzen için çizim, kamera ve kod paneli.

Fiziğe dokunmaz: hikâye dosyası her adımda bu sınıfa konumları verir,
bu sınıf da hangi karenin çizileceğine ve panelde hangi satırın
vurgulanacağına karar verir. Panel, hikâye dosyasının kendi satırlarını gösterir.
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")

W, HEIGHT = 1080, 1920
H_TOP = 1152                       # üst %60: simülasyon
PANEL_H = HEIGHT - H_TOP           # alt %40: kod
PX = 120
WU, HU = W / PX, H_TOP / PX        # 9 x 9.6 birim
FPS = 30
ACCENT = (250, 200, 110)
CAP_Y = H_TOP - 92                 # hikâye yazısı: görselin altında
CALL_Y = H_TOP - 196               # büyütülmüş kod satırı
INFO_Y = 236                       # sayaç: platform başlığının altında
OUT = Path(__file__).resolve().parent / "cikti"

ETIKET = {"ileri": "düzen → kaos", "ters": "hızları ters çevir", "yasa": "aynı yasa",
          "geri": "geri sar", "dogrula": "başlangıçla karşılaştır",
          "zerre": "bir zerre kaydır", "tekrar": "tekrar geri sar", "olc": "kaç parçacık döndü"}


# ── başlangıç düzeni: 8 köşeli yıldız ve renkleri ─────────────────────
STAR_C, STAR_R = (4.5, 4.8), 2.9


def yildiz(n, rng):
    res = 1200
    m = Image.new("L", (res, res), 0)
    d = ImageDraw.Draw(m)
    c, rad = res / 2, res / 2 * 0.98
    for phi in (math.pi / 4, 0.0):
        d.polygon([(c + rad * math.cos(phi + k * math.pi / 2),
                    c + rad * math.sin(phi + k * math.pi / 2)) for k in range(4)], fill=255)
    h = rad * 0.34
    d.ellipse((c - h, c - h, c + h, c + h), fill=0)
    h = rad * 0.21
    d.ellipse((c - h, c - h, c + h, c + h), fill=255)
    mask = np.asarray(m) > 0
    us, vs, need = [], [], n
    while need > 0:
        u = rng.uniform(0, res, need * 3)
        v = rng.uniform(0, res, need * 3)
        ok = mask[v.astype(int), u.astype(int)]
        us.append(u[ok][:need])
        vs.append(v[ok][:need])
        need -= len(us[-1])
    u, v = np.concatenate(us), np.concatenate(vs)
    return STAR_C[0] + (u - c) / (res / 2) * STAR_R, STAR_C[1] - (v - c) / (res / 2) * STAR_R


PAL_T = np.array([0.0, 0.30, 0.55, 0.80, 1.0])
PAL_C = np.array([[1.00, 0.93, 0.78], [0.98, 0.74, 0.36], [0.95, 0.42, 0.32],
                  [0.26, 0.76, 0.80], [0.22, 0.38, 0.90]])


def renkler(wx, wy):
    rho = np.clip(np.hypot(wx - STAR_C[0], wy - STAR_C[1]) / STAR_R, 0, 1)
    return np.stack([np.interp(rho, PAL_T, PAL_C[:, c]) for c in range(3)], 1).astype(np.float32)


# ── çizim yardımcıları ────────────────────────────────────────────────
def font(size, bold=False):
    p = Path("C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf")
    return ImageFont.truetype(str(p), size) if p.exists() else ImageFont.load_default()


F_CODE, F_CODE_B = font(23), font(23, True)
F_CAP, F_INFO, F_CALL, F_SMALL = font(46, True), font(26), font(30, True), font(22)


def ease(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def box_blur(a, r):
    for axis in (0, 1):
        a = np.swapaxes(a, 0, axis)
        p = np.pad(a, [(r + 1, r)] + [(0, 0)] * (a.ndim - 1))
        cs = np.cumsum(p, axis=0)
        a = (cs[2 * r + 1:] - cs[: -2 * r - 1]) / (2 * r + 1)
        a = np.swapaxes(a, 0, axis)
    return a


_ramp = np.ones(H_TOP, dtype=np.float32)
_ramp[:160] = np.linspace(0.55, 1.0, 160)
_ramp[-300:] = np.linspace(1.0, 0.30, 300)
VIGNETTE = _ramp[:, None, None]
BG = np.array([5, 8, 18], dtype=np.float32)
CENTER = (WU / 2, HU / 2)


def w2s(wx, wy, cam, zoom):
    return (wx - cam[0]) * zoom * PX + W / 2, (cam[1] - wy) * zoom * PX + H_TOP / 2


def kamera(p, z, zmax=8.0):
    zoom = zmax ** z
    return (p[0] - (p[0] - CENTER[0]) * (1 - z) / zoom,
            p[1] - (p[1] - CENTER[1]) * (1 - z) / zoom), zoom


def egri(u):                          # sonlara doğru yavaşlayan zaman
    return 0.55 * u + 0.45 * math.sin(u * math.pi / 2)


def ok_ciz(d, sx, sy, aci, uzun, renk):
    ex, ey = sx + uzun * math.cos(aci), sy + uzun * math.sin(aci)
    d.line((sx, sy, ex, ey), fill=renk, width=5)
    for s in (0.62, -0.62):
        d.line((ex, ey, ex - 22 * math.cos(aci + s), ey - 22 * math.sin(aci + s)), fill=renk, width=5)


_TOK = re.compile(r"(#.*$)|(\".*?\"|'.*?')|(\b(?:def|return|for|in|while|if|else|int|range|"
                  r"import|from|as)\b)|(\b\d+(?:\.\d+)?\b)")


def renkli_yaz(d, x, y, line, f):
    pos, cx = 0, x
    for m in _TOK.finditer(line):
        a, b = m.span()
        if a > pos:
            d.text((cx, y), line[pos:a], font=f, fill=(198, 206, 216))
            cx += d.textlength(line[pos:a], font=f)
        col = ((110, 140, 128) if m.group(1) else (165, 214, 167) if m.group(2)
               else ACCENT if m.group(3) else (240, 170, 120))
        d.text((cx, y), m.group(0), font=f, fill=col)
        cx += d.textlength(m.group(0), font=f)
        pos = b
    if pos < len(line):
        d.text((cx, y), line[pos:], font=f, fill=(198, 206, 216))


class Panel:
    """Alt yarı: üstte terminal, altında hikâye dosyasının satırları."""

    def __init__(self, src, ad):
        self.src, self.ad = src, ad
        self.scroll = float(self.bul("ileri") - 4)
        self.term = [("› python " + ad, -999)]

    def bul(self, etiket):
        hedef = "# " + ETIKET[etiket]
        for i, s in enumerate(self.src):
            if hedef in s:
                return i
        raise ValueError(etiket)

    def ciz(self, f, etiket):
        img = Image.new("RGB", (W, PANEL_H), (7, 9, 13))
        d = ImageDraw.Draw(img)
        hl = self.bul(etiket)
        self.scroll += (hl - 4 - self.scroll) * 0.16
        top, lh = 176, 31
        s0 = math.floor(self.scroll)
        frac = self.scroll - s0
        for k in range(-1, (PANEL_H - top) // lh + 2):
            i = s0 + k
            if not 0 <= i < len(self.src):
                continue
            yy = top + (k - frac) * lh
            if i == hl:
                d.rectangle((0, yy - 3, W, yy + lh - 5), fill=(46, 37, 20))
                d.rectangle((0, yy - 3, 6, yy + lh - 5), fill=ACCENT)
            d.text((22, yy), f"{i + 1:3d}", font=F_CODE, fill=(78, 88, 100))
            satir = re.sub(r"(\S)\s{3,}#", r"\1   #", self.src[i])[:77]
            renkli_yaz(d, 88, yy, satir, F_CODE_B if i == hl else F_CODE)
        d.rectangle((0, 0, W, 166), fill=(3, 4, 6))
        d.rectangle((0, 0, W, 52), fill=(14, 17, 24))
        for j, c in enumerate([(235, 95, 90), (240, 190, 80), (95, 200, 120)]):
            d.ellipse((26 + j * 26, 19, 40 + j * 26, 33), fill=c)
        d.text((118, 26), self.ad, font=F_CODE, fill=(200, 208, 218), anchor="lm")
        d.text((W - 26, 26), "python · numpy", font=F_CODE, fill=(110, 120, 135), anchor="rm")
        d.line((0, 166, W, 166), fill=(34, 40, 52), width=2)
        son = self.term[-3:]
        for j, (t, f0) in enumerate(son):
            n = len(t) if f0 < 0 else max(0, min(len(t), (f - f0) * 2))
            d.text((26, 62 + j * 33), t[:n], font=F_CODE,
                   fill=(150, 220, 160) if j == len(son) - 1 else (120, 135, 150))
        return np.asarray(img)


class Film:
    """Hikâye dosyasından gelen konumları sahnelere dönüştürür."""

    A_N, A_STEP, B_N, C_N, D_N, E_N, F_N, G_N = 90, 2, 105, 300, 90, 90, 210, 60

    def __init__(self, kaynak, x0, y0, engeller, gen, scale, dt, n_adim):
        kaynak = Path(kaynak)
        self.panel = Panel(kaynak.read_text(encoding="utf-8").splitlines(), kaynak.name)
        self.renk = renkler(x0 / scale, y0 / scale)
        self.eng, self.gen, self.scale, self.dt, self.n = engeller, gen, scale, dt, n_adim
        self.toplam = n_adim - 1
        self.c_hedef = [max(1, round(self.toplam * egri(i / (self.C_N - 1)))) for i in range(self.C_N)]
        self.f_hedef = [max(1, round(self.toplam * egri(i / (self.F_N - 1)))) for i in range(self.F_N)]
        self.ci = self.fi = 0
        self.f = 0
        OUT.mkdir(exist_ok=True)
        self.yol = OUT / "kaostan_duzen_v3.mp4"
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
             "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(self.yol)], stdin=subprocess.PIPE)

    # ── çizim ──
    def parcaciklar(self, x, y, cam=CENTER, zoom=1.0):
        sx, sy = w2s(x / self.scale, y / self.scale, cam, zoom)
        sx, sy = np.floor(sx).astype(np.int64), np.floor(sy).astype(np.int64)
        m = (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H_TOP)
        idx = sy[m] * W + sx[m]
        acc = np.empty((H_TOP * W, 3), dtype=np.float32)
        for c in range(3):
            acc[:, c] = np.bincount(idx, weights=self.renk[m, c], minlength=H_TOP * W)
        acc = acc.reshape(H_TOP, W, 3)
        dots = box_blur(acc, 1) * 9.0
        small = acc.reshape(H_TOP // 4, 4, W // 4, 4, 3).sum(axis=(1, 3))
        glow = np.repeat(np.repeat(box_blur(box_blur(small, 4), 4), 4, 0), 4, 1)
        out = (BG + 255.0 * (1.0 - np.exp(-(dots * 0.55 + glow * 0.9) * 1.3))) * VIGNETTE
        return np.clip(out, 0, 255).astype(np.uint8)

    def ust(self, arr, *, cam=CENTER, zoom=1.0, cap, k, sayac, hiz, call=None, call_a=0.0,
            vurgu=None, hayalet=None):
        img = Image.fromarray(arr)
        d = ImageDraw.Draw(img, "RGBA")
        for ox, oy in self.eng:
            cx, cy = w2s(ox, oy, cam, zoom)
            for rr, a in ((self.gen * PX * zoom, 70), (self.gen * PX * zoom * 0.45, 50)):
                d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=(40, 60, 100, a), width=2)
        d.text((W / 2, INFO_Y), f"{sayac}   ·   {hiz}", font=F_INFO, fill=(200, 210, 225, 200), anchor="mm")
        if vurgu is not None:
            vx, vy, aci, a = vurgu
            sx, sy = w2s(vx, vy, cam, zoom)
            if a > 0.01:
                d.ellipse((sx - 16, sy - 16, sx + 16, sy + 16), outline=ACCENT + (int(255 * a),), width=3)
                ok_ciz(d, sx, sy, aci, 110, ACCENT + (int(255 * a),))
        if hayalet is not None:
            hx, hy, kay, a = hayalet
            sx, sy = w2s(hx, hy, cam, zoom)
            d.ellipse((sx - 16, sy - 16, sx + 16, sy + 16), outline=(220, 225, 235, int(200 * a)), width=3)
            d.ellipse((sx + kay - 7, sy - 7, sx + kay + 7, sy + 7), fill=ACCENT + (int(255 * a),))
            d.text((sx, sy + 46), "temsilî büyütme", font=F_SMALL, fill=(220, 225, 235, int(220 * a)), anchor="mm")
            d.text((sx, sy + 74), "gerçek kayma: 0,00000006 birim", font=F_SMALL,
                   fill=(220, 225, 235, int(220 * a)), anchor="mm")
        if call and call_a > 0.01:
            tw = d.textlength(call, font=F_CALL)
            bx0, bx1 = (W - tw) / 2 - 26, (W + tw) / 2 + 26
            d.rounded_rectangle((bx0, CALL_Y - 34, bx1, CALL_Y + 34), radius=12,
                                fill=(10, 12, 18, int(225 * call_a)), outline=ACCENT + (int(230 * call_a),), width=2)
            d.text((W / 2, CALL_Y), call, font=F_CALL, fill=(255, 236, 200, int(255 * call_a)), anchor="mm")
        a = ease(k / 10)
        if a > 0.01:
            d.text((W / 2 + 2, CAP_Y + 2), cap, font=F_CAP, fill=(0, 0, 0, int(170 * a)), anchor="mm")
            d.text((W / 2, CAP_Y), cap, font=F_CAP, fill=(255, 244, 222, int(255 * a)), anchor="mm")
        return np.asarray(img)

    def kare(self, ust, etiket):
        self.p.stdin.write(np.vstack([ust, self.panel.ciz(self.f, etiket)]).tobytes())
        self.f += 1

    def satir(self, etiket):
        return re.sub(r"\s{2,}", "   ", self.panel.src[self.panel.bul(etiket)].strip())

    # ── sahneler ──
    def ileri(self, n, x, y):
        bas = self.n - self.A_N * self.A_STEP
        if n <= bas or (n - bas) % self.A_STEP:
            return
        k = (n - bas) // self.A_STEP - 1
        if k == 64:
            self.panel.term.append((f"› ileri: {self.n} adım tamam", self.f))
        self.kare(self.ust(self.parcaciklar(x, y), cap="Bu kaos 20 saniye önce bir düzendi.", k=k,
                           sayac=f"adım {n}", hiz="hızlar: ileri"), "ileri")

    def yakinlas(self, x, y, xo, yo):
        px, py = x / self.scale, y / self.scale
        de = np.min(np.hypot(px[:, None] - self.eng[None, :, 0], py[:, None] - self.eng[None, :, 1]), 1)
        i = int(np.argmin(np.hypot(px - 4.5, py - 5.0) + 10.0 * (de < 0.9)))
        self.P = (px[i], py[i])
        th0 = math.atan2(-(y[i] - yo[i]), x[i] - xo[i])
        for k in range(self.B_N):
            z = ease(k / 30) if k < 30 else (1.0 if k < 80 else 1 - ease((k - 80) / 25))
            cam, zoom = kamera(self.P, z)
            oka = min(1.0, max(0.0, (k - 26) / 8)) * (1 - min(1.0, max(0.0, (k - 82) / 10)))
            if k == 58:
                self.panel.term.append(("› hızlar ters çevrildi", self.f))
            ust = self.ust(self.parcaciklar(x, y, cam, zoom), cam=cam, zoom=zoom,
                           cap="Bütün hızları tersine çeviriyoruz.", k=k, sayac=f"adım {self.n}",
                           hiz="hızlar: ters" if k >= 58 else "hızlar: ileri",
                           call=self.satir("ters"), call_a=ease((k - 18) / 10) * (1 - ease((k - 92) / 10)),
                           vurgu=(self.P[0], self.P[1], th0 + math.pi * ease((k - 45) / 25), oka))
            self.kare(ust, "ters")

    def geri(self, kalan, x, y):
        yapilan = self.toplam - kalan
        while self.ci < self.C_N and self.c_hedef[self.ci] <= yapilan:
            k = self.ci
            ust = self.ust(self.parcaciklar(x, y), cap="Aynı yasa. Geri yönde.", k=k,
                           sayac=f"adım {kalan}", hiz="hızlar: ters",
                           call=self.satir("yasa"), call_a=ease(k / 10) * (1 - ease((k - 70) / 12)))
            self.kare(ust, "yasa" if k < 90 else "geri")
            self.ci += 1

    def sonuc(self, birebir, x, y):
        print(f"geri dönüş: {birebir} parçacık bit bit aynı")
        self.panel.term.append((f"› birebir dönen: {birebir} / {len(x)}", self.f + 6))
        cap = "Sapma: sıfır." if birebir == len(x) else f"Birebir dönen: {birebir}"
        duzen = self.parcaciklar(x, y)
        for k in range(self.D_N):
            self.kare(self.ust(duzen, cap=cap, k=k, sayac="adım 0", hiz="hızlar: ters"), "dogrula")

    def zerre(self, x, y):
        for k in range(self.E_N):
            z = ease(k / 25) if k < 25 else (1.0 if k < 66 else 1 - ease((k - 66) / 24))
            cam, zoom = kamera(self.P, z)
            ha = min(1.0, max(0.0, (k - 24) / 6)) * (1 - min(1.0, max(0.0, (k - 66) / 8)))
            if k == 46:
                self.panel.term.append(("› her parçacık +1/2^24 birim kaydırıldı", self.f))
            ust = self.ust(self.parcaciklar(x, y, cam, zoom), cam=cam, zoom=zoom,
                           cap="Şimdi her parçacığı bir zerre kaydıralım.", k=k,
                           sayac=f"adım {self.n}", hiz="hızlar: ileri",
                           call=self.satir("zerre"), call_a=ease((k - 14) / 10) * (1 - ease((k - 80) / 8)),
                           hayalet=(self.P[0], self.P[1], 34 * ease((k - 34) / 18), ha))
            self.kare(ust, "zerre")

    def tekrar(self, kalan, x, y):
        yapilan = self.toplam - kalan
        while self.fi < self.F_N and self.f_hedef[self.fi] <= yapilan:
            self.kare(self.ust(self.parcaciklar(x, y), cap="Aynı geri sarma, bir kez daha.", k=self.fi,
                               sayac=f"adım {kalan}", hiz="hızlar: ters"), "tekrar")
            self.fi += 1

    def final(self, yakin, x, y):
        print(f"kelebek: 1 piksel içinde dönen {yakin}")
        self.panel.term.append((f"› 1 piksel içinde dönen: {yakin} / {len(x)}", self.f + 4))
        son = self.parcaciklar(x, y)
        for k in range(self.G_N):
            self.kare(self.ust(son, cap="Bir zerre fark, her şeyi değiştirir.", k=k,
                               sayac="adım 0", hiz="hızlar: ters"), "olc")
        self.p.stdin.close()
        self.p.wait()
        print(f"video: {self.f} kare, {self.f / FPS:.1f} sn -> {self.yol}")
