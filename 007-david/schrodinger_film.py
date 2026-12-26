"""Schrödinger videosu için çizim, sahneler ve sondaki "Ne izledim?" kartları.

Fiziğe dokunmaz. Hikâye dosyası her adımda dalga fonksiyonunu (psi) ve duvarın
öbür tarafındaki ihtimali verir; bu sınıf hangi karenin çizileceğine, hangi
yazının çıkacağına ve kod panelinde hangi satırın vurgulanacağına karar verir.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from kaos_film import (ACCENT, BG, CALL_Y, CAP_Y, F_CALL, F_CAP, F_INFO, FPS, H_TOP, HEIGHT, INFO_Y,
                       OUT, PANEL_H, VIGNETTE, W, Panel, box_blur, ease, renkli_yaz)

_FONT = {}


def yazi(ad, boy):
    if (ad, boy) not in _FONT:
        _FONT[(ad, boy)] = ImageFont.truetype("C:/Windows/Fonts/" + ad, boy)
    return _FONT[(ad, boy)]


F_KOD, F_KOD_B = yazi("consola.ttf", 21), yazi("consolab.ttf", 21)

ETIKET = {"ileri": "elektronu duvara gönder", "duvar": "duvar: enerjiden %30 yüksek",
          "zaman": "zamanı ilerlet", "V": "V'yi sil", "hareket": "hareketi sil", "i": "i'yi sil",
          "m": "kütleyi 4 katına çıkar", "insan": "bir insan için", "kural_i": "iħ ∂ψ/∂t",
          "kural_V": "+ Vψ", "kural_har": "hareket", "gecen": "öbür taraf",
          "sonme": "dalganın sönme hızı"}

RENK = {"i": (190, 120, 255), "sol": (232, 236, 245), "eq": (150, 160, 175),
        "har": (120, 225, 150), "m": (120, 225, 150), "V": ACCENT}
M4 = (255, 135, 160)
SEG = [("i", "i", "i"), ("ℏ ∂ψ/∂t", "sol", None), (" = ", "eq", None), ("−ℏ²/2", "har", "har"),
       ("m", "m", "har"), (" ∇²ψ", "har", "har"), (" + ", "eq", None), ("Vψ", "V", "V")]
GRUP_AD = {"i": "i", "har": "hareket", "V": "duvar"}
C1 = np.array([90, 210, 255], np.float32) / 255
C2 = np.array([190, 120, 255], np.float32) / 255
HALE = np.array([0.25, 0.45, 0.75], np.float32)
FAZ_RENK = np.array([[70, 225, 255], [140, 100, 255], [255, 95, 200]], np.float32) / 255
CALL = {"V": "calistir(..., 0 * DUVAR, ...)   # V'yi sil",
        "hareket": "calistir(..., hareket=False)   # hareketi sil",
        "i": "calistir(..., i=1.0)   # i'yi sil",
        "m": "paket(4.0), m=4.0   # kütleyi 4 katına çıkar",
        "insan": "film.son(t1, t4, insan_icin())   # bir insan için"}
KART_BG = (7, 9, 14)

PLAN = {"tunel": {**{n: 1 for n in range(4, 241, 4)}, **{n: 1 for n in range(242, 461, 2)},
                  **{n: 1 for n in range(461, 481)}},
        "V": {n: 1 for n in range(4, 481, 4)},
        "hareket": {n: 1 for n in range(2, 121, 2)},
        "i": {n: 3 for n in range(1, 25)},
        "m": {n: 1 for n in range(6, 961, 6)}}


def karis(a, b, t):
    return tuple(int(a[c] + (b[c] - a[c]) * t) for c in range(3))


def yuzde(g):
    v = 100 * g
    return (f"{v:.1f}" if v >= 0.95 or v == 0 else f"{v:.2f}").replace(".", ",")


_UST = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def bilimsel(v):
    if not math.isfinite(v):
        return "sonsuz"
    if v < 1000:
        return f"{v:.2f}".replace(".", ",")
    us = math.floor(math.log10(v))
    return f"{v / 10**us:.1f}".replace(".", ",") + "·10" + str(us).translate(_UST)


def sar(d, metin, f, gen):
    satirlar = []
    for par in metin.split("\n"):
        s = ""
        for kelime in par.split(" "):
            aday = (s + " " + kelime).strip()
            if d.textlength(aday, font=f) <= gen:
                s = aday
            else:
                satirlar.append(s)
                s = kelime
        satirlar.append(s)
    return satirlar


def formul(d, cx, cy, boy, *, cizik=None, m4=0.0, vurgu=None, etiket_a=0.0, alfa=1.0):
    cizik = cizik or {}
    f = yazi("cambria.ttc", boy)
    parca = []
    for metin, rk, g in SEG:
        if rk == "m" and m4 > 0.5:
            metin = "(4m)"
        parca.append([metin, rk, g, d.textlength(metin, font=f)])
    x = cx - sum(p[3] for p in parca) / 2
    aralik = {}
    for p in parca:
        p.append(x)
        if p[2]:
            a0, a1 = aralik.get(p[2], (x, x))
            aralik[p[2]] = (min(a0, x), x + p[3])
        x += p[3]
    A = int(255 * alfa)
    if vurgu in aralik:
        x0, x1 = aralik[vurgu]
        c = RENK[vurgu]
        d.rounded_rectangle((x0 - 10, cy - boy * 0.98, x1 + 10, cy + boy * 0.32), radius=10,
                            fill=c + (int(45 * alfa),), outline=c + (int(170 * alfa),), width=2)
    for metin, rk, g, w, x0 in parca:
        c = RENK[rk]
        if rk == "m" and m4 > 0:
            c = karis(c, M4, m4)
        if g and cizik.get(g, 0) > 0:
            c = karis(c, (85, 90, 100), 0.7 * cizik[g])
        d.text((x0, cy), metin, font=f, fill=c + (A,), anchor="ls")
    for g, amt in cizik.items():
        if amt > 0.01 and g in aralik:
            x0, x1 = aralik[g]
            yy = cy - boy * 0.33
            d.line((x0 - 6, yy, x0 - 6 + (x1 - x0 + 12) * amt, yy), fill=(240, 90, 90, A), width=max(3, boy // 13))
    if etiket_a > 0.01:
        fe = yazi("segoeui.ttf", max(18, int(boy * 0.42)))
        for g, (x0, x1) in aralik.items():
            d.text(((x0 + x1) / 2, cy + boy * 0.62), GRUP_AD[g], font=fe,
                   fill=RENK[g] + (int(255 * alfa * etiket_a),), anchor="mm")


class KodPanel(Panel):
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
        self.scroll += (hl - 5 - self.scroll) * 0.16
        top, lh = 176, 28
        s0 = math.floor(self.scroll)
        frac = self.scroll - s0
        for k in range(-1, (PANEL_H - top) // lh + 2):
            i = s0 + k
            if not 0 <= i < len(self.src):
                continue
            yy = top + (k - frac) * lh
            if i == hl:
                d.rectangle((0, yy - 3, W, yy + lh - 4), fill=(46, 37, 20))
                d.rectangle((0, yy - 3, 6, yy + lh - 4), fill=ACCENT)
            d.text((18, yy), f"{i + 1:3d}", font=F_KOD, fill=(78, 88, 100))
            satir = re.sub(r"(\S)\s{3,}#", r"\1   #", self.src[i])[:86]
            renkli_yaz(d, 72, yy, satir, F_KOD_B if i == hl else F_KOD)
        d.rectangle((0, 0, W, 166), fill=(3, 4, 6))
        d.rectangle((0, 0, W, 52), fill=(14, 17, 24))
        for j, c in enumerate([(235, 95, 90), (240, 190, 80), (95, 200, 120)]):
            d.ellipse((26 + j * 26, 19, 40 + j * 26, 33), fill=c)
        d.text((118, 26), self.ad, font=F_KOD, fill=(200, 208, 218), anchor="lm")
        d.text((W - 26, 26), "python · numpy", font=F_KOD, fill=(110, 120, 135), anchor="rm")
        d.line((0, 166, W, 166), fill=(34, 40, 52), width=2)
        son = self.term[-3:]
        for j, (t, f0) in enumerate(son):
            n = len(t) if f0 < 0 else max(0, min(len(t), (f - f0) * 2))
            d.text((26, 62 + j * 33), t[:n], font=F_KOD,
                   fill=(150, 220, 160) if j == len(son) - 1 else (120, 135, 150))
        return np.asarray(img)


class Film:
    def __init__(self, kaynak, duvar_x, kalinlik):
        kaynak = Path(kaynak)
        self.panel = KodPanel(kaynak.read_text(encoding="utf-8").splitlines(), kaynak.name)
        self.wx0, self.wx1 = (duvar_x - kalinlik / 2) * 2, (duvar_x + kalinlik / 2) * 2
        self.f = 0
        self.log, self.etap, self.g, self.toplam = [], "tunel", 0.0, 1.0
        self.sahne = None
        self.ref = None
        self.cap, self.cap_f = None, 0
        self.cizik = {"i": 0.0, "har": 0.0, "V": 0.0}
        self.m4 = 0.0
        self.form = dict(y=330, boy=44, alfa=0.0, vurgu=None, etiket_a=0.0)
        self.klip, self.son_kare, self.sonuc = {}, {}, {}
        OUT.mkdir(exist_ok=True)
        self.yol = OUT / "schrodinger_v1.mp4"
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
             "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(self.yol)], stdin=subprocess.PIPE)

    # ── çizim ──
    def dalga(self, psi):
        with np.errstate(all="ignore"):
            P = np.nan_to_num(np.abs(psi) ** 2, nan=1e30, posinf=1e30)
            b = np.clip(np.sqrt(P / self.ref), 0, 1).astype(np.float32)      # parlaklık |ψ|² ile artar
            faz = np.nan_to_num(np.angle(psi)).astype(np.float32)
        w = np.stack([0.5 + 0.5 * np.cos(faz - 2 * np.pi * j / 3) for j in range(3)], -1) ** 2
        renk = (w / w.sum(-1, keepdims=True)) @ FAZ_RENK
        ny, nx = b.shape
        kucuk = b.reshape(ny // 4, 4, nx // 4, 4).mean((1, 3))
        hale = np.repeat(np.repeat(box_blur(box_blur(kucuk, 3), 3), 4, 0), 4, 1)
        rgb = b[..., None] * renk + (b**4)[..., None] * 0.25 + hale[..., None] * HALE * 0.35
        out = np.clip(BG / 255 + rgb, 0, 1)
        img = Image.fromarray((out * 255).astype(np.uint8)).resize((W, H_TOP), Image.BILINEAR)
        return (np.asarray(img).astype(np.float32) * VIGNETTE).astype(np.uint8)

    def duvarli(self, ham):
        a = 1 - self.cizik["V"]
        if a < 0.01:
            return ham
        img = Image.fromarray(ham)
        d = ImageDraw.Draw(img, "RGBA")
        for pay, al in ((14, 30), (6, 70), (0, 230)):
            d.rectangle((self.wx0 - pay, 0, self.wx1 + pay, H_TOP), fill=ACCENT + (int(al * a),))
        d.text((self.wx1 + 22, 430), "V", font=yazi("cambria.ttc", 40), fill=ACCENT + (int(255 * a),), anchor="lm")
        return np.asarray(img)

    def ust(self, arr, *, cap, info="", call=None, call_a=0.0, ekstra=None):
        img = Image.fromarray(arr)
        d = ImageDraw.Draw(img, "RGBA")
        if info:
            tw = d.textlength(info, font=F_INFO)
            d.rounded_rectangle(((W - tw) / 2 - 18, INFO_Y - 22, (W + tw) / 2 + 18, INFO_Y + 22), radius=10,
                                fill=(6, 8, 14, 170))
            d.text((W / 2, INFO_Y), info, font=F_INFO, fill=(200, 210, 225, 220), anchor="mm")
        fm = self.form
        if fm["alfa"] > 0.01:
            fw = d.textlength("iℏ ∂ψ/∂t = −ℏ²/2(4m) ∇²ψ + Vψ", font=yazi("cambria.ttc", fm["boy"]))
            d.rounded_rectangle(((W - fw) / 2 - 22, fm["y"] - fm["boy"] * 1.05, (W + fw) / 2 + 22,
                                 fm["y"] + fm["boy"] * (0.45 + 0.5 * fm["etiket_a"])), radius=14,
                                fill=(6, 8, 14, int(165 * fm["alfa"])))
            formul(d, W / 2, fm["y"], fm["boy"], cizik=self.cizik, m4=self.m4, vurgu=fm["vurgu"],
                   etiket_a=fm["etiket_a"], alfa=fm["alfa"])
        if ekstra:
            ekstra(d)
        if call and call_a > 0.01:
            tw = d.textlength(call, font=F_CALL)
            d.rounded_rectangle(((W - tw) / 2 - 26, CALL_Y - 34, (W + tw) / 2 + 26, CALL_Y + 34), radius=12,
                                fill=(10, 12, 18, int(225 * call_a)), outline=ACCENT + (int(230 * call_a),), width=2)
            d.text((W / 2, CALL_Y), call, font=F_CALL, fill=(255, 236, 200, int(255 * call_a)), anchor="mm")
        if cap != self.cap:
            self.cap, self.cap_f = cap, self.f
        a = ease((self.f - self.cap_f) / 10)
        if cap and a > 0.01:
            tw = d.textlength(cap, font=F_CAP)
            d.rounded_rectangle(((W - tw) / 2 - 24, CAP_Y - 38, (W + tw) / 2 + 24, CAP_Y + 38), radius=14,
                                fill=(6, 8, 14, int(150 * a)))
            d.text((W / 2 + 2, CAP_Y + 2), cap, font=F_CAP, fill=(0, 0, 0, int(170 * a)), anchor="mm")
            d.text((W / 2, CAP_Y), cap, font=F_CAP, fill=(255, 244, 222, int(255 * a)), anchor="mm")
        return np.asarray(img)

    def kare(self, ust, etiket):
        self.p.stdin.write(np.vstack([ust, self.panel.ciz(self.f, etiket)]).tobytes())
        self.kaydet()

    def kaydet(self):                      # müzik için kare kare sahne ve veri kaydı
        self.log.append([self.etap, round(self.g, 6), round(math.log10(max(self.toplam, 1e-300)), 3)
                         if math.isfinite(self.toplam) else 999.0])
        self.f += 1

    def satir(self, etiket):
        if etiket in CALL:
            return CALL[etiket]
        return re.sub(r"\s{2,}", "   ", self.panel.src[self.panel.bul(etiket)].strip())

    def terminal(self, metin, gecikme=4):
        self.panel.term.append((metin, self.f + gecikme))

    def bilgi(self, n, g):
        return f"adım {n:3d}   ·   duvarın öbür tarafında: %{yuzde(g)}"

    # ── simülasyon sahneleri ──
    def goster(self, sahne, n, psi, g):
        if self.ref is None:
            self.ref = float(np.max(np.abs(psi) ** 2))
        if sahne != self.sahne:
            self.sahne, self.k, self.gecti = sahne, 0, None
            self.etap, self.g = sahne + "_giris", 0.0
            getattr(self, "giris_" + sahne)(psi)
        self.etap, self.g = sahne, g
        tekrar = PLAN[sahne].get(n, 0)
        if not tekrar:
            return
        taban = self.duvarli(self.dalga(psi))
        self.son_kare[sahne] = taban
        if self.k % 2 == 0:
            self.klip.setdefault(sahne, []).append(taban[::2, ::2].copy())
        if sahne == "i":
            with np.errstate(all="ignore"):
                self.toplam = float(np.sum(np.abs(psi) ** 2))
        for _ in range(tekrar):
            cap, info, et, call, call_a = getattr(self, "akis_" + sahne)(n, g)
            self.kare(self.ust(taban, cap=cap, info=info, call=call, call_a=call_a), et)
        self.k += 1

    def bitti(self, sahne, psi, g):
        self.sonuc[sahne] = g
        getattr(self, "bitis_" + sahne)(g)

    def bekle(self, sahne, n, cap, info, et, vurgu=None, karart=0.0):
        self.form["vurgu"] = vurgu
        self.etap = sahne + "_bekle"
        son = self.son_kare[sahne].astype(np.float32)
        for k in range(n):
            c = 1 - karart * ease(k / 20)
            self.kare(self.ust((son * c).astype(np.uint8), cap=cap, info=info), et)
        self.form["vurgu"] = None

    def giris(self, psi, n, cap, call_et, et, guncelle):
        ham = self.dalga(psi)
        for k in range(n):
            guncelle(k)
            self.kare(self.ust(self.duvarli(ham), cap=cap, info=self.bilgi(0, 0.0), call=self.satir(call_et),
                               call_a=ease((k - 6) / 10) * (1 - ease((k - n + 8) / 8))), et)

    # tünelleme
    def giris_tunel(self, psi):
        self.form["alfa"] = 0.0

    def akis_tunel(self, n, g):
        k = self.k
        if k < 75:
            return ("Bir elektronu bir duvara gönderelim.", self.bilgi(n, g), "duvar" if k < 70 else "zaman",
                    self.satir("duvar"), ease((k - 12) / 10) * (1 - ease((k - 62) / 10)))
        if self.gecti is None and g > 0.02:
            self.gecti = k
        cap = "Ama bir kısmı öbür tarafa geçti." if self.gecti is not None else "Enerjisi duvarı aşmaya yetmiyor."
        return cap, self.bilgi(n, g), "zaman" if self.gecti is None else "gecen", None, 0.0

    def bitis_tunel(self, g):
        self.terminal(f"› duvarın öbür tarafına geçen: %{yuzde(g)}")
        self.bekle("tunel", 66, "Ama bir kısmı öbür tarafa geçti.", self.bilgi(480, g), "gecen")

    # denklem ve V
    def giris_V(self, psi):
        bg = (self.son_kare["tunel"].astype(np.float32) * 0.28).astype(np.uint8)
        fm = self.form
        for k in range(135):
            self.etap = "denklem"
            if k < 108:
                fm.update(y=560, boy=64, alfa=ease(k / 15), etiket_a=ease((k - 24) / 12),
                          vurgu="i" if 30 <= k < 56 else "har" if 56 <= k < 82 else "V" if 82 <= k < 108 else None)
            else:
                u = ease((k - 108) / 27)
                fm.update(y=560 + (330 - 560) * u, boy=round(64 + (44 - 64) * u), etiket_a=1 - u, vurgu=None)
            cap = "Hepsini yapan tek bir denklem." if k < 64 else "Şimdi parçalarını tek tek silelim."
            et = "kural_i" if k < 56 else "kural_har" if k < 82 else "kural_V"
            self.kare(self.ust(bg, cap=cap, info="Schrödinger denklemi  ·  1926"), et)
        fm.update(y=330, boy=44, etiket_a=0.0)
        self.etap = "V_giris"

        def g(k):
            self.cizik["V"] = ease((k - 10) / 18)
        self.giris(psi, 56, "V'yi silelim.", "V", "V", g)

    def akis_V(self, n, g):
        return ("V'yi silelim." if self.k < 30 else "Duvar yok oldu.", self.bilgi(n, g), "zaman", None, 0.0)

    def bitis_V(self, g):
        self.terminal(f"› V olmadan geçen: %{yuzde(g)}")
        self.bekle("V", 56, "Duvarı yapan harf: V.", self.bilgi(480, g), "kural_V", vurgu="V")

    # hareket
    def giris_hareket(self, psi):
        def g(k):
            self.cizik["V"] = 1 - ease(k / 12)
            self.cizik["har"] = ease((k - 16) / 18)
        self.giris(psi, 58, "Şimdi hareket terimini silelim.", "hareket", "hareket", g)

    def akis_hareket(self, n, g):
        return ("Şimdi hareket terimini silelim." if self.k < 16 else "Dalga olduğu yerde donup kaldı.",
                self.bilgi(n, g), "zaman", None, 0.0)

    def bitis_hareket(self, g):
        self.terminal("› hareket olmadan: dalga yerinden kıpırdamadı")
        self.bekle("hareket", 56, "Hareketi yapan bu terim.", self.bilgi(120, g), "kural_har", vurgu="har")

    # i
    def giris_i(self, psi):
        def g(k):
            self.cizik["har"] = 1 - ease(k / 12)
            self.cizik["i"] = ease((k - 18) / 18)
        self.giris(psi, 66, "Peki tek bir harfi, i'yi silersek?", "i", "i", g)

    def akis_i(self, n, g):
        cap = "Toplam ihtimal hep 1 olmalı." if self.toplam < 50 else "Denklem patladı."
        return cap, f"adım {n:2d}   ·   toplam ihtimal: {bilimsel(self.toplam)}", "zaman", None, 0.0

    def bitis_i(self, g):
        self.patlama = self.toplam
        self.terminal(f"› i olmadan toplam ihtimal: {bilimsel(self.toplam)}")
        self.bekle("i", 60, "Her şeyi dengede tutan tek harf: i.",
                   f"adım 24   ·   toplam ihtimal: {bilimsel(self.toplam)}", "kural_i", vurgu="i", karart=0.7)

    # kütle
    def giris_m(self, psi):
        def g(k):
            self.cizik["i"] = 1 - ease(k / 12)
            self.m4 = ease((k - 16) / 16)
        self.giris(psi, 66, "Elektrondan 4 kat ağır bir parçacık.", "m", "m", g)

    def akis_m(self, n, g):
        return ("Elektrondan 4 kat ağır bir parçacık." if self.k < 30 else "Aynı duvar. Aynı enerji.",
                self.bilgi(n, g), "zaman", None, 0.0)

    def bitis_m(self, g):
        t1 = self.sonuc["tunel"]
        self.terminal(f"› 4 kat ağır parçacık: geçen %{yuzde(g)}")
        self.bekle("m", 70, f"Geçen: %{yuzde(t1)} yerine %{yuzde(g)}.", self.bilgi(960, g), "gecen", vurgu="har")

    # ── insan ve kapanış ──
    def son(self, t1, t4, us):
        print(f"tünelleme %{100 * t1:.2f}, 4 kat kütle %{100 * t4:.3f}, i'siz toplam {self.patlama:.3g}, insan 10^{us:.3g}")
        self.t1, self.t4, self.us = t1, t4, us
        self.terminal(f"› insan için ihtimal: 10^({us:.2e})".replace("e+", "e"))
        bg = (self.son_kare["m"].astype(np.float32) * 0.22).astype(np.uint8)
        sifir = bilimsel(-us)

        def ciz(a):
            def f(d):
                d.text((W / 2, 440), "70 kg  ·  10 cm duvar  ·  1 J enerji açığı", font=yazi("segoeui.ttf", 32),
                       fill=(200, 210, 225, int(230 * a)), anchor="mm")
                d.text((W / 2, 570), "0,000 … 0001", font=yazi("cambria.ttc", 96), fill=ACCENT + (int(255 * a),),
                       anchor="mm")
                d.text((W / 2, 680), f"virgülden sonra ≈ {sifir} sıfır", font=yazi("cambria.ttc", 40),
                       fill=(235, 238, 245, int(240 * a)), anchor="mm")
            return f

        self.etap, self.g = "insan", 0.0
        for k in range(170):
            self.form["alfa"] = 1 - ease(k / 15)
            a = ease((k - 10) / 15)
            cap = "Aynı hesap, bir insan için:" if k < 85 else "Bu yüzden duvarlardan geçemiyoruz."
            ust = self.ust(bg, cap=cap, info="", call=self.satir("insan"),
                           call_a=ease((k - 5) / 10) * (1 - ease((k - 75) / 10)), ekstra=ciz(a))
            self.kare(ust, "sonme" if k < 60 else "insan")
        self.son_ust = ust
        self.etap = "kararma"
        for k in range(24):
            a = 1 - ease(k / 22)
            tam = np.vstack([self.son_ust, self.panel.ciz(self.f, "insan")]).astype(np.float32)
            self.p.stdin.write((tam * a + np.array(KART_BG) * (1 - a)).astype(np.uint8).tobytes())
            self.kaydet()
        self.kartlar()
        self.p.stdin.close()
        self.p.wait()
        (OUT / "schrodinger_v1_olay.json").write_text(json.dumps(self.log), encoding="utf-8")
        print(f"video: {self.f} kare, {self.f / FPS:.1f} sn -> {self.yol}")

    # ── Ne izledim? ──
    def kartlar(self):
        t1, t4 = yuzde(self.t1), yuzde(self.t4)
        kartlar = [
            ("Schrödinger denklemi", dict(etiket_a=1.0), ("tunel", 0, 48, 2),
             "Erwin Schrödinger, 1926. Bir parçacığın dalgasının zaman içinde nasıl değiştiğini söyler. "
             "Ekrandaki parlaklık |ψ|²: parçacığı o noktada bulma ihtimali. Renkli halkalar dalganın "
             "açısı (fazı). Videodaki her kare, alttaki kodun bu denklemi adım adım çözmesiyle hesaplandı; "
             "hiçbiri elle çizilmedi."),
            ("Tünelleme", dict(), ("tunel", 0, None, 2),
             "Duvarın yüksekliği (V), elektronun enerjisinden %30 fazlaydı. Klasik fizikte bir top böyle bir "
             "duvardan geri seker. Ama dalga duvarın içinde sıfıra inmez, sönerek ilerler; duvar yeterince "
             f"inceyse bir parçası öbür tarafa çıkar. Bu simülasyonda geçen: %{t1}.\n"
             "Güneş'teki füzyon da bu sayede gerçekleşir: çekirdekler aralarındaki itme duvarını tünelleyerek aşar."),
            ("V'yi sildik", dict(cizik={"V": 1.0}), ("V", 0, None, 2),
             "V, ortamı anlatan terim: parçacığın her noktada karşılaştığı enerji engeli. Ekrandaki duvar, "
             "V'nin yüksek olduğu ince bir şeritten ibaretti. V silinince engel kalmadı ve dalganın "
             f"neredeyse tamamı geçti (%{yuzde(self.sonuc['V'])})."),
            ("Hareket terimini sildik", dict(cizik={"har": 1.0}), ("hareket", 0, None, 2),
             "−ℏ²/2m ∇²ψ hareket enerjisini anlatır: dalganın kıvrımlarını ilerlemeye ve yayılmaya çevirir. "
             "Bu terim silinince denklemde dalgayı yerinden oynatacak hiçbir şey kalmadı. Dalga olduğu yerde "
             "dondu; duvara hiç ulaşamadı."),
            ("i'yi sildik", dict(cizik={"i": 1.0}), ("i", 0, None, 4),
             "i, −1'in kareköküdür. Dalgayı büyütmeden döndürür; bu yüzden toplam ihtimal hep 1 kalır. "
             "i silinince denklem, zamanda geriye işleyen bir ısı denklemine dönüşür. Bu kararsızdır: en küçük "
             "dalgacıklar, bilgisayarın yuvarlama hataları bile, her adımda katlanarak büyür. 24 adımda toplam "
             f"ihtimal 1'den {bilimsel(self.patlama)} değerine çıktı."),
            ("Kütleyi 4 katına çıkardık", dict(m4=1.0), ("m", 0, None, 2),
             "Aynı enerjide, ağır bir parçacığın dalgası duvarın içinde daha hızlı söner. "
             f"Geçen oran: %{t1} → %{t4}.\n"
             "Aynı hesabı kaba bir yaklaşımla 70 kg'lık bir insan, 10 cm'lik bir duvar ve 1 joule'lük enerji "
             f"açığı için yaptık: ihtimal 10 üzeri −{bilimsel(-self.us)}. Yani virgülden sonra yaklaşık "
             "bu kadar sıfır var. Kuantum etkileri ancak çok küçük kütlelerde görünür hâle gelir."),
            ("Dürüst notlar", dict(), None,
             "• Simülasyon 2 boyutlu; gerçek dünya 3 boyutlu.\n"
             "• Birimler: ℏ = 1, elektron kütlesi = 1. Duvarın yüksekliği ve kalınlığı, etki görünür olsun diye "
             "seçildi.\n"
             "• Kenarlarda dalgayı yutan bir şerit var; dalga ekrandan çıkıp öbür kenardan geri girmesin diye.\n"
             "• İnsan hesabı kaba bir tahmin (WKB yaklaşımı); önemli olan sayının büyüklüğü.\n"
             "• Bütün sonuçlar ekranda akan koddan hesaplandı. Kod: schrodinger_v1.py"),
        ]
        for j, (baslik, fm, klip, govde) in enumerate(kartlar):
            self.kart(j + 1, len(kartlar), baslik, fm, klip, govde)

    def kart(self, no, toplam, baslik, fm, klip, govde):
        n = int(FPS * (4.0 + len(govde) / 21))
        kareler, hiz = [], 2
        if klip:
            ad, a, b, hiz = klip
            kareler = self.klip.get(ad, [])[a:b]
        olcu = ImageDraw.Draw(Image.new("RGB", (8, 8)))
        fg = yazi("cambria.ttc", 33)
        satirlar = sar(olcu, govde, fg, 940)
        for k in range(n):
            img = Image.new("RGB", (W, HEIGHT), KART_BG)
            d = ImageDraw.Draw(img, "RGBA")
            a = ease(k / 12) * (1 - ease((k - n + 12) / 10))
            A = int(255 * a)
            d.text((W / 2, 250), f"NE İZLEDİM?   {no}/{toplam}", font=yazi("segoeuib.ttf", 26),
                   fill=ACCENT + (A,), anchor="mm")
            d.text((W / 2, 312), baslik, font=yazi("segoeuib.ttf", 50), fill=(245, 246, 250, A), anchor="mm")
            formul(d, W / 2, 410, 44, cizik=fm.get("cizik"), m4=fm.get("m4", 0.0), etiket_a=fm.get("etiket_a", 0.0),
                   alfa=a)
            y = 470
            if kareler:
                kk = kareler[(k // hiz) % len(kareler)]
                kk = Image.fromarray((kk.astype(np.float32) * a + np.array(KART_BG) * (1 - a)).astype(np.uint8))
                img.paste(kk.resize((600, 640), Image.BILINEAR), (240, 450))
                d.rectangle((239, 449, 240 + 600, 450 + 640), outline=(60, 70, 90, A), width=1)
                y = 1118
            for s in satirlar:
                d.text((70, y), s, font=fg, fill=(226, 230, 238, A))
                y += 46
            self.p.stdin.write(np.asarray(img).tobytes())
            self.etap = f"kart{no}"
            self.kaydet()
