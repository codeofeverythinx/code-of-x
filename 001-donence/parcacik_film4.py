"""Müziğe oturan parçacık filmi, dördüncü sürüm.

Farkları (parcacik_film3'e göre):
  - kamera şeklin etrafında sağa sola ve yukarı aşağı döner; ışık dünyaya sabit,
    kamera döndükçe gölgeler yer değiştirir
  - "dal" geçişi: kamera şekle hızla dalar, şekil patlayarak dağılır, kamera geri
    çekilirken yeni şekil toparlanır; "geri" geçişi: kamera yakından geri çekilir
  - ritim yumuşatıldı: vuruşta hafif nabız, basla ince titreşim
  - kod paneli: o an kurulan şeklin fonksiyonu satır satır yazılır, kod akar
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from kaos_film import ACCENT, FPS, H_TOP, HEIGHT, OUT, PANEL_H, W, box_blur, renkli_yaz
from parcacik_film import CY, DIST, FPX, GECIKME, YON, toz
from parcacik_film2 import renk_rgb
from schrodinger_film import F_KOD, F_KOD_B

ISIK = np.array([-0.55, 0.65, -0.5]) / np.linalg.norm([-0.55, 0.65, -0.5])   # dünyaya sabit
KIVILCIM = np.array([0.82, 0.93, 1.0], np.float32)
F_VERI = ImageFont.truetype("consola.ttf", 12)
# veri göstergesi renkleri: etiket, değer, dolu, o anki vuruş, boş nokta, boş çubuk
VERI_RENK = {
    "mavi": ((92, 128, 170), (205, 228, 255), (120, 170, 230), (235, 245, 255), (60, 82, 110), (30, 42, 58)),
    "beyaz": ((255, 255, 255), (255, 255, 255), (255, 255, 255), (255, 255, 255), (110, 110, 110), (55, 55, 55)),
    "mavi_beyaz": ((92, 128, 170), (205, 228, 255), (255, 255, 255), (255, 255, 255), (60, 82, 110), (30, 42, 58)),
}
VERI_RENK["blue_white"] = VERI_RENK["mavi_beyaz"]     # videoda görünen kod İngilizce
# white: beyaz parçacıklı videolar (David): soluk gri etiket, beyaz değer
VERI_RENK["white"] = ((150, 150, 150), (255, 255, 255), (255, 255, 255), (255, 255, 255), (70, 70, 70), (40, 40, 40))
# kanal adı (sağ alt, morph'un üstü): "@" rengi, ad rengi. None = veri göstergesinin renkleri
_H_BOLUK, _CY_BOLUK = H_TOP, CY                       # bölünmüş düzen (001-009)
VERI_Y, VERI_SAG = H_TOP - 26, W - 30                # veri satırının yeri
KANAL = "@codeofeverything"
KANAL_RENK = {"blue": None, "green": ((0, 150, 40), (0, 255, 65)),   # green: yeşil videolar için
              "white": ((150, 150, 150), (255, 255, 255))}           # white: beyaz videolar için


def yumusak(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def disk(yaricap):
    """Kenarı net (yalnızca kenar pikselinde yumuşatılmış) yuvarlak tane damgası."""
    r = int(math.ceil(yaricap))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    k = np.clip(yaricap + 0.5 - np.hypot(xx, yy), 0, 1).astype(np.float32)
    return k / k.sum()


DAMGA = {1: disk(1.15), 2: disk(2.3)}         # orta tane · iri tane


def damga(img, k):
    """Her parçacığı damga şekliyle basar (küçük çekirdekli katlama)."""
    r = k.shape[0] // 2
    p = np.pad(img, ((r, r), (r, r), (0, 0)))
    out = np.zeros_like(img)
    h, w = img.shape[:2]
    for dy in range(k.shape[0]):
        for dx in range(k.shape[1]):
            if k[dy, dx] > 0:
                out += k[dy, dx] * p[dy:dy + h, dx:dx + w]
    return out


def blok(src, ad):
    """Bir şekil fonksiyonunun (üstündeki yorum başlığıyla) satır aralığı."""
    d = next(n for n, s in enumerate(src) if s.startswith(f"def {ad}("))
    i = d
    while i > 0 and src[i - 1].startswith("#"):
        i -= 1
    j = d + 1
    while j < len(src) and (not src[j].strip() or src[j][0] in " \t)"):
        j += 1
    while not src[j - 1].strip():
        j -= 1
    return i, j


def muzik_analiz(yol, nf, fps):
    """Her kare için ses akışı ve bas gücü (kare hızına göre)."""
    with wave.open(str(yol)) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, w.getnchannels()).mean(1) / 32768
    hop, n = sr // fps, 2048
    x = np.pad(x, (n, n + hop * nf))
    pen = np.lib.stride_tricks.sliding_window_view(x, n)[n // 2::hop][: nf + 1] * np.hanning(n)
    S = np.abs(np.fft.rfft(pen, axis=1))
    frek = np.fft.rfftfreq(n, 1 / sr)
    L = np.log1p(20 * S)
    aki = np.r_[0, np.maximum(np.diff(L, axis=0), 0).sum(1)][:nf]
    bas = S[:, (frek > 35) & (frek < 160)].sum(1)[:nf]
    return aki / np.percentile(aki, 95), bas / np.percentile(bas, 95)


def tam_ekran_yap(ac=True):
    """Görsel alanı: tam ekran (1920 px, kod paneli yok) ya da eski bölünmüş düzen (1152 px)."""
    global H_TOP, CY, VERI_Y, VERI_SAG
    H_TOP, CY = (HEIGHT, 880.0) if ac else (_H_BOLUK, _CY_BOLUK)
    # tam ekranda veri satırı Instagram'ın açıklama yazısının üstünde, düğmelerin solunda durur
    VERI_Y, VERI_SAG = (1540, W - 150) if ac else (_H_BOLUK - 26, W - 30)


class AkisPanel:
    """Alt yarı: üstte terminal; altta dosya, şekil kurulurken satır satır yazılır."""

    def __init__(self, src, ad, bloklar):
        self.src, self.ad, self.bloklar = src, ad, bloklar      # (t0, t1, i0, i1)
        self.term = [("› python " + ad, -999)]
        self.scroll = float(bloklar[0][2])
        self.fps = FPS

    def konum(self, t):
        once = [b for b in self.bloklar if b[0] <= t]
        if not once:
            return self.bloklar[0][2], 0
        t0, t1, i0, i1 = once[-1]
        maliyet = [len(self.src[i].rstrip()) + 6 for i in range(i0, i1)]
        yazilan = sum(maliyet) * min(1.0, (t - t0) / (t1 - t0))
        for n, m in enumerate(maliyet):
            if yazilan < m:
                return i0 + n, int(max(0, yazilan - 6))
            yazilan -= m
        return i1 - 1, 999

    def ciz(self, f, t):
        img = Image.new("RGB", (W, PANEL_H), (7, 9, 13))
        d = ImageDraw.Draw(img)
        cur, nc = self.konum(t)
        self.scroll += (cur - self.scroll) * (1 - 0.7 ** (30 / self.fps))   # çalışan satır en üstte
        top, lh = 176, 28
        s0 = math.floor(self.scroll)
        frac = self.scroll - s0
        for kk in range(-1, (PANEL_H - top) // lh + 2):
            i = s0 + kk
            if not 0 <= i < len(self.src):
                continue
            yy = top + (kk - frac) * lh
            satir = re.sub(r"(\S)\s{3,}#", r"\1   #", self.src[i])[:86]
            if i == cur:                        # satır çalıştıkça turuncu dolgu ilerler
                ilerle = 72 + d.textlength(satir[:nc], font=F_KOD_B) if nc < len(satir) else W
                d.rectangle((0, yy - 3, W, yy + lh - 4), fill=(30, 25, 15))
                d.rectangle((0, yy - 3, ilerle, yy + lh - 4), fill=(52, 41, 20))
                d.rectangle((0, yy - 3, 6, yy + lh - 4), fill=ACCENT)
            d.text((18, yy), f"{i + 1:3d}", font=F_KOD, fill=(78, 88, 100))
            renkli_yaz(d, 72, yy, satir, F_KOD_B if i == cur else F_KOD)
        d.rectangle((0, 0, W, 166), fill=(3, 4, 6))
        d.rectangle((0, 0, W, 52), fill=(14, 17, 24))
        for j, c in enumerate([(235, 95, 90), (240, 190, 80), (95, 200, 120)]):
            d.ellipse((26 + j * 26, 19, 40 + j * 26, 33), fill=c)
        d.text((118, 26), self.ad, font=F_KOD, fill=(200, 208, 218), anchor="lm")
        d.text((W - 26, 26), "python · numpy", font=F_KOD, fill=(110, 120, 135), anchor="rm")
        d.line((0, 166, W, 166), fill=(34, 40, 52), width=2)
        son = self.term[-3:]
        for j, (tx, f0) in enumerate(son):
            n = len(tx) if f0 < 0 else max(0, min(len(tx), int((f - f0) * 60 / self.fps)))
            d.text((26, 62 + j * 33), tx[:n], font=F_KOD,
                   fill=(150, 220, 160) if j == len(son) - 1 else (120, 135, 150))
        return np.asarray(img)


class Sekil:
    def __init__(self, fn, n, rng):
        self.fn, self.ad = fn, fn.__name__
        self.rgb = self.ortu = None
        u, v, w = rng.random((3, n))
        x, y, z = fn(u, v, w, 0.0)[:3]
        sira = np.argsort(x * YON[0] + y * YON[1] + z * YON[2])
        self.u, self.v, self.w = u[sira], v[sira], w[sira]

    def __call__(self, t):
        r = self.fn(self.u, self.v, self.w, t)
        n = len(self.u)
        tam = lambda a: np.broadcast_to(np.asarray(a, np.float32), (n,)).astype(np.float32)
        P = np.stack([tam(r[0]), tam(r[1]), tam(r[2])], 1)
        c = r[4] if len(r) > 4 else 0.0
        # 5. satır (n, 3) dizi ise her tanenin kendi rengi (RGB 0-1, ör. armanın renkleri);
        # tek sayı/dizi ise renk ölçeği (eski davranış). Kendi rengi olan şekle mono dokunmaz.
        self.rgb = None
        if np.ndim(c) == 2:
            self.rgb, c = np.broadcast_to(np.asarray(c, np.float32), (n, 3)), 0.0
        B, C = tam(r[3]), tam(c)
        Nn = np.stack([tam(r[5]), tam(r[6]), tam(r[7])], 1) if len(r) > 7 else np.zeros_like(P)
        # 9. satır (isteğe bağlı): bu tane arkasındakini örter mi (derinlik testi; yoksa hepsi)
        self.ortu = tam(r[8]) > 0.5 if len(r) > 8 else None
        return P, B, C, Nn


def kanal_ciz(d, kanal, renk, etiket, deger):
    """Sağ alt, morph'un hemen üstü: kanal adı, "particles" satırıyla aynı sırada, sağa yaslı."""
    if not kanal:
        return
    if KANAL_RENK.get(renk):
        etiket, deger = KANAL_RENK[renk]
    y, sag = VERI_Y - 30, VERI_SAG
    x = sag - d.textlength(kanal, font=F_KOD)
    on, ad = (kanal[0], kanal[1:]) if kanal.startswith("@") else ("", kanal)
    d.text((x, y), on, font=F_KOD, fill=etiket, anchor="lm")
    d.text((x + d.textlength(on, font=F_KOD), y), ad, font=F_KOD, fill=deger, anchor="lm")


F_KANAL = ImageFont.truetype("consola.ttf", 32)         # tek başına duran kanal adı


def kanal_orta(ust, kanal, renk, etiket, deger, y):
    """hud="handle": veri satırı yok; kanal adı tek başına, karenin tam ortasında, hep aynı yerde."""
    img = Image.fromarray(ust)
    d = ImageDraw.Draw(img)
    if KANAL_RENK.get(renk):
        etiket, deger = KANAL_RENK[renk]
    x = W / 2 - d.textlength(kanal, font=F_KANAL) / 2
    on, ad = (kanal[0], kanal[1:]) if kanal.startswith("@") else ("", kanal)
    for yazi, x, c in ((on, x, etiket), (ad, x + d.textlength(on, font=F_KANAL), deger)):
        d.text((x, y), yazi, font=F_KANAL, fill=c, anchor="lm", stroke_width=5, stroke_fill=(0, 0, 0))
    return np.asarray(img)


class Film:
    def __init__(self, kaynak, n, muzik, vurus_json, ad, cizelge, seed=7, silkele=False,
                 hale=0.09, boyutlar=False, tek_renk=False, net_gecis=False, keskin=False,
                 veri=False, son_not=None, veri_renk="mavi", fps=FPS, kamera_fn=None,
                 kanal=KANAL, kanal_renk="blue", arka=None, isik=None, yakin=0.25, ton=None,
                 tam_ekran=False):
        self.fps = fps
        # tam_ekran: görsel bütün kareyi kaplar, kod paneli hiç çizilmez (010'dan itibaren)
        self.tam_ekran = tam_ekran
        tam_ekran_yap(tam_ekran)
        # kamera_fn(t) -> (yaw, pitch, uzaklık, hedef xyz): videoya özel kamera yolu (yoksa varsayılan dönüş)
        self.kamera_fn, self.hedef = kamera_fn, np.zeros(3, np.float32)
        # keskin: kenarı net taneler, sönük sis yok, en yüksek kalitede kodlama
        self.keskin = keskin
        # veri: sol üstte canlı gösterge; son_not: kapanış şekli oturunca 4. satırın yerine geçer
        self.veri, self.son_not, self.veri_renk = veri, son_not, veri_renk
        self.kanal, self.kanal_renk = kanal, kanal_renk     # kanal adı; "" verilirse yazılmaz
        # arka: kameraya sırtı dönük yüzeylerin parlaklık çarpanı (None: iki yüz de aynı, eski davranış)
        self.arka, self.derin, self.ortu = arka, False, None
        # şekle özel: fn.rim (kenar ışığı, varsayılan 0.7) ve fn.halo_scale (0-1, hale miktarı)
        self.kenar_k, self.hale_s = 0.7, 1.0
        self.isima = 1.0                        # parlama (bloom) çarpanı; render(glow=) ile verilir
        self.ortam = 0.1                        # fn.ambient: ışık almayan yüzün parlaklığı (vars. 0.1)
        self.duz = 0.0                          # fn.even (0-1): pürüzsüz deri, parıltı ve iri benek söner
        # isik: dünyaya sabit ışığın yönü (None: ISIK, eski davranış)
        self.yakin = yakin                      # kameraya bundan yakın taneler çizilmez
        # ton: toz ve kıvılcımların rengi (RGB 0-1; None: mavi toz, mavimsi kıvılcım, eski davranış)
        self.toz_rgb = renk_rgb(np.zeros(1)) if ton is None else np.asarray([ton], np.float32)
        self.kivilcim = KIVILCIM if ton is None else np.asarray(ton, np.float32)
        # isik bir fonksiyon da olabilir: isik(t) -> yön (ör. kamerayla dönen ışık)
        self.isik_fn = isik if callable(isik) else None
        self.isik = ISIK if isik is None or callable(isik) else np.asarray(isik, float) / np.linalg.norm(isik)
        self.havada, self.morf, self.son_bolum = 0, 0.0, False
        self.yalniz_kanal = 0                   # render(hud="handle"): yalnız ortada kanal adı (y değeri)
        self.silk_k = 1.0                       # fn.shake: şekle özel silkelenme gücü
        self.nabiz_k = 1.0                      # fn.pulse: şekle özel vuruş nabzı gücü
        # net_gecis: uçuşta karart, haleyi geçişte geri çek, rastgele saçılma yerine akıntı
        self.net_gecis = net_gecis
        # hale: şeklin etrafında serbestçe gezinen parçacıkların oranı
        # boyutlar: kum tanesi, tane ve iri benek; parlaklıkta büyük fark
        # tek_renk: bütün şekiller ağacın mavisi
        self.silkele, self.boyutlar, self.tek_renk = silkele, boyutlar, tek_renk
        self.gezin = hale > 0.09
        kaynak = Path(kaynak)
        src = kaynak.read_text(encoding="utf-8").splitlines()
        self.n, self.rng, self.muzik = n, np.random.default_rng(seed), Path(muzik)
        with wave.open(str(self.muzik)) as w:
            self.sure = w.getnframes() / w.getframerate()
        self.nf = int(self.sure * fps)
        self.cizelge = cizelge
        baslar = [c[1] for c in cizelge] + [self.sure]
        self.panel = AkisPanel(src, kaynak.name, [
            (b, b + 0.86 * (baslar[j + 1] - b), *blok(src, c[0].__name__))
            for j, (c, b) in enumerate(zip(cizelge, baslar))])
        self.panel.fps = fps
        self.aki, self.bas = muzik_analiz(self.muzik, self.nf, fps)
        self.vurus = np.array(json.loads(Path(vurus_json).read_text(encoding="utf-8"))["vuruslar"])
        self.bpm = 60 / float(np.median(np.diff(self.vurus)))
        r = self.rng
        self.sapma = (r.normal(size=(n, 3)) * (0.25 + 0.5 * r.random((n, 1)))).astype(np.float32)
        self.sira = np.arange(n, dtype=np.float32) / n
        self.o1 = r.normal(size=(n, 3)).astype(np.float32)
        self.o2 = r.normal(size=(n, 3)).astype(np.float32)
        self.kiv = r.random(n) < hale           # şekilden kopup etrafında gezinen parçacıklar
        uzak = (0.08 + 0.4 * r.random(n) ** 2) if hale <= 0.09 else (0.04 + 0.75 * r.random(n) ** 2.2)
        self.dag = np.where(self.kiv, uzak, 0.0).astype(np.float32)[:, None]
        self.faz = (r.random(n) * 2 * np.pi).astype(np.float32)
        if boyutlar:                            # çoğu sönük, azı çok parlak
            self.parilti = (0.3 + 1.9 * r.random(n) ** 4).astype(np.float32)
            b = r.random(n)
            self.boy = np.select([b < 0.035, b < 0.2], [2, 1], 0).astype(np.int8)
        else:
            self.parilti = (0.6 + 0.8 * r.random(n) ** 3).astype(np.float32)
            self.boy = np.zeros(n, np.int8)
        if keskin:                              # en sönük toz yok: her tane görünür olsun
            self.parilti = (0.6 + 1.7 * r.random(n) ** 3).astype(np.float32)
        self.ton = (0.2 * r.random(n) ** 2.5).astype(np.float32)
        nd = 2000 if keskin else 5000
        self.toz_p = (r.random((nd, 3)) * [12, 12, 12] - [6, 6, 6]).astype(np.float32)
        self.toz_v = (r.normal(size=(nd, 3)) * 0.02).astype(np.float32)
        self.toz_b = ((0.25 + 0.5 * r.random(nd) ** 2) if keskin
                      else (0.05 + 0.3 * r.random(nd) ** 3)).astype(np.float32)
        self.toz_boy = (r.random(nd) < (0.15 if boyutlar else 0)).astype(np.int8)
        self.yaw = self.pitch = 0.0
        self.d = DIST
        OUT.mkdir(exist_ok=True)
        self.sessiz, self.yol = OUT / ("_" + ad), OUT / ad
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{HEIGHT}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
             *(["-preset", "slower", "-crf", "18", "-tune", "grain", "-profile:v", "high"] if keskin
               else ["-preset", "medium", "-crf", "17"]),
             "-pix_fmt", "yuv420p", str(self.sessiz)], stdin=subprocess.PIPE)

    def nabiz(self, t):
        once = self.vurus[self.vurus <= t + 1e-6]
        if len(once) == 0:
            return 0.0
        fk = min(int(round(once[-1] * self.fps)), self.nf - 1)
        vurgu = 0.55 + 0.45 * min(1.5, self.aki[max(0, fk - 1):fk + 2].max())
        return math.exp(-(t - once[-1]) / 0.1) * vurgu * (1.3 if (len(once) - 1) % 4 == 0 else 1.0)

    def silkme(self, P, t):
        """Her vuruşta parçacıkların bir kısmı kum gibi silkelenir: dışa savrulur,
        biraz aşağı düşer, sonra yerine döner. Bas ne kadar güçlüyse o kadar çok."""
        k = int(np.searchsorted(self.vurus, t + 1e-6)) - 1
        off = np.zeros_like(P)
        parla = np.ones(len(P), np.float32)
        merkez = P.mean(0)
        for kk in (k, k - 1):
            if kk < 0:
                continue
            dt = t - self.vurus[kk]
            if dt > 0.9:
                continue
            fk = min(int(round(self.vurus[kk] * self.fps)), self.nf - 1)
            bas = min(1.5, float(self.bas[max(0, fk - 1):fk + 2].max()))
            g = np.random.default_rng(900 + kk)
            sec, guc = g.random(self.n), g.random(self.n)
            oran = (0.045 + 0.075 * bas) * (1.4 if kk % 4 == 0 else 1.0)
            m = sec < oran
            dis = P[m] - merkez
            dis /= np.linalg.norm(dis, axis=1, keepdims=True) + 1e-6
            yon = dis * 0.75 + g.normal(size=(int(m.sum()), 3)) * 0.5
            A = (0.15 + 0.75 * guc[m] ** 2) * (0.6 + 0.5 * bas)
            tau = 0.11
            s = (dt / tau) * math.exp(1 - dt / tau)      # hızla savrul, yavaşça dön
            dus = 0.45 * min(dt / 0.35, 1.6) * s        # yerçekimiyle biraz düş
            off[m] += yon * (A * s)[:, None]
            off[m, 1] -= A * dus
            parla[m] += 1.6 * s                         # havadaki kum parlar
        self.havada = int((np.abs(off).max(1) > 0.1).sum())    # gözle görülür savrulanlar
        return off, parla

    def veri_ciz(self, ust, f, t, itis):
        """Görsel alanın en altı: canlı veri tek sırada, dosya adıyla aynı boyutta."""
        if self.yalniz_kanal:
            return kanal_orta(ust, self.kanal, self.kanal_renk, *VERI_RENK[self.veri_renk][:2], self.yalniz_kanal)
        img = Image.fromarray(ust)
        d = ImageDraw.Draw(img)
        etiket, deger, dolu_r, simdi_r, bos_r, bos_cubuk = VERI_RENK[self.veri_renk]
        y, sol, sag = VERI_Y, 30, VERI_SAG
        k = int(np.searchsorted(self.vurus, t + 1e-6)) - 1
        konum = k % 8 if k >= 0 else -1

        def noktalar(x):                        # 8 vuruşluk ölçü, geçilenler dolu
            for j in range(8):
                cx = x + 5 + j * 13
                if j < konum:
                    d.ellipse((cx - 4, y - 4, cx + 4, y + 4), fill=dolu_r)
                elif j == konum:                # o anki vuruş, vurunca parlar
                    g = min(1.0, 0.55 + 0.6 * itis)
                    d.ellipse((cx - 5, y - 5, cx + 5, y + 5),
                              fill=tuple(int(a * g + b * (1 - g)) for a, b in zip(simdi_r, dolu_r)))
                else:
                    d.ellipse((cx - 4, y - 4, cx + 4, y + 4), outline=bos_r, width=1)

        def cubuk(x):                           # geçiş ilerlemesi, 10 kare
            dolu = int(round(self.morf * 10))
            for j in range(10):
                d.rectangle((x + j * 11, y - 6, x + j * 11 + 7, y + 6),
                            fill=dolu_r if j < dolu else bos_cubuk)

        # her öğe: (yazı, renk) ya da (çizim, genişlik); genişlikler sabit, sıra titremesin
        gruplar = [
            [("t ", etiket), (f"{t:5.2f}s", deger)],
            [("frame ", etiket), (f"{f:04d}", deger)],
            [("airborne ", etiket), (f"{self.havada:>6,}", deger)],
            [("morph ", etiket), (cubuk, 10 * 11 - 4), (f" {self.morf * 100:3.0f}%", deger)],
        ]
        # son_not bir fonksiyon da olabilir: son_not(t) -> "rpm 8,000"; baştan sona canlı yazılır
        canli = self.son_not(t) if callable(self.son_not) else None
        son = canli or (self.son_not and self.son_bolum and self.morf >= 1)
        if son:                                 # kapanış oturunca morph yerine son not
            ad, _, sayi = (canli or self.son_not).rpartition(" ")
            son_grup = [(ad + " ", etiket), (sayi, deger)]
        gen = lambda g: sum(d.textlength(a, font=F_KOD) if isinstance(a, str) else b for a, b in g)
        genislik = [gen(g) for g in gruplar]
        bosluk = (sag - sol - sum(genislik)) / (len(gruplar) - 1)
        x = sol
        for n, g in enumerate(gruplar):
            if son and n == len(gruplar) - 1:   # son not, morph'un yerine sağa yaslı
                g, x = son_grup, sag - gen(son_grup)
            for a, b in g:
                if isinstance(a, str):
                    d.text((x, y), a, font=F_KOD, fill=b, anchor="lm")
                    x += d.textlength(a, font=F_KOD)
                else:
                    a(x)
                    x += b
            if n < len(gruplar) - 1:            # gruplar arasında ortalanmış ayraç
                d.text((x + bosluk / 2, y), "·", font=F_KOD, fill=bos_r, anchor="mm")
                x += bosluk
        # sol alt, zaman verisinin hemen üstünde: parçacık sayısı
        d.text((sol, y - 30), "particles ", font=F_KOD, fill=etiket, anchor="lm")
        d.text((sol + d.textlength("particles ", font=F_KOD), y - 30), f"{self.n:,}",
               font=F_KOD, fill=deger, anchor="lm")
        kanal_ciz(d, self.kanal, self.kanal_renk, etiket, deger)
        return np.asarray(img)

    def kamera(self, P, otele=True):
        if otele:                               # hedef noktası ekranın ortasına gelir
            P = P - self.hedef
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        x = P[:, 0] * cy + P[:, 2] * sy
        z = -P[:, 0] * sy + P[:, 2] * cy
        return x, P[:, 1] * cp - z * sp, P[:, 1] * sp + z * cp

    def ciz(self, P, B, Crgb, Nn, t, itis):
        tp = (self.toz_p + self.toz_v * t + 6) % 12 - 6
        P = np.concatenate([P, tp.astype(np.float32)])
        B = np.concatenate([B, self.toz_b])
        Crgb = np.concatenate([Crgb, np.tile(self.toz_rgb, (len(tp), 1))])
        Nn = np.concatenate([Nn, np.zeros_like(tp)])
        boy = np.concatenate([self.boy, self.toz_boy])
        x, y, z = self.kamera(P)
        _, _, ncz = self.kamera(Nn, otele=False)
        # ışık dünyaya sabit; yüzeyin kameraya bakan yüzü aydınlanır, kenarlar parlar
        nl = np.linalg.norm(Nn, axis=1)
        var = nl > 1e-3
        nl = np.where(var, nl, 1)
        isaret = np.where(ncz > 0, -1, 1) / nl
        ndl = np.clip((Nn @ self.isik) * isaret, 0, None)
        kenar = (1 - np.clip(-ncz * isaret, 0, 1)) ** 2.5
        B = B * np.where(var, self.ortam + 1.05 * ndl + self.kenar_k * kenar, 1.0)
        if self.arka is not None:               # arka yüz sönük: şekil dolu bir cisim gibi okunur
            on_yuz = np.clip(0.5 - 2.0 * ncz / nl, 0, 1)
            B = B * np.where(var, self.arka + (1 - self.arka) * on_yuz, 1.0)
        zc = z + self.d
        on = zc > self.yakin
        s = FPX * (1 + 0.01 * itis) / np.where(on, zc, 1)
        fx, fy = W / 2 + x * s, CY - y * s
        m = on & (fx >= 0) & (fx < W - 1) & (fy >= 0) & (fy < H_TOP - 1)
        fx, fy = fx[m], fy[m]
        isik = (B * np.clip((DIST / np.where(on, zc, DIST)) ** 1.6, 0.25, 2.5))[m] * 0.55
        if self.arka is not None and self.derin:   # derinlik testi (solid şekiller): önü kapalı tane sönük
            zm, yuz = zc[m], var[m]             # (yüzeysiz, kendi ışıyan taneler hep görünür)
            # örten: yüzeyin kendisi; havada süzülen hale tanesi ve şeklin "örtmez"
            # dediği seyrek taneler (zar, toz) örtmez, yoksa arkası kare kare kararır
            ortu = np.concatenate([~self.kiv if self.ortu is None else self.ortu & ~self.kiv,
                                   np.zeros(len(P) - self.n, bool)])[m] & yuz
            gw, gh = W // 5 + 1, H_TOP // 5 + 1
            hucre = (fy // 5).astype(np.int64) * gw + (fx // 5).astype(np.int64)
            zbuf = np.full(gh * gw, np.inf, np.float32)
            np.minimum.at(zbuf, hucre[ortu], zm[ortu])
            pad = np.pad(zbuf.reshape(gh, gw), 1, constant_values=np.inf)
            zbuf = np.min([pad[i:i + gh, j:j + gw] for i in range(3) for j in range(3)], axis=0)
            arkada = yuz & (zm > zbuf.reshape(-1)[hucre] + 0.05 + 0.03 * zm)
            isik = np.where(arkada, isik * self.arka, isik)
        Cm, bm = Crgb[m], boy[m]
        if self.duz > 0.5:                      # pürüzsüz deri: iri benek de ince tane olur
            bm = np.minimum(bm, 1)
        acc = np.zeros((H_TOP, W, 3), np.float32)
        for sinif, (yay, kat) in enumerate([(None, 1.0), ((1,), 3.2), ((2, 1), 9.0)]):
            sec = bm == sinif                   # kum tanesi · tane · iri benek
            if not sec.any():
                continue
            kat = kat + (min(kat, (1.0, 1.4, 1.4)[sinif]) - kat) * self.duz
            sx, sy, si, sc = fx[sec], fy[sec], isik[sec] * kat, Cm[sec]
            x0, y0 = sx.astype(np.int64), sy.astype(np.int64)
            ax, ay = (sx - x0).astype(np.float32), (sy - y0).astype(np.float32)
            idx = np.concatenate([y0 * W + x0, y0 * W + x0 + 1, (y0 + 1) * W + x0, (y0 + 1) * W + x0 + 1])
            ag = np.concatenate([(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay]) * np.tile(si, 4)
            kat_ = np.empty((H_TOP, W, 3), np.float32)
            for k in range(3):
                kat_[..., k] = np.bincount(idx, ag * np.tile(sc[:, k], 4), H_TOP * W).reshape(H_TOP, W)
            if self.keskin and sinif:           # yumuşak benek yerine kenarı net yuvarlak tane
                acc += damga(kat_, DAMGA[sinif])
                continue
            for r_ in yay or ():
                kat_ = box_blur(kat_, r_)
            acc += kat_
        kucuk = acc.reshape(H_TOP // 4, 4, W // 4, 4, 3).mean((1, 3))
        hale_g, parlama_g = (0.06, 0.18) if self.keskin else (0.22, 0.35)
        parlama = np.repeat(np.repeat(box_blur(box_blur(kucuk, 3), 3), 4, 0), 4, 1) * parlama_g
        top = acc + (hale_g * box_blur(acc, 1) + parlama) * self.isima
        rgb = 1 - np.exp(-top * 2.0)
        beyaz = (1 - np.exp(-top.mean(-1) * 1.2))[..., None] ** 3 * (0.15 if self.tek_renk else 0.35)
        rgb = rgb + beyaz
        if self.keskin:                         # siyah eşiği: görünmeyen sis tamamen siyaha iner
            rgb = (rgb - 0.025) / 0.975
        return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

    def calis(self, sadece=None):
        bolum = []
        for c in self.cizelge:
            s = Sekil(c[0], self.n, self.rng)
            # carry: bir önceki şeklin tanelerini aynen sürdürür (aynı dünya, kesintisiz geçiş)
            if getattr(c[0], "carry", False) and bolum:
                s.u, s.v, s.w = bolum[-1][0].u, bolum[-1][0].v, bolum[-1][0].w
            bolum.append((s, *c[1:]))
        once, hedef_i, once_t0 = Sekil(toz, self.n, self.rng), -1, 0.0
        for f in (range(self.nf) if sadece is None else sadece):
            t = f / self.fps
            # kamera: şeklin etrafında sağa sola, yukarı aşağı gezinir
            self.yaw = 0.85 * math.sin(2 * math.pi * t / 19) + 0.15 * math.sin(2 * math.pi * t / 7)
            self.pitch = 0.12 + 0.34 * math.sin(2 * math.pi * t / 13 + 1)
            self.d = DIST
            i = max([j for j, b in enumerate(bolum) if b[1] <= t], default=-1)
            if i != hedef_i:
                if hedef_i >= 0:
                    once, once_t0 = bolum[hedef_i][0], bolum[hedef_i][1]
                hedef_i = i
                if i >= 0:
                    self.panel.term.append((f"› {t:5.2f} s  {bolum[i][0].ad}()", f + round(0.1 * self.fps)))
            hale_k = 1.0
            renk_k = None                       # (önceki şeklin rengi, şimdiki, karışım) kendi renkli şekillerde
            if i < 0:
                P, B, C, Nn = once(t)
                ortu = once.ortu
                if once.rgb is not None:
                    renk_k = (once.rgb, once.rgb, 1.0)
            else:
                sekil, bas, sure, tur = bolum[i]
                self.derin = getattr(sekil.fn, "solid", False)   # derinlik testi bu şekilde açık mı
                self.kenar_k = getattr(sekil.fn, "rim", 0.7)
                self.ortam = getattr(sekil.fn, "ambient", 0.1)
                h_simdi = getattr(sekil.fn, "halo_scale", 1.0)
                h_once = getattr(bolum[i - 1][0].fn, "halo_scale", 1.0) if i > 0 else h_simdi
                self.hale_s = h_once + (h_simdi - h_once) * yumusak((t - bas) / 1.2)
                # fn.shake (0-1): kum silkelenmesinin bu şekildeki gücü (yoksa 1, eski davranış)
                k_simdi = getattr(sekil.fn, "shake", 1.0)
                k_once = getattr(bolum[i - 1][0].fn, "shake", 1.0) if i > 0 else k_simdi
                self.silk_k = k_once + (k_simdi - k_once) * yumusak((t - bas) / 0.6)
                # fn.pulse (0-1): vuruştaki nabzın (büyüme, parlama) gücü (yoksa 1, eski davranış)
                n_simdi = getattr(sekil.fn, "pulse", 1.0)
                n_once = getattr(bolum[i - 1][0].fn, "pulse", 1.0) if i > 0 else n_simdi
                self.nabiz_k = n_once + (n_simdi - n_once) * yumusak((t - bas) / 0.6)
                e_simdi = getattr(sekil.fn, "even", 0.0)
                e_once = getattr(bolum[i - 1][0].fn, "even", 0.0) if i > 0 else e_simdi
                self.duz = e_once + (e_simdi - e_once) * yumusak((t - bas) / 1.2)
                P, B, C, Nn = sekil(t - bas)
                ortu = sekil.ortu
                if sekil.rgb is not None:
                    renk_k = (None, sekil.rgb, 1.0)
                ilerleme = (t - bas) / sure
                self.morf, self.son_bolum = min(1.0, ilerleme), i == len(bolum) - 1
                # steady: yüz, yazı, göz gibi karşıdan bakılan şekillerde kamera sakinleşir
                s_simdi = getattr(sekil.fn, "steady", 0.0)
                s_once = getattr(bolum[i - 1][0].fn, "steady", 0.0) if i > 0 else s_simdi
                sakin = s_once + (s_simdi - s_once) * yumusak((t - bas) / 1.2)
                self.yaw *= 1 - sakin
                self.pitch *= 1 - sakin
                if tur == "dal":                # dal, patlat, geri çekil
                    yakin = yumusak(ilerleme / 0.38) if ilerleme < 0.38 else 1 - yumusak((ilerleme - 0.38) / 0.62)
                    self.d = DIST * (1 - 0.74 * yakin)
                elif tur == "geri":             # yakından geri çekil
                    self.d = DIST * (0.6 + 0.4 * yumusak(ilerleme))
                if self.net_gecis and not getattr(sekil.fn, "carry", False):
                    # hale geçişte şekle yapışık, oturunca yavaşça dağılır (carry'de hale yerinde kalır)
                    hale_k = 0.12 + 0.88 * yumusak((t - bas - sure) / 1.3)
                if ilerleme < 1:
                    PA, BA, CA, NA = once(t - once_t0)
                    if ortu is not None or once.ortu is not None:
                        hep = np.ones(self.n, bool)
                        s0 = np.clip((ilerleme - GECIKME * self.sira) / (1 - GECIKME), 0, 1)
                        ortu = np.where(s0 > 0.5, *(o if o is not None else hep
                                                    for o in (ortu, once.ortu)))
                    s = np.clip((ilerleme - GECIKME * self.sira) / (1 - GECIKME), 0, 1)
                    e = (s * s * (3 - 2 * s))[:, None]
                    tepe = np.sin(np.pi * e)
                    if tur == "carp":           # çarp: eski şekil dışa patlar, yenisi sertçe oturur
                        dis = PA - PA.mean(0)
                        dis = dis / (np.linalg.norm(dis, axis=1, keepdims=True) + 1e-6)
                        sac = dis * 1.3 + self.sapma * 0.45
                    elif tur == "dal":
                        dis = PA - PA.mean(0)
                        dis = dis / (np.linalg.norm(dis, axis=1, keepdims=True) + 1e-6)
                        sac = self.sapma * (1.2 if self.net_gecis else 2.2) + dis * 1.8
                    elif self.net_gecis:        # akıntı: yakın parçacıklar aynı yöne kıvrılır
                        orta = PA * (1 - e) + P * e
                        akinti = np.stack([np.sin(1.3 * orta[:, 1] + 0.7 * orta[:, 2] + 1.0),
                                           np.sin(1.1 * orta[:, 2] + 0.9 * orta[:, 0] + 2.0),
                                           np.sin(1.2 * orta[:, 0] + 0.8 * orta[:, 1] + 3.0)], 1)
                        sac = akinti * 0.75 + self.sapma * 0.15
                    else:
                        sac = self.sapma
                    P = PA * (1 - e) + P * e + sac * tepe
                    aci = (0.0 if tur == "carp" else 1.1) * tepe[:, 0]   # çarpta dönme yok
                    ca, sa = np.cos(aci), np.sin(aci)
                    P[:, 0], P[:, 2] = P[:, 0] * ca - P[:, 2] * sa, P[:, 0] * sa + P[:, 2] * ca
                    yol = (1 - 0.45 * tepe[:, 0]) if self.net_gecis else (1 + 0.6 * tepe[:, 0])
                    if tur == "carp":           # patlayan taneler bir an parlar
                        yol = 1 + 0.9 * tepe[:, 0]
                    B = (BA * (1 - e[:, 0]) + B * e[:, 0]) * yol
                    C = CA * (1 - e[:, 0]) + C * e[:, 0]
                    if sekil.rgb is not None or once.rgb is not None:
                        renk_k = (once.rgb, sekil.rgb, e)
                    Nn = NA * (1 - e) + Nn * e
            if self.kamera_fn is not None:      # videoya özel kamera yolu her şeyin yerine geçer
                self.yaw, self.pitch, self.d, hedef = self.kamera_fn(t)
                self.hedef = np.asarray(hedef, np.float32)
            if self.isik_fn is not None:
                yon = np.asarray(self.isik_fn(t), float)
                self.isik = yon / np.linalg.norm(yon)
            # özel kamera yakına gelince hale, silkme ve titreşim de mesafeyle küçülür
            # (hepsi ~6 birim uzaklık için ayarlı; yakın planda ince ayrıntıyı silmesin)
            olcek = min(1.0, max(self.d, 0.3) / 4.0) if self.kamera_fn is not None else 1.0
            # kıvılcımlar: yüzeyden kopar, kendi etrafında süzülür
            a = 0.4 * t + self.faz[:, None]
            hale_k = hale_k * self.hale_s
            P = P + (self.o1 * np.cos(a) + self.o2 * np.sin(a)) * (self.dag * hale_k * olcek)
            if self.gezin:                      # serbest parçacıklar şeklin etrafında başıboş gezinir
                f3 = self.faz[:, None] * np.array([3.0, 5.0, 7.0], np.float32)
                P = P + np.sin(f3 + t * np.array([0.7, 0.5, 0.6], np.float32)) * (0.45 * hale_k * self.dag * olcek)
            B = B * (1 + (self.parilti - 1) * (1 - self.duz)) * np.where(self.kiv, 1 + self.hale_s * (0.5 * np.sin(self.faz * 5 + 4 * t) - 0.3), 1.0)
            if self.tek_renk:                   # bütün şekiller ağacın mavisinde
                C = self.ton
            Crgb = renk_rgb(C)
            if renk_k is not None:              # kendi renkli şekil: geçişte iki renk arası kayar
                ra, rs, e_ = renk_k
                ra = Crgb if ra is None else ra
                rs = Crgb if rs is None else rs
                Crgb = (ra * (1 - e_) + rs * e_).astype(np.float32)
            Crgb[self.kiv] = (1 - 0.65 * self.hale_s) * Crgb[self.kiv] + 0.65 * self.hale_s * self.kivilcim
            Nn = np.where(self.kiv[:, None] & (self.hale_s > 0.5), 0, Nn)   # hale kapalıyken yüzeyin parçası
            # ritim: vuruşta hafif nabız ve parlama, basla ince titreşim
            itis = self.nabiz(t)
            nk = self.nabiz_k if i >= 0 else 1.0    # fn.pulse: şekil vuruşta atmasın (0) ya da atsın (1)
            sekil_itis = itis * nk
            bas_g = float(self.bas[min(f, self.nf - 1)])
            merkez = P.mean(0)
            P = merkez + (P - merkez) * (1 + 0.018 * sekil_itis)
            if self.silkele:
                off, parla = self.silkme(P, t)
                sk = self.silk_k if i >= 0 else 1.0
                P, B = P + off * (olcek * sk), B * (1 + (parla - 1) * sk)
                self.havada = int(self.havada * min(1.0, sk))
            P = P + self.o2 * ((0.002 + 0.005 * bas_g) * olcek * nk * np.sin(self.faz * 7 + 31 * t))[:, None]
            B = B * (1 + 0.3 * sekil_itis)
            self.ortu = ortu
            ust = self.ciz(P, B, Crgb, Nn, t, sekil_itis)
            if self.veri:
                ust = self.veri_ciz(ust, f, t, itis)
            kare = ust if self.tam_ekran else np.vstack([ust, self.panel.ciz(f, t)])
            if sadece is not None:
                yield f, kare
                continue
            self.p.stdin.write(kare.tobytes())
            if f % (2 * self.fps) == 0:
                print(f"{t:5.1f}/{self.sure:.1f} sn", flush=True)
        if sadece is not None:
            return
        self.p.stdin.close()
        self.p.wait()
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(self.sessiz), "-i", str(self.muzik),
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "320k" if self.keskin else "192k", "-shortest", "-movflags", "+faststart",
                        str(self.yol)], check=True)
        self.sessiz.unlink()            # sadece müzikli sürüm teslim edilir
        print(f"video: {self.nf} kare, {self.sure:.1f} sn -> {self.yol}")

    def uret(self):
        for _ in self.calis():
            pass


def render(source, n, music, beats, out, timeline, seed=7, shake=False, halo=0.09,
           sizes=False, mono=False, clean_morph=False, sharp=False, final_note=None,
           hud_color="mavi", fps=30, camera=None, handle=KANAL, handle_color="blue",
           backface=None, light=None, near=0.25, tint=None, glow=1.0,
           fullscreen=False, hud="full", handle_y=1540):
    """İngilizce giriş: videoda görünen kod İngilizce olsun diye aynı filmin İngilizce adları."""
    tur = {"flow": "akis", "dive": "dal", "pull": "geri", "slam": "carp"}
    cizelge = [(fn, t0, sure, tur.get(g, g)) for fn, t0, sure, g in timeline]
    film = Film(source, n, OUT / music, OUT / beats, out, cizelge, seed=seed, silkele=shake,
                hale=halo, boyutlar=sizes, tek_renk=mono, net_gecis=clean_morph, keskin=sharp,
                veri=True, son_not=final_note, veri_renk=hud_color, fps=fps, kamera_fn=camera,
                kanal=handle, kanal_renk=handle_color, arka=backface, isik=light, yakin=near,
                ton=tint, tam_ekran=fullscreen)
    film.yalniz_kanal = handle_y if hud == "handle" else 0
    film.isima = glow                   # parlama/ışıma çarpanı (1: eski davranış)
    film.uret()
    return film
