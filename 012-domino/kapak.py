"""Code of X: Reels kapağı şablonu (1080x1920).

Kapak, videonun kendi motorundan seçilen bir anın parçacık görselidir (veri
göstergesi ve kod paneli olmadan) + sabit yazı düzeni. Bütün yazılar profil
ızgarasında görünen orta 1080x1350 alanın (y 285..1635) içinde kalır; 3:4 ve 4:5
kırpımın ikisinde de kesilmez.

    python kapak.py <video> <saniye> "<BAŞLIK>" "<Sanatçı>" <no> [muzik.wav vurus.json]
    örnek: python kapak.py numb 17.55 "NUMB" "Linkin Park" 003
    şarkısız video: sanatçı "" verilir, yalnız başlık yazılır
    --ad <isim>: kapaktaki komut satırında betik adı yerine "python <isim>.py"

Çıktı: cikti/kapak/<video>_kapak.png (+ _izgara.png: profil ızgarasında görünüşü)
Aday bakmak için: python kapak.py <video> --aday 12.0 17.5 30.0
"""

import importlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from parcacik_film4 import Film, H_TOP, OUT, W

KAPAK_H = 1920
UST = 285                       # profil ızgarası (4:5) kırpımının üst sınırı
ALT = KAPAK_H - UST             # ve alt sınırı: 1635
GORSEL_Y = UST + 20             # parçacık görselinin üst kenarı
MAVI = (205, 228, 255)          # veri göstergesindeki değer mavisi
SOLUK = (92, 128, 170)          # etiket mavisi
TURUNCU = (250, 200, 110)       # kod panelindeki çalışan satır
BEYAZ = (255, 255, 255)


def font(ad, boy, wght=None):
    f = ImageFont.truetype(ad, boy)
    if wght:
        f.set_variation_by_axes([wght, 75])         # kalın, dar
    return f


def ayarlar(mod):
    """Videonun render(...) çağrısındaki ayarlar; main() video üretmeden yakalanır."""
    al = {}
    if hasattr(mod, "main") and hasattr(mod, "render"):
        eski = mod.render
        mod.render = lambda *a, **k: al.update(k)
        try:
            mod.main()
        finally:
            mod.render = eski
    return al


def film(video, muzik=None, vurus=None):
    mod = importlib.import_module(video)
    tur = {"flow": "akis", "dive": "dal", "pull": "geri", "slam": "carp"}
    cz = [(fn, a, s, tur.get(g, g)) for fn, a, s, g in mod.TIMELINE]
    ay = ayarlar(mod)                   # arka yüz ayarı videodakiyle aynı olsun
    f = Film(Path(mod.__file__), mod.N, OUT / (muzik or f"{video}_music.wav"),
             OUT / (vurus or f"{video}_beats.json"), "_kapak_bos.mp4", cz, seed=7,
             silkele=ay.get("shake", True), hale=ay.get("halo", 0.2),
             boyutlar=ay.get("sizes", True),
             tek_renk=True, net_gecis=True, keskin=True, veri=False, fps=60,
             kamera_fn=getattr(mod, "camera", None), arka=ay.get("backface"),
             isik=ay.get("light"), yakin=ay.get("near", 0.25),
             ton=ay.get("tint"), tam_ekran=ay.get("fullscreen", False))
    f.isima = ay.get("glow", 1.0)
    f.p.stdin.close()
    f.p.wait()
    (OUT / "__kapak_bos.mp4").unlink(missing_ok=True)
    return f


def gorseller(f, saniyeler):
    kareler = [int(round(s * 60)) for s in saniyeler]
    boy = KAPAK_H if f.tam_ekran else H_TOP         # tam ekran videoda bütün kare
    return {k / 60: img[:boy] for k, img in f.calis(sadece=kareler)}


def isikli_yazi(tuval, xy, yazi, f, renk, isik=0.55, anchor="la"):
    """Yazı + aynı renkte yumuşak ışıma (parçacıkların parlamasıyla uyumlu)."""
    kat = Image.new("RGB", tuval.size)
    ImageDraw.Draw(kat).text(xy, yazi, font=f, fill=renk, anchor=anchor)
    hale = np.asarray(kat.filter(ImageFilter.GaussianBlur(14)), float) * isik
    taban = np.asarray(tuval, float)
    ust = np.asarray(kat, float)
    out = np.maximum(taban + hale, ust)
    tuval.paste(Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)))


def kapak(gorsel, video, baslik, sanatci, no):
    img = Image.new("RGB", (W, KAPAK_H))
    d = ImageDraw.Draw(img)
    boy = 190
    buyuk = font("bahnschrift.ttf", boy, 700)
    genis = lambda s: d.textlength(s, font=buyuk)
    satirlar = [baslik]
    if genis(baslik) > W - 110 and " " in baslik:   # sığmayan başlık iki dengeli satır
        k = baslik.split()
        i = min(range(1, len(k)), key=lambda i: max(genis(" ".join(k[:i])),
                                                    genis(" ".join(k[i:]))))
        satirlar = [" ".join(k[:i]), " ".join(k[i:])]
    while max(map(genis, satirlar)) > W - 110:      # yine sığmıyorsa küçülür
        boy -= 6
        buyuk = font("bahnschrift.ttf", boy, 700)
    aralik = int(boy * 0.86)
    fazla = aralik * (len(satirlar) - 1)            # ikinci satırın kapladığı yer
    # parçacık görseli: alt ve üst kenarı siyaha yumuşak geçer (başlık uzunsa erken)
    g = np.asarray(gorsel, float)
    tam = len(gorsel) == KAPAK_H                    # tam ekran görsel yerinde durur
    yy = np.arange(len(gorsel))[:, None, None]
    alt = H_TOP + (GORSEL_Y if tam else 0) - (fazla + 60 if fazla else 0)
    g = g * np.clip(yy / 60, 0, 1) * np.clip((alt - yy) / 160, 0, 1)
    img.paste(Image.fromarray(g.astype(np.uint8)), (0, 0 if tam else GORSEL_Y))
    d = ImageDraw.Draw(img)
    kod = font("consola.ttf", 30)
    kod_b = font("consolab.ttf", 30)
    # üst satır: kanal adı solda, video numarası sağda
    y = UST + 46
    d.text((60, y), "CODE OF ", font=kod_b, fill=MAVI, anchor="lm")
    d.text((60 + d.textlength("CODE OF ", font=kod_b), y), "X", font=kod_b,
           fill=BEYAZ, anchor="lm")
    d.text((W - 60, y), f"#{no}", font=kod, fill=SOLUK, anchor="rm")
    # başlık bloğu: komut satırı, büyük başlık, sanatçı
    y0 = ALT - 250 + (0 if sanatci else 44)         # sanatçı yoksa başlık aşağı iner
    y0 -= fazla                                     # ikinci satır için blok yukarı çıkar
    # Ö, Ç gibi aksanlı büyük harflerin üst noktası komut satırına değmesin
    ust = y0 + 8 + buyuk.getbbox(satirlar[0])[1]
    d.text((60, min(y0, ust - 16)), f"› python {video}.py", font=kod, fill=TURUNCU,
           anchor="ls")
    for j, satir in enumerate(satirlar):
        isikli_yazi(img, (54, y0 + 8 + j * aralik), satir, buyuk, BEYAZ)
    d = ImageDraw.Draw(img)
    if sanatci:                                     # şarkısız videoda sanatçı satırı yok
        d.text((62, ALT - 34), sanatci.upper(), font=font("bahnschrift.ttf", 44, 600),
               fill=MAVI, anchor="ls")
    return img


def izgara(img):                                    # profil ızgarasındaki görünüş
    k = img.crop((0, (KAPAK_H - 1440) // 2, W, (KAPAK_H + 1440) // 2))
    yan = Image.new("RGB", (W * 2 + 40, 1440), (24, 24, 24))
    yan.paste(k, (0, 0))
    yan.paste(img.crop((0, UST, W, ALT)).resize((W, 1350)), (W + 40, 45))
    return yan


def main():
    ad = None                           # --ad <isim>: kapakta "python <isim>.py" yazsın
    if "--ad" in sys.argv:
        i = sys.argv.index("--ad")
        ad = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    video = sys.argv[1]
    hedef = OUT / "kapak"
    hedef.mkdir(exist_ok=True)
    if sys.argv[2] == "--aday":
        ss = [float(a) for a in sys.argv[3:]]
        for s, g in gorseller(film(video), ss).items():
            Image.fromarray(g).save(hedef / f"{video}_aday_{s:05.2f}.png")
        return
    s, baslik, sanatci, no = float(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
    ek = sys.argv[6:8] + [None, None]
    g = next(iter(gorseller(film(video, ek[0], ek[1]), [s]).values()))
    img = kapak(g, ad or video, baslik, sanatci, no)
    img.save(hedef / f"{video}_kapak.png")
    izgara(img).save(hedef / f"{video}_izgara.png")
    print("kapak:", hedef / f"{video}_kapak.png")


if __name__ == "__main__":
    main()
