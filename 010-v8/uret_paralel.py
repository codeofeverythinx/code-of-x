"""Bir videoyu parçalara bölüp aynı anda üretir (motor ve ayarlar aynı, yalnız daha hızlı).

    python uret_paralel.py <video> [işçi=8]              tam video -> cikti/<video>.mp4
    python uret_paralel.py <video> --kare 0 3.5 9.1 ...  tek kareler -> cikti/kare/<video>_*.png
"""
import importlib
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")


def film(video, ad):
    """Betiğin kendi render(...) çağrısıyla kurulan film; üretim başlamadan yakalanır."""
    import parcacik_film4 as m
    mod = importlib.import_module(video)
    al, eski = [], m.Film.uret
    m.Film.uret = lambda self: al.append(self)
    ren = mod.render
    mod.render = lambda src, n, mz, v, out, *a, **k: ren(src, n, mz, v, ad, *a, **k)
    try:
        mod.main()
    finally:
        m.Film.uret, mod.render = eski, ren
    f = al[0]
    if hasattr(mod, "airborne"):        # canlı "airborne" sayısı betikten gelir
        ciz = f.veri_ciz

        def veri_ciz(ust, k, t, itis):
            f.havada = mod.airborne(t)
            return ciz(ust, k, t, itis)
        f.veri_ciz = veri_ciz
    if hasattr(mod, "frame"):           # betik kendi karesini çizer: frame(t) -> 1080x1920 görsel
        def calis(sadece):
            for k in sadece:
                t = k / f.fps
                f.morf, f.son_bolum = 1.0, True
                yield k, f.veri_ciz(mod.frame(t), k, t, f.nabiz(t))
        f.calis = calis
    return f


def parca(a):
    video, i, kareler, png = a
    f = film(video, f"{video}_parca{i:02d}.mp4")
    if png:
        from PIL import Image
        for k, img in f.calis(sadece=kareler):
            Image.fromarray(img).save(f.sessiz.parent / "kare" / f"{video}_{k / f.fps:05.2f}.png")
    else:
        for k, img in f.calis(sadece=kareler):
            f.p.stdin.write(img.tobytes())
    f.p.stdin.close()
    f.p.wait()
    if png:
        f.sessiz.unlink(missing_ok=True)
    return str(f.sessiz), str(f.muzik), f.nf


def main():
    video = sys.argv[1]
    from parcacik_film4 import OUT
    if "--kare" in sys.argv:
        (OUT / "kare").mkdir(exist_ok=True)
        ks = [round(float(s) * 60) for s in sys.argv[3:]]
        n = min(6, len(ks))
        with ProcessPoolExecutor(n) as p:
            list(p.map(parca, [(video, i, ks[i::n], True) for i in range(n)]))
        return
    isci = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    import wave
    mod = importlib.import_module(video)
    with wave.open(str(OUT / f"{video}_music.wav")) as w:
        nf = int(w.getnframes() / w.getframerate() * 60)
    adet = isci * 2                     # kısa parçalar: işçiler dengeli dolar
    sinir = [round(nf * i / adet) for i in range(adet + 1)]
    with ProcessPoolExecutor(isci) as p:
        son = list(p.map(parca, [(video, i, range(sinir[i], sinir[i + 1]), False) for i in range(adet)]))
    liste = OUT / f"_{video}_parcalar.txt"
    liste.write_text("".join(f"file '{Path(s).name}'\n" for s, _, _ in son), encoding="utf-8")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(liste),
                    "-i", son[0][1], "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-shortest",
                    "-movflags", "+faststart", str(OUT / f"{video}.mp4")], check=True)
    for s, _, _ in son:
        Path(s).unlink()
    liste.unlink()
    print("video:", nf, "kare ->", OUT / f"{video}.mp4")


if __name__ == "__main__":
    main()
