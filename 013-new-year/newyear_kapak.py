"""013'ün kapağı: meydan, kalabalık ve 2027, kapak alanına sığacak boyda.

    python newyear_kapak.py  ->  cikti/kapak/newyear_kapak.png (+ _izgara.png)
"""
import numpy as np

import newyear as v
import newyear_city
import newyear_crowd
from kapak import izgara, kapak
from parcacik_film4 import OUT

for m in (v, newyear_city, newyear_crowd):
    m.F = 1000.0                        # daha geniş açı: kule 2027'nin altında kalsın
word, move, paper = v.write, v.city_camera, v.confetti


def write(text, width, cx, cy, n, *a, **k):     # başlık zaten altta; yalnız 2027 kalsın, üst satırın altında
    if text.startswith("HAPPY"):
        return np.zeros((0, 2), np.float32), np.zeros(0, bool)
    return word(text, *((850, cx, 548) if text == "2027" else (width, cx, cy)), n, *a, **k)


def camera(T):
    pos, M, _ = move(T)
    return pos, M, 1240.0


def confetti(img, *a):                  # üst satırdaki yazıların üstüne kâğıt düşmesin
    new = np.zeros_like(img)
    paper(new, *a)
    new[300:360, :240] = new[300:360, 930:] = 0
    img += new


v.write, v.city_camera, v.confetti = write, camera, confetti
v.bursts = lambda: [(v.MIDNIGHT + a, x, y, s, c, t) for a, x, y, s, c, t in (
    (0.95, 150, 800, 300, v.ICE, v.PALE), (1.00, 930, 790, 310, v.ROSE, v.GOLD), (0.85, 330, 640, 260, v.VIOLET, v.ICE),
    (0.88, 770, 620, 270, v.MINT, v.PALE), (1.05, 560, 760, 230, v.GOLD, v.PALE))]
img = kapak(v.frame(v.MIDNIGHT + 1.55), "newyear", "NEW YEAR", "", "013")
(OUT / "kapak").mkdir(exist_ok=True)
img.save(OUT / "kapak" / "newyear_kapak.png")
izgara(img).save(OUT / "kapak" / "newyear_izgara.png")
