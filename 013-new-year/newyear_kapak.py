"""013'ün kapağı: yanan yörünge ve 2027, kapak alanına sığacak boyda.

    python newyear_kapak.py  ->  cikti/kapak/newyear_kapak.png (+ _izgara.png)
"""
import numpy as np

import newyear as v
from kapak import izgara, kapak
from parcacik_film4 import OUT

v.TEXT_Y = 530                          # 2027 üst satırın altında başlasın


def camera(T):                          # videodaki son bakış, biraz daha uzaktan
    up, d = 0.74, 3.90
    pos = d * np.array([0.0, np.sin(up), np.cos(up)])
    f = v.unit(-pos)
    r = v.unit(np.cross(f, [0, 1, 0]))
    return pos, np.stack([r, np.cross(r, f), f]), 1112


v.camera = camera
pairs = [(v.ICE, v.PALE), (v.ROSE, v.GOLD), (v.VIOLET, v.ICE), (v.GOLD, v.PALE)]
v.bursts = lambda: [(8.35, 130, 1010, 250, *pairs[0]), (8.45, 960, 1060, 240, *pairs[1]),
                    (8.62, 850, 1330, 200, *pairs[2]), (8.52, 200, 1340, 210, *pairs[3])]
img = kapak(v.frame(9.05), "newyear", "NEW YEAR", "", "013")
(OUT / "kapak").mkdir(exist_ok=True)
img.save(OUT / "kapak" / "newyear_kapak.png")
izgara(img).save(OUT / "kapak" / "newyear_izgara.png")
