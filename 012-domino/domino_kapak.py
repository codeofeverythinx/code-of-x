"""012'nin kapağı: son dominonun gökdelene yaslandığı an, kapak için ayrı bir bakışla.

    python domino_kapak.py  ->  cikti/kapak/domino_kapak.png (+ _izgara.png)
"""
import numpy as np

import domino as v
from kapak import izgara, kapak
from parcacik_film4 import OUT

v.LABEL, v._town = False, []            # sayaç ve küçük evler yazıların altına düşmesin
v.FPX, v.CX, v.CY = 890.0, 545.0, 925.0
v._eye = lambda t: np.array([25.8, 2.0, 0.50])
v._aim = lambda t: np.array([27.6, 0.0, 0.38])
img = kapak(v.frame(28.97), "domino", "DOMINO", "", "012")
(OUT / "kapak").mkdir(exist_ok=True)
img.save(OUT / "kapak" / "domino_kapak.png")
izgara(img).save(OUT / "kapak" / "domino_izgara.png")
