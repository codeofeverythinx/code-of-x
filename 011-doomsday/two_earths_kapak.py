"""011'in kapağı: videonun kendi çarpışma karesi, kapak alanına sığacak boyda.

    python two_earths_kapak.py  ->  cikti/kapak/two_earths_kapak.png (+ _izgara.png)
"""
import numpy as np

import two_earths as v
from kapak import izgara, kapak
from parcacik_film4 import OUT

v.ZOOM = lambda s: 318.0                # gezegenler üst satırla başlığın arasına sığsın
v.MID = np.array([540.0, 868.0])
v.title = lambda img, T: img            # videodaki yazı yerine kapağın kendi başlığı var
img = kapak(v.frame(1.0), "two_earths", "DOOMSDAY", "", "011")
(OUT / "kapak").mkdir(exist_ok=True)
img.save(OUT / "kapak" / "two_earths_kapak.png")
izgara(img).save(OUT / "kapak" / "two_earths_izgara.png")
