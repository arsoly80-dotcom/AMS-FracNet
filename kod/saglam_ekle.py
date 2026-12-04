"""Eğitim ve doğrulama için ek kırıksız görüntüler hazırlar ("S" konfigürasyonları).

Eşik seçimi ve test için ayrılmış 600 kırıksız görüntü kullanılmaz; bunlardan farklı görüntüler seçilir.
Kırıklı görüntülerle 1:1 oran: eğitim için kırıklı eğitim sayısı kadar, doğrulama için kırıklı doğrulama sayısı kadar.

Kullanım:  python saglam_ekle.py ..\\..\\FracAtlas.zip veri
"""
import io
import json
import random
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

TOHUM = 43
zip_yolu, kok = Path(sys.argv[1]), Path(sys.argv[2])
b = json.load(open(kok / "bolme.json"))
kullanilmis = set(b["saglam_esik"]) | set(b["saglam_test"])
n_egitim, n_dog = len(b["egitim"]), len(b["dogrulama"])

z = zipfile.ZipFile(zip_yolu)
adaylar = sorted(n.split("/")[-1] for n in z.namelist()
                 if n.startswith("FracAtlas/images/Non_fractured/") and n.lower().endswith(".jpg")
                 and Path(n).stem not in kullanilmis)
random.Random(TOHUM).shuffle(adaylar)

secilen, bozuk = [], []
for ad in adaylar:
    if len(secilen) == n_egitim + n_dog:
        break
    try:
        g = Image.open(io.BytesIO(z.read(f"FracAtlas/images/Non_fractured/{ad}"))).convert("L")
    except OSError:
        bozuk.append(ad)
        continue
    ImageOps.pad(g, (b["boyut"], b["boyut"]), method=Image.BICUBIC, color=0).save(kok / "saglam" / f"{Path(ad).stem}.png")
    secilen.append(Path(ad).stem)

b["saglam_egitim"] = secilen[:n_egitim]
b["saglam_dogrulama"] = secilen[n_egitim:]
json.dump(b, open(kok / "bolme.json", "w"), indent=1)
print("atlanan bozuk:", bozuk)
print("saglam_egitim:", len(b["saglam_egitim"]), "saglam_dogrulama:", len(b["saglam_dogrulama"]))
