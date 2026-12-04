"""FracAtlas.zip içinden eğitim verisini hazırlar.

- Kırıklı 719 görüntü ve COCO çokgenlerinden üretilen ikili maskeler
- Resmi bölme (Utilities/Fracture Split): eğitim / doğrulama / test
- Yanlış alarm analizi için kırıksız görüntüler (100 eşik seçimi + 500 test)
Tüm görüntüler en-boy oranı korunarak 512x512'ye dolgulu (letterbox) yeniden boyutlandırılır.

Kullanım:  python veri_hazirla.py ..\\..\\FracAtlas.zip veri
"""
import csv
import io
import json
import random
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

BOYUT = 512
TOHUM = 42
N_SAGLAM_ESIK, N_SAGLAM_TEST = 100, 500

zip_yolu, cikti = Path(sys.argv[1]), Path(sys.argv[2])
for alt in ("goruntu", "maske", "saglam"):
    (cikti / alt).mkdir(parents=True, exist_ok=True)

z = zipfile.ZipFile(zip_yolu)
coco = json.loads(z.read("FracAtlas/Annotations/COCO JSON/COCO_fracture_masks.json"))
ann = {}
for a in coco["annotations"]:
    ann.setdefault(a["image_id"], []).append(a)
bilgi = {i["file_name"]: i for i in coco["images"]}


def yukle(klasor, ad):
    return Image.open(io.BytesIO(z.read(f"FracAtlas/images/{klasor}/{ad}"))).convert("L")


def kutula(im, yontem):
    return ImageOps.pad(im, (BOYUT, BOYUT), method=yontem, color=0)


def maske(i):
    m = Image.new("L", (i["width"], i["height"]), 0)
    d = ImageDraw.Draw(m)
    for a in ann.get(i["id"], []):
        for poly in a["segmentation"]:
            d.polygon(list(map(float, poly)), fill=255)
    return m


bolme = {}
for ad in ("train", "valid", "test"):
    satirlar = z.read(f"FracAtlas/Utilities/Fracture Split/{ad}.csv").decode().splitlines()[1:]
    bolme[ad] = sorted({s.strip().strip('"') for s in satirlar if s.strip()})

for ad in sorted(bolme["train"] + bolme["valid"] + bolme["test"]):
    i = bilgi[ad]
    kok = Path(ad).stem
    kutula(yukle("Fractured", ad), Image.BICUBIC).save(cikti / "goruntu" / f"{kok}.png")
    m = kutula(maske(i), Image.NEAREST).point(lambda v: 255 if v > 127 else 0)
    m.save(cikti / "maske" / f"{kok}.png")

saglam = sorted(n.split("/")[-1] for n in z.namelist()
                if n.startswith("FracAtlas/images/Non_fractured/") and n.lower().endswith(".jpg"))
random.Random(TOHUM).shuffle(saglam)
secilen, bozuk = [], []
for ad in saglam:
    if len(secilen) == N_SAGLAM_ESIK + N_SAGLAM_TEST:
        break
    try:
        g = yukle("Non_fractured", ad)
    except OSError:
        bozuk.append(ad)  # veri setinde eksik/bozuk dosya; atlanır
        continue
    kutula(g, Image.BICUBIC).save(cikti / "saglam" / f"{Path(ad).stem}.png")
    secilen.append(ad)
print("atlanan bozuk kırıksız görüntü:", bozuk)

meta = {r["image_id"]: r for r in csv.DictReader(io.StringIO(z.read("FracAtlas/dataset.csv").decode()))}
bolge = {}
for ad in bolme["train"] + bolme["valid"] + bolme["test"]:
    r = meta[ad]
    bolge[Path(ad).stem] = [b for b in ("hand", "leg", "hip", "shoulder") if r[b] == "1"]

json.dump({
    "egitim": [Path(a).stem for a in bolme["train"]],
    "dogrulama": [Path(a).stem for a in bolme["valid"]],
    "test": [Path(a).stem for a in bolme["test"]],
    "saglam_esik": [Path(a).stem for a in secilen[:N_SAGLAM_ESIK]],
    "saglam_test": [Path(a).stem for a in secilen[N_SAGLAM_ESIK:]],
    "bolge": bolge,
    "boyut": BOYUT,
}, open(cikti / "bolme.json", "w"), indent=1)
print({k: len(v) for k, v in bolme.items()}, "saglam:", len(secilen))
