"""Eğitilmiş modelleri resmi test kümesinde ve kırıksız görüntülerde değerlendirir.

Çıktılar (../sonuclar):
  test_ozet.csv          her konfigürasyon için ortalama metrikler, hız ve parametre sayısı
  goruntu_bazli_dice.csv her test görüntüsü için Dice (istatistiksel test ve alt grup analizi için)
  istatistik.csv         A0'a karşı Wilcoxon testleri (Holm düzeltmeli)
Kullanım:  python degerlendir.py            (model klasöründeki tüm *_en_iyi.pt dosyaları)
"""
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage, stats
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

from modeller import model_olustur
from veri import KirikVeri, bolme

import sys

KOK = Path(__file__).resolve().parent
VERI = KOK / "veri"
MODEL = Path(sys.argv[1]) if len(sys.argv) > 1 else KOK.parent / "model"
SONUC = Path(sys.argv[2]) if len(sys.argv) > 2 else KOK.parent / "sonuclar"
cihaz = "cuda" if torch.cuda.is_available() else "cpu"


def hd95(t, g):
    """Tahmin ve referans sınırları arasındaki uzaklığın 95. yüzdeliği (piksel, 512x512 ölçeğinde)."""
    if t.sum() == 0 or g.sum() == 0:
        return np.nan
    st = t ^ ndimage.binary_erosion(t)
    sg = g ^ ndimage.binary_erosion(g)
    dt = ndimage.distance_transform_edt(~sg)[st]
    dg = ndimage.distance_transform_edt(~st)[sg]
    return float(np.percentile(np.concatenate([dt, dg]), 95))


@torch.no_grad()
def tahmin_et(model, adlar, saglam=False):
    yuk = DataLoader(KirikVeri(VERI, adlar, saglam=saglam), batch_size=8, num_workers=2)
    olasilik, maske, isim = [], [], []
    for x, y, ad in yuk:
        with torch.autocast("cuda", enabled=cihaz == "cuda"):
            c = model(x.to(cihaz))
        olasilik.append(torch.sigmoid(c["out"].float()).cpu().numpy()[:, 0])
        maske.append(y.numpy()[:, 0] > 0.5)
        isim += list(ad)
    return np.concatenate(olasilik), np.concatenate(maske), isim


def segmentasyon_metrikleri(p, g):
    t = p > 0.5
    tp = (t & g).sum((1, 2)); fp = (t & ~g).sum((1, 2)); fn = (~t & g).sum((1, 2)); tn = (~t & ~g).sum((1, 2))
    dice = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    iou = tp / np.maximum(tp + fp + fn, 1)
    kes = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), np.nan)
    duy = tp / np.maximum(tp + fn, 1)
    h = np.array([hd95(t[i], g[i]) for i in range(len(t))])
    T = lambda a: float(a.sum())
    iou_k = T(tp) / max(T(tp) + T(fp) + T(fn), 1)
    iou_a = T(tn) / max(T(tn) + T(fp) + T(fn), 1)
    return dict(
        dice=dice, iou=iou,
        dice_ort=float(dice.mean()), dice_std=float(dice.std()), iou_ort=float(iou.mean()),
        kesinlik=float(np.nanmean(kes)), duyarlilik=float(duy.mean()),
        hd95_medyan=float(np.nanmedian(h)), hd95_bos_tahmin=int(np.isnan(h).sum()),
        dice_toplu=2 * T(tp) / max(2 * T(tp) + T(fp) + T(fn), 1), iou_kirik_toplu=iou_k,
        miou_arka_dahil=(iou_k + iou_a) / 2, piksel_dogrulugu=(T(tp) + T(tn)) / t.size)


def youden_esigi(s_k, s_s, alt=0.0):
    """Kırıklı (s_k) ve kırıksız (s_s) skorlarında Youden indeksini en büyük yapan eşik (skor > eşik => kırık)."""
    adaylar = np.unique(np.concatenate([[alt], s_k, s_s]))
    en, esik = -1, alt
    for e in adaylar:
        j = (s_k > e).mean() + (s_s <= e).mean() - 1
        if j > en:
            en, esik = j, float(e)
    return esik


def alan(p):
    return (p > 0.5).sum((1, 2))


def maks(p):
    return p.max((1, 2))


def auc(s_k, s_s):
    return float(stats.mannwhitneyu(s_k, s_s).statistic / (len(s_k) * len(s_s)))


def hiz_ve_boyut(model):
    model.eval()
    param = sum(p.numel() for p in model.parameters())
    x = torch.zeros(1, 3, 512, 512, device=cihaz)
    with FlopCounterMode(display=False) as fc:
        model(x)
    gflops = fc.get_total_flops() / 2 / 1e9  # çarp-topla (MAC) cinsinden, literatürdeki GFLOPs gibi
    ms = {}
    for ad, dev in (("gpu", cihaz), ("cpu", "cpu")):
        if ad == "gpu" and cihaz != "cuda":
            continue
        # Isınmadan sonra 5 tekrar ölçülür ve medyanı alınır (GPU saat hızı dalgalanmalarına karşı)
        m = model.to(dev); xx = x.to(dev); n = 50 if ad == "gpu" else 5
        sureler = []
        with torch.no_grad():
            for _ in range(10 if ad == "gpu" else 2):
                m(xx)
            for _ in range(5):
                if dev == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(n):
                    m(xx)
                if dev == "cuda":
                    torch.cuda.synchronize()
                sureler.append((time.perf_counter() - t0) / n * 1000)
        ms[ad] = float(np.median(sureler))
    model.to(cihaz)
    return param, gflops, ms


def main():
    b = bolme(VERI)
    SONUC.mkdir(parents=True, exist_ok=True)
    ozet, goruntu, dice_kayit, esikler = [], {}, {}, {}
    for yol in sorted(MODEL.glob("*_en_iyi.pt")):
        ck = torch.load(yol, map_location="cpu", weights_only=False)
        ad = ck["konfig"]
        model = model_olustur(ad).to(cihaz)
        model.load_state_dict(ck["model"]); model.eval()

        p, g, isim = tahmin_et(model, b["test"])
        m = segmentasyon_metrikleri(p, g)
        dice_kayit[ad] = m["dice"]
        for i, n in enumerate(isim):
            goruntu.setdefault(n, {"alan": int(g[i].sum()), "bolge": "+".join(b["bolge"][n])})[ad] = float(m["dice"][i])

        pd_, _, _ = tahmin_et(model, b["dogrulama"])
        ps_e, _, _ = tahmin_et(model, b["saglam_esik"], saglam=True)
        ps_t, _, _ = tahmin_et(model, b["saglam_test"], saglam=True)
        # Görüntü düzeyinde karar, iki skorla: tahmin edilen kırık alanı ve en yüksek piksel olasılığı.
        # Eşikler yalnızca doğrulama kırıklı + eşik kırıksız görüntülerinde seçilir; test görüntüleri kullanılmaz.
        esik = int(youden_esigi(alan(pd_), alan(ps_e)))
        esik_m = youden_esigi(maks(pd_), maks(ps_e), alt=0.5)
        esikler[ad] = {"alan_px": esik, "maks_olasilik": esik_m}
        duy_g = float((alan(p) > esik).mean()); ozg = float((alan(ps_t) <= esik).mean())
        duy_m = float((maks(p) > esik_m).mean()); ozg_m = float((maks(ps_t) <= esik_m).mean())

        param, gflops, ms = hiz_ve_boyut(model)
        satir = {"konfig": ad, "en_iyi_epok": ck["epok"],
                 **{k: v for k, v in m.items() if k not in ("dice", "iou")},
                 "alan_esigi_px": esik, "goruntu_duyarlilik": duy_g, "ozgulluk": ozg, "yanlis_alarm": 1 - ozg,
                 "auc_alan": auc(alan(p), alan(ps_t)),
                 "maks_esigi": esik_m, "goruntu_duyarlilik_maks": duy_m, "ozgulluk_maks": ozg_m,
                 "auc_maks": auc(maks(p), maks(ps_t)),
                 "parametre": param, "gflops": gflops, "ms_gpu": ms.get("gpu"), "ms_cpu": ms.get("cpu")}
        ozet.append(satir)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in satir.items()}, ensure_ascii=False))
        del model; torch.cuda.empty_cache()

    with open(SONUC / "test_ozet.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ozet[0].keys())); w.writeheader(); w.writerows(ozet)
    json.dump(esikler, open(SONUC / "esikler.json", "w"), indent=1)  # prototip bu eşikleri kullanır
    konfigler = [s["konfig"] for s in ozet]
    with open(SONUC / "goruntu_bazli_dice.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["goruntu", "alan_px", "bolge"] + konfigler)
        for n, r in goruntu.items():
            w.writerow([n, r["alan"], r["bolge"]] + [r.get(k, "") for k in konfigler])

    if "A0" in dice_kayit:
        testler = []
        for k in konfigler:
            if k == "A0":
                continue
            fark = dice_kayit[k] - dice_kayit["A0"]
            s = stats.wilcoxon(dice_kayit[k], dice_kayit["A0"])
            z = stats.norm.isf(s.pvalue / 2)
            testler.append([k, float(fark.mean()), float(s.pvalue), float(z / np.sqrt(len(fark)))])
        sira = np.argsort([t[2] for t in testler])
        m_ = len(testler); onceki = 0.0
        for r, i in enumerate(sira):
            onceki = max(onceki, min(1.0, testler[i][2] * (m_ - r)))
            testler[i].append(onceki)
        with open(SONUC / "istatistik.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["konfig", "ort_dice_farki_A0a_gore", "p", "etki_buyuklugu_r", "p_holm"])
            w.writerows(testler)
    print("Sonuçlar kaydedildi:", SONUC)


if __name__ == "__main__":
    main()
