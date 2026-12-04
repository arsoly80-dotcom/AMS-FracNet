"""Bir konfigürasyonu eğitir; en iyi doğrulama Dice skoruna sahip ağırlıkları kaydeder.

Kullanım:
  python egit.py --konfig A5                 (tam eğitim, 50 epok)
  python egit.py --konfig A5 --epok 1 --sinir 5   (hızlı deneme)
"""
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from modeller import KONFIG, kayip, model_olustur
from veri import KirikVeri, bolme

KOK = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--konfig", required=True)
p.add_argument("--epok", type=int, default=50)
p.add_argument("--yigin", type=int, default=16)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--tohum", type=int, default=42)
p.add_argument("--isci", type=int, default=4)
p.add_argument("--sinir", type=int, default=0, help="deneme için epok başına en fazla yığın sayısı")
p.add_argument("--veri", default=str(KOK / "veri"))
p.add_argument("--cikti", default=str(KOK.parent / "model"))


@torch.no_grad()
def dogrula(model, yukleyici, ad, cihaz, sinir=0):
    model.eval()
    kayiplar, dice, tp_t, fp_t, fn_t, tn_t = [], [], 0, 0, 0, 0
    for k, (x, y, _) in enumerate(yukleyici):
        if sinir and k >= sinir:
            break
        x, y = x.to(cihaz), y.to(cihaz)
        with torch.autocast("cuda", enabled=cihaz == "cuda"):
            c = model(x)
        kayiplar.append(kayip(ad, {"out": c["out"].float(), "yrd": []}, y).item())
        tahmin = (torch.sigmoid(c["out"].float()) > 0.5).float()
        tp = (tahmin * y).sum((1, 2, 3))
        fp = (tahmin * (1 - y)).sum((1, 2, 3))
        fn = ((1 - tahmin) * y).sum((1, 2, 3))
        dice += ((2 * tp) / (2 * tp + fp + fn).clamp(min=1)).tolist()
        tp_t += tp.sum().item(); fp_t += fp.sum().item(); fn_t += fn.sum().item()
        tn_t += ((1 - tahmin) * (1 - y)).sum().item()
    iou_kirik = tp_t / max(tp_t + fp_t + fn_t, 1)
    iou_arka = tn_t / max(tn_t + fp_t + fn_t, 1)
    return dict(kayip=float(np.mean(kayiplar)), dice=float(np.mean(dice)), iou_kirik=iou_kirik,
                miou_arka_dahil=(iou_kirik + iou_arka) / 2, n=len(dice))


@torch.no_grad()
def saglam_temiz(model, yukleyici, cihaz):
    """Kırıksız doğrulama görüntülerinden hiç kırık pikseli tahmin edilmeyenlerin sayısı ve toplamı."""
    model.eval()
    temiz, n = 0, 0
    for x, _, _ in yukleyici:
        with torch.autocast("cuda", enabled=cihaz == "cuda"):
            c = model(x.to(cihaz))
        alan = (torch.sigmoid(c["out"].float()) > 0.5).sum((1, 2, 3))
        temiz += int((alan == 0).sum()); n += len(alan)
    return temiz, n


def main():
    a = p.parse_args()
    random.seed(a.tohum); np.random.seed(a.tohum); torch.manual_seed(a.tohum)
    torch.backends.cudnn.benchmark = True
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    b = bolme(a.veri)
    saglamli = KONFIG[a.konfig].get("saglam", False)
    egitim_veri = KirikVeri(a.veri, b["egitim"], egitim=True)
    if saglamli:  # boş maskeli kırıksız görüntüler de eğitime eklenir (1:1)
        egitim_veri = ConcatDataset([egitim_veri, KirikVeri(a.veri, b["saglam_egitim"], egitim=True, saglam=True)])
    egitim = DataLoader(egitim_veri, batch_size=a.yigin, shuffle=True,
                        num_workers=a.isci, pin_memory=True, drop_last=True, persistent_workers=a.isci > 0)
    dog = DataLoader(KirikVeri(a.veri, b["dogrulama"]), batch_size=a.yigin, num_workers=a.isci, pin_memory=True,
                     persistent_workers=a.isci > 0)  # Windows'ta her epokta işçileri yeniden başlatmak ~20 sn sürüyor
    dog_s = DataLoader(KirikVeri(a.veri, b["saglam_dogrulama"], saglam=True), batch_size=a.yigin,
                       num_workers=a.isci, pin_memory=True, persistent_workers=a.isci > 0) if saglamli else None

    model = model_olustur(a.konfig).to(cihaz)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    makale_tekrari = KONFIG[a.konfig]["tur"] == "deeplabv3"
    if makale_tekrari:  # Turk vd. (2024): doğrulama kaybı iyileşmezse öğrenme oranı %10 azaltılır
        zaman_ayar = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.9, patience=5)
    else:
        zaman_ayar = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5)
    olcek = torch.amp.GradScaler("cuda", enabled=cihaz == "cuda")

    cikti = Path(a.cikti); cikti.mkdir(parents=True, exist_ok=True)
    log_yolu = cikti / f"{a.konfig}_log.csv"
    en_iyi = -1.0
    with open(log_yolu, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["epok", "lr", "egitim_kayip", "dog_kayip", "dog_dice", "dog_iou_kirik", "dog_miou_arka_dahil", "sure_sn",
                    "dog_saglam_temiz", "secim_skoru"])
        for epok in range(1, a.epok + 1):
            t0 = time.time()
            model.train()
            kayiplar = []
            for k, (x, y, _) in enumerate(egitim):
                if a.sinir and k >= a.sinir:
                    break
                x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=cihaz == "cuda"):
                    c = model(x)
                c = {"out": c["out"].float(), "yrd": [(wt, t.float()) for wt, t in c["yrd"]]}
                l = kayip(a.konfig, c, y)
                olcek.scale(l).backward()
                olcek.step(opt)
                olcek.update()
                kayiplar.append(l.item())
            v = dogrula(model, dog, a.konfig, cihaz, a.sinir)
            # Seçim skoru: kırıklı görüntülerde Dice. "S" konfigürasyonlarında bu Dice ile kırıksız doğrulama
            # görüntülerinde hiç kırık tahmin edilmeme oranının harmonik ortalaması (hiçbir şey tahmin etmeyen model 0 alır).
            temiz = ""
            skor = v["dice"]
            if saglamli:
                tz, ns = saglam_temiz(model, dog_s, cihaz)
                temiz = tz / ns
                skor = 2 * v["dice"] * temiz / max(v["dice"] + temiz, 1e-8)
            zaman_ayar.step(v["kayip"] if makale_tekrari else skor)
            sure = time.time() - t0
            w.writerow([epok, opt.param_groups[0]["lr"], np.mean(kayiplar), v["kayip"], v["dice"], v["iou_kirik"],
                        v["miou_arka_dahil"], round(sure, 1), temiz, skor])
            fh.flush()
            if skor > en_iyi:
                en_iyi = skor
                torch.save({"konfig": a.konfig, "epok": epok, "model": model.state_dict(), "dog": v},
                           cikti / f"{a.konfig}_en_iyi.pt")
            ek = f"  saglam_temiz {temiz:.2f}  skor {skor:.4f}" if saglamli else ""
            print(f"[{a.konfig}] epok {epok}/{a.epok}  kayip {np.mean(kayiplar):.4f}  dog_dice {v['dice']:.4f}  "
                  f"iou_kirik {v['iou_kirik']:.4f}  miou(arka) {v['miou_arka_dahil']:.4f}{ek}  {sure:.0f} sn", flush=True)
    print(f"[{a.konfig}] bitti. en iyi seçim skoru: {en_iyi:.4f}")


if __name__ == "__main__":
    main()
