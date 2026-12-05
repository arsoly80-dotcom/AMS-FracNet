"""Makale için mimari şeması: (a) temel DeepLabV3 (A0), (b) AMS-FracNet (nihai A6S).

Şema, modeller.py'deki gerçek uygulamayı yansıtır (kanal sayıları, ölçekler, yardımcı çıkış ağırlıkları).
Kullanım:  python mimari_sekli.py   ->  ../sonuclar/sekiller/sekil_mimari.{pdf,png}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

CIKTI = Path(__file__).resolve().parent.parent / "sonuclar" / "sekiller"
RENK = {"m": ("#dbe7f3", "#2370cd"), "t": ("#fde3d2", "#e76624"), "g": ("#f3f3f3", "#9c9c9c")}
METIN, OK = "#191919", "#474747"
FS = 5.3

plt.rcParams.update({"font.family": "DejaVu Sans"})


def kutu(ax, x, y, w, h, yazi, tur="m"):
    k, d = RENK[tur]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=k, ec=d, lw=1.1,
                                ls="--" if tur == "g" else "-"))
    ax.text(x + w / 2, y + h / 2, yazi, ha="center", va="center", fontsize=FS, linespacing=1.3,
            color=d if tur == "g" else METIN)
    return (x, y, w, h)


def ok(ax, a, b, renk=OK, kesik=False, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=renk,
                                 ls="--" if kesik else "-", connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def sag(k, f=0.5):
    return (k[0] + k[2], k[1] + k[3] * f)


def sol(k, f=0.5):
    return (k[0], k[1] + k[3] * f)


def ust(k, f=0.5):
    return (k[0] + k[2] * f, k[1] + k[3])


def alt(k, f=0.5):
    return (k[0] + k[2] * f, k[1])


def main():
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    ax.set_xlim(0, 16); ax.set_ylim(0, 13.2); ax.axis("off")

    # (a) Temel yöntem
    ax.text(0.1, 12.9, "(a) Temel yöntem (A0): DeepLabV3 + MobileNetV3-Large (Turk vd., 2024)", fontsize=7.5,
            weight="bold", color=METIN)
    w, g = 2.45, 0.24
    yazilar = ["Röntgen\n512×512", "MobileNetV3-Large\n(çıkış adımı 16)", "ASPP\n(r = 12, 24, 36)",
               "1×1 evrişim\n×16 yukarı örnekleme", "Kırık maskesi", "Kayıp: BCE\nyalnızca kırıklı\ngörüntüler"]
    a = [kutu(ax, 0.1 + i * (w + g), 11.2, w, 1.1, s) for i, s in enumerate(yazilar)]
    for i in range(5):
        ok(ax, sag(a[i]), sol(a[i + 1]), kesik=i == 4)

    # (b) AMS-FracNet
    ax.text(0.1, 10.55, "(b) Önerilen yöntem: AMS-FracNet (nihai model A6S)", fontsize=7.5, weight="bold", color=METIN)
    ax.add_patch(FancyBboxPatch((1.85, 2.95), 2.3, 6.55, boxstyle="round,pad=0.02,rounding_size=0.1", fc="none",
                                ec="#9c9c9c", lw=0.7, ls=":"))
    ax.text(3.0, 9.68, "Kodlayıcı: MobileNetV3-Large (ImageNet)", ha="center", fontsize=5.6, color="#666666")
    giris = kutu(ax, 0.1, 8.0, 1.5, 1.0, "Röntgen\n512×512")
    e4 = kutu(ax, 2.0, 8.0, 2.0, 1.0, "1/4 ölçek (24 k.)\n→ 1×1: 48 k.")
    e8 = kutu(ax, 2.0, 5.6, 2.0, 1.0, "1/8 ölçek (40 k.)\n→ 1×1: 64 k.")
    e16 = kutu(ax, 2.0, 3.2, 2.0, 1.0, "1/16 ölçek\n(960 kanal)")
    ok(ax, sag(giris), sol(e4)); ok(ax, alt(e4), ust(e8)); ok(ax, alt(e8), ust(e16))

    ag4 = kutu(ax, 4.6, 8.0, 2.0, 1.0, "Dikkat kapısı\n(ablasyonda)", "g")
    ag8 = kutu(ax, 4.6, 5.6, 2.0, 1.0, "Dikkat kapısı\n(ablasyonda)", "g")
    aspp = kutu(ax, 4.6, 3.2, 2.0, 1.0, "ASPP\n(r = 6, 12, 18)\n256 kanal")
    cbam = kutu(ax, 4.6, 1.75, 2.0, 0.85, "CBAM\n(ablasyonda)", "g")
    ok(ax, sag(e4), sol(ag4)); ok(ax, sag(e8), sol(ag8)); ok(ax, sag(e16), sol(aspp))
    ok(ax, alt(aspp), ust(cbam), renk="#9c9c9c", kesik=True)

    d4 = kutu(ax, 7.1, 8.0, 2.9, 1.0, "D4: ×2 yukarı örnekleme\n+ birleştirme, 2× 3×3 evr.\n→ 96 kanal", "t")
    d8 = kutu(ax, 7.1, 5.6, 2.9, 1.0, "D8: ×2 yukarı örnekleme\n+ birleştirme, 2× 3×3 evr.\n→ 128 kanal", "t")
    ok(ax, sag(ag4), sol(d4)); ok(ax, sag(ag8), sol(d8)); ok(ax, ust(d8), alt(d4))
    ok(ax, ust(aspp, 0.85), alt(d8, 0.15))

    fuz = kutu(ax, 10.4, 5.1, 2.6, 2.3, "Çok ölçekli füzyon\nP16, P8, D4 → 1/4 ölçek\n(1×1 → 96 k.)\n"
               "GAP + MLP → softmax\nağırlıklar w16, w8, w4\nağırlıklı toplam", "t")
    ok(ax, sag(d4), ust(fuz, 0.2)); ok(ax, sag(d8), sol(fuz, 0.45)); ok(ax, sag(aspp, 0.8), sol(fuz, 0.1))
    bas = kutu(ax, 10.4, 8.0, 2.6, 1.0, "3×3 evr. + 1×1 → logit\n×4 yukarı örnekleme", "t")
    maske = kutu(ax, 13.6, 8.0, 2.3, 1.0, "Kırık maskesi\n(512×512)")
    ok(ax, ust(fuz, 0.5), alt(bas)); ok(ax, sag(bas), sol(maske))

    y8 = kutu(ax, 10.4, 3.4, 2.6, 0.95, "Yardımcı çıkış 1/8\n(kayıp ağırlığı 0,4)", "t")
    y16 = kutu(ax, 10.4, 1.95, 2.6, 0.95, "Yardımcı çıkış 1/16\n(kayıp ağırlığı 0,2)", "t")
    ok(ax, sag(d8, 0.1), sol(y8, 0.8), renk="#e76624", kesik=True)
    ok(ax, sag(aspp, 0.2), sol(y16, 0.6), renk="#e76624", kesik=True)
    kayip = kutu(ax, 13.6, 1.95, 2.3, 5.45,
                 "Eğitim kaybı:\n0,5·Focal (γ = 2)\n+ 0,5·Dice\n\nana çıkış +\nderin denetim\n\n"
                 "Dice terimi\nyalnızca kırık\niçeren görüntülerde\n\nEğitim verisi:\n574 kırıklı +\n574 kırıksız\n(boş maske)", "t")
    ok(ax, sag(y8), sol(kayip, 0.3), renk="#e76624", kesik=True)
    ok(ax, sag(y16), sol(kayip, 0.05), renk="#e76624", kesik=True)
    ok(ax, alt(maske), ust(kayip), renk="#e76624", kesik=True)

    for i, (t, yazi) in enumerate([("m", "Temel yöntemden / kodlayıcıdan devralınan"), ("t", "Bu çalışmada eklenen"),
                                   ("g", "Ablasyonda denenen, nihai modelde (A6S) bulunmayan")]):
        k, d = RENK[t]
        ax.add_patch(FancyBboxPatch((0.15, 1.05 - i * 0.45), 0.35, 0.25, boxstyle="round,pad=0.01", fc=k, ec=d,
                                    ls="--" if t == "g" else "-"))
        ax.text(0.65, 1.17 - i * 0.45, yazi, va="center", fontsize=5.8, color=METIN)

    CIKTI.mkdir(parents=True, exist_ok=True)
    for uz in ("pdf", "png"):
        fig.savefig(CIKTI / f"sekil_mimari.{uz}", dpi=300, bbox_inches="tight")
    print("kaydedildi: sekil_mimari")


if __name__ == "__main__":
    main()
