"""Makale için şekilleri üretir (../sonuclar/sekiller altında PNG 300 dpi + PDF).

Girdi: ../model/*_log.csv, ../sonuclar/test_ozet.csv, ../sonuclar/goruntu_bazli_dice.csv,
       ../sonuclar/esikler.json ve eğitilmiş ağırlıklar (ROC ve örnek tahminler için).
Örnek görüntüler test kümesinden sabit tohumla rastgele seçilir; iyi sonuçlar elle seçilmez.
Kullanım:  python sekiller.py
"""
import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import degerlendir as d  # noqa: E402
from modeller import model_olustur  # noqa: E402

KOK = Path(__file__).resolve().parent
MODEL, SONUC = KOK.parent / "model", KOK.parent / "sonuclar"
CIKTI = SONUC / "sekiller"

# Renkler: doğrulanmış kategorik palet, sabit sıra (A0 mavi, A5 turuncu, A6 su yeşili, A6S mor)
RENK = {"A0": "#257de0", "A5": "#f47230", "A6": "#00b894", "A6S": "#6a4ce2", "A0S": "#ee7fac"}
GRI, METIN, IKINCIL, IZGARA, EKSEN = "#9c9c9c", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ETIKET = {"A0": "A0 (DeepLabV3, makale tekrarı)", "A5": "A5 (tam AMS-FracNet)", "A6": "A6 (dikkatsiz)",
          "A6S": "A6S (A6 + kırıksız görüntüler)", "A0S": "A0S (A0 + kırıksız görüntüler)"}
TEK, CIFT = 3.5, 7.0  # inç: elsarticle tek / çift sütun

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "axes.edgecolor": EKSEN, "axes.labelcolor": IKINCIL, "xtick.color": IKINCIL, "ytick.color": IKINCIL,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": IZGARA,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "text.color": METIN,
    "lines.linewidth": 2, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def kaydet(fig, ad):
    for uz in ("png", "pdf"):
        fig.savefig(CIKTI / f"{ad}.{uz}")
    plt.close(fig)
    print("kaydedildi:", ad)


def oku_csv(yol):
    return list(csv.DictReader(open(yol, encoding="utf-8")))


def ozet():
    return {r["konfig"]: r for r in oku_csv(SONUC / "test_ozet.csv")}


def goruntu_dice():
    return oku_csv(SONUC / "goruntu_bazli_dice.csv")


def bootstrap_ga(x, n=5000, tohum=0):
    r = np.random.default_rng(tohum)
    x = np.asarray(x, float)
    ort = r.choice(x, (n, len(x))).mean(1)
    return np.percentile(ort, [2.5, 97.5])


# ---------- Şekil 1: doğrulama Dice eğrileri ----------
def sekil_egriler():
    fig, ax = plt.subplots(figsize=(TEK, 2.4))
    for k in ("A0", "A5", "A6", "A6S"):
        r = oku_csv(MODEL / f"{k}_log.csv")
        ax.plot([int(x["epok"]) for x in r], [float(x["dog_dice"]) for x in r], color=RENK[k], label=ETIKET[k])
    ax.set_xlabel("Epok"); ax.set_ylabel("Doğrulama Dice (kırıklı görüntüler)")
    ax.set_xlim(1, 50); ax.set_ylim(0, None)
    ax.legend(loc="lower right", fontsize=6.5)
    kaydet(fig, "sekil_dogrulama_egrileri")


# ---------- Şekil 2: ablasyon (test Dice, %95 GA) ----------
def sekil_ablasyon():
    g = goruntu_dice()
    sira = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A0S", "A5S", "A6S"]
    ort, alt, ust = [], [], []
    for k in sira:
        x = [float(r[k]) for r in g]
        lo, hi = bootstrap_ga(x)
        ort.append(np.mean(x)); alt.append(np.mean(x) - lo); ust.append(hi - np.mean(x))
    fig, ax = plt.subplots(figsize=(CIFT, 2.6))
    renk = [RENK["A0"] if k == "A0" else RENK["A6S"] if k == "A6S" else GRI for k in sira]
    ax.bar(sira, ort, width=0.6, color=renk, edgecolor="white", linewidth=2)
    ax.errorbar(sira, ort, yerr=[alt, ust], fmt="none", ecolor=METIN, elinewidth=0.8, capsize=2.5)
    for i, v in enumerate(ort):
        ax.text(i, v + ust[i] + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, color=METIN)
    ax.axvline(7.5, color=EKSEN, lw=0.8, ls="--")
    ax.text(3.5, 0.66, "Yalnızca kırıklı görüntülerle eğitim", ha="center", fontsize=7, color=IKINCIL)
    ax.text(9.1, 0.66, "Kırıksız görüntüler eklenerek", ha="center", fontsize=7, color=IKINCIL)
    ax.set_ylim(0, 0.7); ax.set_ylabel("Test Dice (ortalama, %95 GA)")
    ax.grid(axis="x", visible=False)
    kaydet(fig, "sekil_ablasyon")


# ---------- Şekil 3: hız-doğruluk ----------
def sekil_hiz():
    # CPU süresi kullanılır: dizüstü GPU'da aynı mimariler arasında bile ±%30 dalgalanma gözlendi
    o = ozet()
    fig, ax = plt.subplots(figsize=(TEK, 2.6))
    kaydir = {"A0": (6, -3), "A1": (6, -3), "A2": (-15, -3), "A3": (6, -3), "A4": (6, 1),
              "A5": (6, -7), "A6": (-4, 6), "A7": (-15, -3), "A6S": (-22, -3)}
    for k, (dx, dy) in kaydir.items():
        x, y = float(o[k]["ms_cpu"]), float(o[k]["dice_ort"])
        ax.scatter(x, y, s=40, color=RENK.get(k, GRI), edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(k, (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=6.5, color=METIN)
    ax.set_xlabel("CPU çıkarım süresi (ms/görüntü, i9-13900HX, 512×512)")
    ax.set_ylabel("Test Dice")
    ax.set_xlim(40, 130); ax.set_ylim(0.3, 0.55)
    ax.text(0.98, 0.04, "A1 ve A7: ~30 GMAC; A2–A6: ~16,7 GMAC; A0: 9,8 GMAC", transform=ax.transAxes,
            ha="right", fontsize=5.8, color=IKINCIL)
    kaydet(fig, "sekil_hiz_dogruluk")


# ---------- Şekil 4: alt gruplar (kırık boyutu, bölge) ----------
def sekil_altgrup():
    g = goruntu_dice()
    alan = np.array([float(r["alan_px"]) for r in g])
    sinir = np.percentile(alan, [33.33, 66.67])
    grup = np.digitize(alan, sinir)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(CIFT, 2.4), sharey=True)
    w = 0.38
    for j, k in enumerate(("A0", "A6S")):
        x = np.array([float(r[k]) for r in g])
        a1.bar(np.arange(3) + (j - 0.5) * w, [x[grup == i].mean() for i in range(3)], w, color=RENK[k],
               edgecolor="white", linewidth=2, label=ETIKET[k])
        bol = [r["bolge"] for r in g]
        el = np.array(["hand" in b for b in bol]); bacak = np.array(["leg" in b for b in bol])
        a2.bar(np.arange(2) + (j - 0.5) * w, [x[el].mean(), x[bacak].mean()], w, color=RENK[k],
               edgecolor="white", linewidth=2)
    n = [int((grup == i).sum()) for i in range(3)]
    a1.set_xticks(range(3), [f"Küçük\n(<{sinir[0]:.0f} px, n={n[0]})", f"Orta\n(n={n[1]})",
                             f"Büyük\n(>{sinir[1]:.0f} px, n={n[2]})"])
    a1.set_title("Kırık alanına göre", loc="left"); a1.set_ylabel("Test Dice (ortalama)")
    bol = [r["bolge"] for r in g]
    a2.set_xticks(range(2), [f"El (n={sum('hand' in b for b in bol)})", f"Bacak (n={sum('leg' in b for b in bol)})"])
    a2.set_title("Anatomik bölgeye göre", loc="left")
    for a in (a1, a2):
        a.grid(axis="x", visible=False)
    a1.legend(loc="upper left", fontsize=6.5)
    kaydet(fig, "sekil_alt_gruplar")


# ---------- Şekil 5: eşli görüntü bazlı Dice ----------
def sekil_eslesik():
    g = goruntu_dice()
    x = np.array([float(r["A0"]) for r in g]); y = np.array([float(r["A6S"]) for r in g])
    fig, ax = plt.subplots(figsize=(TEK, TEK))
    ax.plot([0, 1], [0, 1], color=EKSEN, lw=1, ls="--")
    ax.scatter(x, y, s=22, color=RENK["A6S"], edgecolor="white", linewidth=1, zorder=3)
    ax.set_xlabel("A0 Dice (görüntü başına)"); ax.set_ylabel("A6S Dice (görüntü başına)")
    ax.set_xlim(-0.02, 1); ax.set_ylim(-0.02, 1); ax.set_aspect("equal")
    ax.text(0.03, 0.95, f"A6S daha iyi: {int((y > x).sum())}\nA0 daha iyi: {int((x > y).sum())}\n"
            f"Eşit: {int((x == y).sum())}  (n={len(x)})", va="top", fontsize=7, color=METIN)
    kaydet(fig, "sekil_eslesik_dice")


# ---------- Tahmin gerektiren şekiller ----------
def tahminler(adlar_k, adlar_s, konfigler):
    sonuc = {}
    for k in konfigler:
        ck = torch.load(MODEL / f"{k}_en_iyi.pt", map_location="cpu", weights_only=False)
        m = model_olustur(k).to(d.cihaz); m.load_state_dict(ck["model"]); m.eval()
        pk, gk, _ = d.tahmin_et(m, adlar_k)
        ps, _, _ = d.tahmin_et(m, adlar_s, saglam=True)
        sonuc[k] = (pk, gk, ps)
        del m; torch.cuda.empty_cache()
    return sonuc


def roc(s_k, s_s):
    esikler = np.unique(np.concatenate([s_k, s_s]))[::-1]
    tpr = [0.0] + [(s_k >= t).mean() for t in esikler]
    fpr = [0.0] + [(s_s >= t).mean() for t in esikler]
    return np.array(fpr), np.array(tpr)


def sekil_roc(t):
    o = ozet(); e = json.load(open(SONUC / "esikler.json"))
    fig, ax = plt.subplots(figsize=(TEK, TEK))
    ax.plot([0, 1], [0, 1], color=EKSEN, lw=1, ls="--")
    for k in ("A0", "A6", "A0S", "A6S"):
        pk, _, ps = t[k]
        fpr, tpr = roc(d.maks(pk), d.maks(ps))
        ax.plot(fpr, tpr, color=RENK[k], label=f"{k} (AUC={float(o[k]['auc_maks']):.3f})")
        sk, ss = d.maks(pk), d.maks(ps); th = e[k]["maks_olasilik"]
        ax.scatter([(ss > th).mean()], [(sk > th).mean()], s=40, color=RENK[k], edgecolor="white", linewidth=1.5,
                   zorder=4)
    ax.set_xlabel("Yanlış alarm oranı (1 − özgüllük)"); ax.set_ylabel("Duyarlılık")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=6.5, title="En yüksek olasılık skoru", title_fontsize=6.5)
    ax.text(0.98, 0.32, "● seçilen eşik (doğrulamada)", ha="right", fontsize=6, color=IKINCIL)
    kaydet(fig, "sekil_roc")


def bindir(gri, maske, renk):
    rgb = np.repeat(gri[..., None], 3, 2).astype(np.float32)
    c = np.array(matplotlib.colors.to_rgb(renk)) * 255
    rgb[maske] = 0.5 * rgb[maske] + 0.5 * c
    return rgb.clip(0, 255).astype(np.uint8)


def sekil_ornekler(b, t):
    r = random.Random(2024)
    adlar = r.sample(sorted(b["test"]), 5)
    saglam = r.sample(sorted(b["saglam_test"]), 2)
    indis = {n: i for i, n in enumerate(sorted(b["test"]))}
    s_indis = {n: i for i, n in enumerate(sorted(b["saglam_test"]))}
    e = json.load(open(SONUC / "esikler.json"))
    satirlar = [(n, False) for n in adlar] + [(n, True) for n in saglam]
    fig, axs = plt.subplots(len(satirlar), 4, figsize=(CIFT, 1.75 * len(satirlar)))
    basliklar = ["Görüntü", "Referans maske", "A0 tahmini", "A6S tahmini"]
    for i, (n, s) in enumerate(satirlar):
        gri = np.array(Image.open(d.VERI / ("saglam" if s else "goruntu") / f"{n}.png").convert("L"))
        if s:
            g = np.zeros_like(gri, bool)
            p0, p6 = t["A0"][2][s_indis[n]], t["A6S"][2][s_indis[n]]
        else:
            j = indis[n]; g = t["A0"][1][j]; p0, p6 = t["A0"][0][j], t["A6S"][0][j]
        paneller = [np.repeat(gri[..., None], 3, 2), bindir(gri, g, "#00b894"),
                    bindir(gri, p0 > 0.5, RENK["A0"]), bindir(gri, p6 > 0.5, "#ec4647")]
        for c, p in enumerate(paneller):
            ax = axs[i, c]; ax.imshow(p); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(basliklar[c], fontsize=8)
        def karar(k, p):
            return "kırık" if p.max() > e[k]["maks_olasilik"] else "kırık yok"
        def dice(p):
            tp = ((p > 0.5) & g).sum(); return 2 * tp / max((p > 0.5).sum() + g.sum(), 1)
        axs[i, 0].set_ylabel(("Kırıksız\n" if s else "Kırıklı\n") + n, fontsize=6.5, color=IKINCIL)
        for c, k, p in ((2, "A0", p0), (3, "A6S", p6)):
            ek = f"Dice {dice(p):.2f} · " if not s else ""
            axs[i, c].set_xlabel(ek + "karar: " + karar(k, p), fontsize=6.5, color=METIN)
    fig.tight_layout(h_pad=0.6, w_pad=0.3)
    kaydet(fig, "sekil_ornek_tahminler")


# ---------- Veri seti dağılımı ----------
def sekil_veri():
    b = d.bolme(d.VERI)
    bolgeler = [("hand", "El"), ("leg", "Bacak"), ("hip", "Kalça"), ("shoulder", "Omuz")]
    kumeler = [("egitim", "Eğitim (574)", "#257de0"), ("dogrulama", "Doğrulama (82)", "#f47230"),
               ("test", "Test (63)", "#00b894")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(CIFT, 2.4))
    w = 0.26
    for j, (k, et, r) in enumerate(kumeler):
        sayi = [sum(bk in b["bolge"][n] for n in b[k]) for bk, _ in bolgeler]
        a1.bar(np.arange(4) + (j - 1) * w, sayi, w, color=r, edgecolor="white", linewidth=1.5, label=et)
        for i, s in enumerate(sayi):
            a1.text(i + (j - 1) * w, s + 4, str(s), ha="center", fontsize=5.5, color=METIN)
    a1.set_xticks(range(4), [t for _, t in bolgeler]); a1.set_ylabel("Kırıklı görüntü sayısı")
    a1.set_title("(a) Anatomik bölgeye göre", loc="left", fontsize=7.5)
    a1.legend(fontsize=6.5); a1.grid(axis="x", visible=False)
    alanlar = []
    for n in b["egitim"] + b["dogrulama"] + b["test"]:
        m = np.array(Image.open(d.VERI / "maske" / f"{n}.png")) > 127
        alanlar.append(m.mean() * 100)
    alanlar = np.array(alanlar)
    a2.hist(alanlar, bins=np.logspace(np.log10(max(alanlar.min(), 1e-3)), np.log10(alanlar.max()), 30),
            color=GRI, edgecolor="white", linewidth=1)
    a2.set_xscale("log"); a2.set_xlabel("Kırık alanı (görüntünün %'si, 512×512, log ölçek)")
    a2.set_ylabel("Görüntü sayısı")
    a2.axvline(np.median(alanlar), color=RENK["A0"], lw=1.5, ls="--")
    a2.text(np.median(alanlar) * 1.1, a2.get_ylim()[1] * 0.9, f"medyan %{np.median(alanlar):.2f}", fontsize=6.5,
            color=METIN)
    a2.set_title(f"(b) Kırık alanı dağılımı (n={len(alanlar)})", loc="left", fontsize=7.5)
    kaydet(fig, "sekil_veri")


def main():
    CIKTI.mkdir(parents=True, exist_ok=True)
    sekil_veri()
    sekil_egriler(); sekil_ablasyon(); sekil_hiz(); sekil_altgrup(); sekil_eslesik()
    b = d.bolme(d.VERI)
    t = tahminler(sorted(b["test"]), sorted(b["saglam_test"]), ["A0", "A6", "A0S", "A6S"])
    sekil_roc(t); sekil_ornekler(b, t)


if __name__ == "__main__":
    main()
