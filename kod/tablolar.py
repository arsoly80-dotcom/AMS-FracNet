"""Makale tablolarını üretir (../sonuclar/tablolar altında .csv ve LaTeX booktabs .tex).

Tüm sayılar ../sonuclar/test_ozet.csv, istatistik.csv ve bolme.json'dan okunur; elle sayı girilmez.
Tek istisna: Turk vd. (2024) makalesinden alınan değerler (MAKALE sözlüğü; kaynak: makalenin Tablo 1-2 ve Bölüm 4.3).
Kullanım:  python tablolar.py
"""
import csv
import json
from pathlib import Path

from modeller import KONFIG

KOK = Path(__file__).resolve().parent
SONUC = KOK.parent / "sonuclar"
CIKTI = SONUC / "tablolar"

# Turk vd. (2024), DeepLabV3 + MobileNetV3, özgün FracAtlas görüntüleri
MAKALE = {"iou": 0.9386, "dice": 0.8492, "piksel": 0.99607, "auc": 0.95447, "param": 11024188, "gflops": 39.60}


def oku(yol):
    return list(csv.DictReader(open(yol, encoding="utf-8")))


o = {r["konfig"]: r for r in oku(SONUC / "test_ozet.csv")}
ist = {r["konfig"]: r for r in oku(SONUC / "istatistik.csv")}
b = json.load(open(KOK / "veri" / "bolme.json"))
f = lambda k, a, n=3: f"{float(o[k][a]):.{n}f}"  # noqa: E731


def yaz(ad, baslik, satirlar, aciklama, etiket, hizalama=None, genis=None):
    with open(CIKTI / f"{ad}.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(baslik); w.writerows(satirlar)
    def esc(s):
        s = str(s).replace("%", r"\%").replace("_", r"\_").replace("±", r"$\pm$").replace("✓", r"$\checkmark$").replace("Δ", r"$\Delta$")
        return s.replace("×", r"$\times$").replace("√n", r"$\sqrt{n}$").replace("<0.001", r"$<$0.001")
    hiz = hizalama or "l" + "c" * (len(baslik) - 1)
    genis = len(baslik) > 5 if genis is None else genis
    tex = [r"\begin{table*}[t]" if genis else r"\begin{table}[t]", r"\centering",
           rf"\caption{{{esc(aciklama)}}}", rf"\label{{{etiket}}}", r"\small", r"\setlength{\tabcolsep}{4pt}", rf"\begin{{tabular}}{{{hiz}}}", r"\toprule",
           " & ".join(esc(x) for x in baslik) + r" \\", r"\midrule"]
    tex += [" & ".join(esc(x) for x in s) + r" \\" for s in satirlar]
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}" if genis else r"\end{table}"]
    open(CIKTI / f"{ad}.tex", "w", encoding="utf-8").write("\n".join(tex) + "\n")
    print("kaydedildi:", ad)


def p_yaz(p):
    p = float(p)
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main():
    CIKTI.mkdir(parents=True, exist_ok=True)

    # Tablo 1: veri bölümü
    yaz("tablo_veri", ["Küme", "Kırıklı (maskeli)", "Kırıksız", "Kullanım"], [
        ["Eğitim", len(b["egitim"]), len(b["saglam_egitim"]), "Model eğitimi (kırıksızlar yalnızca S konfigürasyonlarında)"],
        ["Doğrulama", len(b["dogrulama"]), len(b["saglam_dogrulama"]), "En iyi epok seçimi (kırıksızlar yalnızca S'de)"],
        ["Eşik seçimi", "(doğrulama kümesi)", len(b["saglam_esik"]), "Görüntü düzeyi karar eşiği (Youden)"],
        ["Test", len(b["test"]), len(b["saglam_test"]), "Yalnızca nihai değerlendirme"],
    ], "FracAtlas veri kümesinin bölümlenmesi. Kırıklı görüntüler için resmi bölme kullanılmıştır; "
       "kırıksız görüntüler sabit tohumla rastgele ve birbiriyle örtüşmeyecek şekilde seçilmiştir.",
        "tab:veri", "llll", genis=True)

    # Tablo 2: makale - tekrar - geliştirilmiş
    yaz("tablo_karsilastirma", ["Ölçüt", "Makalenin sonucu", "Bizim tekrarladığımız sonuç (A0)",
                                "Geliştirilmiş yöntemin sonucu (A6S)"], [
        ["Dice (kırık sınıfı)", f"{MAKALE['dice']:.4f}*", f("A0", "dice_ort", 4), f("A6S", "dice_ort", 4)],
        ["IoU (kırık sınıfı)", "—", f("A0", "iou_ort", 4), f("A6S", "iou_ort", 4)],
        ["IoU (makalede bildirilen, tanımı belirsiz)", f"{MAKALE['iou']:.4f}", "—", "—"],
        ["mIoU (arka plan dahil)", "—", f("A0", "miou_arka_dahil", 4), f("A6S", "miou_arka_dahil", 4)],
        ["Piksel doğruluğu", f"{MAKALE['piksel']:.5f}", f("A0", "piksel_dogrulugu", 5), f("A6S", "piksel_dogrulugu", 5)],
        ["HD95 medyan (piksel)", "—", f("A0", "hd95_medyan", 1), f("A6S", "hd95_medyan", 1)],
        ["Görüntü düzeyi duyarlılık", "—", f("A0", "goruntu_duyarlilik_maks"), f("A6S", "goruntu_duyarlilik_maks")],
        ["Görüntü düzeyi özgüllük", "—", f("A0", "ozgulluk_maks"), f("A6S", "ozgulluk_maks")],
        ["Görüntü düzeyi AUC", f"{MAKALE['auc']:.4f}**", f("A0", "auc_maks"), f("A6S", "auc_maks")],
        ["Parametre sayısı", f"{MAKALE['param']:,}", f"{int(o['A0']['parametre']):,}", f"{int(o['A6S']['parametre']):,}"],
        ["İşlem yükü", f"{MAKALE['gflops']:.2f} GFLOPs***", f"{float(o['A0']['gflops']):.2f} GMAC",
         f"{float(o['A6S']['gflops']):.2f} GMAC"],
    ], "Temel makale (Turk vd., 2024; DeepLabV3+MobileNetV3) ile tekrarımız ve geliştirilmiş yöntemin karşılaştırılması. "
       "Bizim değerlerimiz 63 resmi test görüntüsünde aynı tanımlarla hesaplanmıştır. "
       "* Makalede doğrulama mı test mi olduğu belirtilmemiştir. ** Makalede AUC'nin hangi düzeyde hesaplandığı "
       "belirtilmemiştir. *** Girdi boyutu ve sayım yöntemi belirtilmemiştir; bizim değerlerimiz 512×512 girdide "
       "çarp-topla (MAC) sayısıdır.", "tab:karsilastirma", "lccc", genis=True)

    # Tablo 3: ablasyon
    sira = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A0S", "A5S", "A6S"]
    kc = {"deeplabv3": "DeepLabV3", "v3plus": "V3+ tarzı", "fuzyon": "Çok ölçekli füzyon"}
    satir = []
    for k in sira:
        c = KONFIG[k]
        cozucu = kc["deeplabv3"] if c["tur"] == "deeplabv3" else kc[c["kod_cozucu"]]
        e = lambda a: "✓" if c.get(a) else "–"  # noqa: E731
        satir.append([k, cozucu, e("dikkat"), e("derin"), "BCE" if c["kayip"] == "bce" else "Focal+Dice", e("saglam"),
                      f"{float(o[k]['dice_ort']):.3f} ± {float(o[k]['dice_std']):.3f}", f(k, "iou_ort"),
                      f(k, "hd95_medyan", 1), "—" if k == "A0" else p_yaz(ist[k]["p_holm"])])
    yaz("tablo_ablasyon", ["Konf.", "Kod çözücü", "Dikkat", "Derin den.", "Kayıp", "Kırıksız eğt.",
                           "Dice (ort ± ss)", "IoU", "HD95 (px)", "p (Holm)"], satir,
        "Ablasyon çalışması: 63 test görüntüsünde segmentasyon sonuçları. p değerleri, görüntü başına Dice üzerinde "
        "A0'a karşı iki yönlü Wilcoxon işaretli sıra testi ve Holm düzeltmesiyle elde edilmiştir. "
        "HD95, boş tahmin içermeyen görüntülerin medyanıdır.", "tab:ablasyon", "llcccccccc")

    # Tablo 4: görüntü düzeyi karar
    yaz("tablo_goruntu_duzeyi", ["Konf.", "Eşik (en yüksek olasılık)", "Duyarlılık", "Özgüllük", "AUC",
                                 "AUC (alan skoru)"],
        [[k, f(k, "maks_esigi", 4), f(k, "goruntu_duyarlilik_maks"), f(k, "ozgulluk_maks"), f(k, "auc_maks"),
          f(k, "auc_alan")] for k in sira],
        f"Görüntü düzeyi kırık var/yok kararı: {len(b['test'])} kırıklı ve {len(b['saglam_test'])} kırıksız test "
        "görüntüsü. Karar skoru, tahmin edilen en yüksek piksel olasılığıdır; eşik yalnızca doğrulama kırıklı ve "
        f"{len(b['saglam_esik'])} eşik kırıksız görüntüsünde Youden indeksiyle seçilmiştir.", "tab:goruntu")

    # Tablo 5: verimlilik
    yaz("tablo_verimlilik", ["Konf.", "Parametre", "GMAC", "CPU (ms)", "GPU (ms)"],
        [[k, f"{int(o[k]['parametre']):,}", f(k, "gflops", 2), f(k, "ms_cpu", 1), f(k, "ms_gpu", 1)] for k in sira[:8]],
        "Hesaplama maliyeti (tek 512×512 görüntü, yığın boyutu 1). CPU: Intel i9-13900HX; GPU: RTX 4060 Dizüstü. "
        "Süreler 5 ölçümün medyanıdır; dizüstü GPU sürelerinde aynı mimariler arasında bile yaklaşık 3 ms "
        "dalgalanma gözlenmiştir, bu nedenle CPU süreleri karşılaştırma için daha güvenilirdir. "
        "S konfigürasyonları aynı mimariyi kullandığı için ayrıca listelenmemiştir.", "tab:verimlilik")

    # Tablo 6: istatistik
    yaz("tablo_istatistik", ["Konf.", "ΔDice", "p", "r", "p (Holm)"],
        [[k, f"{float(ist[k]['ort_dice_farki_A0a_gore']):+.3f}", p_yaz(ist[k]["p"]),
          f"{float(ist[k]['etki_buyuklugu_r']):.2f}", p_yaz(ist[k]["p_holm"])] for k in sira[1:]],
        "A0'a karşı eşleştirilmiş Wilcoxon işaretli sıra testleri (n=63 görüntü). ΔDice: A0'a göre ortalama Dice farkı; pozitif fark, konfigürasyonun "
        "A0'dan daha yüksek Dice elde ettiğini gösterir. r: etki büyüklüğü (Z/√n).", "tab:istatistik")


if __name__ == "__main__":
    main()
