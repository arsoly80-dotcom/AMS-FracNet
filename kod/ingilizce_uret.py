"""İngilizce makale için şekil ve tabloları üretir.

sekiller.py, mimari_sekli.py ve tablolar.py kodunu aynen kullanır; yalnızca etiket metinlerini çevirir ve
çıktıları ../sonuclar/sekiller_en ile ../sonuclar/tablolar_en klasörlerine yazar. Sayılar aynı dosyalardan okunur.
Kullanım:  python ingilizce_uret.py
"""
import sys
import types
from pathlib import Path

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))

SEKIL = [
    ('"A0 (DeepLabV3, makale tekrarı)"', '"A0 (DeepLabV3, baseline reproduction)"'),
    ('"A5 (tam AMS-FracNet)"', '"A5 (full AMS-FracNet)"'),
    ('"A6 (dikkatsiz)"', '"A6 (no attention)"'),
    ('"A6S (A6 + kırıksız görüntüler)"', '"A6S (A6 + non-fracture images)"'),
    ('"A0S (A0 + kırıksız görüntüler)"', '"A0S (A0 + non-fracture images)"'),
    ('"Epok"', '"Epoch"'),
    ('"Doğrulama Dice (kırıklı görüntüler)"', '"Validation Dice (fracture images)"'),
    ('"Yalnızca kırıklı görüntülerle eğitim"', '"Trained on fracture images only"'),
    ('"Kırıksız görüntüler eklenerek"', '"Non-fracture images added"'),
    ('"Test Dice (ortalama, %95 GA)"', '"Test Dice (mean, 95% CI)"'),
    ('"CPU çıkarım süresi (ms/görüntü, i9-13900HX, 512×512)"', '"CPU inference time (ms/image, i9-13900HX, 512×512)"'),
    ('"A1 ve A7: ~30 GMAC; A2–A6: ~16,7 GMAC; A0: 9,8 GMAC"', '"A1 and A7: ~30 GMAC; A2–A6: ~16.7 GMAC; A0: 9.8 GMAC"'),
    ('f"Küçük\\n', 'f"Small\\n'), ('f"Orta\\n', 'f"Medium\\n'), ('f"Büyük\\n', 'f"Large\\n'),
    ('"Kırık alanına göre"', '"By fracture area"'),
    ('"Test Dice (ortalama)"', '"Test Dice (mean)"'),
    ('f"El (n=', 'f"Hand (n='), ('f"Bacak (n=', 'f"Leg (n='),
    ('"Anatomik bölgeye göre"', '"By anatomical region"'),
    ('"A0 Dice (görüntü başına)"', '"A0 Dice (per image)"'),
    ('"A6S Dice (görüntü başına)"', '"A6S Dice (per image)"'),
    ('A6S daha iyi: ', 'A6S better: '), ('A0 daha iyi: ', 'A0 better: '), ('f"Eşit: ', 'f"Equal: '),
    ('"Yanlış alarm oranı (1 − özgüllük)"', '"False alarm rate (1 − specificity)"'),
    ('"Duyarlılık"', '"Sensitivity"'),
    ('"En yüksek olasılık skoru"', '"Maximum probability score"'),
    ('"● seçilen eşik (doğrulamada)"', '"● threshold chosen on validation"'),
    ('["Görüntü", "Referans maske", "A0 tahmini", "A6S tahmini"]', '["Image", "Reference mask", "A0 prediction", "A6S prediction"]'),
    ('"kırık" if', '"fracture" if'), ('else "kırık yok"', 'else "no fracture"'),
    ('("Kırıksız\\n" if s else "Kırıklı\\n")', '("Non-fracture\\n" if s else "Fracture\\n")'),
    ('"karar: "', '"decision: "'),
    ('("hand", "El"), ("leg", "Bacak"), ("hip", "Kalça"), ("shoulder", "Omuz")',
     '("hand", "Hand"), ("leg", "Leg"), ("hip", "Hip"), ("shoulder", "Shoulder")'),
    ('"Eğitim (574)"', '"Training (574)"'), ('"Doğrulama (82)"', '"Validation (82)"'),
    ('"Kırıklı görüntü sayısı"', '"Number of fracture images"'),
    ('"(a) Anatomik bölgeye göre"', '"(a) By anatomical region"'),
    ('"Kırık alanı (görüntünün %\'si, 512×512, log ölçek)"', '"Fracture area (% of image, 512×512, log scale)"'),
    ('"Görüntü sayısı"', '"Number of images"'),
    ('f"medyan %{', 'f"median {'), (':.2f}", fontsize=6.5', ':.2f}%", fontsize=6.5'),
    ('f"(b) Kırık alanı dağılımı (n=', 'f"(b) Fracture area distribution (n='),
    ('CIKTI = SONUC / "sekiller"', 'CIKTI = SONUC / "sekiller_en"'),
]

MIMARI = [
    ('"(a) Temel yöntem (A0): DeepLabV3 + MobileNetV3-Large (Turk vd., 2024)"',
     '"(a) Baseline (A0): DeepLabV3 + MobileNetV3-Large (Turk et al., 2024)"'),
    ('"Röntgen\\n512×512"', '"X-ray\\n512×512"'),
    ('"MobileNetV3-Large\\n(çıkış adımı 16)"', '"MobileNetV3-Large\\n(output stride 16)"'),
    ('"1×1 evrişim\\n×16 yukarı örnekleme"', '"1×1 convolution\\n×16 upsampling"'),
    ('"Kırık maskesi"', '"Fracture mask"'),
    ('"Kayıp: BCE\\nyalnızca kırıklı\\ngörüntüler"', '"Loss: BCE\\nfracture images\\nonly"'),
    ('"(b) Önerilen yöntem: AMS-FracNet (nihai model A6S)"', '"(b) Proposed method: AMS-FracNet (final model A6S)"'),
    ('"Kodlayıcı: MobileNetV3-Large (ImageNet)"', '"Encoder: MobileNetV3-Large (ImageNet)"'),
    ('"1/4 ölçek (24 k.)\\n→ 1×1: 48 k."', '"1/4 scale (24 ch.)\\n→ 1×1: 48 ch."'),
    ('"1/8 ölçek (40 k.)\\n→ 1×1: 64 k."', '"1/8 scale (40 ch.)\\n→ 1×1: 64 ch."'),
    ('"1/16 ölçek\\n(960 kanal)"', '"1/16 scale\\n(960 channels)"'),
    ('"Dikkat kapısı\\n(ablasyonda)"', '"Attention gate\\n(ablation only)"'),
    ('"ASPP\\n(r = 6, 12, 18)\\n256 kanal"', '"ASPP\\n(r = 6, 12, 18)\\n256 channels"'),
    ('"CBAM\\n(ablasyonda)"', '"CBAM\\n(ablation only)"'),
    ('"D4: ×2 yukarı örnekleme\\n+ birleştirme, 2× 3×3 evr.\\n→ 96 kanal"', '"D4: ×2 upsampling\\n+ concat, 2× 3×3 conv.\\n→ 96 channels"'),
    ('"D8: ×2 yukarı örnekleme\\n+ birleştirme, 2× 3×3 evr.\\n→ 128 kanal"', '"D8: ×2 upsampling\\n+ concat, 2× 3×3 conv.\\n→ 128 channels"'),
    ('"Çok ölçekli füzyon\\nP16, P8, D4 → 1/4 ölçek\\n(1×1 → 96 k.)\\n"', '"Multi-scale fusion\\nP16, P8, D4 → 1/4 scale\\n(1×1 → 96 ch.)\\n"'),
    ('"GAP + MLP → softmax\\nağırlıklar w16, w8, w4\\nağırlıklı toplam"', '"GAP + MLP → softmax\\nweights w16, w8, w4\\nweighted sum"'),
    ('"3×3 evr. + 1×1 → logit\\n×4 yukarı örnekleme"', '"3×3 conv. + 1×1 → logit\\n×4 upsampling"'),
    ('"Kırık maskesi\\n(512×512)"', '"Fracture mask\\n(512×512)"'),
    ('"Yardımcı çıkış 1/8\\n(kayıp ağırlığı 0,4)"', '"Auxiliary output 1/8\\n(loss weight 0.4)"'),
    ('"Yardımcı çıkış 1/16\\n(kayıp ağırlığı 0,2)"', '"Auxiliary output 1/16\\n(loss weight 0.2)"'),
    ('"Eğitim kaybı:\\n0,5·Focal (γ = 2)\\n+ 0,5·Dice\\n\\nana çıkış +\\nderin denetim\\n\\n"',
     '"Training loss:\\n0.5·Focal (γ = 2)\\n+ 0.5·Dice\\n\\nmain output +\\ndeep supervision\\n\\n"'),
    ('"Dice terimi\\nyalnızca kırık\\niçeren görüntülerde\\n\\nEğitim verisi:\\n574 kırıklı +\\n574 kırıksız\\n(boş maske)"',
     '"Dice term only\\non images that\\ncontain a fracture\\n\\nTraining data:\\n574 fracture +\\n574 non-fracture\\n(empty mask)"'),
    ('"Temel yöntemden / kodlayıcıdan devralınan"', '"Inherited from the baseline / encoder"'),
    ('"Bu çalışmada eklenen"', '"Added in this work"'),
    ('"Ablasyonda denenen, nihai modelde (A6S) bulunmayan"', '"Tested in the ablation, not in the final model (A6S)"'),
    ('CIKTI = Path(__file__).resolve().parent.parent / "sonuclar" / "sekiller"',
     'CIKTI = Path(__file__).resolve().parent.parent / "sonuclar" / "sekiller_en"'),
]

TABLO = [
    ('CIKTI = SONUC / "tablolar"', 'CIKTI = SONUC / "tablolar_en"'),
    ('["Küme", "Kırıklı (maskeli)", "Kırıksız", "Kullanım"]', '["Subset", "Fracture (masked)", "Non-fracture", "Use"]'),
    ('["Eğitim", len(b["egitim"])', '["Training", len(b["egitim"])'),
    ('"Model eğitimi (kırıksızlar yalnızca S konfigürasyonlarında)"', '"Model training (non-fracture images only in S configurations)"'),
    ('["Doğrulama", len(b["dogrulama"])', '["Validation", len(b["dogrulama"])'),
    ('"En iyi epok seçimi (kırıksızlar yalnızca S\'de)"', '"Best-epoch selection (non-fracture images only in S)"'),
    ('["Eşik seçimi", "(doğrulama kümesi)"', '["Threshold selection", "(validation set)"'),
    ('"Görüntü düzeyi karar eşiği (Youden)"', '"Image-level decision threshold (Youden)"'),
    ('"Yalnızca nihai değerlendirme"', '"Final evaluation only"'),
    ('"FracAtlas veri kümesinin bölümlenmesi. Kırıklı görüntüler için resmi bölme kullanılmıştır; "\n       "kırıksız görüntüler sabit tohumla rastgele ve birbiriyle örtüşmeyecek şekilde seçilmiştir."',
     '"Data split of FracAtlas. The official split was used for fracture images; "\n       "non-fracture images were sampled at random with a fixed seed into non-overlapping groups."'),
    ('["Ölçüt", "Makalenin sonucu", "Bizim tekrarladığımız sonuç (A0)",\n                                "Geliştirilmiş yöntemin sonucu (A6S)"]',
     '["Metric", "Result reported in the paper", "Our reproduction (A0)",\n                                "Improved method (A6S)"]'),
    ('"Dice (kırık sınıfı)"', '"Dice (fracture class)"'), ('"IoU (kırık sınıfı)"', '"IoU (fracture class)"'),
    ('"IoU (makalede bildirilen, tanımı belirsiz)"', '"IoU (as reported, definition unclear)"'),
    ('"mIoU (arka plan dahil)"', '"mIoU (incl. background)"'), ('"Piksel doğruluğu"', '"Pixel accuracy"'),
    ('"HD95 medyan (piksel)"', '"HD95 median (pixels)"'),
    ('"Görüntü düzeyi duyarlılık"', '"Image-level sensitivity"'), ('"Görüntü düzeyi özgüllük"', '"Image-level specificity"'),
    ('"Görüntü düzeyi AUC"', '"Image-level AUC"'), ('"Parametre sayısı"', '"Parameters"'), ('"İşlem yükü"', '"Compute"'),
    ('"Temel makale (Turk vd., 2024; DeepLabV3+MobileNetV3) ile tekrarımız ve geliştirilmiş yöntemin karşılaştırılması. "\n'
     '       "Bizim değerlerimiz 63 resmi test görüntüsünde aynı tanımlarla hesaplanmıştır. "\n'
     '       "* Makalede doğrulama mı test mi olduğu belirtilmemiştir. ** Makalede AUC\'nin hangi düzeyde hesaplandığı "\n'
     '       "belirtilmemiştir. *** Girdi boyutu ve sayım yöntemi belirtilmemiştir; bizim değerlerimiz 512×512 girdide "\n'
     '       "çarp-topla (MAC) sayısıdır."',
     '"Comparison of the baseline paper (Turk et al., 2024; DeepLabV3+MobileNetV3), our reproduction and the improved method. "\n'
     '       "Our values were computed on the 63 official test images with the same definitions. "\n'
     '       "* The paper does not state whether this is a validation or test value. ** The paper does not state at which "\n'
     '       "level AUC was computed. *** Input size and counting method are not stated; our values are multiply-accumulate "\n'
     '       "operations (MAC) for a 512×512 input."'),
    ('{"deeplabv3": "DeepLabV3", "v3plus": "V3+ tarzı", "fuzyon": "Çok ölçekli füzyon"}',
     '{"deeplabv3": "DeepLabV3", "v3plus": "V3+ style", "fuzyon": "Multi-scale fusion"}'),
    ('["Konf.", "Kod çözücü", "Dikkat", "Derin den.", "Kayıp", "Kırıksız eğt.",\n                           "Dice (ort ± ss)", "IoU", "HD95 (px)", "p (Holm)"]',
     '["Config.", "Decoder", "Attention", "Deep sup.", "Loss", "Non-fracture",\n                           "Dice (mean ± sd)", "IoU", "HD95 (px)", "p (Holm)"]'),
    ('"Ablasyon çalışması: 63 test görüntüsünde segmentasyon sonuçları. p değerleri, görüntü başına Dice üzerinde "\n'
     '        "A0\'a karşı iki yönlü Wilcoxon işaretli sıra testi ve Holm düzeltmesiyle elde edilmiştir. "\n'
     '        "HD95, boş tahmin içermeyen görüntülerin medyanıdır."',
     '"Ablation study: segmentation results on the 63 test images. p values come from two-sided Wilcoxon signed-rank "\n'
     '        "tests against A0 on per-image Dice, with Holm correction. "\n'
     '        "HD95 is the median over images with a non-empty prediction."'),
    ('["Konf.", "Eşik (en yüksek olasılık)", "Duyarlılık", "Özgüllük", "AUC",\n                                 "AUC (alan skoru)"]',
     '["Config.", "Threshold (max. probability)", "Sensitivity", "Specificity", "AUC",\n                                 "AUC (area score)"]'),
    ('f"Görüntü düzeyi kırık var/yok kararı: {len(b[\'test\'])} kırıklı ve {len(b[\'saglam_test\'])} kırıksız test "\n'
     '        "görüntüsü. Karar skoru, tahmin edilen en yüksek piksel olasılığıdır; eşik yalnızca doğrulama kırıklı ve "\n'
     '        f"{len(b[\'saglam_esik\'])} eşik kırıksız görüntüsünde Youden indeksiyle seçilmiştir."',
     'f"Image-level fracture/no-fracture decision: {len(b[\'test\'])} fracture and {len(b[\'saglam_test\'])} non-fracture test "\n'
     '        "images. The decision score is the maximum predicted pixel probability; the threshold was chosen with the "\n'
     '        f"Youden index using only the validation fracture images and {len(b[\'saglam_esik\'])} non-fracture threshold images."'),
    ('["Konf.", "Parametre", "GMAC", "CPU (ms)", "GPU (ms)"]', '["Config.", "Parameters", "GMAC", "CPU (ms)", "GPU (ms)"]'),
    ('"Hesaplama maliyeti (tek 512×512 görüntü, yığın boyutu 1). CPU: Intel i9-13900HX; GPU: RTX 4060 Dizüstü. "\n'
     '        "Süreler 5 ölçümün medyanıdır; dizüstü GPU sürelerinde aynı mimariler arasında bile yaklaşık 3 ms "\n'
     '        "dalgalanma gözlenmiştir, bu nedenle CPU süreleri karşılaştırma için daha güvenilirdir. "\n'
     '        "S konfigürasyonları aynı mimariyi kullandığı için ayrıca listelenmemiştir."',
     '"Computational cost (single 512×512 image, batch size 1). CPU: Intel i9-13900HX; GPU: RTX 4060 Laptop. "\n'
     '        "Times are the median of 5 measurements. Laptop GPU times varied by about 3 ms even between identical "\n'
     '        "architectures, so CPU times are more reliable for comparison. "\n'
     '        "S configurations share the same architecture and are not listed separately."'),
    ('["Konf.", "ΔDice", "p", "r", "p (Holm)"]', '["Config.", "ΔDice", "p", "r", "p (Holm)"]'),
    ('"A0\'a karşı eşleştirilmiş Wilcoxon işaretli sıra testleri (n=63 görüntü). ΔDice: A0\'a göre ortalama Dice farkı; pozitif fark, konfigürasyonun "\n'
     '        "A0\'dan daha yüksek Dice elde ettiğini gösterir. r: etki büyüklüğü (Z/√n)."',
     '"Paired Wilcoxon signed-rank tests against A0 (n=63 images). ΔDice: mean Dice difference to A0; a positive value means "\n'
     '        "the configuration scored higher than A0. r: effect size (Z/√n)."'),
]


def calistir(dosya, ceviriler, cagir):
    kaynak = (KOK / dosya).read_text(encoding="utf-8-sig")
    for eski, yeni in ceviriler:
        if eski not in kaynak:
            raise SystemExit(f"{dosya}: metin bulunamadı -> {eski[:70]}")
        kaynak = kaynak.replace(eski, yeni)
    mod = types.ModuleType(dosya[:-3] + "_en")
    mod.__file__ = str(KOK / dosya)
    exec(compile(kaynak, dosya, "exec"), mod.__dict__)
    cagir(mod)


def sekiller(m):
    m.CIKTI.mkdir(parents=True, exist_ok=True)
    m.main()


if __name__ == "__main__":
    calistir("mimari_sekli.py", MIMARI, lambda m: m.main())
    calistir("tablolar.py", TABLO, lambda m: m.main())
    calistir("sekiller.py", SEKIL, sekiller)
