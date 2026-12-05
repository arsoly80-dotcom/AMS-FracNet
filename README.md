# AMS-FracNet: Röntgen Görüntülerinde Kırık Segmentasyonu

Sakarya Uygulamalı Bilimler Üniversitesi, Bilgisayar Mühendisliği. **Görüntü İşleme** dersi projesi (Ödev 2 + Makale).

**Ekip:** Aryan Soleimani, Sarina Varesikhanghah, Beyza Küçükyılmaz, Eyüp Yavuz
**Ders sorumlusu:** Dr. Öğr. Üyesi Emin Güney

Bu depo, FracAtlas veri kümesinde kemik kırığı segmentasyonu için:
- temel makalenin (Turk vd., 2024; DeepLabV3 + MobileNetV3) **yeniden uygulanmasını**,
- önerdiğimiz **AMS-FracNet** modelini ve 11 konfigürasyonluk **ablasyon çalışmasını**,
- tarayıcıda çalışan bir **prototipi** (Gradio)

içerir.

> ⚠️ Bu çalışma bir ders projesidir. **Klinik tanı amaçlı kullanılamaz.**

## Sonuçlar (63 resmi test görüntüsü)

| Ölçüt | Temel makale (bildirilen) | Tekrarımız (A0) | AMS-FracNet (A6S) |
|---|---|---|---|
| Dice (kırık sınıfı) | 0.8492* | 0.4166 | **0.4832** |
| IoU (kırık sınıfı) | — | 0.3064 | **0.3689** |
| Piksel doğruluğu | 0.99607 | 0.99738 | **0.99750** |
| Görüntü düzeyi AUC (63 kırıklı / 500 sağlam) | — | 0.740 | **0.833** |
| Parametre | 11,024,188 | 11,020,337 | 11,315,894 |

\* Makalede IoU (0.9386) Dice'tan büyük bildirilmiştir. Tek sınıfta IoU ≤ Dice olduğundan, iki ölçüt farklı tanımlarla hesaplanmış olmalıdır. Bu nedenle karşılaştırmalar aynı koşullarda yeniden uygulanan A0 üzerinden yapılmıştır.

A6S, A0'a göre istatistiksel olarak anlamlı biçimde daha iyidir (Wilcoxon, Holm düzeltmeli p = 0.003). Tüm tablolar `sonuclar/tablolar/`, şekiller `sonuclar/sekiller/` klasöründedir.

![Örnek tahminler](sonuclar/sekiller/sekil_ornek_tahminler.png)

## Yöntem kısaca

- **Kodlayıcı:** MobileNetV3-Large (ImageNet ön eğitimli).
- **Çok ölçekli füzyon kod çözücü:** ASPP (6/12/18) ile 1/16, 1/8 ve 1/4 ölçeklerinin softmax ağırlıklarla birleştirilmesi.
- **Derin denetim:** 1/8 ve 1/16 çıkışlarına yardımcı kayıp.
- **Focal + Dice kaybı.** Dice terimi yalnızca kırık içeren görüntülerde hesaplanır.
- **Kırıksız görüntülerle eğitim (S):** yanlış alarmları azaltmak için.
- **Dikkat modülleri** (CBAM ve dikkat kapıları) ablasyonda test edildi; katkı sağlamadığı için nihai modelde (A6S) yoktur.

| Konf. | Açıklama |
|---|---|
| A0 | DeepLabV3 + MobileNetV3, BCE (temel makalenin tekrarı) |
| A1 | DeepLabV3+ tarzı kod çözücü, BCE |
| A2 | Çok ölçekli füzyon, BCE |
| A3 | A2 + dikkat |
| A4 | A3 + Focal/Dice |
| A5 | A4 + derin denetim (önerideki tam model) |
| A6 | A5'ten dikkat çıkarılmış |
| A7 | DeepLabV3+ tarzı + dikkat + derin denetim |
| A0S / A5S / A6S | Kırıksız görüntüler eklenerek eğitilmiş sürümler; **A6S nihai model** |

## Kurulum

Python 3.13 ile test edilmiştir.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

CPU kullanılacaksa sondaki adresi `https://download.pytorch.org/whl/cpu` ile değiştirin.

## Prototipi çalıştırma (eğitim gerekmez)

1. Eğitilmiş model ağırlığını indirin: [Releases](../../releases) sayfasından `A6S_en_iyi.pt` dosyasını alın ve `model/` klasörüne koyun.
2. Prototipi başlatın:
   ```
   cd prototip
   python app.py
   ```
   Windows'ta `baslat.bat` dosyasına çift tıklamak da yeterlidir (sanal ortam `kod/.venv` içinde kuruluysa).
3. Tarayıcıda açılan sayfada bir röntgen görüntüsü yükleyin ve **Analiz et** düğmesine basın. Model kırık bölgesini kırmızı ile işaretler ve "Kırık bulundu" ya da "Kırık bulunamadı" yazar.

## Deneyleri yeniden üretme

1. FracAtlas veri kümesini indirin: https://doi.org/10.6084/m9.figshare.22363012 (`FracAtlas.zip`).
2. Veriyi hazırlayın:
   ```
   cd kod
   python veri_hazirla.py <FracAtlas.zip yolu> veri
   python saglam_ekle.py <FracAtlas.zip yolu> veri
   ```
3. Modelleri eğitin ve değerlendirin. RTX 4060 dizüstü GPU'da toplam süre yaklaşık 3 saattir:
   ```
   powershell -ExecutionPolicy Bypass -File tum_deneyler.ps1 A0 A1 A2 A3 A4 A5 A6 A7 A0S A5S A6S
   ```
4. Şekilleri ve tabloları üretin:
   ```
   python sekiller.py
   python mimari_sekli.py
   python tablolar.py
   python ingilizce_uret.py
   ```
   Son komut, İngilizce makale için aynı şekil ve tabloları `sonuclar/sekiller_en` ve `sonuclar/tablolar_en` klasörlerine üretir.

Kullandığımız veri bölmesi `kod/veri/bolme.json` dosyasındadır. Eğitim günlükleri `model/*_log.csv` dosyalarındadır.

## Dosyalar

| Dosya | Görevi |
|---|---|
| `kod/veri_hazirla.py`, `kod/saglam_ekle.py` | FracAtlas'tan maske üretimi ve veri bölmesi |
| `kod/veri.py` | Veri yükleme ve veri artırma |
| `kod/modeller.py` | A0 ve AMS-FracNet varyantları, kayıp fonksiyonları |
| `kod/egit.py` | Eğitim |
| `kod/degerlendir.py` | Test ölçütleri, eşik seçimi, Wilcoxon testleri, hız ölçümü |
| `kod/sekiller.py`, `kod/tablolar.py` | Makale şekilleri ve tabloları |
| `kod/mimari_sekli.py` | Mimari şeması (A0 ve AMS-FracNet) |
| `kod/ingilizce_uret.py` | İngilizce makale için şekil ve tablolar |
| `prototip/app.py` | Gradio prototipi |

## Kaynaklar

- S. Turk, et al. (2024). *Engineering Science and Technology, an International Journal*, 59, 101883. https://doi.org/10.1016/j.jestch.2024.101883
- I. Abedeen, et al. (2023). FracAtlas: A Dataset for Fracture Classification, Localization and Segmentation of Musculoskeletal Radiographs. *Scientific Data*, 10. https://doi.org/10.1038/s41597-023-02432-4

`prototip/ornekler/` klasöründeki örnek görüntüler FracAtlas veri kümesinden alınmıştır (CC BY 4.0).

## Yapay zekâ kullanımı beyanı

Kodun yazımında ve deneylerin düzenlenmesinde yapay zekâ destekli bir kodlama asistanından (Claude) yararlanılmıştır. Tüm sonuçlar bu depodaki kodla, ekibin bilgisayarında üretilmiştir.
