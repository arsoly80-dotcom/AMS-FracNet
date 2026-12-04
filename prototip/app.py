"""AMS-FracNet prototipi: röntgen görüntüsünde kırık bölgesini işaretler.

Model: A6S (çok ölçekli füzyon kod çözücü + derin denetim, Focal+Dice kaybı, kırıksız görüntülerle eğitim).
Karar kuralı: en yüksek piksel olasılığı, doğrulama verisinde seçilen eşiği aşarsa "Kırık bulundu".

Kullanım (prototip klasöründe):  ..\\kod\\.venv\\Scripts\\python.exe app.py
Tarayıcıda http://127.0.0.1:7860 adresi açılır. İnternet bağlantısı gerekmez.
"""
import json
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageOps

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK.parent / "kod"))
from modeller import model_olustur  # noqa: E402
from veri import tensor_yap  # noqa: E402

KONFIG = "A6S"
BOYUT = 512
cihaz = "cuda" if torch.cuda.is_available() else "cpu"

ck = torch.load(KOK.parent / "model" / f"{KONFIG}_en_iyi.pt", map_location="cpu", weights_only=False)
model = model_olustur(KONFIG)
model.load_state_dict(ck["model"])
model.to(cihaz).eval()
ESIK = json.load(open(KOK.parent / "sonuclar" / "esikler.json"))[KONFIG]["maks_olasilik"]


@torch.no_grad()
def analiz_et(goruntu):
    if goruntu is None:
        return None, "Lütfen bir röntgen görüntüsü yükleyin."
    gri = goruntu.convert("L")
    w, h = gri.size
    # Eğitimdeki gibi: en-boy oranı korunarak 512x512'ye dolgulu yeniden boyutlandırma
    kutulu = ImageOps.pad(gri, (BOYUT, BOYUT), method=Image.BICUBIC, color=0)
    x = tensor_yap(np.array(kutulu))[None].to(cihaz)
    with torch.autocast("cuda", enabled=cihaz == "cuda"):
        c = model(x)
    olasilik = torch.sigmoid(c["out"].float())[0, 0].cpu().numpy()

    # Olasılık haritasını dolgudan arındırıp özgün görüntü boyutuna geri getir
    iw, ih = ImageOps.contain(gri, (BOYUT, BOYUT)).size
    ox, oy = round((BOYUT - iw) * 0.5), round((BOYUT - ih) * 0.5)
    harita = Image.fromarray(olasilik[oy:oy + ih, ox:ox + iw].astype(np.float32), mode="F").resize((w, h), Image.BILINEAR)
    maske = np.array(harita) > 0.5

    maks = float(olasilik.max())
    kirik = maks > ESIK
    renkli = np.array(gri.convert("RGB")).astype(np.float32)
    if kirik:
        kirmizi = np.array([255, 0, 0], dtype=np.float32)
        renkli[maske] = 0.55 * renkli[maske] + 0.45 * kirmizi
    sonuc = Image.fromarray(renkli.clip(0, 255).astype(np.uint8))

    if kirik:
        metin = (f"## 🔴 Kırık bulundu\nİşaretlenen bölge: görüntünün %{100 * maske.mean():.2f}'i  \n"
                 f"Modelin en yüksek olasılığı: {maks:.3f} (karar eşiği {ESIK:.3f})")
    else:
        metin = (f"## 🟢 Kırık bulunamadı\nModelin en yüksek olasılığı: {maks:.3f} (karar eşiği {ESIK:.3f})")
    metin += "\n\n⚠️ *Bu prototip bir ders projesidir; klinik tanı amaçlı değildir.*"
    return sonuc, metin


ornekler = sorted(str(p) for p in (KOK / "ornekler").glob("*.jpg"))

with gr.Blocks(title="AMS-FracNet") as demo:
    gr.Markdown("# AMS-FracNet: Röntgen Görüntülerinde Kırık Segmentasyonu\n"
                "Bir röntgen görüntüsü yükleyin ve **Analiz et** düğmesine basın. "
                "Model kırık olduğunu düşündüğü bölgeyi kırmızı ile işaretler.")
    with gr.Row():
        giris = gr.Image(type="pil", label="Röntgen görüntüsü")
        cikis = gr.Image(type="pil", label="Sonuç")
    dugme = gr.Button("Analiz et", variant="primary")
    yazi = gr.Markdown()
    dugme.click(analiz_et, inputs=giris, outputs=[cikis, yazi])
    if ornekler:
        gr.Examples(ornekler, inputs=giris, label="Örnek görüntüler (FracAtlas test kümesi)")
    gr.Markdown(f"Model: {KONFIG} · Cihaz: {cihaz.upper()} · Test kümesinde: kırıklı görüntülerin ~%75'i bulunuyor, "
                "kırıksız görüntülerin ~%77'si doğru sınıflanıyor.")

if __name__ == "__main__":
    demo.launch(inbrowser=True)
