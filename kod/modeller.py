"""Temel yöntem (DeepLabV3) ve AMS-FracNet ile ablasyon konfigürasyonları.

A0  DeepLabV3 (Turk vd., 2024 tekrarı)                       BCE
A1  DeepLabV3+ (1/4 kod çözücü)                               BCE
A2  Çok ölçekli füzyon kod çözücü                             BCE
A3  Füzyon + dikkat (CBAM + dikkat kapıları)                  BCE
A4  Füzyon + dikkat                                           Focal + Dice
A5  Füzyon + dikkat + derin denetim  (tam AMS-FracNet)         Focal + Dice
A6  Füzyon + derin denetim (dikkat yok)                       Focal + Dice
A7  DeepLabV3+ (1/4) + dikkat + derin denetim (füzyon yok)    Focal + Dice
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
from torchvision.models.segmentation.deeplabv3 import ASPP

KONFIG = {
    "A0": dict(tur="deeplabv3", kayip="bce"),
    "A1": dict(tur="ams", kod_cozucu="v3plus", dikkat=False, derin=False, kayip="bce"),
    "A2": dict(tur="ams", kod_cozucu="fuzyon", dikkat=False, derin=False, kayip="bce"),
    "A3": dict(tur="ams", kod_cozucu="fuzyon", dikkat=True, derin=False, kayip="bce"),
    "A4": dict(tur="ams", kod_cozucu="fuzyon", dikkat=True, derin=False, kayip="focal_dice"),
    "A5": dict(tur="ams", kod_cozucu="fuzyon", dikkat=True, derin=True, kayip="focal_dice"),
    "A6": dict(tur="ams", kod_cozucu="fuzyon", dikkat=False, derin=True, kayip="focal_dice"),
    "A7": dict(tur="ams", kod_cozucu="v3plus", dikkat=True, derin=True, kayip="focal_dice"),
}
# "S" sonekli konfigürasyonlar: aynı model, eğitime boş maskeli kırıksız görüntüler de eklenir
for _k in ("A0", "A5", "A6"):
    KONFIG[_k + "S"] = dict(KONFIG[_k], saglam=True)


def cbr(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class CBAM(nn.Module):
    """Kanal ve uzamsal dikkat (Woo vd., 2018)."""

    def __init__(self, c, r=16, k=7):
        super().__init__()
        self.mlp = nn.Sequential(nn.Conv2d(c, c // r, 1, bias=False), nn.ReLU(inplace=True),
                                 nn.Conv2d(c // r, c, 1, bias=False))
        self.uzamsal = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)
        self.harita = None

    def forward(self, x):
        x = x * torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))
        s = torch.sigmoid(self.uzamsal(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))
        self.harita = s.detach()
        return x * s


class DikkatKapisi(nn.Module):
    """Atlama bağlantısı dikkat kapısı (Oktay vd., 2018): a = sigma(psi(ReLU(Wx x + Wg g)))."""

    def __init__(self, x_c, g_c, ara):
        super().__init__()
        self.wx = nn.Sequential(nn.Conv2d(x_c, ara, 1, bias=False), nn.BatchNorm2d(ara))
        self.wg = nn.Sequential(nn.Conv2d(g_c, ara, 1, bias=False), nn.BatchNorm2d(ara))
        self.psi = nn.Sequential(nn.Conv2d(ara, 1, 1), nn.BatchNorm2d(1))
        self.harita = None

    def forward(self, x, g):
        g = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False)
        a = torch.sigmoid(self.psi(F.relu(self.wx(x) + self.wg(g))))
        self.harita = a.detach()
        return x * a


class Kodlayici(nn.Module):
    """ImageNet ön eğitimli MobileNetV3-Large; 1/4, 1/8 ve 1/16 çözünürlükteki öznitelikleri verir."""

    def __init__(self):
        super().__init__()
        self.ozellik = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V1, dilated=True).features
        self.ozellik.eval()
        son, kanal = {}, {}
        with torch.no_grad():
            x = torch.zeros(1, 3, 64, 64)
            for i, m in enumerate(self.ozellik):
                x = m(x)
                adim = 64 // x.shape[-1]
                son[adim], kanal[adim] = i, x.shape[1]
        self.ozellik.train()
        self.indeks = {son[a]: a for a in (4, 8, 16)}
        self.kanal = {a: kanal[a] for a in (4, 8, 16)}

    def forward(self, x):
        cikis = {}
        for i, m in enumerate(self.ozellik):
            x = m(x)
            if i in self.indeks:
                cikis[self.indeks[i]] = x
        return cikis


class AMSFracNet(nn.Module):
    def __init__(self, kod_cozucu="fuzyon", dikkat=True, derin=True):
        super().__init__()
        self.kod_cozucu, self.dikkat, self.derin = kod_cozucu, dikkat, derin
        self.enc = Kodlayici()
        c4, c8, c16 = self.enc.kanal[4], self.enc.kanal[8], self.enc.kanal[16]
        self.aspp = ASPP(c16, [6, 12, 18], 256)
        self.cbam = CBAM(256) if dikkat else None
        if kod_cozucu == "v3plus":
            self.alt4 = cbr(c4, 48, 1)
            self.ag4 = DikkatKapisi(48, 256, 32) if dikkat else None
            self.birles = nn.Sequential(cbr(256 + 48, 256), cbr(256, 256))
            self.bas = nn.Conv2d(256, 1, 1)
        else:
            self.alt8 = cbr(c8, 64, 1)
            self.ag8 = DikkatKapisi(64, 256, 32) if dikkat else None
            self.d8 = nn.Sequential(cbr(256 + 64, 128), cbr(128, 128))
            self.alt4 = cbr(c4, 48, 1)
            self.ag4 = DikkatKapisi(48, 128, 24) if dikkat else None
            self.d4 = nn.Sequential(cbr(128 + 48, 96), cbr(96, 96))
            self.p16, self.p8 = cbr(256, 96, 1), cbr(128, 96, 1)
            self.agirlik = nn.Sequential(nn.Linear(96 * 3, 32), nn.ReLU(inplace=True), nn.Linear(32, 3))
            self.incelt = cbr(96, 96)
            self.bas = nn.Conv2d(96, 1, 1)
            self.olcek_agirliklari = None
        if derin:
            self.yrd16 = nn.Conv2d(256, 1, 1)
            self.yrd8 = nn.Conv2d(128, 1, 1) if kod_cozucu == "fuzyon" else None

    def forward(self, x):
        H, W = x.shape[-2:]
        f = self.enc(x)
        d16 = self.aspp(f[16])
        if self.cbam is not None:
            d16 = self.cbam(d16)
        yrd = []
        if self.kod_cozucu == "v3plus":
            s4 = self.alt4(f[4])
            if self.ag4 is not None:
                s4 = self.ag4(s4, d16)
            y = F.interpolate(d16, size=s4.shape[-2:], mode="bilinear", align_corners=False)
            out = self.bas(self.birles(torch.cat([y, s4], 1)))
        else:
            s8 = self.alt8(f[8])
            if self.ag8 is not None:
                s8 = self.ag8(s8, d16)
            d8 = self.d8(torch.cat([F.interpolate(d16, size=s8.shape[-2:], mode="bilinear", align_corners=False), s8], 1))
            s4 = self.alt4(f[4])
            if self.ag4 is not None:
                s4 = self.ag4(s4, d8)
            d4 = self.d4(torch.cat([F.interpolate(d8, size=s4.shape[-2:], mode="bilinear", align_corners=False), s4], 1))
            boyut = d4.shape[-2:]
            p = [F.interpolate(self.p16(d16), size=boyut, mode="bilinear", align_corners=False),
                 F.interpolate(self.p8(d8), size=boyut, mode="bilinear", align_corners=False), d4]
            ozet = torch.cat([F.adaptive_avg_pool2d(t, 1).flatten(1) for t in p], 1)
            w = torch.softmax(self.agirlik(ozet), 1)
            self.olcek_agirliklari = w.detach()
            birlesik = sum(w[:, i, None, None, None] * p[i] for i in range(3))
            out = self.bas(self.incelt(birlesik))
            if self.derin and self.yrd8 is not None:
                yrd.append((0.4, F.interpolate(self.yrd8(d8), size=(H, W), mode="bilinear", align_corners=False)))
        if self.derin:
            yrd.append((0.2, F.interpolate(self.yrd16(d16), size=(H, W), mode="bilinear", align_corners=False)))
        return {"out": F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False), "yrd": yrd}


class DeepLabV3Temel(nn.Module):
    """Temel makaledeki yöntem: torchvision DeepLabV3 + MobileNetV3-Large (ImageNet ön eğitimli omurga)."""

    def __init__(self):
        super().__init__()
        self.m = deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V1,
                                              num_classes=1, aux_loss=False)

    def forward(self, x):
        return {"out": self.m(x)["out"], "yrd": []}


def model_olustur(ad):
    k = KONFIG[ad]
    if k["tur"] == "deeplabv3":
        return DeepLabV3Temel()
    return AMSFracNet(k["kod_cozucu"], k["dikkat"], k["derin"])


def focal(logit, hedef, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logit, hedef, reduction="none")
    p = torch.sigmoid(logit)
    pt = p * hedef + (1 - p) * (1 - hedef)
    return ((1 - pt) ** gamma * bce).mean()


def dice_kaybi(logit, hedef, eps=1.0):
    """Görüntü başına Dice kaybı; yalnızca kırık içeren görüntülerde hesaplanır.

    Boş maskeli (kırıksız) görüntülerde Dice terimi her pozitif pikseli aşırı cezalandırıp modeli
    hiç kırık tahmin etmemeye itiyor; bu görüntüler yalnızca Focal terimiyle öğrenilir.
    Yalnızca kırıklı görüntülerle eğitilen A1-A7 için sonuç değişmez.
    """
    p = torch.sigmoid(logit)
    dolu = hedef.sum((1, 2, 3)) > 0
    if not dolu.any():
        return logit.sum() * 0
    p, hedef = p[dolu], hedef[dolu]
    kesisim = (p * hedef).sum((1, 2, 3))
    return 1 - ((2 * kesisim + eps) / (p.sum((1, 2, 3)) + hedef.sum((1, 2, 3)) + eps)).mean()


def kayip(ad, cikis, hedef, lam=0.5, gamma=2.0):
    def tek(logit):
        if KONFIG[ad]["kayip"] == "bce":
            return F.binary_cross_entropy_with_logits(logit, hedef)
        return lam * focal(logit, hedef, gamma) + (1 - lam) * dice_kaybi(logit, hedef)

    toplam = tek(cikis["out"])
    for w, logit in cikis["yrd"]:
        toplam = toplam + w * tek(logit)
    return toplam
