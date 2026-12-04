"""Veri kümesi ve veri artırma."""
import json
from pathlib import Path

import albumentations as A
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

ORT = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def artirma():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-15, 15), p=0.7),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
    ])


def tensor_yap(gri):
    """Gri (H,W) uint8 -> ImageNet ile normalize edilmiş (3,H,W) float tensör."""
    x = gri.astype(np.float32) / 255.0
    x = (np.repeat(x[..., None], 3, axis=2) - ORT) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class KirikVeri(Dataset):
    def __init__(self, kok, adlar, egitim=False, saglam=False):
        self.kok, self.adlar, self.saglam = Path(kok), list(adlar), saglam
        self.aug = artirma() if egitim else None

    def __len__(self):
        return len(self.adlar)

    def __getitem__(self, i):
        ad = self.adlar[i]
        klasor = "saglam" if self.saglam else "goruntu"
        g = np.array(Image.open(self.kok / klasor / f"{ad}.png").convert("L"))
        m = np.zeros_like(g) if self.saglam else np.array(Image.open(self.kok / "maske" / f"{ad}.png"))
        if self.aug is not None:
            r = self.aug(image=g, mask=m)
            g, m = r["image"], r["mask"]
        return tensor_yap(g), torch.from_numpy((m > 127).astype(np.float32))[None], ad


def bolme(kok):
    return json.load(open(Path(kok) / "bolme.json"))
