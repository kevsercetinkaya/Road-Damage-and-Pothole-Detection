"""Kırpıntı veri kümesi: kutular.csv satırından görüntüyü ve maskeyi kırpar.

Eğitimde kutu rastgele kaydırılır/büyütülür (YOLO kutuları da tam oturmaz), doğrulama ve testte
uygulamadakiyle AYNI sabit pay kullanılır (cekirdek/segmentasyon.py -> payli_kutu).
"""
from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path

import numpy as np

from ortak import goruntu_oku, maske_oku, seg


@lru_cache(maxsize=64)
def _goruntu(yol: str) -> np.ndarray:
    return goruntu_oku(Path(yol))


@lru_cache(maxsize=64)
def _maske(yol: str, h: int, w: int) -> np.ndarray:
    return maske_oku(Path(yol), (h, w))


class KirpintiKumesi:
    def __init__(self, satirlar: list[dict], kaynak: Path, egitim: bool, boyut: int = seg.GIRIS_BOYUTU):
        self.satirlar, self.kaynak, self.egitim, self.boyut = satirlar, kaynak, egitim, boyut

    def __len__(self):
        return len(self.satirlar)

    def kirp(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """(kırpıntı RGB uint8, kırpıntı maske bool) — kendi boyutunda."""
        s = self.satirlar[i]
        im = _goruntu(str(self.kaynak / s["goruntu"]))
        h, w = im.shape[:2]
        mk = _maske(str(self.kaynak / s["maske"]), h, w)
        x1, y1, x2, y2 = (int(s[k]) for k in ("x1", "y1", "x2", "y2"))
        if self.egitim:  # YOLO kutusu gibi kusurlu kutu: kaydır + farklı pay
            r = random  # DataLoader her işçide `random`ı farklı ama tekrarlanabilir tohumla başlatır
            bw, bh = x2 - x1, y2 - y1
            dx, dy = r.uniform(-0.1, 0.1) * bw, r.uniform(-0.1, 0.1) * bh
            kutu = seg.payli_kutu((x1 + dx, y1 + dy, x2 + dx, y2 + dy), w, h, pay_orani=r.uniform(0.05, 0.30))
        else:
            kutu = seg.payli_kutu((x1, y1, x2, y2), w, h)
        a1, b1, a2, b2 = kutu
        return im[b1:b2, a1:a2], mk[b1:b2, a1:a2]

    def __getitem__(self, i: int):
        import torch
        from PIL import Image

        k, m = self.kirp(i)
        if self.egitim:
            r = random
            if r.random() < 0.5:
                k, m = k[:, ::-1], m[:, ::-1]
            if r.random() < 0.5:
                k, m = k[::-1], m[::-1]
            k = np.clip(k.astype(np.float32) * r.uniform(0.75, 1.25) + r.uniform(-25, 25), 0, 255).astype(np.uint8)
        x = seg.on_isle(np.ascontiguousarray(k), self.boyut)
        y = np.asarray(Image.fromarray(np.ascontiguousarray(m).astype(np.uint8) * 255)
                       .resize((self.boyut, self.boyut), Image.NEAREST)) > 127
        return torch.from_numpy(x), torch.from_numpy(y[None].astype(np.float32))
