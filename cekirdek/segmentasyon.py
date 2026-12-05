"""Kutu içi segmentasyon: YOLO kutusunu pay bırakarak kırpar, U-Net / DeepLabv3+ ile maske çıkarır,
maskeyi orijinal fotoğraftaki yerine geri koyar. Çukurda (secim.json "cukur": "sam") bunun yerine SAM 2.1 kullanılır:
fotoğrafın tamamı + YOLO kutusu "kutu istemi" olarak verilir, dönen maske paylı kutu bölgesine kırpılır.

Bu dosya hem uygulamada (çıkarım) hem de eğitim kodunda (egitim/) kullanılır. Kırpma ve ön işleme
TEK yerde tanımlı olsun diye eğitim betikleri de buradaki fonksiyonları çağırır; böylece modelin
eğitimde gördüğü kırpıntı ile uygulamada gördüğü kırpıntı aynı kurala göre hazırlanır.

Model dosyaları (eğitimden sonra):
    models/seg/<gorev>_<mimari>.pt     ör. catlak_unet.pt, cukur_deeplabv3plus.pt
    models/seg/secim.json              {"catlak": "unet", "cukur": "deeplabv3plus"}  (doğrulama IoU'suna göre)
    models/seg/catlak_hazir_unet.pt    (isteğe bağlı) hazır eğitilmiş ikinci çatlak U-Net'i; kaynak ve gerekçe:
                                       models/seg/catlak_hazir.json. Varsa çatlak maskesi iki U-Net'in birleşimidir.
    models/seg/sam2.1_b.pt             SAM 2.1 base (Meta, Apache-2.0; ultralytics). secim.json'da "sam" seçiliyse
                                       çukur maskesi bununla çizilir; dosya yoksa DeepLabv3+'ya dönülür.
                                       Seçim dayanağı: sonuclar/seg_karsilastirma_cukur.md (egitim/seg_karsilastir.py).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GOREVLER = ("catlak", "cukur")
MIMARILER = ("unet", "deeplabv3plus")
MIMARI_AD = {"unet": "U-Net", "deeplabv3plus": "DeepLabv3+", "sam": "SAM 2.1"}
SAM_AGIRLIK = "sam2.1_b.pt"
VARSAYILAN_SECIM = {"catlak": "unet", "cukur": "deeplabv3plus"}  # hocanın önerisi; secim.json varsa o geçerli

GIRIS_BOYUTU = 320          # 32'nin katı olmalı (DeepLabv3+ ve U-Net kodlayıcı adımları)
PAY_ORANI = 0.15            # kutunun her kenarına eklenen pay (kutu boyunun oranı)
PAY_EN_AZ = 16              # piksel
MASKE_ESIGI = 0.5
HAZIR_CATLAK = "catlak_hazir_unet.pt"   # Dihao/crackevo-unet-r34: smp Unet(resnet34), CFD/CrackTree/DeepCrack ile eğitilmiş
HAZIR_ESIK = 0.3                        # model kartındaki doğrulama eşiği
IMAGENET_ORT = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------- kırpma / geri yerleştirme
def payli_kutu(kutu, w: int, h: int, pay_orani: float = PAY_ORANI, pay_en_az: int = PAY_EN_AZ) -> tuple[int, int, int, int]:
    """(x1,y1,x2,y2) kutusunu her yönde pay bırakarak büyütür ve görüntü sınırına kırpar."""
    x1, y1, x2, y2 = (float(v) for v in kutu)
    px = max(pay_en_az, pay_orani * (x2 - x1))
    py = max(pay_en_az, pay_orani * (y2 - y1))
    nx1, ny1 = max(0, int(round(x1 - px))), max(0, int(round(y1 - py)))
    nx2, ny2 = min(w, int(round(x2 + px))), min(h, int(round(y2 + py)))
    if nx2 <= nx1:
        nx2 = min(w, nx1 + 1)
    if ny2 <= ny1:
        ny2 = min(h, ny1 + 1)
    return nx1, ny1, nx2, ny2


def on_isle(kirpinti_rgb: np.ndarray, boyut: int = GIRIS_BOYUTU) -> np.ndarray:
    """HxWx3 uint8 RGB -> 3xSxS float32 (ImageNet normalizasyonu). Kırpıntı doğrudan kareye yeniden boyutlanır."""
    from PIL import Image

    im = Image.fromarray(kirpinti_rgb).resize((boyut, boyut), Image.BILINEAR)
    x = np.asarray(im, dtype=np.float32) / 255.0
    x = (x - IMAGENET_ORT) / IMAGENET_STD
    return x.transpose(2, 0, 1).copy()


def maske_boyutla(maske: np.ndarray, w: int, h: int) -> np.ndarray:
    """SxS olasılık/ikili maske -> h x w ikili maske (kırpıntı boyutuna geri)."""
    from PIL import Image

    m = Image.fromarray((maske * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    return np.asarray(m) >= int(255 * MASKE_ESIGI)


def yerine_koy(tuval: np.ndarray, yerel_maske: np.ndarray, kirpim_kutu) -> None:
    """Kırpıntı maskesini tam boyutlu ikili tuvale (yerinde) VEYA ile ekler."""
    x1, y1, x2, y2 = kirpim_kutu
    tuval[y1:y2, x1:x2] |= yerel_maske


# ---------------------------------------------------------------- model
def model_olustur(mimari: str, encoder: str = "resnet34", encoder_weights: str | None = None):
    """segmentation_models_pytorch modeli (1 sınıf, ikili maske, logit çıkışı)."""
    import segmentation_models_pytorch as smp

    return smp.create_model(mimari, encoder_name=encoder, encoder_weights=encoder_weights, in_channels=3, classes=1)


@dataclass
class SegModel:
    gorev: str
    mimari: str
    ag: object  # torch.nn.Module
    boyut: int = GIRIS_BOYUTU
    pay_orani: float = PAY_ORANI
    dosya: str = ""
    ek: object = None        # hazır ikinci ağ (yalnızca çatlak): tam çözünürlükte çalışır, maskesi VEYA ile eklenir
    ek_esik: float = HAZIR_ESIK


def model_dizini(kok: Path) -> Path:
    """models/seg (değerlendirme/deneme için YH_SEG_MODEL ortam değişkeniyle değiştirilebilir)."""
    import os

    return Path(os.environ.get("YH_SEG_MODEL", kok / "seg"))


def secim_oku(seg_dizin: Path) -> dict:
    yol = seg_dizin / "secim.json"
    if yol.exists():
        try:
            veri = json.loads(yol.read_text(encoding="utf-8"))
            return {g: veri.get(g, VARSAYILAN_SECIM[g]) for g in GOREVLER}
        except Exception:
            pass
    return dict(VARSAYILAN_SECIM)


def yukle(seg_dizin: Path, cihaz: str) -> tuple[dict[str, SegModel], list[str]]:
    """secim.json'daki (yoksa varsayılan) mimarileri yükler. ({gorev: SegModel}, notlar) döndürür.

    Kütüphane veya ağırlık yoksa hata vermez: o görev için segmentasyon atlanır, kutular yine gösterilir.
    """
    notlar: list[str] = []
    try:
        import torch
        import segmentation_models_pytorch  # noqa: F401
    except Exception:
        return {}, ["Segmentasyon kapalı: segmentation_models_pytorch kurulu değil (yalnızca YOLO kutuları)."]
    secim = secim_oku(seg_dizin)
    modeller: dict[str, SegModel] = {}
    for gorev in GOREVLER:
        mimari = secim[gorev]
        if mimari == "sam":
            sam = seg_dizin / SAM_AGIRLIK
            if sam.exists():
                try:
                    from ultralytics import SAM

                    modeller[gorev] = SegModel(gorev, "sam", SAM(str(sam)), dosya=sam.name)
                    continue
                except Exception as e:
                    notlar.append(f"{sam.name} yüklenemedi ({type(e).__name__}: {e}); DeepLabv3+ kullanılıyor.")
            else:
                notlar.append(f"{sam.name} bulunamadı; {gorev} maskesi için DeepLabv3+ kullanılıyor.")
            mimari = "deeplabv3plus"
        dosya = seg_dizin / f"{gorev}_{mimari}.pt"
        if not dosya.exists():
            notlar.append(f"{gorev} maskesi kapalı: {dosya.name} bulunamadı (önce eğitim gerekli).")
            continue
        try:
            ck = torch.load(str(dosya), map_location="cpu", weights_only=True)
            ag = model_olustur(ck.get("mimari", mimari), ck.get("encoder", "resnet34"), None)
            ag.load_state_dict(ck["state_dict"])
            ag.eval().to(cihaz)
            modeller[gorev] = SegModel(gorev, mimari, ag, int(ck.get("boyut", GIRIS_BOYUTU)),
                                       float(ck.get("pay_orani", PAY_ORANI)), dosya.name)
        except Exception as e:
            notlar.append(f"{dosya.name} yüklenemedi: {type(e).__name__}: {e}")
    hazir = seg_dizin / HAZIR_CATLAK
    if "catlak" in modeller and hazir.exists():
        try:
            ag = model_olustur("unet", "resnet34", None)
            ag.load_state_dict(torch.load(str(hazir), map_location="cpu", weights_only=True))
            modeller["catlak"].ek = ag.eval().to(cihaz)
        except Exception as e:
            notlar.append(f"{hazir.name} yüklenemedi: {type(e).__name__}: {e}")
    return modeller, notlar


def _tam_cozunurluk(ag, kirpinti_rgb: np.ndarray, cihaz: str) -> np.ndarray:
    """Kırpıntıyı yeniden boyutlandırmadan (32'nin katına yansıtarak doldurup) çalıştırır -> HxW olasılık."""
    import torch

    h, w = kirpinti_rgb.shape[:2]
    H, W = -(-h // 32) * 32, -(-w // 32) * 32
    x = (kirpinti_rgb.astype(np.float32) / 255.0 - IMAGENET_ORT) / IMAGENET_STD
    x = np.pad(x, ((0, H - h), (0, W - w), (0, 0)), mode="reflect" if min(h, w) > 1 else "edge")
    with torch.no_grad():
        p = torch.sigmoid(ag(torch.from_numpy(x.transpose(2, 0, 1)[None].copy()).to(cihaz)))[0, 0]
    return p.float().cpu().numpy()[:h, :w]


def sam_tahmin(sm: SegModel, rgb: np.ndarray, kutular: list, kirpim_kutulari: list, cihaz: str) -> list[np.ndarray]:
    """SAM 2.1: tam fotoğraf (HxWx3 RGB) + her YOLO kutusu bir kutu istemi -> her kutu için, kendi paylı kırpım
    bölgesi boyutunda ikili maske (diğer modellerle aynı biçim: maske, maske_kutu)."""
    if not kutular:
        return []
    h, w = rgb.shape[:2]
    r = sm.ag(rgb[:, :, ::-1].copy(), bboxes=[[int(v) for v in k] for k in kutular], device=cihaz, verbose=False)[0]
    if r.masks is None:
        return [np.zeros((y2 - y1, x2 - x1), bool) for x1, y1, x2, y2 in kirpim_kutulari]
    tam = r.masks.data.cpu().numpy() > 0.5          # (kutu sayısı, H, W), kutularla aynı sırada
    if tam.shape[1:] != (h, w):
        from PIL import Image
        tam = np.stack([np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h))) > 127 for m in tam])
    return [tam[i, y1:y2, x1:x2] if i < len(tam) else np.zeros((y2 - y1, x2 - x1), bool)
            for i, (x1, y1, x2, y2) in enumerate(kirpim_kutulari)]


def tahmin_et(sm: SegModel, kirpintilar: list[np.ndarray], cihaz: str) -> list[np.ndarray]:
    """Kırpıntılar (HxWx3 uint8) -> her biri kendi boyutunda ikili maske. Tek ileri geçişte toplu çalışır."""
    import torch

    if not kirpintilar:
        return []
    x = torch.from_numpy(np.stack([on_isle(k, sm.boyut) for k in kirpintilar])).to(cihaz)
    with torch.no_grad():
        p = torch.sigmoid(sm.ag(x))[:, 0].float().cpu().numpy()
    maskeler = [maske_boyutla(pi, k.shape[1], k.shape[0]) for pi, k in zip(p, kirpintilar)]
    if sm.ek is not None:  # iki ağın bulduğu piksellerin birleşimi
        maskeler = [mk | (_tam_cozunurluk(sm.ek, k, cihaz) > sm.ek_esik) for mk, k in zip(maskeler, kirpintilar)]
    return maskeler
