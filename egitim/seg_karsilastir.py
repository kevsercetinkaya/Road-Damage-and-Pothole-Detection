"""Hazır ve projede eğitilen segmentasyon modellerini, eğitimde HİÇ kullanılmamış etiketli sokak fotoğraflarında karşılaştırır.

    python egitim/seg_karsilastir.py --gorev cukur --kok <veri_klasoru>

Amaç: "Hangi maske yöntemi daha doğru?" sorusunu birkaç örneğe gözle bakarak değil, piksel IoU'suyla cevaplamak.
Hiçbir model burada eğitilmez; veri yalnızca TEST için kullanılır.

Çukur verisi: Roboflow "Pothole Detection" (Dataset_90, IMACS, CC BY 4.0), Hugging Face'te
`keremberke/pothole-segmentation` (commit 2f3f894). 90 sokak fotoğrafı, 120 çukur poligonu (COCO).
Projedeki modeller bu veriyi görmedi (yalnızca Mendeley ile eğitildi); SAM 2.1 de görmedi.
(Uygulamadaki Samdutse çukur YOLO'su bu veriyi görmüş olabilir; o yüzden burada YOLO KULLANILMAZ.)

Yöntem (segmentasyonu tespitten ayırmak için):
- Her çukurun GERÇEK kutusu poligondan çıkarılır (YOLO yerine; böylece yalnızca maske kalitesi ölçülür).
- Projedeki ağlar: kutu uygulamadakiyle aynı kuralla (seg.payli_kutu, %15 pay) kırpılır, seg.tahmin_et ile maske.
- SAM 2.1 (Meta, Apache-2.0): aynı kutu "kutu istemi" (box prompt) olarak verilir, maske döner.
- Birleşim: iki maskenin VEYA'sı.
- Ölçü: fotoğraf maskesi (tüm kutuların maskeleri birleştirilmiş) ile gerçek maske arasında mikro piksel
  IoU / Dice / Precision / Recall (tüm fotoğrafların pikselleri toplanarak).
Çıktı: sonuclar/seg_karsilastirma_<gorev>.md
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ortak import SEG_MODEL_DIZIN, SONUC_DIZIN, PikselSayaci, md_tablo, seg

SAM_AGIRLIK = "sam2.1_b.pt"   # ultralytics resmi varlığı (Meta SAM 2.1 base)


def coco_ornekler(kok: Path) -> list[dict]:
    """train/valid/test klasörlerindeki _annotations.coco.json -> [{"yol", "poligonlar": [[x,y,...], ...]}]."""
    ornekler = []
    for bolum in ("train", "valid", "test"):
        js = kok / bolum / "_annotations.coco.json"
        if not js.exists():
            continue
        veri = json.loads(js.read_text(encoding="utf-8"))
        poli: dict[int, list] = {}
        for a in veri["annotations"]:
            poli.setdefault(a["image_id"], []).extend(p for p in a["segmentation"] if len(p) >= 6)
        for im in veri["images"]:
            if poli.get(im["id"]):
                ornekler.append({"yol": kok / bolum / im["file_name"], "poligonlar": poli[im["id"]]})
    return ornekler


def poligon_maske(poligonlar: list, w: int, h: int) -> tuple[np.ndarray, list]:
    """Tek tek poligon maskeleri -> (birleşik maske, her poligonun sıkı kutusu)."""
    from PIL import Image, ImageDraw

    tum = np.zeros((h, w), bool)
    kutular = []
    for p in poligonlar:
        im = Image.new("L", (w, h), 0)
        ImageDraw.Draw(im).polygon([(p[i], p[i + 1]) for i in range(0, len(p) - 1, 2)], fill=1)
        m = np.asarray(im, bool)
        if not m.any():
            continue
        ys, xs = np.nonzero(m)
        kutular.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
        tum |= m
    return tum, kutular


def proje_maskesi(sm, rgb: np.ndarray, kutular: list, cihaz: str) -> np.ndarray:
    h, w = rgb.shape[:2]
    tuval = np.zeros((h, w), bool)
    payli = [seg.payli_kutu(k, w, h, sm.pay_orani) for k in kutular]
    for k, mk in zip(payli, seg.tahmin_et(sm, [rgb[y1:y2, x1:x2] for x1, y1, x2, y2 in payli], cihaz)):
        seg.yerine_koy(tuval, mk, k)
    return tuval


def sam_maskesi(sam, rgb: np.ndarray, kutular: list) -> np.ndarray:
    h, w = rgb.shape[:2]
    r = sam(rgb[:, :, ::-1].copy(), bboxes=[list(k) for k in kutular], verbose=False)[0]  # ultralytics BGR bekler
    if r.masks is None:
        return np.zeros((h, w), bool)
    m = r.masks.data.cpu().numpy().astype(bool)
    if m.shape[1:] != (h, w):
        from PIL import Image
        m = np.stack([np.asarray(Image.fromarray(x.astype(np.uint8) * 255).resize((w, h))) > 127 for x in m])
    return m.any(0)


def main():
    from PIL import Image

    from cekirdek import yolo_tespit as yt

    ap = argparse.ArgumentParser()
    ap.add_argument("--gorev", default="cukur", choices=["cukur"])
    ap.add_argument("--kok", type=Path, required=True, help="train/valid/test klasörlerini içeren veri klasörü")
    ap.add_argument("--gorsel", type=int, default=6, help="sonuclar/gorseller/ altına kaç örnek görsel yazılsın")
    a = ap.parse_args()

    cihaz = yt.cihaz()
    modeller = {}
    for mimari in seg.MIMARILER:  # projede eğitilen iki ağ da ölçülür
        dosya = SEG_MODEL_DIZIN / f"{a.gorev}_{mimari}.pt"
        if dosya.exists():
            import torch
            ck = torch.load(str(dosya), map_location="cpu", weights_only=True)
            ag = seg.model_olustur(mimari, ck.get("encoder", "resnet34"), None)
            ag.load_state_dict(ck["state_dict"])
            modeller[seg.MIMARI_AD[mimari]] = seg.SegModel(a.gorev, mimari, ag.eval().to(cihaz),
                                                           int(ck.get("boyut", seg.GIRIS_BOYUTU)),
                                                           float(ck.get("pay_orani", seg.PAY_ORANI)), dosya.name)
    from ultralytics import SAM
    sam = SAM(str(SEG_MODEL_DIZIN / SAM_AGIRLIK))

    ornekler = coco_ornekler(a.kok)
    yontemler = list(modeller) + ["SAM 2.1"] + [f"{ad} ∪ SAM 2.1" for ad in modeller]
    sayac = {y: PikselSayaci() for y in yontemler}
    sure = {y: 0.0 for y in list(modeller) + ["SAM 2.1"]}
    gorsel_dizin = SONUC_DIZIN / "gorseller" / f"seg_karsilastirma_{a.gorev}"
    gorsel_dizin.mkdir(parents=True, exist_ok=True)
    n_poligon = 0
    for i, o in enumerate(ornekler):
        rgb = np.asarray(Image.open(o["yol"]).convert("RGB"))
        h, w = rgb.shape[:2]
        gercek, kutular = poligon_maske(o["poligonlar"], w, h)
        n_poligon += len(kutular)
        tah = {}
        for ad, sm in modeller.items():
            t0 = time.perf_counter()
            tah[ad] = proje_maskesi(sm, rgb, kutular, cihaz)
            sure[ad] += time.perf_counter() - t0
        t0 = time.perf_counter()
        tah["SAM 2.1"] = sam_maskesi(sam, rgb, kutular)
        sure["SAM 2.1"] += time.perf_counter() - t0
        for ad in modeller:
            tah[f"{ad} ∪ SAM 2.1"] = tah[ad] | tah["SAM 2.1"]
        for y in yontemler:
            sayac[y].ekle(tah[y], gercek)
        if i < a.gorsel:  # orijinal | gerçek (yeşil) | her yöntem (kırmızı)
            paneller = []
            for ad, mk in [("gercek", gercek)] + [(y, tah[y]) for y in yontemler if "∪" not in y]:
                d = rgb.astype(np.float32).copy()
                renk = np.array((34, 197, 94) if ad == "gercek" else (220, 38, 38), np.float32)
                d[mk] = 0.45 * d[mk] + 0.55 * renk
                paneller.append(d.astype(np.uint8))
            Image.fromarray(np.hstack([rgb] + paneller)).save(gorsel_dizin / f"{i:02d}.jpg", quality=85)
        print(f"{i + 1}/{len(ornekler)}", flush=True)

    satirlar = [{"Yöntem": y, **sayac[y].sonuc()} for y in yontemler]
    sure_satir = {y: sure[y] / max(1, len(ornekler)) * 1000 for y in sure}
    metin = (f"# Segmentasyon karşılaştırması — {a.gorev} (eğitimde kullanılmamış sokak fotoğrafları)\n\n"
             f"Veri: {len(ornekler)} fotoğraf, {n_poligon} çukur poligonu (Roboflow Pothole Detection Dataset_90, CC BY 4.0, "
             "HF `keremberke/pothole-segmentation`@2f3f894). Projedeki ağlar ve SAM 2.1 bu veriyi görmedi.\n\n"
             "Kutular gerçek poligonlardan alındı (YOLO hatası hariç; yalnızca maske kalitesi). Projedeki ağlar uygulamadaki "
             "kırpma kuralıyla (%15 pay, 320×320), SAM 2.1 kutu istemiyle çalıştı. Mikro piksel metrikleri.\n\n"
             + md_tablo(satirlar, 4)
             + "\nFotoğraf başına ortalama süre (ms, " + cihaz + "): "
             + ", ".join(f"{y} {s:.0f}" for y, s in sure_satir.items()) + "\n\n"
             f"Örnek görseller: `sonuclar/gorseller/seg_karsilastirma_{a.gorev}/` "
             "(soldan: fotoğraf | gerçek maske | her yöntem).\n")
    yol = SONUC_DIZIN / f"seg_karsilastirma_{a.gorev}.md"
    yol.write_text(metin, encoding="utf-8")
    print(metin)


if __name__ == "__main__":
    main()
