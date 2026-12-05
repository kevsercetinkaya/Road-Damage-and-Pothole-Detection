"""Yol hasarı tespit sistemi: YOLOv8s + U-Net (çatlak) + SAM 2.1 (çukur) (tek akış).

    1. YOLOv8s fotoğrafta hasarı bulur -> kutu + sınıf + güven
    2. Kutu pay bırakılarak kırpılır                        (cekirdek/segmentasyon.py -> payli_kutu)
    3. Çatlak sınıfları -> çatlak U-Net'i (+ hazır U-Net, birleşim),  Çukur -> SAM 2.1 (YOLO kutusu istem olarak)
       Hangi modelin hangi işte kullanılacağı models/seg/secim.json'da yazar. Çukurda SAM 2.1, eğitimde görülmemiş
       etiketli sokak fotoğraflarında DeepLabv3+'dan belirgin iyi çıktığı için seçildi (sonuclar/seg_karsilastirma_cukur.md);
       SAM dosyası yoksa DeepLabv3+'ya dönülür.
    4. Maske orijinal fotoğraftaki yerine geri konur
    5. Çıktı: tür, güven, kutular, maskeler, hasarlı piksel oranı (gerçek ölçü / cm² VERİLMEZ)

Hasar modeli (çatlak + çukur): Hugging Face `vinothvikas1987/pothole-detection-yolov8` (RDD2022 sokak fotoğraflarıyla
eğitilmiş YOLOv8s, 5 sınıf). `models/best.pt` konursa onun yerine o kullanılır (2026-12-05'te ince ayarlı model sokak
fotoğraflarında çukur/çatlağı karıştırdığı için çıkarıldı: ../arsiv/2026-12-05_cikarilan_modeller/).
Çukur modeli: `models/cukur_yolo.pt` (Samdutse/pothole-yolov8, tek sınıf). Yalnızca çukur bildiği için büyük çatlakları da
düşük güvenle çukur sanabilir; bu yüzden kutuları CUKUR_ESIGI (0.50) üstündeyse alınır ve ana modelin çukur kutularıyla
birleştirilir (aynı yeri gösteren kutulardan güveni yüksek olan kalır). Çatlaklar yalnızca ana modelden gelir.
Ana modelin "Other" sınıfı (çatlak da çukur da değil) sonuçlara eklenmez.
Sınıf adları SINIF_ESLEME ile doğru koda çevrilir.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import segmentasyon as seg
from .yardimci import MODEL_DIZIN

MODEL_ADAYLARI = [
    ("vinothvikas1987/pothole-detection-yolov8", "best.pt"),
    ("Samdutse/pothole-yolov8", "best.pt"),
]

# --- Türler
CUKUR, HASAR, YOK = "Çukur", "Yol hasarı", "Sorun bulunamadı"
TURLER = [CUKUR, HASAR]
TUR_IKON = {CUKUR: "🕳️", HASAR: "🧱", YOK: "✅"}

# Hasar modeli sınıf adı (küçük harf, içerir) -> (kod, Türkçe ad)
SINIF_ESLEME = [
    ("pothole", ("cukur", "Çukur")),
    ("alligator", ("timsah", "Timsah derisi çatlak")),
    ("longitudinal", ("boyuna", "Boyuna çatlak")),
    ("transverse", ("enine", "Enine çatlak")),
    ("crack", ("catlak", "Çatlak")),
    ("d40", ("cukur", "Çukur")),
    ("d20", ("timsah", "Timsah derisi çatlak")),
    ("d00", ("boyuna", "Boyuna çatlak")),
    ("d10", ("enine", "Enine çatlak")),
    ("other", ("diger", "Yüzey bozulması")),
]
# YOLO sınıf kodu -> segmentasyon görevi (None: segmentasyon yok, yalnızca kutu)
SEG_GOREVI = {"cukur": "cukur", "timsah": "catlak", "boyuna": "catlak", "enine": "catlak", "catlak": "catlak", "diger": None}
# YOLO sınıf kodu -> nihai tür
SINIF_TUR = {"cukur": CUKUR, "timsah": HASAR, "boyuna": HASAR, "enine": HASAR, "catlak": HASAR, "diger": HASAR}


def sinif_cevir(ad: str) -> tuple[str, str]:
    a = str(ad).lower()
    for anahtar, deger in SINIF_ESLEME:
        if anahtar in a:
            return deger
    return ("diger", str(ad))


def cihaz() -> str:
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


@dataclass
class Modeller:
    hasar: object                                   # ultralytics YOLO (çatlak + çukur)
    cukur: object = None                            # ayrı çukur YOLO'su (models/cukur_yolo.pt varsa)
    seg: dict = field(default_factory=dict)         # {"catlak": SegModel, "cukur": SegModel}
    notlar: list[str] = field(default_factory=list)


def _hasar_modeli():
    from ultralytics import YOLO

    MODEL_DIZIN.mkdir(exist_ok=True)
    yerel = MODEL_DIZIN / "best.pt"
    if yerel.exists():
        return YOLO(str(yerel)), f"Yerel model: {yerel.name}"
    for repo, dosya in MODEL_ADAYLARI:  # daha önce indirilmişse internete gitme
        onceki = MODEL_DIZIN / repo.replace("/", "__") / dosya
        if onceki.exists():
            return YOLO(str(onceki)), f"Hasar modeli: {repo}"
    from huggingface_hub import hf_hub_download

    hatalar = []
    for repo, dosya in MODEL_ADAYLARI:
        try:
            yol = hf_hub_download(repo_id=repo, filename=dosya, local_dir=str(MODEL_DIZIN / repo.replace("/", "__")))
            return YOLO(yol), f"Hasar modeli: {repo}"
        except Exception as e:
            hatalar.append(f"{repo}: {type(e).__name__}")
    return None, "Hasar modeli indirilemedi (" + "; ".join(hatalar) + "). models/best.pt dosyasını elle koyabilirsiniz."


CUKUR_MODELI = "cukur_yolo.pt"   # varsa çukur kutuları bu modelden de alınır (models/cukur_secim.json: neden seçildi)
CUKUR_ESIGI = 0.50               # tek sınıflı çukur modeli için güven eşiği (çatlakları 0.33-0.40 ile çukur sanıyordu)
BIRLESTIRME_IOU = 0.5            # bu IoU'nun üstündeki iki çukur kutusu aynı çukur sayılır


def _cukur_modeli():
    yol = MODEL_DIZIN / CUKUR_MODELI
    if not yol.exists():
        return None, ""
    from ultralytics import YOLO
    import json

    kaynak = ""
    secim = MODEL_DIZIN / "cukur_secim.json"
    if secim.exists():
        kaynak = json.loads(secim.read_text(encoding="utf-8")).get("secilen", "")
    return YOLO(str(yol)), f"Çukur modeli: {kaynak or yol.name}"


def model_yukle():
    """(Modeller, bilgi_metni) döndürür. Hasar modeli yoksa (None, hata_metni)."""
    try:
        hasar, bilgi = _hasar_modeli()
    except Exception as e:
        return None, f"Hasar modeli yüklenemedi: {e}"
    if hasar is None:
        return None, bilgi
    m = Modeller(hasar=hasar)
    try:
        m.cukur, cukur_bilgi = _cukur_modeli()
    except Exception as e:
        m.cukur, cukur_bilgi = None, f"Çukur modeli yüklenemedi ({e}); ana YOLO kullanılıyor."
    if cukur_bilgi:
        bilgi += f"\n{cukur_bilgi}"
    m.seg, m.notlar = seg.yukle(seg.model_dizini(MODEL_DIZIN), cihaz())
    parcalar = (["YOLOv8s (kutu)"] + (["çukur YOLO'su (kutu)"] if m.cukur is not None else [])
                + [f"{seg.MIMARI_AD[s.mimari]}{' + hazır U-Net' if s.ek is not None else ''} ({g})" for g, s in m.seg.items()])
    return m, f"{bilgi}\n\nBileşenler: " + ", ".join(parcalar)


def isit(m: Modeller) -> None:
    """İlk tahmin (CUDA başlatma vb.) yavaştır; boş bir görüntüyle önceden bir kez çalıştırır."""
    try:
        bos = np.zeros((640, 640, 3), dtype=np.uint8)
        m.hasar.predict(bos, device=cihaz(), verbose=False)
        if m.cukur is not None:
            m.cukur.predict(bos, device=cihaz(), verbose=False)
        for s in m.seg.values():
            if s.mimari == "sam":
                seg.sam_tahmin(s, bos, [(100, 100, 300, 300)], [(80, 80, 320, 320)], cihaz())
            else:
                seg.tahmin_et(s, [bos[:64, :64]], cihaz())
    except Exception:
        pass


def _kutular(sonuc, w, h) -> list[dict]:
    out = []
    adlar = sonuc.names
    for kutu in sonuc.boxes:
        x1, y1, x2, y2 = (float(v) for v in kutu.xyxy[0].tolist())
        sinif_id = int(kutu.cls[0])
        kod, tr = sinif_cevir(adlar.get(sinif_id, sinif_id) if isinstance(adlar, dict) else adlar[sinif_id])
        out.append({
            "sinif": kod,
            "tur_tr": tr,
            "guven": float(kutu.conf[0]),
            "kutu": (int(x1), int(y1), int(x2), int(y2)),
            "alan_orani": max(0.0, (x2 - x1) * (y2 - y1) / (w * h)),
            "seg_gorevi": SEG_GOREVI.get(kod),
            "maske": None,          # kırpım bölgesi boyutunda bool dizi (segmentasyon yapıldıysa)
            "maske_kutu": None,     # maskenin fotoğraftaki yeri (x1,y1,x2,y2) — paylı kutu
            "seg_model": None,      # "U-Net" / "DeepLabv3+"
            "piksel_orani": None,   # maskeli piksel / fotoğraf pikseli
        })
    return out


def _kutuya_kirp(maske, maske_kutu, yolo_kutu):
    """Maskeyi YOLO kutusunun içine kırpar. Kırpımdaki %15 pay yalnızca modele BAĞLAM göstermek içindir; payın içinde
    bulunan pikseller (ör. duvar dibi, kaldırım kenarı) hasar olarak boyanmaz: hasarın nerede olduğuna YOLO karar verir,
    segmentasyon yalnızca kutunun içinde hangi piksellerin hasar olduğunu söyler."""
    x1, y1 = maske_kutu[0], maske_kutu[1]
    bx1, by1, bx2, by2 = yolo_kutu
    ic = np.zeros_like(maske, dtype=bool)
    ic[max(0, by1 - y1):max(0, by2 - y1), max(0, bx1 - x1):max(0, bx2 - x1)] = True
    return maske & ic


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    kesisim = ix * iy
    birlesim = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - kesisim
    return kesisim / birlesim if birlesim > 0 else 0.0


def _cukurlari_birlestir(cukurlar: list[dict]) -> list[dict]:
    """İki modelden gelen çukur kutuları: güvene göre sıralanır, öncekiyle IoU > BIRLESTIRME_IOU olan atılır."""
    kalan: list[dict] = []
    for t in sorted(cukurlar, key=lambda t: -t["guven"]):
        if all(_iou(t["kutu"], k["kutu"]) <= BIRLESTIRME_IOU for k in kalan):
            kalan.append(t)
    return kalan


def tur_karari(tespitler: list[dict]) -> tuple[str, float]:
    """Tür doğrudan YOLO sınıfından gelir: en az bir çukur kutusu varsa Çukur, yoksa çatlak/diğer varsa Yol hasarı.
    Güven = o türdeki kutuların en yüksek YOLO güveni. Kutu yoksa 'Sorun bulunamadı'."""
    if not tespitler:
        return YOK, 0.0
    tur = CUKUR if any(SINIF_TUR.get(t["sinif"]) == CUKUR for t in tespitler) else HASAR
    return tur, max(t["guven"] for t in tespitler if SINIF_TUR.get(t["sinif"], HASAR) == tur)


def tam_maske(tespitler: list[dict], w: int, h: int, gorev: str | None = None) -> np.ndarray:
    """Tespitlerin maskelerini fotoğraf boyutunda tek bir ikili maskede birleştirir (gorev verilirse yalnızca o görev)."""
    tuval = np.zeros((h, w), dtype=bool)
    for t in tespitler:
        if t.get("maske") is not None and (gorev is None or t["seg_gorevi"] == gorev):
            seg.yerine_koy(tuval, t["maske"], t["maske_kutu"])
    return tuval


def tespit_et(m: Modeller, pil_goruntu, guven_esigi: float = 0.30) -> dict:
    """Dönüş: {"tur", "guven", "olasiliklar", "tespitler", "hasarli_piksel_orani", "segmentasyon_var",
               "sure_ms", "sure_yolo_ms", "sure_seg_ms"}"""
    w, h = pil_goruntu.size
    dev = cihaz()
    t0 = time.perf_counter()
    tespitler = [t for t in _kutular(m.hasar.predict(pil_goruntu, conf=guven_esigi, device=dev, verbose=False)[0], w, h)
                 if t["sinif"] != "diger"]
    if m.cukur is not None:  # ayrı çukur modeli: yüksek güvenli kutuları ana modelin çukurlarıyla birleştirilir
        ek = [t for t in _kutular(m.cukur.predict(pil_goruntu, conf=max(guven_esigi, CUKUR_ESIGI), device=dev,
                                                  verbose=False)[0], w, h) if t["sinif"] == "cukur"]
        tespitler = [t for t in tespitler if t["sinif"] != "cukur"] + _cukurlari_birlestir(
            [t for t in tespitler if t["sinif"] == "cukur"] + ek)
    t1 = time.perf_counter()

    rgb = np.asarray(pil_goruntu.convert("RGB"))
    for gorev, sm in m.seg.items():
        secilen = [t for t in tespitler if t["seg_gorevi"] == gorev]
        if not secilen:
            continue
        kutular = [seg.payli_kutu(t["kutu"], w, h, sm.pay_orani) for t in secilen]
        if sm.mimari == "sam":  # SAM: tam fotoğraf + YOLO kutusu istem olarak
            maskeler = seg.sam_tahmin(sm, rgb, [t["kutu"] for t in secilen], kutular, dev)
        else:
            maskeler = seg.tahmin_et(sm, [rgb[y1:y2, x1:x2] for x1, y1, x2, y2 in kutular], dev)
        for t, k, mk in zip(secilen, kutular, maskeler):
            mk = _kutuya_kirp(mk, k, t["kutu"])
            t.update(maske=mk, maske_kutu=k, seg_model=seg.MIMARI_AD[sm.mimari], piksel_orani=float(mk.sum()) / (w * h))
    t2 = time.perf_counter()

    tur, guven = tur_karari(tespitler)
    segmentasyon_var = any(t["maske"] is not None for t in tespitler)
    oran = float(tam_maske(tespitler, w, h).sum()) / (w * h) if segmentasyon_var else None
    olasiliklar: dict[str, float] = {}
    for t in tespitler:  # arayüz için: her türün en yüksek YOLO güveni (olasılık değil, güven skoru)
        tt = SINIF_TUR.get(t["sinif"], HASAR)
        olasiliklar[tt] = max(olasiliklar.get(tt, 0.0), t["guven"])
    return {
        "tur": tur,
        "guven": guven,
        "olasiliklar": olasiliklar,
        "tespitler": tespitler,
        "hasarli_piksel_orani": oran,
        "segmentasyon_var": segmentasyon_var,
        "sure_ms": (t2 - t0) * 1000,
        "sure_yolo_ms": (t1 - t0) * 1000,
        "sure_seg_ms": (t2 - t1) * 1000,
    }
