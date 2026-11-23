"""Yapay zekâ ile yol sorunu tespiti: Çukur / Yol hasarı / Su birikintisi.

Üç parça birlikte çalışır (hepsi önceden eğitilmiş, hazır modeller):
  1. Hasar YOLOv8 modeli  -> çukur ve çatlakları KUTU ile etiketler
       models/best.pt (elle koyduysanız) veya Hugging Face'ten otomatik indirilen model
  2. YOLO-World (açık sözlüklü YOLO) -> su birikintisini KUTU ile etiketler
       (hazır yol hasarı veri setlerinde "su birikintisi" sınıfı yok; YOLO-World'e metinle tanımlanır)
  3. CLIP sahne sınıflandırması -> fotoğrafın BÜTÜNÜNE bakıp türü belirler
       (YOLO-World'ün içinde de kullanılan görüntü-metin modeli)

Nihai tür = CLIP olasılıkları + YOLO bulgularından gelen katkı (bkz. `tur_karari`).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .yardimci import MODEL_DIZIN

# (repo_id, dosya_adı) — sırayla denenir. Birincisi 5 sınıflı (çukur + 3 çatlak türü + diğer).
MODEL_ADAYLARI = [
    ("vinothvikas1987/pothole-detection-yolov8", "best.pt"),
    ("Samdutse/pothole-yolov8", "best.pt"),
]
WORLD_TABAN = "yolov8s-worldv2.pt"  # ultralytics otomatik indirir
WORLD_KAYIT = "su_birikintisi_world.pt"  # sınıfları gömülü kayıt (sonraki açılışlarda metin modeli gerekmez)
WORLD_SINIFLAR = ["water puddle on road"]
CLIP_MODEL = "ViT-B/32"

# --- Nihai türler
CUKUR, HASAR, SU, YOK = "Çukur", "Yol hasarı", "Su birikintisi", "Sorun bulunamadı"
TURLER = [CUKUR, HASAR, SU]
TUR_IKON = {CUKUR: "🕳️", HASAR: "🧱", SU: "💧", YOK: "✅"}

# CLIP sahne istemleri -> tür
# (29 açık lisanslı fotoğrafla denenen setler arasında en iyisi: 24/29 doğru)
SAHNE_ISTEMLERI = [
    ("a photo of a pothole in the road", CUKUR),
    ("a photo of a pothole filled with water", CUKUR),
    ("a photo of cracks in the asphalt", HASAR),
    ("a photo of a water puddle on the road", SU),
    ("a photo of a flooded road", SU),
    ("a photo of a muddy puddle", SU),
    ("a photo of a road in good condition", YOK),
]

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
    hasar: object  # ultralytics YOLO
    su: object | None = None  # ultralytics YOLO (YOLO-World, sınıflar gömülü)
    clip: tuple | None = None  # (model, preprocess, metin_ozellikleri)
    notlar: list[str] = field(default_factory=list)


def _hasar_modeli():
    from ultralytics import YOLO

    MODEL_DIZIN.mkdir(exist_ok=True)
    yerel = MODEL_DIZIN / "best.pt"
    if yerel.exists():
        return YOLO(str(yerel)), f"Yerel model: {yerel.name}"
    # daha önce indirilmiş model varsa internete hiç gitme
    for repo, dosya in MODEL_ADAYLARI:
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


def _su_modeli():
    from ultralytics import YOLO, YOLOWorld

    kayit = MODEL_DIZIN / WORLD_KAYIT
    if not kayit.exists():
        w = YOLOWorld(str(MODEL_DIZIN / WORLD_TABAN))
        w.set_classes(WORLD_SINIFLAR)
        w.save(str(kayit))
    return YOLO(str(kayit))


def _clip():
    import clip
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, on_isle = clip.load(CLIP_MODEL, device=dev)
    with torch.no_grad():
        t = model.encode_text(clip.tokenize([m for m, _ in SAHNE_ISTEMLERI]).to(dev))
        t = t / t.norm(dim=-1, keepdim=True)
    return model, on_isle, t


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
        m.su = _su_modeli()
    except Exception as e:
        m.notlar.append(f"Su birikintisi modeli yüklenemedi: {type(e).__name__}")
    try:
        m.clip = _clip()
    except Exception as e:
        m.notlar.append(f"Sahne sınıflandırıcı yüklenemedi: {type(e).__name__}")
    parcalar = ["YOLOv8 hasar", "YOLO-World su" if m.su else None, "CLIP sahne" if m.clip else None]
    return m, f"{bilgi}\n\nBileşenler: " + ", ".join(p for p in parcalar if p)


def isit(m: Modeller) -> None:
    """İlk tahmin (CUDA başlatma vb.) yavaştır; boş bir görüntüyle önceden bir kez çalıştırır."""
    try:
        import numpy as np
        from PIL import Image

        bos = np.zeros((640, 640, 3), dtype=np.uint8)
        m.hasar.predict(bos, device=cihaz(), verbose=False)
        if m.su is not None:
            m.su.predict(bos, device=cihaz(), verbose=False)
        if m.clip is not None:
            sahne_olasiliklari(m, Image.fromarray(bos))
    except Exception:
        pass


def _kutular(sonuc, w, h, cevir) -> list[dict]:
    out = []
    adlar = sonuc.names
    for kutu in sonuc.boxes:
        x1, y1, x2, y2 = (float(v) for v in kutu.xyxy[0].tolist())
        sinif_id = int(kutu.cls[0])
        kod, tr = cevir(adlar.get(sinif_id, sinif_id) if isinstance(adlar, dict) else adlar[sinif_id])
        out.append(
            {
                "sinif": kod,
                "tur_tr": tr,
                "guven": float(kutu.conf[0]),
                "kutu": (int(x1), int(y1), int(x2), int(y2)),
                "alan_orani": max(0.0, (x2 - x1) * (y2 - y1) / (w * h)),
            }
        )
    return out


def sahne_olasiliklari(m: Modeller, pil_goruntu) -> dict[str, float]:
    """CLIP ile fotoğrafın tamamı için {tür: olasılık} (Çukur, Yol hasarı, Su birikintisi, Sorun bulunamadı)."""
    import torch

    model, on_isle, metin = m.clip
    dev = metin.device
    with torch.no_grad():
        g = model.encode_image(on_isle(pil_goruntu).unsqueeze(0).to(dev))
        g = g / g.norm(dim=-1, keepdim=True)
        p = (100.0 * g @ metin.T).softmax(dim=-1)[0].float().cpu().tolist()
    sonuc = {CUKUR: 0.0, HASAR: 0.0, SU: 0.0, YOK: 0.0}
    for (_, tur), olasilik in zip(SAHNE_ISTEMLERI, p):
        sonuc[tur] += olasilik
    return sonuc


def tur_karari(sahne: dict[str, float], hasar_kutulari: list[dict], su_kutulari: list[dict]) -> tuple[str, float, dict]:
    """Nihai tür ve güven. Sahne olasılıklarına YOLO bulgularının katkısı eklenir, sonra normalize edilir."""
    puan = dict(sahne)
    en = lambda ks, kodlar: max((k["guven"] for k in ks if k["sinif"] in kodlar), default=0.0)  # noqa: E731
    puan[CUKUR] += 0.35 * en(hasar_kutulari, {"cukur"})
    puan[HASAR] += 0.25 * en(hasar_kutulari, {"timsah", "boyuna", "enine", "catlak", "diger"})
    puan[SU] += 0.15 * en(su_kutulari, {"su"})
    toplam = sum(puan.values()) or 1.0
    puan = {k: v / toplam for k, v in puan.items()}
    tur = max(puan, key=puan.get)
    return tur, puan[tur], puan


def tespit_et(m: Modeller, pil_goruntu, guven_esigi: float = 0.30) -> dict:
    """Dönüş: {"tur", "guven", "olasiliklar", "tespitler" (çizilecek kutular), "sure_ms"}"""
    w, h = pil_goruntu.size
    t0 = time.perf_counter()
    hasar = _kutular(m.hasar.predict(pil_goruntu, conf=guven_esigi, device=cihaz(), verbose=False)[0], w, h, sinif_cevir)
    su = []
    if m.su is not None:
        su = _kutular(m.su.predict(pil_goruntu, conf=0.10, device=cihaz(), verbose=False)[0], w, h,
                      lambda _ad: ("su", "Su birikintisi"))
    if m.clip is not None:
        tur, guven, olasiliklar = tur_karari(sahne_olasiliklari(m, pil_goruntu), hasar, su)
    else:  # sınıflandırıcı yoksa yalnızca YOLO kutularına göre karar
        if any(k["sinif"] == "cukur" for k in hasar):
            tur = CUKUR
        elif hasar:
            tur = HASAR
        elif su:
            tur = SU
        else:
            tur = YOK
        guven = max((k["guven"] for k in hasar + su), default=0.0)
        olasiliklar = {tur: guven}

    # Gösterilecek kutular: türle tutarlı olanlar (su birikintisi fotoğrafında çatlak kutusu karışıklık yaratmasın)
    if tur == SU:
        tespitler = sorted(su, key=lambda k: -k["guven"])[:3] + [k for k in hasar if k["sinif"] == "cukur"]
    else:
        tespitler = hasar
    return {
        "tur": tur,
        "guven": guven,
        "olasiliklar": olasiliklar,
        "tespitler": tespitler,
        "sure_ms": (time.perf_counter() - t0) * 1000,
    }
