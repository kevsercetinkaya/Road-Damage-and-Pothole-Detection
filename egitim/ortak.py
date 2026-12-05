"""Eğitim / değerlendirme betiklerinin ortak parçaları: veri bulma, sabit bölme, kutu üretme, metrikler.

Veri seti: "Cracks and Potholes in Road Images" (Passos vd., Mendeley Data, CC BY 4.0, DOI 10.17632/t576ydh9v8.4).
Her görüntü için ayrı ikili maskeler vardır: *_RAW.jpg, *_CRACK.png, *_POTHOLE.png (ve *_LANE.png, kullanılmıyor).
"""
from __future__ import annotations

import csv
import random
import re
import sys
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parent.parent
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from cekirdek import segmentasyon as seg  # noqa: E402  (kırpma kuralı uygulamayla ortak)

import os  # noqa: E402

SONUC_DIZIN = Path(os.environ.get("YH_SONUC", KOK / "sonuclar"))           # deneme için başka klasör verilebilir
from cekirdek.yardimci import MODEL_DIZIN  # noqa: E402

SEG_MODEL_DIZIN = seg.model_dizini(MODEL_DIZIN)
MASKE_EKI = {"catlak": "CRACK", "cukur": "POTHOLE"}
GORUNTU_UZANTI = (".jpg", ".jpeg", ".png")
EN_KUCUK_BILESEN = 0.0005   # görüntü alanının bu oranından küçük maske parçaları kutu sayılmaz (gürültü)
BIRLESTIRME_ORANI = 0.02    # birbirine bu kadar (kısa kenarın oranı) yakın parçalar tek hasar sayılır


# ---------------------------------------------------------------- süre sınırı (Kaggle oturumu)
def sure_doldu(sonraki_adim_sn: float = 0.0) -> bool:
    """YH_BITIS (Unix zamanı) ortam değişkeni verildiyse, bir sonraki adım bu zamanı aşacaksa True.
    Not defteri oturum sınırından önce eğitimi düzgünce durdurmak için kullanır; devam noktası korunur."""
    import time

    bitis = os.environ.get("YH_BITIS")
    return bool(bitis) and time.time() + sonraki_adim_sn > float(bitis)


# ---------------------------------------------------------------- veri bulma ve bölme
def ornekleri_bul(kaynak: Path) -> list[dict]:
    """*_RAW.* dosyalarını ve yanlarındaki *_CRACK.png / *_POTHOLE.png maskelerini bulur.
    Mendeley zip'indeki "Preview Images" klasörü, veri setindeki bir görüntünün KOPYASIDIR: atlanır
    (aksi hâlde aynı görüntü iki bölüme düşebilir). Aynı dosya adı iki kez görülürse ilki tutulur."""
    ornekler, gorulen = [], set()
    for g in sorted(kaynak.rglob("*")):
        if g.suffix.lower() not in GORUNTU_UZANTI or "_RAW" not in g.stem.upper():
            continue
        if any("preview" in parca.lower() for parca in g.relative_to(kaynak).parts[:-1]) or g.name in gorulen:
            continue
        gorulen.add(g.name)
        kayit = {"goruntu": g.relative_to(kaynak).as_posix()}
        for gorev, ek in MASKE_EKI.items():
            adaylar = [g.with_name(re.sub("_RAW", f"_{ek}", g.stem, flags=re.I) + u) for u in (".png", ".jpg", ".bmp")]
            bulunan = next((a for a in adaylar if a.exists()), None)
            kayit[gorev] = bulunan.relative_to(kaynak).as_posix() if bulunan else ""
        ornekler.append(kayit)
    return ornekler


# ör. 1097248_DF_070_070BDF0010_04158_RAW ve 1078403_DF_010_010BDF0030_1_00189_RAW (ek "_1" geçiş numarası)
YOL_DESENI = re.compile(r"^\d+_([A-Z]{2})_(\d+)_([0-9A-Z]+)(?:_\d{1,2})?_\d+_RAW$", re.I)


def grup_anahtari(goruntu_yolu: str, kural: str) -> str:
    """Aynı yoldan/çekimden gelen kareler aynı bölüme düşsün diye grup anahtarı (veri sızıntısını önler).
    yol: dosya adındaki eyalet_otoyol_kesim kodu, ör. 1097248_DF_070_070BDF0010_04158_RAW.jpg -> DF_070_070BDF0010
         (ardışık kareler aynı kesimden gelir; uymayan adlarda klasör + ad kullanılır)
    klasor: üst klasör adı · onek: dosya adının ilk sayı bloğu · tekil: her görüntü ayrı grup."""
    p = Path(goruntu_yolu)
    if kural == "yol":
        m = YOL_DESENI.match(p.stem)
        return "_".join(m.groups()) if m else f"?{p.parent}/{p.stem}"
    if kural == "klasor":
        return str(p.parent)
    if kural == "onek":
        m = re.match(r"(\d+)", p.stem)
        return m.group(1) if m else p.stem
    return str(p)


def bol(ornekler: list[dict], kural: str, oranlar=(0.70, 0.15, 0.15), tohum: int = 42) -> list[dict]:
    """Gruplara göre eğitim/doğrulama/test bölmesi: bir grubun tüm görüntüleri aynı bölüme düşer.
    Gruplar karıştırılıp görüntü sayısı oranlara ulaşana kadar sırayla doldurulur. Aynı tohum -> aynı sonuç."""
    from collections import Counter

    boyut = Counter(grup_anahtari(o["goruntu"], kural) for o in ornekler)
    gruplar = sorted(boyut)
    random.Random(tohum).shuffle(gruplar)
    toplam, birikim, bolum = len(ornekler), 0, {}
    for gr in gruplar:
        oran = birikim / toplam
        bolum[gr] = "egitim" if oran < oranlar[0] else ("dogrulama" if oran < oranlar[0] + oranlar[1] else "test")
        birikim += boyut[gr]
    for o in ornekler:
        o["grup"] = grup_anahtari(o["goruntu"], kural)
        o["bolum"] = bolum[o["grup"]]
    return ornekler


def bol_dengeli(ornekler: list[dict], kural: str, sayilar: dict, oranlar=(0.70, 0.15, 0.15),
                deneme: int = 3000, en_az_grup: int = 3) -> tuple[list[dict], dict]:
    """Katmanlı gruplu bölme (stratified group split): gruplar asla bölünmez; birçok karıştırma
    denenir ve doğrulama/test bölümlerinde görüntü, çatlak ve çukur ORANLARI hedefe en yakın olan seçilir.
    Yalnızca etiket sayılarına bakılır (model sonucu kullanılmaz), seçim tohumdan bağımsız ve tekrarlanabilirdir.
    sayilar: {goruntu: {"catlak": pozitif kutu sayısı, "cukur": ...}}"""
    olcutler = ("goruntu", "catlak", "cukur")
    toplam = {"goruntu": len(ornekler), **{g: sum(v[g] for v in sayilar.values()) for g in ("catlak", "cukur")}}
    hedef = {"dogrulama": oranlar[1], "test": oranlar[2]}
    en_iyi = None
    for tohum in range(deneme):
        aday = bol([dict(o) for o in ornekler], kural, oranlar, tohum)
        puan, bilgi = 0.0, {}
        for bolum, h in hedef.items():
            secili = [o for o in aday if o["bolum"] == bolum]
            pay = {"goruntu": len(secili) / toplam["goruntu"],
                   **{g: sum(sayilar[o["goruntu"]][g] for o in secili) / max(1, toplam[g]) for g in ("catlak", "cukur")}}
            puan += sum(abs(pay[m] - h) / h for m in olcutler)
            gs = len({o["grup"] for o in secili})
            puan += 10.0 * max(0, en_az_grup - gs)
            bilgi[bolum] = {"pay": pay, "grup": gs}
        if en_iyi is None or puan < en_iyi[0] - 1e-12:
            en_iyi = (puan, tohum, aday, bilgi)
    puan, tohum, aday, bilgi = en_iyi
    return aday, {"secilen_karistirma": tohum, "sapma_puani": puan, "denenen": deneme, "paylar": bilgi}


def csv_yaz(yol: Path, satirlar: list[dict]) -> None:
    yol.parent.mkdir(parents=True, exist_ok=True)
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)


def csv_oku(yol: Path) -> list[dict]:
    with open(yol, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- görüntü / maske
def goruntu_oku(yol: Path) -> np.ndarray:
    from PIL import Image, ImageOps

    return np.asarray(ImageOps.exif_transpose(Image.open(yol)).convert("RGB"))


def maske_oku(yol: Path | str, sekil: tuple[int, int] | None = None) -> np.ndarray:
    """İkili maske (bool). Dosya yoksa boş maske döner (sekil verilmeli)."""
    from PIL import Image

    if not yol or not Path(yol).exists():
        return np.zeros(sekil, dtype=bool)
    a = np.asarray(Image.open(yol))
    # Maskeler 3 kanallı (RGB) geliyor: herhangi bir kanal parlaksa hasar say (renkli maskede gri dönüşüm pikselleri kaçırabilir)
    m = (a[..., :3].max(-1) if a.ndim == 3 else a) > 127
    if sekil is not None and m.shape != sekil:
        m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((sekil[1], sekil[0]), Image.NEAREST)) > 127
    return m


def maskeden_kutular(maske: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Maskedeki hasar parçalarından kutu üretir: yakın parçalar birleştirilir, çok küçükler atılır.
    Bu kutular hem segmentasyon eğitim kırpıntıları hem de YOLO değerlendirmesindeki 'gerçek kutular' içindir."""
    import cv2

    h, w = maske.shape
    if not maske.any():
        return []
    k = max(3, int(BIRLESTIRME_ORANI * min(h, w)) | 1)
    genis = cv2.dilate(maske.astype(np.uint8), np.ones((k, k), np.uint8))
    n, etiket, _, _ = cv2.connectedComponentsWithStats(genis, connectivity=8)
    kutular = []
    for i in range(1, n):
        parca = (etiket == i) & maske
        if parca.sum() < EN_KUCUK_BILESEN * h * w:
            continue
        ys, xs = np.nonzero(parca)
        kutular.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    return kutular


# ---------------------------------------------------------------- metrikler
class PikselSayaci:
    """Mikro (tüm pikseller toplanarak) IoU, Dice, precision, recall. Boş-boş kırpıntılar sonucu bozmaz."""

    def __init__(self):
        self.tp = self.fp = self.fn = 0

    def ekle(self, tahmin: np.ndarray, gercek: np.ndarray) -> None:
        tahmin, gercek = tahmin.astype(bool), gercek.astype(bool)
        self.tp += int((tahmin & gercek).sum())
        self.fp += int((tahmin & ~gercek).sum())
        self.fn += int((~tahmin & gercek).sum())

    def sonuc(self) -> dict:
        tp, fp, fn = self.tp, self.fp, self.fn
        bol_ = lambda a, b: a / b if b else 0.0  # noqa: E731
        return {"IoU": bol_(tp, tp + fp + fn), "Dice": bol_(2 * tp, 2 * tp + fp + fn),
                "Precision": bol_(tp, tp + fp), "Recall": bol_(tp, tp + fn)}


def kutu_iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    ic = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    bir = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ic
    return ic / bir if bir > 0 else 0.0


def ortalama_hassasiyet(tahminler: list[tuple], gercekler: dict, esik: float) -> float:
    """COCO tarzı 101 noktalı AP. tahminler: [(goruntu_id, guven, kutu)], gercekler: {goruntu_id: [kutu,...]}."""
    toplam_gercek = sum(len(v) for v in gercekler.values())
    if toplam_gercek == 0:
        return float("nan")
    kullanildi = {g: np.zeros(len(v), bool) for g, v in gercekler.items()}
    tp = []
    for gid, _, kutu in sorted(tahminler, key=lambda t: -t[1]):
        gk = gercekler.get(gid, [])
        en_iyi, en_iyi_i = 0.0, -1
        for i, g in enumerate(gk):
            if not kullanildi[gid][i]:
                v = kutu_iou(kutu, g)
                if v > en_iyi:
                    en_iyi, en_iyi_i = v, i
        if en_iyi >= esik:
            kullanildi[gid][en_iyi_i] = True
            tp.append(1)
        else:
            tp.append(0)
    if not tp:
        return 0.0
    tp = np.array(tp)
    tp_c, fp_c = np.cumsum(tp), np.cumsum(1 - tp)
    recall = tp_c / toplam_gercek
    precision = tp_c / (tp_c + fp_c)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    noktalar = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, noktalar, side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in idx]))


def md_tablo(satirlar: list[dict], ondalik: int = 3) -> str:
    if not satirlar:
        return "_(veri yok)_\n"
    basliklar = list(satirlar[0].keys())
    bicim = lambda v: f"{v:.{ondalik}f}" if isinstance(v, float) else str(v)  # noqa: E731
    out = ["| " + " | ".join(basliklar) + " |", "|" + "---|" * len(basliklar)]
    out += ["| " + " | ".join(bicim(s[b]) for b in basliklar) + " |" for s in satirlar]
    return "\n".join(out) + "\n"
