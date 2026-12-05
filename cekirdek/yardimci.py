"""Ortak yardımcılar: yollar, font, çizim (Türkçe karakter destekli), EXIF/GPS, mesafe."""
from __future__ import annotations

import io
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

KOK = Path(__file__).resolve().parent.parent
FONT_NORMAL = KOK / "fonts" / "DejaVuSans.ttf"
FONT_KALIN = KOK / "fonts" / "DejaVuSans-Bold.ttf"
ESKI_FOTO_DIZIN = KOK / "data" / "fotograflar"  # yalnızca eski kurulumlardan taşıma için; yeni fotoğraflar veritabanında
OUTBOX_DIZIN = KOK / "outbox"
MODEL_DIZIN = Path(os.environ.get("YH_MODELLER", KOK / "models"))  # deneme/değerlendirme için değiştirilebilir

RENKLER = {  # RGB
    "Yüksek": (220, 38, 38),
    "Orta": (234, 179, 8),
    "Düşük": (34, 197, 94),
}


def font(boyut: int = 16, kalin: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_KALIN if kalin else FONT_NORMAL), boyut)


def pil_oku(kaynak) -> Image.Image:
    """Dosya yolu / bytes / UploadedFile -> EXIF yönü düzeltilmiş RGB PIL görüntüsü."""
    if isinstance(kaynak, (str, Path)):
        im = Image.open(kaynak)
    elif isinstance(kaynak, (bytes, bytearray)):
        im = Image.open(io.BytesIO(kaynak))
    else:
        im = Image.open(kaynak)
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def pil_to_bgr(im: Image.Image) -> np.ndarray:
    return np.array(im)[:, :, ::-1].copy()


def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    if bgr.ndim == 2:
        return Image.fromarray(bgr).convert("RGB")
    return Image.fromarray(bgr[:, :, ::-1])


def kucult(im: Image.Image, max_kenar: int = 960) -> Image.Image:
    w, h = im.size
    olcek = max_kenar / max(w, h)
    if olcek >= 1:
        return im
    return im.resize((int(w * olcek), int(h * olcek)), Image.LANCZOS)


EN_AZ_MASKE_ORANI = 0.005  # maske YOLO kutusunun %0.5'inden azsa segmentasyon "bulamadı" sayılır, kutu çizilir


def _maske_siniri(t: dict) -> tuple[int, int, int, int] | None:
    """Maskeli piksellerin fotoğraftaki sınırı (x1, y1, x2, y2); maske yoksa veya neredeyse boşsa None."""
    mk = t.get("maske")
    x1, y1, x2, y2 = t["kutu"]
    if mk is None or mk.sum() < EN_AZ_MASKE_ORANI * max(1, (x2 - x1) * (y2 - y1)):
        return None
    ys, xs = np.nonzero(mk)
    ox, oy = t["maske_kutu"][:2]
    return ox + int(xs.min()), oy + int(ys.min()), ox + int(xs.max()) + 1, oy + int(ys.max()) + 1


def kutulari_ciz(im: Image.Image, tespitler: list[dict], renk=(220, 38, 38)) -> Image.Image:
    """Tespit kutularını Türkçe etiketlerle çizer.

    Çatlaklar kutuyla değil, maskeleri_ciz'in boyadığı piksellerle gösterilir: maskesi doluysa kutu çizilmez,
    yalnızca etiket boyanan bölgenin sol üstüne konur. Maskesi boşsa ya da kutunun %0.5'inden azsa (segmentasyon
bulamadıysa) tespit görünmez kalmasın diye kutu çizilir."""
    im = im.copy()
    d = ImageDraw.Draw(im)
    f = font(max(14, im.size[0] // 55), kalin=True)
    for t in tespitler:
        sinir = _maske_siniri(t) if t.get("seg_gorevi") == "catlak" else None
        if sinir is not None:
            x1, y1, x2, y2 = sinir
        else:
            x1, y1, x2, y2 = t["kutu"]
            d.rectangle([x1, y1, x2, y2], outline=renk, width=max(2, im.size[0] // 300))
        etiket = t["tur_tr"]  # güven skoru gösterilmez (kullanıcı alan oranı / olasılık sanıyordu)
        tb = d.textbbox((0, 0), etiket, font=f)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, y1 - th - 8)
        etiket_renk = MASKE_RENK["catlak"] if sinir is not None else renk
        d.rectangle([x1, ty, x1 + tw + 8, ty + th + 8], fill=etiket_renk)
        d.text((x1 + 4, ty + 2), etiket, fill=(255, 255, 255), font=f)
    return im


MASKE_RENK = {"catlak": (234, 88, 12), "cukur": (220, 38, 38)}  # RGB
MASKE_SAYDAMLIK = {"catlak": 0.85}  # çatlaklar ince ve kutusuz gösterildiği için daha koyu boyanır


def maskeleri_ciz(im: Image.Image, tespitler: list[dict], saydamlik: float = 0.5) -> Image.Image:
    """Segmentasyon maskelerini yarı saydam renkle fotoğrafın üstüne boyar (maskesi olmayan tespitleri atlar).
    Çatlak maskeleri MASKE_SAYDAMLIK'taki daha yüksek oranla boyanır."""
    dizi = np.asarray(im.convert("RGB")).astype(np.float32)
    for t in tespitler:
        if t.get("maske") is None:
            continue
        x1, y1, x2, y2 = t["maske_kutu"]
        bolge = dizi[y1:y2, x1:x2]
        renk = np.array(MASKE_RENK.get(t.get("seg_gorevi"), (147, 51, 234)), dtype=np.float32)
        a = MASKE_SAYDAMLIK.get(t.get("seg_gorevi"), saydamlik)
        bolge[t["maske"]] = (1 - a) * bolge[t["maske"]] + a * renk
    return Image.fromarray(dizi.clip(0, 255).astype(np.uint8))


def exif_gps(im_kaynak) -> tuple[float, float] | None:
    """Fotoğraf EXIF'inden (enlem, boylam) döndürür; yoksa None."""
    try:
        if isinstance(im_kaynak, (bytes, bytearray)):
            im = Image.open(io.BytesIO(im_kaynak))
        else:
            im = Image.open(im_kaynak)
        gps = im.getexif().get_ifd(0x8825)
        if not gps or 2 not in gps or 4 not in gps:
            return None

        def cevir(dms, ref):
            d, m, s = (float(x) for x in dms)
            v = d + m / 60 + s / 3600
            return -v if ref in ("S", "W") else v

        lat = cevir(gps[2], gps.get(1, "N"))
        lon = cevir(gps[4], gps.get(3, "E"))
        if abs(lat) > 90 or abs(lon) > 180:
            return None
        return lat, lon
    except Exception:
        return None


def exifsiz_jpeg(im: Image.Image, kalite: int = 88) -> bytes:
    """Kişisel veri içerebilecek EXIF'i atarak JPEG bytes üretir (KVKK önlemi)."""
    tamponlu = io.BytesIO()
    temiz = Image.new("RGB", im.size)
    temiz.paste(im)  # piksel kopyalanır, EXIF/metadata kopyalanmaz
    temiz.save(tamponlu, "JPEG", quality=kalite)
    return tamponlu.getvalue()


def mesafe_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine, metre."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0
