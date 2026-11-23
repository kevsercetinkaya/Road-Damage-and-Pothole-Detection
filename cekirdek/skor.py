"""Yol Sağlık Skoru ve öncelik hesabı (sezgisel, açıklanabilir formül).

Her tespit için şiddet:   s = ağırlık(sınıf) * min(1, alan_oranı / 0.10)
  - alan_oranı: kutu alanı / görüntü alanı. Görüntünün %10'unu kaplayan hasar "tam şiddet" sayılır.
Toplam hasar:            H = min(1, Σ s)
Yol Sağlık Skoru:        100 - 100*H      (100 = sağlam, 0 = çok kötü)
Öncelik (skora göre):    < 40 Yüksek,  < 70 Orta,  aksi Düşük
Çukur varsa öncelik en az "Orta" olur (sürüş güvenliği). Su birikintisi ağırlığı 0.5.
"""
from __future__ import annotations

AGIRLIK = {
    "cukur": 1.0,
    "timsah": 0.8,
    "enine": 0.5,
    "boyuna": 0.4,
    "catlak": 0.4,
    "diger": 0.3,
    "su": 0.5,
}
TAM_SIDDET_ALANI = 0.10
EN_AZ_GUVEN = 0.0


def tespit_siddeti(t: dict) -> float:
    w = AGIRLIK.get(t["sinif"], 0.3)
    return w * min(1.0, t["alan_orani"] / TAM_SIDDET_ALANI)


def oncelik_etiketi(skor: float) -> str:
    if skor < 40:
        return "Yüksek"
    if skor < 70:
        return "Orta"
    return "Düşük"


def hesapla(tespitler: list[dict], tur: str | None = None) -> dict:
    """tur: yapay zekânın/kullanıcının belirlediği nihai tür (Çukur, Yol hasarı, Su birikintisi)."""
    toplam = sum(tespit_siddeti(t) for t in tespitler)
    hasar = min(1.0, toplam)
    skor = round(100 - 100 * hasar, 1)
    oncelik = oncelik_etiketi(skor)
    if (tur == "Çukur" or any(t["sinif"] == "cukur" for t in tespitler)) and oncelik == "Düşük":
        oncelik = "Orta"
    sayim: dict[str, int] = {}
    for t in tespitler:
        sayim[t["tur_tr"]] = sayim.get(t["tur_tr"], 0) + 1
    return {"skor": skor, "oncelik": oncelik, "sayim": sayim, "adet": len(tespitler)}
