"""5. adım: tüm sistemi (YOLO -> kırp -> U-Net/DeepLabv3+ -> geri yerleştir) test bölümünde ölç.

    python egitim/uctan_uca.py --kaynak <veri> --bolum test --son-olcum

- Uygulamanın kullandığı fonksiyonun AYNISI çağrılır: cekirdek.yolo_tespit.tespit_et
- Tam fotoğraf maskesi, gerçek maske ile karşılaştırılır. YOLO'nun kaçırdığı hasarın pikselleri
  tahminde olmadığı için yanlış negatif (FN) sayılır; yani YOLO hataları sonuca dahildir.
- Fotoğraf başına süre (YOLO + segmentasyon) ölçülür; ilk birkaç fotoğraf ısınma olarak sayılmaz.
- Örnek görseller sonuclar/gorseller/ klasörüne yazılır.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ortak import SONUC_DIZIN, PikselSayaci, csv_oku, goruntu_oku, maske_oku, md_tablo, seg

ISINMA = 3


def gorsel(im, gercek: dict, tespitler: list, yol: Path):
    """Yan yana: orijinal | gerçek maske (yeşil) | sistem çıktısı (kutu + maske)."""
    from PIL import Image

    from cekirdek.yardimci import kutulari_ciz, maskeleri_ciz

    dizi = np.asarray(im).astype(np.float32).copy()
    for gorev, renk in (("catlak", (34, 197, 94)), ("cukur", (21, 128, 61))):
        mk = gercek[gorev]
        dizi[mk] = 0.5 * dizi[mk] + 0.5 * np.array(renk)
    gt = Image.fromarray(dizi.astype(np.uint8))
    tah = kutulari_ciz(maskeleri_ciz(im, tespitler), tespitler)
    w, h = im.size
    tuval = Image.new("RGB", (w * 3, h), "white")
    for i, p in enumerate((im, gt, tah)):
        tuval.paste(p, (i * w, 0))
    tuval.thumbnail((1800, 1800))
    tuval.save(yol, quality=88)


def main():
    from PIL import Image

    from cekirdek import yolo_tespit as yt
    from cekirdek.yardimci import kucult

    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", required=True, type=Path)
    ap.add_argument("--bolum", default="test", choices=["dogrulama", "test"])
    ap.add_argument("--son-olcum", action="store_true")
    ap.add_argument("--guven", type=float, default=0.30)
    ap.add_argument("--gorsel-sayisi", type=int, default=12)
    a = ap.parse_args()
    if a.bolum == "test" and not a.son_olcum:
        raise SystemExit("Test bölümü yalnızca son ölçümde kullanılır: --son-olcum ekleyin.")

    m, bilgi = yt.model_yukle()
    if m is None:
        raise SystemExit(bilgi)
    print(bilgi, *m.notlar, sep="\n")
    yt.isit(m)
    ornekler = [o for o in csv_oku(SONUC_DIZIN / "veri" / "bolunme.csv") if o["bolum"] == a.bolum]
    sayac = {"catlak": PikselSayaci(), "cukur": PikselSayaci()}
    sureler, kayitlar = [], []
    gorsel_dizin = SONUC_DIZIN / "gorseller"
    gorsel_dizin.mkdir(parents=True, exist_ok=True)
    adim = max(1, len(ornekler) // max(1, a.gorsel_sayisi))
    for i, o in enumerate(ornekler):
        im = kucult(Image.fromarray(goruntu_oku(a.kaynak / o["goruntu"])), 1600)
        w, h = im.size
        sonuc = yt.tespit_et(m, im, a.guven)
        if i >= ISINMA:
            sureler.append((sonuc["sure_ms"], sonuc["sure_yolo_ms"], sonuc["sure_seg_ms"]))
        gercek = {g: maske_oku(a.kaynak / o[g] if o[g] else "", (h, w)) for g in ("catlak", "cukur")}
        for g in ("catlak", "cukur"):
            sayac[g].ekle(yt.tam_maske(sonuc["tespitler"], w, h, g), gercek[g])
        kayitlar.append({"goruntu": o["goruntu"], "tur": sonuc["tur"], "kutu": len(sonuc["tespitler"]),
                         "piksel_orani": sonuc["hasarli_piksel_orani"] or 0.0,
                         "gercek_piksel_orani": float((gercek["catlak"] | gercek["cukur"]).mean())})
        if i % adim == 0 and len(list(gorsel_dizin.glob("*.jpg"))) < a.gorsel_sayisi:
            gorsel(im, gercek, sonuc["tespitler"], gorsel_dizin / f"{i:04d}_{Path(o['goruntu']).stem}.jpg")
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(ornekler)}")

    tablo = [{"Görev": g, "Model": seg.MIMARI_AD[m.seg[g].mimari] if g in m.seg else "yok", **sayac[g].sonuc()}
             for g in ("catlak", "cukur")]
    s = np.array(sureler) if sureler else np.zeros((1, 3))
    import torch
    cihaz_adi = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    sure_tablo = [{"Ölçüm": ad, "Ortalama ms": float(s[:, j].mean()), "Medyan ms": float(np.median(s[:, j])),
                   "p95 ms": float(np.percentile(s[:, j], 95))}
                  for j, ad in enumerate(("Toplam", "YOLO", "Segmentasyon"))]
    metin = (f"# Uçtan uca sonuç — {a.bolum} ({len(ornekler)} fotoğraf, YOLO güven eşiği {a.guven})\n\n"
             "YOLO'nun kaçırdığı hasar pikselleri yanlış negatif sayılmıştır.\n\n" + md_tablo(tablo, 4)
             + f"\n## Fotoğraf başına süre ({cihaz_adi}, ilk {ISINMA} fotoğraf ısınma, {len(sureler)} ölçüm)\n\n"
             + md_tablo(sure_tablo, 1))
    (SONUC_DIZIN / f"uctan_uca_{a.bolum}.md").write_text(metin, encoding="utf-8")
    from ortak import csv_yaz
    csv_yaz(SONUC_DIZIN / f"uctan_uca_{a.bolum}_fotograflar.csv", kayitlar)
    if a.bolum == "test":
        from datetime import datetime
        with open(SONUC_DIZIN / "TEST_KULLANILDI.txt", "a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M} uctan_uca.py\n")
    print(metin)


if __name__ == "__main__":
    main()
