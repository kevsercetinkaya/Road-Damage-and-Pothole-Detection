"""Veri seti DIŞI fotoğraflarla kontrol (ör. ornek/gercek/ altındaki telefon fotoğrafları).

    python egitim/dis_kontrol.py --klasor ornek/gercek            # uygulamadaki modellerle
    python egitim/dis_kontrol.py --klasor ornek/gercek --yolo models/yolo_ince_ayar.pt --ad ilk_model

Uygulamayla birebir aynı akış kullanılır (kucult 1600, tespit_et eşik 0.30, maskeleri_ciz + kutulari_ciz, skor).
Bu fotoğraflar eğitimde ve model seçiminde KULLANILMAZ; yalnızca rapor için önce/sonra karşılaştırmasıdır.
Klasör adı (cukur / catlak / saglam_yol ...) beklenen tür olarak tabloya yazılır.
Çıktı: sonuclar/dis_kontrol/<ad>.md ve sonuclar/dis_kontrol/<ad>/*.jpg (maskeli görseller).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ortak import GORUNTU_UZANTI, SONUC_DIZIN, md_tablo

BEKLENEN = {"cukur": "Çukur", "catlak": "Yol hasarı", "saglam_yol": "Sorun bulunamadı"}


def main():
    from cekirdek import skor, yolo_tespit as yt
    from cekirdek.yardimci import kucult, kutulari_ciz, maskeleri_ciz, pil_oku

    ap = argparse.ArgumentParser()
    ap.add_argument("--klasor", type=Path, required=True)
    ap.add_argument("--yolo", type=Path, default=None, help="farklı bir YOLO ağırlığıyla dene (varsayılan: uygulamanınki)")
    ap.add_argument("--ad", default="uygulama")
    ap.add_argument("--guven", type=float, default=0.30)
    a = ap.parse_args()

    m, bilgi = yt.model_yukle()
    if m is None:
        raise SystemExit(bilgi)
    if a.yolo:
        from ultralytics import YOLO
        m.hasar = YOLO(str(a.yolo))
        bilgi += f"\nYOLO değiştirildi: {a.yolo}"
    yt.isit(m)
    cikti = SONUC_DIZIN / "dis_kontrol" / a.ad
    cikti.mkdir(parents=True, exist_ok=True)

    satirlar, dogru = [], 0
    for f in sorted(p for p in a.klasor.rglob("*") if p.suffix.lower() in GORUNTU_UZANTI):
        im = kucult(pil_oku(f.read_bytes()), 1600)
        r = yt.tespit_et(m, im, a.guven)
        s = skor.hesapla(r["tespitler"], tur=r["tur"])
        beklenen = BEKLENEN.get(f.parent.name, "?")
        dogru += r["tur"] == beklenen
        renk = {yt.CUKUR: (220, 38, 38), yt.HASAR: (234, 88, 12)}.get(r["tur"], (100, 116, 139))
        kutulari_ciz(maskeleri_ciz(im, r["tespitler"]), r["tespitler"], renk=renk).save(cikti / f"{f.stem}.jpg", quality=85)
        satirlar.append({
            "Fotoğraf": f.name, "Beklenen": beklenen, "Sonuç": r["tur"], "Güven": round(r["guven"], 2),
            "Kutular": ", ".join(f'{t["tur_tr"]} {t["guven"]:.2f}' for t in r["tespitler"]) or "-",
            "Hasarlı piksel %": round((r["hasarli_piksel_orani"] or 0) * 100, 2), "Skor": s["skor"], "Öncelik": s["oncelik"]})
    metin = (f"# Veri seti dışı kontrol — {a.ad}\n\n{bilgi}\n\nGüven eşiği {a.guven}. "
             f"Türü beklenenle aynı: **{dogru}/{len(satirlar)}**. Görseller: `{cikti.relative_to(SONUC_DIZIN.parent).as_posix()}/`\n\n"
             + md_tablo(satirlar, 2))
    yol = SONUC_DIZIN / "dis_kontrol" / f"{a.ad}.md"
    yol.write_text(metin, encoding="utf-8")
    print(metin)
    print(f"-> {yol}")


if __name__ == "__main__":
    main()
