"""3. adım: segmentasyon modellerini karşılaştır.

    python egitim/seg_degerlendir.py --kaynak <veri> --bolum dogrulama     # model SEÇİMİ -> models/seg/secim.json
    python egitim/seg_degerlendir.py --kaynak <veri> --bolum test --son-olcum   # yalnızca EN SONDA, bir kez

Kırpıntılar veri hazırlamada maskeden üretilen kutulardır (YOLO hatası burada yoktur; YOLO dahil sonuç için
uctan_uca.py). Metrikler mikro ortalamadır: tüm kırpıntıların pikselleri toplanarak hesaplanır.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from ortak import SEG_MODEL_DIZIN, SONUC_DIZIN, PikselSayaci, csv_oku, md_tablo, seg
from veri_kumesi import KirpintiKumesi

TEST_KILIDI = SONUC_DIZIN / "TEST_KULLANILDI.txt"


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", required=True, type=Path)
    ap.add_argument("--bolum", required=True, choices=["dogrulama", "test"])
    ap.add_argument("--son-olcum", action="store_true", help="test bölümünü kullanmak için gerekli onay")
    a = ap.parse_args()
    if a.bolum == "test":
        if not a.son_olcum:
            raise SystemExit("Test bölümü yalnızca son ölçümde kullanılır: --son-olcum ekleyin.")
        if not (SEG_MODEL_DIZIN / "secim.json").exists():
            raise SystemExit("Önce doğrulama bölümünde model seçimi yapın (--bolum dogrulama).")
        if TEST_KILIDI.exists():
            print(f"UYARI: test daha önce kullanılmış ({TEST_KILIDI.read_text(encoding='utf-8').strip()}). "
                  "Bu sonuçlara bakıp model değiştirirseniz test artık bağımsız değildir.")

    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    satirlar = [s for s in csv_oku(SONUC_DIZIN / "veri" / "kutular.csv") if s["bolum"] == a.bolum]
    modeller, notlar = {}, []
    tablo = []
    for gorev in seg.GOREVLER:
        kume = KirpintiKumesi([s for s in satirlar if s["gorev"] == gorev], a.kaynak, False)
        kirpintilar = [kume.kirp(i) for i in range(len(kume))]
        for mimari in seg.MIMARILER:
            dosya = SEG_MODEL_DIZIN / f"{gorev}_{mimari}.pt"
            if not dosya.exists():
                notlar.append(f"{dosya.name} yok, atlandı")
                continue
            ck = torch.load(str(dosya), map_location="cpu", weights_only=True)
            ag = seg.model_olustur(mimari, ck.get("encoder", "resnet34"), None)
            ag.load_state_dict(ck["state_dict"])
            sm = seg.SegModel(gorev, mimari, ag.eval().to(cihaz))
            sayac = PikselSayaci()
            for i in range(0, len(kirpintilar), 16):
                parca = kirpintilar[i:i + 16]
                for tahmin, (_, gercek) in zip(seg.tahmin_et(sm, [k for k, _ in parca], cihaz), parca):
                    sayac.ekle(tahmin, gercek)
            tablo.append({"Görev": gorev, "Model": seg.MIMARI_AD[mimari], "Kırpıntı": len(kirpintilar), **sayac.sonuc()})
            modeller.setdefault(gorev, []).append((sayac.sonuc()["IoU"], mimari))

    SONUC_DIZIN.mkdir(exist_ok=True)
    baslik = f"# Segmentasyon sonuçları — {a.bolum} bölümü\n\n" + (("Notlar: " + "; ".join(notlar) + "\n\n") if notlar else "")
    metin = baslik + md_tablo(tablo, 4)
    if a.bolum == "dogrulama":
        secim = {g: max(v)[1] for g, v in modeller.items()}
        tam = {g: secim.get(g, seg.VARSAYILAN_SECIM[g]) for g in seg.GOREVLER}
        (SEG_MODEL_DIZIN / "secim.json").write_text(json.dumps(tam, indent=1), encoding="utf-8")
        metin += "\n## Seçim (doğrulama IoU'su en yüksek olan)\n\n" + "".join(
            f"- {g}: **{seg.MIMARI_AD[m]}**" + ("" if g in secim else " (eğitilmiş model yok, varsayılan)") + "\n"
            for g, m in tam.items())
    else:
        secim = json.loads((SEG_MODEL_DIZIN / "secim.json").read_text(encoding="utf-8"))
        metin += "\nUygulamada kullanılan (doğrulamada seçilen): " + ", ".join(
            f"{g} → {seg.MIMARI_AD[m]}" for g, m in secim.items()) + "\n"
        with open(TEST_KILIDI, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M} seg_degerlendir.py\n")
    yol = SONUC_DIZIN / f"seg_{a.bolum}.md"
    yol.write_text(metin, encoding="utf-8")
    print(metin)
    print(f"-> {yol}")


if __name__ == "__main__":
    main()
