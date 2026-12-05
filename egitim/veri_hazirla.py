"""1. adım: veri setini tara, SABİT eğitim/doğrulama/test bölmesini yaz, kırpıntı kutularını üret.

    python egitim/veri_hazirla.py --kaynak /kaggle/working/veri --grup yol

Çıktılar (sonuclar/veri/):
    bolunme.csv   her görüntünün bölümü (egitim / dogrulama / test) — bir kez yazılır, sonra DEĞİŞMEZ
    kutular.csv   segmentasyon kırpıntıları: bölüm, görev, görüntü, maske, kutu, tip (pozitif / negatif)
    ozet.md       sayılar (rapor için)

Bölme gruplara göre yapılır (--grup): aynı yoldan ardışık kareler farklı bölümlere düşerse test sonucu
şişer (veri sızıntısı). Önce `--sadece-incele` ile klasör yapısına bakıp doğru grup kuralını seçin.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from ortak import (SONUC_DIZIN, bol, bol_dengeli, csv_oku, csv_yaz, goruntu_oku, maske_oku, maskeden_kutular, md_tablo,
                   ornekleri_bul)

NEGATIF_ORANI = 0.2  # pozitif kırpıntı başına bu kadar "hasarsız" kırpıntı (YOLO'nun yanlış alarmlarını taklit eder)


def negatif_kutu(maske, rastgele: random.Random, deneme: int = 20):
    h, w = maske.shape
    for _ in range(deneme):
        bw, bh = rastgele.randint(w // 10, w // 3), rastgele.randint(h // 10, h // 3)
        x1, y1 = rastgele.randint(0, w - bw), rastgele.randint(0, h - bh)
        if not maske[y1:y1 + bh, x1:x1 + bw].any():
            return (x1, y1, x1 + bw, y1 + bh)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", required=True, type=Path, help="veri setinin açıldığı klasör")
    ap.add_argument("--cikti", type=Path, default=SONUC_DIZIN / "veri")
    ap.add_argument("--grup", choices=["yol", "klasor", "onek", "tekil"], default="yol")
    ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--sadece-incele", action="store_true", help="bölme yazmadan klasör/grup yapısını göster")
    ap.add_argument("--zorla", action="store_true", help="var olan bolunme.csv'nin üzerine yaz (önerilmez)")
    ap.add_argument("--dengesiz", action="store_true", help="sınıf dengesi gözetmeden yalnızca gruplu böl")
    a = ap.parse_args()

    ornekler = ornekleri_bul(a.kaynak)
    if not ornekler:
        raise SystemExit(f"{a.kaynak} içinde *_RAW.jpg bulunamadı. Klasör yolunu kontrol edin.")
    print(f"{len(ornekler)} görüntü bulundu. Örnek: {ornekler[0]}")
    from ortak import grup_anahtari
    for kural in ("yol", "klasor", "onek", "tekil"):
        gruplar = Counter(grup_anahtari(o["goruntu"], kural) for o in ornekler)
        uymayan = sum(1 for g in gruplar if g.startswith("?")) if kural == "yol" else 0
        print(f"  grup kuralı '{kural}': {len(gruplar)} grup, en büyük grup {max(gruplar.values())} görüntü"
              + (f", desene uymayan {uymayan} görüntü" if uymayan else ""))
    uymayanlar = [o["goruntu"] for o in ornekler if grup_anahtari(o["goruntu"], "yol").startswith("?")]
    if uymayanlar:
        print("  desene uymayanlar (her biri ayrı grup olur):", *uymayanlar[:10], sep="\n    ")
    if a.sadece_incele:
        return

    # 1) her görüntü için maskelerden pozitif kutular (bölmeden ÖNCE: dengeli bölme sayıları kullanır)
    pozitif, boyut = {}, {}
    for i, o in enumerate(ornekler):
        h, w = goruntu_oku(a.kaynak / o["goruntu"]).shape[:2]
        boyut[o["goruntu"]] = (h, w)
        pozitif[o["goruntu"]] = {g: (maskeden_kutular(maske_oku(a.kaynak / o[g], (h, w))) if o[g] else [])
                                 for g in ("catlak", "cukur")}
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(ornekler)} görüntü işlendi")
    sayilar = {k: {g: len(v[g]) for g in v} for k, v in pozitif.items()}

    # 2) bölme: bir kez yazılır, sonra değişmez
    bolunme_yolu = a.cikti / "bolunme.csv"
    bilgi_yolu = a.cikti / "bolunme_bilgi.json"
    if bolunme_yolu.exists() and not a.zorla:
        print(f"{bolunme_yolu} zaten var; SABİT bölme korunuyor (yeniden bölmek için --zorla).")
        ornekler = csv_oku(bolunme_yolu)
        bilgi = json.loads(bilgi_yolu.read_text(encoding="utf-8")) if bilgi_yolu.exists() else {}
    else:
        if a.dengesiz:
            ornekler, bilgi = bol(ornekler, a.grup, tohum=a.tohum), {"yontem": "gruplu", "tohum": a.tohum}
        else:
            ornekler, bilgi = bol_dengeli(ornekler, a.grup, sayilar)
            bilgi["yontem"] = "katmanli_gruplu"
        bilgi["grup_kurali"] = a.grup
        csv_yaz(bolunme_yolu, ornekler)
        bilgi_yolu.write_text(json.dumps(bilgi, ensure_ascii=False, indent=1), encoding="utf-8")

    # 3) kırpıntı kutuları (+ hasarsız negatifler), görüntü sırası sabit -> tekrarlanabilir
    rastgele = random.Random(a.tohum)
    kutular = []
    for o in ornekler:
        h, w = boyut[o["goruntu"]]
        for gorev in ("catlak", "cukur"):
            if not o[gorev]:
                continue
            poz = pozitif[o["goruntu"]][gorev]
            for k in poz:
                kutular.append({"bolum": o["bolum"], "gorev": gorev, "goruntu": o["goruntu"], "maske": o[gorev],
                                "x1": k[0], "y1": k[1], "x2": k[2], "y2": k[3], "tip": "pozitif"})
            n_neg = sum(rastgele.random() < NEGATIF_ORANI for _ in poz)
            if n_neg:
                maske = maske_oku(a.kaynak / o[gorev], (h, w))
                for _ in range(n_neg):
                    k = negatif_kutu(maske, rastgele)
                    if k:
                        kutular.append({"bolum": o["bolum"], "gorev": gorev, "goruntu": o["goruntu"], "maske": o[gorev],
                                        "x1": k[0], "y1": k[1], "x2": k[2], "y2": k[3], "tip": "negatif"})
    csv_yaz(a.cikti / "kutular.csv", kutular)

    tablo = []
    for bolum in ("egitim", "dogrulama", "test"):
        secili = [o for o in ornekler if o["bolum"] == bolum]
        satir = {"Bölüm": bolum, "Görüntü": len(secili), "Grup": len({o["grup"] for o in secili}),
                 "Çukurlu görüntü": sum(sayilar[o["goruntu"]]["cukur"] > 0 for o in secili)}
        for gorev in ("catlak", "cukur"):
            satir[f"{gorev} kırpıntı (+)"] = sum(k["bolum"] == bolum and k["gorev"] == gorev and k["tip"] == "pozitif" for k in kutular)
            satir[f"{gorev} kırpıntı (-)"] = sum(k["bolum"] == bolum and k["gorev"] == gorev and k["tip"] == "negatif" for k in kutular)
        tablo.append(satir)
    yontem = ("Katmanlı gruplu bölme (gruplar bölünmez; görüntü/çatlak/çukur oranları dengelendi, "
              f"{bilgi.get('denenen', '?')} karıştırma denendi, seçilen #{bilgi.get('secilen_karistirma', '?')})"
              if bilgi.get("yontem") == "katmanli_gruplu" else f"Gruplu bölme, tohum {bilgi.get('tohum', a.tohum)}")
    ozet = (f"# Veri bölmesi\n\nGrup kuralı: `{bilgi.get('grup_kurali', a.grup)}` · {yontem}\n\n" + md_tablo(tablo))
    (a.cikti / "ozet.md").write_text(ozet, encoding="utf-8")
    print(ozet)


if __name__ == "__main__":
    main()
