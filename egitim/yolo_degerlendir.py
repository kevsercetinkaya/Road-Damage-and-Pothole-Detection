"""YOLO ölçümü (mAP50, mAP50-95, precision, recall) ve eski/yeni model karşılaştırması.

    python egitim/yolo_degerlendir.py --kaynak <veri> --bolum dogrulama --agirlik eski yeni   # SEÇİM
    python egitim/yolo_degerlendir.py --kaynak <veri> --bolum test --son-olcum                 # son ölçüm
    python egitim/yolo_degerlendir.py --kaynak <veri> --gorev cukur --agirlik yeni samdutse
        # yalnızca çukur: hazır çukur modelleri ile karşılaştır; kazanan hazır modelse models/cukur_yolo.pt olur

--agirlik: eski = Hugging Face RDD modeli, yeni = models/yolo_ince_ayar.pt, asfalt = models/yolo_asfalt.pt,
ya da bir .pt yolu. --ek-kok verilirse ek_veri.py kaynakları da ayrı ayrı ölçülür.
Doğrulama bölümünde birden fazla model verilirse kaynakların eşit ağırlıklı ortalama mAP50-95'i (eşitlikte mAP50)
en yüksek olan seçilir ve models/yolo_secim.json'a yazılır; "yeni"/"asfalt" seçilirse models/best.pt'ye kopyalanır (uygulama ve
uctan_uca.py models/best.pt'yi kullanır). Testte --agirlik verilmezse seçilen model ölçülür.

ÖNEMLİ: Bu veri setinde kutu etiketi yoktur. "Gerçek kutular" piksel maskelerinden türetilir
(ortak.maskeden_kutular). İnce ayarlı model bu kutu kuralıyla eğitildiği için kutu metriklerinde eski
modele göre avantajlıdır; adil karşılaştırma için uctan_uca.py'deki piksel metriklerine de bakın.
Sınıflar 2 gruba indirilir: çukur ve çatlak (Longitudinal/Transverse/Alligator/crack). "Other" sayılmaz.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from ortak import (MODEL_DIZIN, SONUC_DIZIN, csv_oku, goruntu_oku, kutu_iou, maske_oku, maskeden_kutular, md_tablo,
                   ortalama_hassasiyet)

MODELLER = MODEL_DIZIN
SECIM = MODELLER / "yolo_secim.json"
ADLAR = {"yeni": "yolo_ince_ayar.pt", "asfalt": "yolo_asfalt.pt"}   # eski: Hugging Face RDD modeli
# Hazır eğitilmiş çukur modelleri (Hugging Face): commit'e sabit + SHA256 denetimi. İçlerindeki pickle çağrıları
# yüklemeden önce tarandı (yalnızca torch / ultralytics / collections / builtins.set, getattr(Detect, "forward")).
HAZIR = {
    "samdutse": ("Samdutse/pothole-yolov8", "80c43b9a2ef0f5c2aed48914041bac8191351e17",
                 "1067a09d37e4e9081164e6d6da337ad66d8ec7a884a6a194e58703beee804aa2"),
}
CUKUR_SECIM = MODELLER / "cukur_secim.json"
CUKUR_MODELI = MODELLER / "cukur_yolo.pt"


def hazir_agirlik(ad: str) -> str:
    import hashlib

    repo, surum, sha = HAZIR[ad]
    yol = MODELLER / repo.replace("/", "__") / "best.pt"
    if not yol.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download(repo, "best.pt", revision=surum, local_dir=str(yol.parent))
    if hashlib.sha256(yol.read_bytes()).hexdigest() != sha:
        raise SystemExit(f"{yol}: SHA256 beklenenden farklı; dosya değişmiş olabilir, kullanılmadı.")
    return str(yol)


def agirlik_yolu(ad: str) -> str:
    if ad == "eski":
        from yolo_ince_ayar import eski_agirlik
        return eski_agirlik()
    if ad in HAZIR:
        return hazir_agirlik(ad)
    if ad in ADLAR:
        yol = MODELLER / ADLAR[ad]
        if not yol.exists():
            raise SystemExit(f"{yol} yok: önce yolo_ince_ayar.py çalıştırın.")
        return str(yol)
    return ad


def ornek_listesi(bolum: str, kaynak: Path, ek_kok: Path | None) -> dict[str, list[dict]]:
    """{kaynak_adı: [{"yol": Path, "gercek": callable(w, h) -> {gorev: [kutu]}}]} — Mendeley + ek veri (varsa)."""
    gruplar: dict[str, list[dict]] = {"mendeley": []}
    for o in csv_oku(SONUC_DIZIN / "veri" / "bolunme.csv"):
        if o["bolum"] == bolum:
            def gercek(w, h, o=o):
                return {g: maskeden_kutular(maske_oku(kaynak / o[g] if o[g] else "", (h, w))) for g in ("cukur", "catlak")}
            gruplar["mendeley"].append({"yol": kaynak / o["goruntu"], "gercek": gercek})
    if ek_kok is not None:
        from ek_veri import ek_ornekler

        for o in ek_ornekler(bolum):
            yol = ek_kok / o["goruntu"]
            if not yol.exists():
                continue
            def gercek(w, h, o=o):
                sx, sy = w / float(o["w"]), h / float(o["h"])  # uygulama boyutuna (kucult) ölçekle
                d = {"cukur": [], "catlak": []}
                for k, x1, y1, x2, y2 in json.loads(o["kutular"]):
                    d["cukur" if k == 1 else "catlak"].append((int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)))
                return d
            gruplar.setdefault(o["kaynak"], []).append({"yol": yol, "gercek": gercek})
    return {k: v for k, v in gruplar.items() if v}


def olc(model, ornekler: list[dict], guven_esigi: float, gorevler=("cukur", "catlak")) -> list[dict]:
    from PIL import Image

    from cekirdek import yolo_tespit as yt
    from cekirdek.yardimci import kucult

    gercek = {"cukur": {}, "catlak": {}}
    tahmin = {"cukur": [], "catlak": []}
    for i, o in enumerate(ornekler):
        im = kucult(Image.fromarray(goruntu_oku(o["yol"])), 1600)  # uygulamadaki ile aynı boyut
        w, h = im.size
        for gorev, kutular in o["gercek"](w, h).items():
            gercek[gorev][i] = kutular
        for t in yt._kutular(model.predict(im, conf=0.001, device=yt.cihaz(), verbose=False)[0], w, h):
            if t["seg_gorevi"]:
                tahmin[t["seg_gorevi"]].append((i, t["guven"], t["kutu"]))
    tablo = []
    for gorev, ad in (("cukur", "Çukur"), ("catlak", "Çatlak")):
        if gorev not in gorevler:
            continue
        n_gercek = sum(len(v) for v in gercek[gorev].values())
        if n_gercek == 0:
            continue  # bu kaynakta bu sınıf yok (ör. yalnızca çukur etiketli veri seti)
        ap50 = ortalama_hassasiyet(tahmin[gorev], gercek[gorev], 0.5)
        ap5095 = float(np.nanmean([ortalama_hassasiyet(tahmin[gorev], gercek[gorev], e)
                                   for e in np.arange(0.5, 0.96, 0.05)]))
        secili = [t for t in tahmin[gorev] if t[1] >= guven_esigi]  # uygulamadaki eşikte P/R, IoU >= 0.5
        tp = 0
        for gid, kutular in gercek[gorev].items():
            kullan = [False] * len(kutular)
            for _, _, k in sorted([t for t in secili if t[0] == gid], key=lambda t: -t[1]):
                adaylar = [(kutu_iou(k, g), j) for j, g in enumerate(kutular) if not kullan[j]]
                if adaylar and max(adaylar)[0] >= 0.5:
                    kullan[max(adaylar)[1]] = True
                    tp += 1
        tablo.append({"Sınıf": ad, "Gerçek kutu": n_gercek, "mAP50": ap50, "mAP50-95": ap5095,
                      "Precision": tp / len(secili) if secili else 0.0, "Recall": tp / n_gercek if n_gercek else 0.0})
    ort = {"Sınıf": "Ortalama", "Gerçek kutu": sum(t["Gerçek kutu"] for t in tablo)}
    for k in ("mAP50", "mAP50-95", "Precision", "Recall"):
        ort[k] = float(np.nanmean([t[k] for t in tablo])) if tablo else float("nan")
    return tablo + [ort]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", required=True, type=Path)
    ap.add_argument("--bolum", default="dogrulama", choices=["dogrulama", "test"])
    ap.add_argument("--son-olcum", action="store_true")
    ap.add_argument("--agirlik", nargs="*", default=None)
    ap.add_argument("--guven", type=float, default=0.30, help="precision/recall için uygulamadaki eşik")
    ap.add_argument("--gorev", default="hepsi", choices=["hepsi", "cukur"],
                    help="cukur: yalnızca çukur sınıfı ölçülür; seçilen model ayrı çukur modeli olur (models/cukur_yolo.pt)")
    ap.add_argument("--ek-kok", type=Path, default=None, help="ek_veri.py --hedef klasörü (ek kaynaklar da ölçülür)")
    a = ap.parse_args()
    if a.bolum == "test":
        if not a.son_olcum:
            raise SystemExit("Test bölümü yalnızca son ölçümde kullanılır: --son-olcum ekleyin.")
        if a.agirlik is None:
            dosya = CUKUR_SECIM if a.gorev == "cukur" else SECIM
            a.agirlik = [json.loads(dosya.read_text(encoding="utf-8"))["secilen"]] if dosya.exists() else ["eski"]
    elif a.agirlik is None:
        a.agirlik = ["eski"]

    from ultralytics import YOLO

    gruplar = ornek_listesi(a.bolum, a.kaynak, a.ek_kok)
    satirlar, ozet = [], {}
    for ad in a.agirlik:
        model = YOLO(agirlik_yolu(ad))
        kaynak_ort = []
        for kaynak_adi, ornekler in gruplar.items():
            print(f"{ad} · {kaynak_adi}: {len(ornekler)} görüntü ölçülüyor…", flush=True)
            tablo = olc(model, ornekler, a.guven, ("cukur",) if a.gorev == "cukur" else ("cukur", "catlak"))
            kaynak_ort.append(tablo[-1])
            satirlar += [{"Model": ad, "Kaynak": f"{kaynak_adi} ({len(ornekler)})", **t} for t in tablo]
        ozet[ad] = {k: float(np.nanmean([t[k] for t in kaynak_ort])) for k in ("mAP50", "mAP50-95", "Precision", "Recall")}
        satirlar.append({"Model": ad, "Kaynak": "KAYNAK ORTALAMASI", "Sınıf": "", "Gerçek kutu": "", **ozet[ad]})
    metin = (f"# YOLO tespit sonuçları — {a.bolum}\n\n"
             f"Precision/Recall: güven ≥ {a.guven}, IoU ≥ 0.5. mAP: COCO tarzı 101 nokta. "
             "Kaynak ortalaması: her veri kaynağı eşit ağırlıklı.\n\n" + md_tablo(satirlar, 4)
             + "\nNot: Mendeley'de gerçek kutular piksel maskelerinden türetilmiştir; ek kaynaklarda veri setinin kendi kutuları.\n"
             "Not: 'eski' model RDD ile eğitildiği için RDD kaynaklarındaki sonuçları iyimser olabilir "
             "(aynı görüntüleri eğitimde görmüş olabilir); 'asfalt' modeli de o ağırlıklardan başlar.\n")
    if a.bolum == "dogrulama" and len(a.agirlik) > 1 and a.gorev == "cukur":
        secilen = max(a.agirlik, key=lambda m: (ozet[m]["mAP50-95"], ozet[m]["mAP50"]))
        CUKUR_SECIM.write_text(json.dumps({"secilen": secilen, "dogrulama": ozet, "kaynaklar": list(gruplar)},
                                          ensure_ascii=False, indent=1), encoding="utf-8")
        if secilen in HAZIR:
            shutil.copy2(agirlik_yolu(secilen), CUKUR_MODELI)
        elif CUKUR_MODELI.exists():
            CUKUR_MODELI.unlink()  # ana YOLO'nun çukur kutuları kullanılır
        metin += (f"\n**Çukur için seçilen (doğrulama, çukur mAP50-95):** {secilen}"
                  + (" → models/cukur_yolo.pt (ayrı çukur modeli)" if secilen in HAZIR else " (ana YOLO)") + "\n")
    elif a.bolum == "dogrulama" and len(a.agirlik) > 1:
        secilen = max(a.agirlik, key=lambda m: (ozet[m]["mAP50-95"], ozet[m]["mAP50"]))
        SECIM.write_text(json.dumps({"secilen": secilen, "dogrulama": ozet, "kaynaklar": list(gruplar)},
                                    ensure_ascii=False, indent=1), encoding="utf-8")
        best = MODELLER / "best.pt"
        if secilen in ADLAR:
            shutil.copy2(MODELLER / ADLAR[secilen], best)
        elif best.exists():
            best.unlink()  # uygulama eski (Hugging Face) modele döner
        metin += (f"\n**Seçilen (doğrulama, kaynak ortalaması mAP50-95):** {secilen}"
                  + (" → models/best.pt" if secilen in ADLAR else "") + "\n")
    yol = SONUC_DIZIN / (f"yolo_cukur_{a.bolum}.md" if a.gorev == "cukur" else f"yolo_{a.bolum}.md")
    yol.write_text(metin, encoding="utf-8")
    if a.bolum == "test":
        from datetime import datetime
        with open(SONUC_DIZIN / "TEST_KULLANILDI.txt", "a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M} yolo_degerlendir.py\n")
    print(metin)
    print(f"-> {yol}")


if __name__ == "__main__":
    main()
