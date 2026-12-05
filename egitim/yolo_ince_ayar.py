"""YOLOv8s ince ayarı: mevcut RDD modelini, maskelerden türetilen kutularla bu veri setine uyarla.

    python egitim/yolo_ince_ayar.py --kaynak <veri>               # veri yaz + eğit (kesildiyse devam eder)
    python egitim/yolo_ince_ayar.py --kaynak <veri> --epoch 2 --en-fazla 40   # hızlı deneme

- Segmentasyonla AYNI sabit bölme kullanılır (sonuclar/veri/bolunme.csv). Test görüntüleri YOLO veri
  klasörüne hiç yazılmaz.
- Kutular: ortak.maskeden_kutular (yakın parçalar birleştirilir). Sınıflar: 0 crack, 1 pothole.
  Uygulama bu adları otomatik tanır (crack -> Çatlak -> çatlak modeli, pothole -> Çukur -> çukur modeli).
  Yeni modelde "Other/Diğer" sınıfı yoktur (bu veri setinde o etiket yok).
- Başlangıç ağırlığı: Hugging Face `vinothvikas1987/pothole-detection-yolov8` (betik indirir).
- En iyi epoch ultralytics tarafından DOĞRULAMA bölümüne göre seçilir (best.pt).
- Devam: runs/yolo_ince_ayar/weights/last.pt varsa ve eğitim bitmediyse kaldığı yerden sürer.
- --ek-kok verilirse ek_veri.py'nin asfalt sokak fotoğrafları (RDD2022 vb.) da eklenir; ikinci model için
  --ad yolo_asfalt kullanılır (ilk modelin koşusu ve ağırlığı korunur).
- Bittiğinde ağırlık models/<ad>.pt (varsayılan yolo_ince_ayar.pt) olarak kopyalanır. Uygulamada kullanılıp kullanılmayacağına
  yolo_degerlendir.py doğrulama karşılaştırmasıyla karar verilir.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from ortak import KOK, MODEL_DIZIN, SONUC_DIZIN, csv_oku, maske_oku, maskeden_kutular, sure_doldu

SINIFLAR = ["crack", "pothole"]
GOREV_SINIF = {"catlak": 0, "cukur": 1}
ESKI_REPO, ESKI_DOSYA = "vinothvikas1987/pothole-detection-yolov8", "best.pt"
CALISMA = Path(os.environ.get("YH_CALISMA", KOK / "runs"))
AD = "yolo_ince_ayar"


def eski_agirlik() -> str:
    """Mevcut (ince ayarsız) YOLO ağırlığı; yoksa Hugging Face'ten indirir."""
    hedef = MODEL_DIZIN / ESKI_REPO.replace("/", "__") / ESKI_DOSYA
    if hedef.exists():
        return str(hedef)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=ESKI_REPO, filename=ESKI_DOSYA, local_dir=str(hedef.parent))


def _bagla(src: Path, dst: Path) -> None:
    if not dst.exists():
        try:
            os.symlink(src.resolve(), dst)  # Kaggle'da kopyalamadan bağla
        except OSError:
            shutil.copy2(src, dst)


def ek_veri_yaz(ek_kok: Path, hedef: Path, en_fazla: int = 0) -> None:
    """ek_veri.py'nin sabit bölmesindeki eğitim/doğrulama görüntülerini (test HARİÇ) YOLO klasörüne ekler."""
    from ek_veri import ek_ornekler

    for bolum, klasor in (("egitim", "train"), ("dogrulama", "val")):
        secili = ek_ornekler(bolum)
        if en_fazla:
            secili = secili[: en_fazla if bolum == "egitim" else max(2, en_fazla // 4)]
        sayac = 0
        for o in secili:
            src = ek_kok / o["goruntu"]
            if not src.exists():
                continue
            ad = f'{o["kaynak"]}__{Path(o["goruntu"]).stem}'
            _bagla(src, hedef / "images" / klasor / (ad + src.suffix.lower()))
            w, h = float(o["w"]), float(o["h"])
            satirlar = [f"{k} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                        for k, x1, y1, x2, y2 in json.loads(o["kutular"])]
            (hedef / "labels" / klasor / f"{ad}.txt").write_text("\n".join(satirlar), encoding="utf-8")
            sayac += 1
        print(f"  {klasor} (ek veri): {sayac} görüntü")


def veri_yaz(kaynak: Path, hedef: Path, en_fazla: int = 0, ek_kok: Path | None = None) -> Path:
    from PIL import Image

    ornekler = csv_oku(SONUC_DIZIN / "veri" / "bolunme.csv")
    for bolum, klasor in (("egitim", "train"), ("dogrulama", "val")):
        secili = [o for o in ornekler if o["bolum"] == bolum]
        if en_fazla:
            secili = secili[: en_fazla if bolum == "egitim" else max(2, en_fazla // 4)]
        (hedef / "images" / klasor).mkdir(parents=True, exist_ok=True)
        (hedef / "labels" / klasor).mkdir(parents=True, exist_ok=True)
        for o in secili:
            src = kaynak / o["goruntu"]
            ad = Path(o["goruntu"]).stem
            _bagla(src, hedef / "images" / klasor / (ad + src.suffix.lower()))
            w, h = Image.open(src).size
            satirlar = []
            for gorev, sinif in GOREV_SINIF.items():
                if not o[gorev]:
                    continue
                for x1, y1, x2, y2 in maskeden_kutular(maske_oku(kaynak / o[gorev], (h, w))):
                    satirlar.append(f"{sinif} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            (hedef / "labels" / klasor / f"{ad}.txt").write_text("\n".join(satirlar), encoding="utf-8")
        print(f"  {klasor}: {len(secili)} görüntü")
    if ek_kok is not None:
        ek_veri_yaz(ek_kok, hedef, en_fazla)
    yaml = hedef / "veri.yaml"
    yaml.write_text(f"path: {hedef.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
                    f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(SINIFLAR)), encoding="utf-8")
    return yaml


class SureDoldu(Exception):
    pass


def sure_geri_cagirimi():
    """last.pt kaydedildikten SONRA çağrılır: süre dolacaksa eğitimi keser (last.pt devam için hazır kalır)."""
    import time

    son = {"t": time.time()}

    def kontrol(trainer):
        simdi = time.time()
        sure, son["t"] = simdi - son["t"], simdi
        if sure_doldu(1.5 * sure):
            raise SureDoldu(f"{trainer.epoch + 1}. epoch")
    return kontrol


def egit(model, **kw):
    model.add_callback("on_model_save", sure_geri_cagirimi())
    try:
        model.train(**kw)
        return True
    except SureDoldu as e:
        print(f"Oturum süresi doluyor: {e} sonunda durduruldu, sonraki oturumda devam edecek.")
        return False


def main():
    import torch
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", required=True, type=Path)
    ap.add_argument("--veri-dizin", type=Path, default=KOK / "yolo_veri")
    ap.add_argument("--epoch", type=int, default=60)
    ap.add_argument("--sabir", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--isci", type=int, default=2)
    ap.add_argument("--en-fazla", type=int, default=0, help="hızlı deneme için görüntü sınırı")
    ap.add_argument("--sifirdan", action="store_true")
    ap.add_argument("--ek-kok", type=Path, default=None,
                    help="ek_veri.py --hedef klasörü: ek asfalt fotoğrafları eğitime/doğrulamaya eklenir (test hariç)")
    ap.add_argument("--ad", default=AD, help="koşu adı; ağırlık models/<ad>.pt olarak kaydedilir")
    a = ap.parse_args()

    kosu = CALISMA / a.ad
    son, en_iyi, bitti_isareti = kosu / "weights" / "last.pt", kosu / "weights" / "best.pt", kosu / "BITTI"
    hedef = MODEL_DIZIN / f"{a.ad}.pt"
    if a.sifirdan and kosu.exists():
        shutil.rmtree(kosu)
    if bitti_isareti.exists():
        print(f"İnce ayar daha önce tamamlanmış -> {hedef}. Yeniden eğitmek için --sifirdan.")
        return

    if sure_doldu(300):
        print("Oturum süresi doldu; YOLO ince ayarı sonraki oturumda.")
        return
    yaml = veri_yaz(a.kaynak, a.veri_dizin, a.en_fazla, a.ek_kok)
    cihaz = 0 if torch.cuda.is_available() else "cpu"
    if son.exists():
        ck = torch.load(str(son), map_location="cpu", weights_only=False)
        if ck.get("optimizer") is not None and ck.get("epoch", -1) >= 0:
            print(f"Devam: {ck['epoch'] + 2}. epoch'tan")
            if not egit(YOLO(str(son)), resume=True):
                return
        else:
            print("last.pt tamamlanmış bir eğitime ait; yalnızca sonuç kopyalanacak.")
    else:
        if not egit(YOLO(eski_agirlik()),
            data=str(yaml), epochs=a.epoch, patience=a.sabir, batch=a.batch, imgsz=a.imgsz, seed=a.tohum,
            deterministic=True, workers=a.isci, device=cihaz, project=str(CALISMA), name=a.ad, exist_ok=True,
            plots=True, val=True):
            return
    if not en_iyi.exists():
        raise SystemExit("best.pt oluşmadı; eğitim günlüğüne bakın.")
    hedef.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(en_iyi, hedef)
    bitti_isareti.write_text("tamam\n", encoding="utf-8")
    print(f"İnce ayarlı model -> {hedef}")


if __name__ == "__main__":
    main()
