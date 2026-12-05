"""Ek YOLO verisi: telefon/araç kamerasıyla çekilmiş ASFALT yol fotoğrafları (kutu etiketli).

    python egitim/ek_veri.py --hedef /tmp/ek_veri --rdd India Czech United_States Japan \
                             --ek-kok /kaggle/input            # indir + bölmeyi yaz (bir kez) / mevcut bölmeyi kullan

Neden: ilk ince ayar yalnızca Mendeley verisini (Brezilya otoyolu, yola tepeden bakan kamera) gördü; telefonla
yakından/eğik çekilmiş asfalt çukurları bulamadı. Bu betik eğitime sokak fotoğrafları ekler.

Kaynaklar
- RDD2022 (Arya vd., 2022/2024), CC BY-SA 4.0. https://github.com/sekilab/RoadDamageDetector
  Figshare'deki 13 GB'lık zip'in yalnızca seçilen ülkelerin train bölümü (HTTP Range ile) indirilir.
  Yalnızca etiketli "train" görüntüleri kullanılır (resmî test etiketsizdir).
  Sınıflar: D00 boyuna, D10 enine, D20 timsah derisi -> 0 crack;  D40 -> 1 pothole;  diğer etiketler atlanır.
  Hiç hasar kutusu olmayan görüntüler "arka plan" olarak kalır (ağaç, gökyüzü, sağlam yol -> yanlış alarm azalır).
- Kaggle'a "Add Input" ile eklenen herhangi bir kutu etiketli çukur veri seti (ör. Chitholian, "Annotated Potholes
  Dataset"): --ek-kok altında Pascal VOC (.xml) veya YOLO (.txt) etiketleri aranır. YOLO etiketlerinde bütün kutular
  çukur sayılır (tek sınıflı çukur veri seti varsayımı; çıktıda raporlanır).

Bölme: sabit ve içerikten bağımsız (dosya adının özetinden) %80 eğitim / %10 doğrulama / %10 test.
RDD görüntüleri ardışık karelerden gelebildiği için aynı ülkede numarası yakın 50 kare aynı gruba konur (sızıntıyı
azaltır). Bölme sonuclar/veri/ek_bolunme.csv'ye BİR KEZ yazılır, sonraki oturumlarda aynen kullanılır.
Test kısmı yalnızca son ölçümde (yolo_degerlendir.py --son-olcum) kullanılır.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree

from ortak import GORUNTU_UZANTI, SONUC_DIZIN, csv_oku, csv_yaz

# Figshare'deki tek dosya (13.3 GB, tüm ülkeler). Ülke zip'lerinin S3 adresleri artık 403 veriyor (2026-12 kontrol).
# Zip'in içinde her ülke ayrı, sıkıştırmasız bir zip; HTTP Range ile yalnızca seçilen ülkelerinki indirilir.
RDD_FIGSHARE = "https://ndownloader.figshare.com/files/38030910"
RDD_BOYUT = 13264172619
RDD_ULKELER = ["Japan", "India", "Czech", "Norway", "United_States", "China_MotorBike", "China_Drone"]
EK_BOLUNME = SONUC_DIZIN / "veri" / "ek_bolunme.csv"
RDD_GRUP = 50


def sinif_kodu(ad: str) -> int | None:
    """Etiket adı -> 0 crack / 1 pothole / None (kullanılmaz)."""
    a = ad.strip().lower()
    if a in ("d40",) or "pothole" in a or "pot hole" in a:
        return 1
    if a in ("d00", "d10", "d20") or "crack" in a:
        return 0
    return None


def bolum_sec(anahtar: str, oranlar=(0.80, 0.10)) -> str:
    """İçerikten bağımsız, sabit bölme: anahtarın MD5 özeti [0,1) aralığına çevrilir."""
    x = int(hashlib.md5(anahtar.encode("utf-8")).hexdigest()[:8], 16) / 0x100000000
    return "egitim" if x < oranlar[0] else ("dogrulama" if x < oranlar[0] + oranlar[1] else "test")


def grup(kaynak: str, stem: str) -> str:
    if kaynak.startswith("rdd_"):
        m = re.search(r"(\d+)$", stem)
        if m:
            return f"{kaynak}:{int(m.group(1)) // RDD_GRUP}"
    return f"{kaynak}:{stem}"


# ---------------------------------------------------------------- indirme
def _aralik(url: str, bas: int, son: int | None = None, hedef=None, deneme: int = 4) -> bytes | None:
    """HTTP Range isteği (yönlendirme izlenir). hedef verilirse akış olarak dosyaya yazar."""
    import time

    for i in range(deneme):
        try:
            istek = urllib.request.Request(url, headers={"Range": f"bytes={bas}-{'' if son is None else son}",
                                                         "User-Agent": "yol-hasari-egitim"})
            with urllib.request.urlopen(istek, timeout=120) as r:
                if r.status != 206:
                    raise OSError(f"Range desteklenmedi (HTTP {r.status})")
                if hedef is None:
                    return r.read()
                shutil.copyfileobj(r, hedef, 1 << 22)
                return None
        except OSError as e:
            if i == deneme - 1:
                raise
            print(f"  yeniden deneniyor ({e})", flush=True)
            if hedef is not None:
                hedef.seek(0)
                hedef.truncate()
            time.sleep(5 * (i + 1))


class ParcaliDosya:
    """zipfile için salt-okunur dosya: uzak zip'in yalnızca bilinen parçaları (kuyruk + indirilen aralıklar)."""

    def __init__(self, boyut: int):
        self.boyut, self.konum, self.parcalar = boyut, 0, []   # (baş, son, bytes | Path)

    def ekle(self, bas: int, veri) -> None:
        uzunluk = len(veri) if isinstance(veri, bytes) else veri.stat().st_size
        self.parcalar.append((bas, bas + uzunluk, veri))

    def seekable(self):
        return True

    def tell(self):
        return self.konum

    def seek(self, n, nereden=0):
        self.konum = {0: n, 1: self.konum + n, 2: self.boyut + n}[nereden]
        return self.konum

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.boyut - self.konum
        n = min(n, self.boyut - self.konum)
        for bas, son, veri in self.parcalar:
            if bas <= self.konum and self.konum + n <= son:
                ofs = self.konum - bas
                if isinstance(veri, bytes):
                    out = veri[ofs:ofs + n]
                else:
                    with open(veri, "rb") as f:
                        f.seek(ofs)
                        out = f.read(n)
                self.konum += n
                return out
        raise OSError(f"İndirilmemiş bölge okunmak istendi: {self.konum}-{self.konum + n}")


def rdd_uzak_zip(url: str = RDD_FIGSHARE, boyut: int = RDD_BOYUT) -> tuple[zipfile.ZipFile, ParcaliDosya]:
    """Uzak zip'in yalnızca sonunu (içindekiler listesi) indirip açar."""
    dosya = ParcaliDosya(boyut)
    for kuyruk in (1 << 20, 8 << 20, 64 << 20):
        bas = max(0, boyut - kuyruk)
        dosya.parcalar = []
        dosya.ekle(bas, _aralik(url, bas))
        try:
            return zipfile.ZipFile(dosya), dosya
        except (OSError, zipfile.BadZipFile):
            if bas == 0:
                break
    raise SystemExit("RDD2022 zip içindekiler listesi okunamadı.")


def rdd_indir(ulke: str, hedef: Path, uzak=None) -> Path:
    """Figshare zip'inin içindeki <ülke>.zip'i (sıkıştırmasız saklandığı için tam bir bayt aralığı) indirir ve
    yalnızca train/ altını (görüntü + xml) açar. Diğer ülkeler indirilmez."""
    import struct

    klasor = hedef / f"rdd_{ulke}"
    if (klasor / "TAMAM").exists():
        return klasor
    z, _ = uzak or rdd_uzak_zip()
    try:
        bilgi = next(i for i in z.infolist() if i.filename.rstrip("/").endswith(f"/{ulke}.zip"))
    except StopIteration:
        raise SystemExit(f"RDD2022 zip'inde {ulke}.zip bulunamadı: {[i.filename for i in z.infolist()]}")
    if bilgi.compress_type != zipfile.ZIP_STORED:
        raise SystemExit(f"{bilgi.filename} sıkıştırılmış; aralıkla indirilemez.")
    yerel = _aralik(RDD_FIGSHARE, bilgi.header_offset, bilgi.header_offset + 29)
    imza, *_, ad_uz, ek_uz = struct.unpack("<4s5H3I2H", yerel)
    if imza != b"PK":
        raise SystemExit("Beklenmeyen zip yerel başlığı.")
    bas = bilgi.header_offset + 30 + ad_uz + ek_uz
    ic_zip = hedef / f"rdd_{ulke}.zip"
    print(f"İndiriliyor: RDD2022 {ulke}.zip — {bilgi.compress_size / 1e6:.0f} MB (yalnızca bu ülke)", flush=True)
    with open(ic_zip, "wb") as f:
        _aralik(RDD_FIGSHARE, bas, bas + bilgi.compress_size - 1, hedef=f)
    if ic_zip.stat().st_size != bilgi.compress_size:
        raise SystemExit(f"{ulke}: indirilen boyut uyuşmadı.")
    kok = klasor.resolve()
    with zipfile.ZipFile(ic_zip) as iz:
        uyeler = [i for i in iz.infolist() if "/train/" in "/" + i.filename and not i.is_dir()]
        for i in uyeler:
            cikis = (klasor / i.filename).resolve()
            if kok not in cikis.parents:
                raise SystemExit(f"Güvensiz zip girdisi: {i.filename}")
        print(f"  {ulke}: {len(uyeler)} train dosyası açılıyor", flush=True)
        iz.extractall(klasor, members=uyeler)
    ic_zip.unlink()
    (klasor / "TAMAM").write_text("ok", encoding="utf-8")
    return klasor


# ---------------------------------------------------------------- etiket okuma
def goruntu_dizini(kok: Path) -> dict[str, list[Path]]:
    d = defaultdict(list)
    for p in kok.rglob("*"):
        if p.suffix.lower() in GORUNTU_UZANTI and p.is_file():
            d[p.stem].append(p)
    return d


def voc_oku(xml: Path) -> tuple[str | None, tuple[int, int] | None, list[tuple]]:
    kok = ElementTree.parse(xml).getroot()
    dosya = (kok.findtext("filename") or "").strip() or None
    boyut = None
    s = kok.find("size")
    if s is not None:
        try:
            boyut = (int(float(s.findtext("width"))), int(float(s.findtext("height"))))
        except (TypeError, ValueError):
            boyut = None
    kutular = []
    for o in kok.iter("object"):
        kod = sinif_kodu(o.findtext("name") or "")
        b = o.find("bndbox")
        if kod is None or b is None:
            continue
        try:
            x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        except (TypeError, ValueError):
            continue
        if x2 > x1 and y2 > y1:
            kutular.append((kod, x1, y1, x2, y2))
    return dosya, boyut, kutular


def kaynak_tara(kok: Path, kaynak: str, ust: Path) -> tuple[list[dict], Counter]:
    """kok altındaki VOC/YOLO etiketli görüntüleri döndürür. goruntu yolu `ust`e görelidir."""
    from PIL import Image

    gor = goruntu_dizini(kok)
    say = Counter()
    ornekler = []
    xmller = sorted(kok.rglob("*.xml"))
    txtler = [] if xmller else sorted(p for p in kok.rglob("*.txt") if p.stem in gor)
    for etiket in xmller + txtler:
        adaylar = gor.get(etiket.stem, [])
        if etiket.suffix == ".xml":
            dosya, boyut, kutular = voc_oku(etiket)
            if dosya and Path(dosya).stem in gor and not adaylar:
                adaylar = gor[Path(dosya).stem]
        else:
            dosya, boyut, kutular = None, None, None
        if not adaylar:
            say["goruntusuz_etiket"] += 1
            continue
        # aynı adlı birden fazla görüntü: etikete en yakın klasördekini seç
        im_yol = min(adaylar, key=lambda p: len(os.path.relpath(p, etiket.parent)))
        with Image.open(im_yol) as im:
            if im.getexif().get(0x0112, 1) in (5, 6, 7, 8):  # EXIF'le 90° döndürülen fotoğraf: kutu ekseni belirsiz
                say["exif_donuk_atlandi"] += 1
                continue
            if boyut is None or kutular is None or 0 in boyut:
                boyut = im.size
        w, h = boyut
        if kutular is None:  # YOLO txt: tek sınıflı çukur veri seti varsayımı
            kutular = []
            for satir in etiket.read_text(encoding="utf-8", errors="ignore").splitlines():
                p = satir.split()
                if len(p) < 5:
                    continue
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                kutular.append((1, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
            say["yolo_txt"] += 1
        else:
            say["voc_xml"] += 1
        kutular = [(k, max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)) for k, x1, y1, x2, y2 in kutular]
        kutular = [k for k in kutular if k[3] > k[1] and k[4] > k[2]]
        say["kutu_catlak"] += sum(k[0] == 0 for k in kutular)
        say["kutu_cukur"] += sum(k[0] == 1 for k in kutular)
        say["arka_plan"] += not kutular
        ornekler.append({"kaynak": kaynak, "goruntu": Path(os.path.relpath(im_yol, ust)).as_posix(), "w": w, "h": h,
                         "kutular": json.dumps([[k, round(a, 1), round(b, 1), round(c, 1), round(d, 1)]
                                                for k, a, b, c, d in kutular])})
    return ornekler, say


def _cift_sayisi(d: Path) -> int:
    """d altında aynı adlı (görüntü, .xml/.txt etiket) çifti sayısı."""
    gor = {p.stem for p in d.rglob("*") if p.suffix.lower() in GORUNTU_UZANTI}
    return len(gor & {p.stem for p in d.rglob("*") if p.suffix.lower() in (".xml", ".txt")})


def _atlanacak(d: Path) -> bool:
    """Bu klasör (ve altı) veri kaynağı değil: kendi kod dataset'imiz, önceki oturum çıktısı ya da Mendeley verisi."""
    return (d / "egitim" / "ek_veri.py").exists() or (d / "durum.zip").exists() or (d / "kod").is_dir() \
        or any(True for _ in d.glob("*_RAW.jpg"))


GENEL_AD = {"datasets", "dataset", "data", "images", "image", "annotated_images", "annotations", "labels", "train",
            "all", "input"}


def _ad(d: Path) -> str:
    return re.sub(r"[^a-z0-9]+", "_", d.name.lower()).strip("_")


def ek_kaynaklari_bul(ek_kok: list[Path], en_az: int = 20, derinlik: int = 5) -> list[tuple[str, Path]]:
    """--ek-kok altında kutu etiketli veri klasörlerini bulur (en az `en_az` görüntü-etiket çifti).
    Kaggle girdi düzeni (/kaggle/input/<ad> ya da /kaggle/input/datasets/<kişi>/<ad>) değişebildiği için birkaç
    kat aşağı inilir. Kod dataset'i ve önceki oturum çıktısı tamamen atlanır."""
    bulunan, kuyruk = [], [(k, 0) for k in ek_kok if k.exists()]
    while kuyruk:
        d, kat = kuyruk.pop(0)
        if kat > 0 and _atlanacak(d):
            continue
        cocuklar = [c for c in sorted(d.iterdir()) if c.is_dir() and not _atlanacak(c)]
        n = _cift_sayisi(d) if kat > 0 else 0
        if n >= en_az and not any(_cift_sayisi(c) >= en_az for c in cocuklar):
            # veri burada (ör. images/ + labels/ alt klasörleri ya da doğrudan bu klasör); daha dar bir kaynak yok
            zincir = [d] + list(d.parents)
            ad = next((_ad(p) for p in zincir if _ad(p) not in GENEL_AD), _ad(d))
            bulunan.append((ad, d))
        elif kat < derinlik:
            kuyruk += [(c, kat + 1) for c in cocuklar]
    return bulunan


# ---------------------------------------------------------------- ana akış
def ek_ornekler(bolum: str | None = None) -> list[dict]:
    """Yazılmış ek bölmeyi okur (dosya yoksa boş liste). goruntu alanı EK_KOK'a görelidir."""
    if not EK_BOLUNME.exists():
        return []
    satirlar = csv_oku(EK_BOLUNME)
    return [s for s in satirlar if bolum is None or s["bolum"] == bolum]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hedef", type=Path, required=True, help="indirme/açma klasörü (ör. /tmp/ek_veri)")
    ap.add_argument("--rdd", nargs="*", default=["India", "Czech", "United_States", "Japan"], choices=RDD_ULKELER)
    ap.add_argument("--ek-kok", nargs="*", type=Path, default=[], help="Kaggle girdileri (/kaggle/input) gibi")
    ap.add_argument("--en-fazla", type=int, default=4000, help="kaynak başına en fazla EĞİTİM görüntüsü (0: sınırsız)")
    ap.add_argument("--en-fazla-deg", type=int, default=600, help="kaynak başına en fazla doğrulama/test görüntüsü")
    a = ap.parse_args()
    a.hedef.mkdir(parents=True, exist_ok=True)

    eksik_ulke = [u for u in a.rdd if not (a.hedef / f"rdd_{u}" / "TAMAM").exists()]
    uzak = rdd_uzak_zip() if eksik_ulke else None
    kaynaklar = [(f"rdd_{u}", rdd_indir(u, a.hedef, uzak)) for u in a.rdd]
    for ad, yol in ek_kaynaklari_bul(a.ek_kok):
        bag = a.hedef / ad
        if not bag.exists():
            try:
                os.symlink(yol, bag, target_is_directory=True)
            except OSError:  # bağ kurulamazsa (ör. Windows) doğrudan kullan; yol ../ ile göreli yazılır
                bag = yol
        kaynaklar.append((ad, bag))
    print("Kaynaklar:", ", ".join(ad for ad, _ in kaynaklar) or "(yok)")

    if EK_BOLUNME.exists():
        mevcut = csv_oku(EK_BOLUNME)
        eksik = [s for s in mevcut if not (a.hedef / s["goruntu"]).exists()]
        print(f"Sabit ek bölme kullanılıyor: {EK_BOLUNME} ({len(mevcut)} görüntü, bulunamayan {len(eksik)})")
        if eksik:
            print("UYARI: bazı görüntüler bulunamadı (aynı kaynaklar eklenmemiş olabilir). İlk 3:",
                  [s["goruntu"] for s in eksik[:3]])
        ozet_yaz(mevcut)
        return

    hepsi = []
    for ad, kok in kaynaklar:
        ornekler, say = kaynak_tara(kok, ad, a.hedef)
        print(f"  {ad}: {len(ornekler)} görüntü · {dict(say)}")
        for o in ornekler:
            o["bolum"] = bolum_sec(grup(ad, Path(o["goruntu"]).stem))
        # sınır: içerikten bağımsız sabit sıra (özet) ile kırp
        for bolum, sinir in (("egitim", a.en_fazla), ("dogrulama", a.en_fazla_deg), ("test", a.en_fazla_deg)):
            secili = sorted((o for o in ornekler if o["bolum"] == bolum),
                            key=lambda o: hashlib.md5(o["goruntu"].encode()).hexdigest())
            hepsi += secili[:sinir] if sinir else secili
    if not hepsi:
        raise SystemExit("Hiç ek görüntü bulunamadı.")
    EK_BOLUNME.parent.mkdir(parents=True, exist_ok=True)
    csv_yaz(EK_BOLUNME, [{k: o[k] for k in ("kaynak", "bolum", "goruntu", "w", "h", "kutular")} for o in hepsi])
    print(f"Ek bölme yazıldı: {EK_BOLUNME}")
    ozet_yaz(hepsi)


def ozet_yaz(satirlar: list[dict]) -> None:
    from ortak import md_tablo

    tablo = []
    for (kaynak, bolum), grup_ in sorted(_grupla(satirlar).items()):
        kutular = [k for s in grup_ for k in json.loads(s["kutular"])]
        tablo.append({"Kaynak": kaynak, "Bölüm": bolum, "Görüntü": len(grup_),
                      "Arka plan": sum(s["kutular"] == "[]" for s in grup_),
                      "Çatlak kutusu": sum(k[0] == 0 for k in kutular), "Çukur kutusu": sum(k[0] == 1 for k in kutular)})
    metin = "# Ek YOLO verisi (asfalt sokak fotoğrafları)\n\n" + md_tablo(tablo, 0)
    (SONUC_DIZIN / "veri" / "ek_ozet.md").write_text(metin, encoding="utf-8")
    print(metin)


def _grupla(satirlar):
    g = defaultdict(list)
    for s in satirlar:
        g[(s["kaynak"], s["bolum"])].append(s)
    return g


if __name__ == "__main__":
    main()
