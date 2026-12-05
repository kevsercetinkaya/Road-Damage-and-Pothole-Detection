"""Sistem parçalarının hızlı testleri (model indirmeden, eğitimsiz çalışır).

    python testler/test_sistem.py      (veya: pytest testler)
"""
import sys
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(KOK), str(KOK / "egitim")]

from cekirdek import segmentasyon as seg  # noqa: E402
from cekirdek import yolo_tespit as yt  # noqa: E402


def test_payli_kutu_sinirlar():
    assert seg.payli_kutu((0, 0, 10, 10), 100, 100) == (0, 0, 26, 26)          # sol üst köşede kırpılır
    assert seg.payli_kutu((90, 90, 100, 100), 100, 100) == (74, 74, 100, 100)  # sağ alt köşede kırpılır
    x1, y1, x2, y2 = seg.payli_kutu((100, 100, 300, 200), 1000, 1000)
    assert (x1, y1, x2, y2) == (70, 84, 330, 216)                               # %15 pay, en az 16 px


def test_yerine_koy_ve_tam_maske():
    yerel = np.zeros((20, 30), bool)
    yerel[5:10, 5:10] = True
    t = {"maske": yerel, "maske_kutu": (40, 60, 70, 80), "seg_gorevi": "cukur"}
    tam = yt.tam_maske([t], 200, 100)
    assert tam.shape == (100, 200) and tam.sum() == 25 and tam[65:70, 45:50].all()
    assert yt.tam_maske([t], 200, 100, "catlak").sum() == 0


def test_tur_karari_yolo_sinifindan():
    t = lambda s, g: {"sinif": s, "guven": g}  # noqa: E731
    assert yt.tur_karari([]) == (yt.YOK, 0.0)
    assert yt.tur_karari([t("boyuna", 0.8), t("cukur", 0.4)]) == (yt.CUKUR, 0.4)
    assert yt.tur_karari([t("boyuna", 0.8), t("diger", 0.9)]) == (yt.HASAR, 0.9)
    assert yt.SEG_GOREVI["diger"] is None and yt.SEG_GOREVI["timsah"] == "catlak"


def test_yonlendirme_sahte_modellerle():
    """YOLO çukur + çatlak + diğer bulursa: çukur -> cukur modeli, çatlak -> catlak modeli, diğer -> sonuçlara girmez."""
    import torch
    from PIL import Image

    class Kutu:
        def __init__(self, xyxy, c, s):
            self.xyxy, self.cls, self.conf = torch.tensor([xyxy]), torch.tensor([c]), torch.tensor([s])

    class Sonuc:
        names = {0: "Longitudinal Crack", 3: "Pothole", 4: "Other"}
        boxes = [Kutu([10, 10, 60, 40], 0, 0.7), Kutu([100, 50, 160, 90], 3, 0.6), Kutu([5, 70, 30, 95], 4, 0.5)]

    class SahteYolo:
        def predict(self, *a, **k):
            return [Sonuc()]

    class HepsiMaske(torch.nn.Module):
        def forward(self, x):
            return torch.full_like(x[:, :1], 10.0)

    m = yt.Modeller(hasar=SahteYolo(), seg={g: seg.SegModel(g, mim, HepsiMaske()) for g, mim in seg.VARSAYILAN_SECIM.items()})
    r = yt.tespit_et(m, Image.new("RGB", (200, 100)))
    modeller = [(t["sinif"], t["seg_model"]) for t in r["tespitler"]]
    assert modeller == [("boyuna", "U-Net"), ("cukur", "DeepLabv3+")]
    assert r["tur"] == yt.CUKUR and abs(r["guven"] - 0.6) < 1e-6
    # her maske paylı kutuyu tamamen doldurur -> oran, paylı kutuların birleşimi / fotoğraf
    beklenen = yt.tam_maske(r["tespitler"], 200, 100).mean()
    assert abs(r["hasarli_piksel_orani"] - beklenen) < 1e-9 and r["hasarli_piksel_orani"] > 0


def test_ayri_cukur_modeli():
    """Ayrı çukur YOLO'su: yalnızca CUKUR_ESIGI üstü kutuları alınır, ana modelin çukurlarıyla birleştirilir
    (aynı yerdeki iki kutudan güveni yüksek olan kalır); çatlaklar ana modelden gelir."""
    import torch
    from PIL import Image

    class Kutu:
        def __init__(self, xyxy, c, s):
            self.xyxy, self.cls, self.conf = torch.tensor([xyxy]), torch.tensor([c]), torch.tensor([s])

    def sahte(adlar, kutular):
        class Sonuc:
            names = adlar

        class Model:
            def predict(self, *a, conf=0.0, **k):
                Sonuc.boxes = [b for b in kutular if float(b.conf[0]) >= conf]  # ultralytics gibi eşik uygular
                return [Sonuc()]
        return Model()

    ana = sahte({0: "crack", 1: "pothole"}, [Kutu([10, 10, 60, 40], 0, 0.7), Kutu([100, 50, 160, 90], 1, 0.4),
                                            Kutu([0, 60, 20, 90], 1, 0.35)])
    cukur = sahte({0: "pothole"}, [Kutu([102, 52, 160, 92], 0, 0.8),   # ana modelin çukuruyla aynı yer -> o atılır
                                   Kutu([170, 10, 195, 30], 0, 0.6),   # yeni çukur
                                   Kutu([20, 5, 80, 45], 0, 0.4)])     # eşiğin altında (çatlağı çukur sanma) -> alınmaz
    r = yt.tespit_et(yt.Modeller(hasar=ana, cukur=cukur), Image.new("RGB", (200, 100)))
    assert [(t["sinif"], t["kutu"], round(t["guven"], 2)) for t in r["tespitler"]] == [
        ("catlak", (10, 10, 60, 40), 0.7), ("cukur", (102, 52, 160, 92), 0.8),
        ("cukur", (170, 10, 195, 30), 0.6), ("cukur", (0, 60, 20, 90), 0.35)]
    assert r["tur"] == yt.CUKUR and abs(r["guven"] - 0.8) < 1e-6


def test_sam_cukur_maskesi():
    """Çukur modeli SAM ise: tam fotoğraf + YOLO kutusu istem olarak gider, maske paylı kutuya kırpılarak döner."""
    import torch
    from PIL import Image

    class Kutu:
        def __init__(self, xyxy, c, s):
            self.xyxy, self.cls, self.conf = torch.tensor([xyxy]), torch.tensor([c]), torch.tensor([s])

    class Sonuc:
        names = {3: "Pothole"}
        boxes = [Kutu([100, 40, 160, 80], 3, 0.9)]

    class SahteYolo:
        def predict(self, *a, **k):
            return [Sonuc()]

    gelen = {}

    class SahteSam:  # ultralytics SAM gibi: (BGR görüntü, bboxes=[...]) -> masks.data (N, H, W)
        def __call__(self, goruntu, bboxes, **k):
            gelen["boyut"], gelen["kutular"] = goruntu.shape, bboxes
            m = torch.zeros((len(bboxes), goruntu.shape[0], goruntu.shape[1]))
            for i, (x1, y1, x2, y2) in enumerate(bboxes):
                m[i, y1:y2, x1:x2] = 1
            return [type("R", (), {"masks": type("M", (), {"data": m})()})()]

    m = yt.Modeller(hasar=SahteYolo(), seg={"cukur": seg.SegModel("cukur", "sam", SahteSam())})
    r = yt.tespit_et(m, Image.new("RGB", (200, 100)))
    t = r["tespitler"][0]
    assert gelen["boyut"] == (100, 200, 3) and gelen["kutular"] == [[100, 40, 160, 80]]
    assert t["seg_model"] == "SAM 2.1" and t["maske_kutu"] == seg.payli_kutu((100, 40, 160, 80), 200, 100)
    assert int(t["maske"].sum()) == 60 * 40 and abs(r["hasarli_piksel_orani"] - 2400 / 20000) < 1e-9


def test_ince_ayarli_sinif_adlari_ve_yol_grubu():
    from ortak import grup_anahtari

    assert yt.sinif_cevir("crack")[0] == "catlak" and yt.sinif_cevir("pothole")[0] == "cukur"
    assert grup_anahtari("Dataset/1097248_DF_070_070BDF0010_04158_RAW.jpg", "yol") == "DF_070_070BDF0010"
    assert grup_anahtari("Dataset/1097249_DF_070_070BDF0010_04159_RAW.jpg", "yol") == "DF_070_070BDF0010"
    assert grup_anahtari("v1/1078403_DF_010_010BDF0030_1_00189_RAW.jpg", "yol") == "DF_010_010BDF0030"
    assert grup_anahtari("v1/1007599_RS_386_386RS289112_28920_RAW.jpg", "yol") == "RS_386_386RS289112"


def test_ek_veri_siniflar_ve_bolme():
    from ek_veri import bolum_sec, grup, sinif_kodu

    assert [sinif_kodu(x) for x in ("D00", "D10", "D20", "D40", "D43", "Repair", "pothole")] == [0, 0, 0, 1, None, None, 1]
    assert grup("rdd_India", "India_000049") == grup("rdd_India", "India_000000") != grup("rdd_India", "India_000050")
    assert bolum_sec("x") == bolum_sec("x") and bolum_sec("x") in ("egitim", "dogrulama", "test")
    oran = sum(bolum_sec(str(i)) == "egitim" for i in range(5000)) / 5000
    assert 0.77 < oran < 0.83


def test_metrikler():
    from ortak import PikselSayaci, maskeden_kutular, ortalama_hassasiyet

    s = PikselSayaci()
    g = np.zeros((10, 10), bool); g[:, :5] = True   # 50 piksel
    p = np.zeros((10, 10), bool); p[:, 3:8] = True   # 50 piksel, 20 kesişim
    s.ekle(p, g)
    r = s.sonuc()
    assert abs(r["IoU"] - 20 / 80) < 1e-9 and abs(r["Dice"] - 40 / 100) < 1e-9
    assert abs(r["Precision"] - 0.4) < 1e-9 and abs(r["Recall"] - 0.4) < 1e-9
    gercek = {0: [(0, 0, 10, 10)], 1: [(0, 0, 10, 10)]}
    assert abs(ortalama_hassasiyet([(0, 0.9, (0, 0, 10, 10)), (1, 0.8, (0, 0, 10, 10))], gercek, 0.5) - 1.0) < 1e-9
    assert ortalama_hassasiyet([(0, 0.9, (50, 50, 60, 60))], gercek, 0.5) == 0.0
    mk = np.zeros((100, 100), bool); mk[10:20, 10:20] = True; mk[10:20, 21:30] = True; mk[80:90, 80:90] = True
    assert maskeden_kutular(mk) == [(10, 10, 30, 20), (80, 80, 90, 90)]  # yakın iki parça birleşir


if __name__ == "__main__":
    for ad, f in list(globals().items()):
        if ad.startswith("test_"):
            f()
            print("geçti:", ad)
