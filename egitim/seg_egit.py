"""Segmentasyon modelini bir görevde eğit (segmentation_models_pytorch).

    python egitim/seg_egit.py --kaynak <veri> --gorev catlak --mimari unet
    python egitim/seg_egit.py --kaynak <veri> --gorev catlak --mimari deeplabv3plus
    python egitim/seg_egit.py --kaynak <veri> --gorev cukur  --mimari unet
    python egitim/seg_egit.py --kaynak <veri> --gorev cukur  --mimari deeplabv3plus

- En iyi ağırlık DOĞRULAMA IoU'suna göre seçilir -> models/seg/<gorev>_<mimari>.pt
- Her epoch sonunda devam noktası yazılır -> models/seg/devam/<gorev>_<mimari>_son.pt
  Oturum kesilirse aynı komut yeniden çalıştırıldığında kaldığı epoch'tan devam eder
  (sıfırdan başlamak için --sifirdan). Eğitim bittiyse ("bitti" işaretli) yeniden eğitmez.
- YH_BITIS ortam değişkeni verilirse (not defteri verir) süre dolmadan epoch sonunda düzgünce durur.
- Test bölümüne bu betik hiç dokunmaz.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from ortak import SEG_MODEL_DIZIN, SONUC_DIZIN, PikselSayaci, csv_oku, seg, sure_doldu
from veri_kumesi import KirpintiKumesi


def tohumla(t: int):
    import torch

    random.seed(t)
    np.random.seed(t)
    torch.manual_seed(t)
    torch.cuda.manual_seed_all(t)


def dogrula(model, yukleyici, cihaz) -> dict:
    import torch

    sayac = PikselSayaci()
    model.eval()
    with torch.no_grad():
        for x, y in yukleyici:
            p = torch.sigmoid(model(x.to(cihaz))) >= seg.MASKE_ESIGI
            sayac.ekle(p.cpu().numpy(), y.numpy() > 0.5)
    return sayac.sonuc()


def main():
    import segmentation_models_pytorch as smp
    import torch
    from torch.utils.data import DataLoader

    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", required=True, type=Path)
    ap.add_argument("--gorev", required=True, choices=seg.GOREVLER)
    ap.add_argument("--mimari", required=True, choices=seg.MIMARILER)
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--onegitim", default="imagenet", choices=["imagenet", "yok"],
                    help="kodlayıcı ön-eğitimi (imagenet indirme gerektirir; 'yok' yalnızca deneme için)")
    ap.add_argument("--epoch", type=int, default=40)
    ap.add_argument("--sabir", type=int, default=8, help="doğrulama IoU'su bu kadar epoch iyileşmezse dur")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--isci", type=int, default=2)
    ap.add_argument("--en-fazla", type=int, default=0, help="hızlı deneme için kırpıntı sınırı (0 = hepsi)")
    ap.add_argument("--sifirdan", action="store_true", help="devam noktasını yok say, baştan eğit")
    a = ap.parse_args()

    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    ad = f"{a.gorev}_{a.mimari}"
    hedef = SEG_MODEL_DIZIN / f"{ad}.pt"
    devam_yolu = SEG_MODEL_DIZIN / "devam" / f"{ad}_son.pt"
    bitti_isareti = SEG_MODEL_DIZIN / "devam" / f"{ad}.BITTI"
    if bitti_isareti.exists() and not a.sifirdan:
        print(f"{ad} eğitimi daha önce tamamlanmış -> {hedef}. Yeniden eğitmek için --sifirdan.")
        return
    if sure_doldu(60):
        print(f"{ad}: oturum süresi doldu, eğitim bir sonraki oturumda devam edecek.")
        return
    gunluk = SONUC_DIZIN / "egitim" / f"{ad}.json"
    devam_yolu.parent.mkdir(parents=True, exist_ok=True)
    gunluk.parent.mkdir(parents=True, exist_ok=True)

    satirlar = [s for s in csv_oku(SONUC_DIZIN / "veri" / "kutular.csv") if s["gorev"] == a.gorev]
    egitim = [s for s in satirlar if s["bolum"] == "egitim"]
    dogrulama = [s for s in satirlar if s["bolum"] == "dogrulama"]
    if a.en_fazla:
        egitim, dogrulama = egitim[: a.en_fazla], dogrulama[: max(1, a.en_fazla // 4)]
    print(f"{ad}: {len(egitim)} eğitim, {len(dogrulama)} doğrulama kırpıntısı · cihaz {cihaz}")

    model = seg.model_olustur(a.mimari, a.encoder, None if a.onegitim == "yok" else "imagenet").to(cihaz)
    dice = smp.losses.DiceLoss(mode="binary", from_logits=True)
    bce = torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    zam = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epoch)
    olcekleyici = torch.amp.GradScaler(enabled=cihaz == "cuda")

    baslangic, gecmis, en_iyi, sayac = 1, [], -1.0, 0
    if devam_yolu.exists() and not a.sifirdan:
        d = torch.load(str(devam_yolu), map_location="cpu", weights_only=False)
        if d.get("bitti"):
            print(f"{ad} eğitimi daha önce tamamlanmış (en iyi doğrulama IoU {d['en_iyi']:.4f}). "
                  "Yeniden eğitmek için --sifirdan.")
            return
        model.load_state_dict(d["model"])
        opt.load_state_dict(d["opt"])
        zam.load_state_dict(d["zam"])
        olcekleyici.load_state_dict(d["olcekleyici"])
        baslangic, gecmis, en_iyi, sayac = d["epoch"] + 1, d["gecmis"], d["en_iyi"], d["sayac"]
        random.setstate(d["py_rng"])
        np.random.set_state(d["np_rng"])
        torch.set_rng_state(d["torch_rng"])
        print(f"Devam: {baslangic}. epoch'tan (en iyi doğrulama IoU şimdiye kadar {en_iyi:.4f})")
    else:
        tohumla(a.tohum)

    ey = DataLoader(KirpintiKumesi(egitim, a.kaynak, True), batch_size=a.batch, shuffle=True,
                    num_workers=a.isci, drop_last=len(egitim) > a.batch,
                    generator=torch.Generator().manual_seed(a.tohum + baslangic))
    dy = DataLoader(KirpintiKumesi(dogrulama, a.kaynak, False), batch_size=a.batch, num_workers=a.isci)

    def gunluk_yaz(bitti: bool):
        gunluk.write_text(json.dumps({"ayarlar": vars(a) | {"kaynak": str(a.kaynak)}, "en_iyi_dogrulama_IoU": en_iyi,
                                      "bitti": bitti, "gecmis": gecmis}, ensure_ascii=False, indent=1), encoding="utf-8")

    bitti = False
    for ep in range(baslangic, a.epoch + 1):
        model.train()
        t0, toplam = time.time(), 0.0
        for x, y in ey:
            x, y = x.to(cihaz), y.to(cihaz)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=cihaz == "cuda"):
                cikti = model(x)
                kayip = dice(cikti, y) + bce(cikti, y)
            olcekleyici.scale(kayip).backward()
            olcekleyici.step(opt)
            olcekleyici.update()
            toplam += kayip.item() * len(x)
        zam.step()
        d = dogrula(model, dy, cihaz)
        kayit = {"epoch": ep, "egitim_kaybi": toplam / max(1, len(egitim)),
                 **{f"dogrulama_{k}": v for k, v in d.items()}, "sure_sn": time.time() - t0}
        gecmis.append(kayit)
        print(f"ep {ep:3d} kayıp {kayit['egitim_kaybi']:.4f} · doğrulama IoU {d['IoU']:.4f} Dice {d['Dice']:.4f}")
        if d["IoU"] > en_iyi:
            en_iyi, sayac = d["IoU"], 0
            torch.save({"mimari": a.mimari, "encoder": a.encoder, "gorev": a.gorev, "boyut": seg.GIRIS_BOYUTU,
                        "pay_orani": seg.PAY_ORANI, "epoch": ep, "dogrulama": d,
                        "state_dict": model.state_dict()}, hedef)
        else:
            sayac += 1
        bitti = sayac >= a.sabir or ep == a.epoch
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "zam": zam.state_dict(),
                    "olcekleyici": olcekleyici.state_dict(), "epoch": ep, "gecmis": gecmis, "en_iyi": en_iyi,
                    "sayac": sayac, "bitti": bitti, "py_rng": random.getstate(), "np_rng": np.random.get_state(),
                    "torch_rng": torch.get_rng_state()}, devam_yolu)
        gunluk_yaz(bitti)
        if bitti:
            bitti_isareti.write_text("tamam\n", encoding="utf-8")
            if sayac >= a.sabir:
                print(f"Erken durdurma: {a.sabir} epoch iyileşme yok.")
            break
        if sure_doldu(1.5 * kayit["sure_sn"]):
            print(f"Oturum süresi doluyor: {ep}. epoch'ta durduruldu, sonraki oturumda devam edecek.")
            return
    print(f"En iyi doğrulama IoU {en_iyi:.4f} -> {hedef}")


if __name__ == "__main__":
    main()
