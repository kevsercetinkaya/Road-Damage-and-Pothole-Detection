"""Belediyeye e-posta bildirimi — SİMÜLASYON.

Gerçek e-posta GÖNDERİLMEZ (SMTP yok, ağ erişimi yok). Her bildirim için outbox/ klasörüne
standart bir .eml dosyası yazılır; Belediye Paneli bunları listeler.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from email.message import EmailMessage
from email.utils import format_datetime

from .yardimci import FOTO_DIZIN, OUTBOX_DIZIN

GONDEREN = "yol-saglik-demo@ornek.local"
ALICI = "yol-hizmetleri@ornek-belediye.local"


def simule_gonder(b: dict, birlesti: bool = False, bildiren_eposta: str | None = None) -> str:
    """Belediyeye bildirim e-postası (simüle)."""
    OUTBOX_DIZIN.mkdir(exist_ok=True)
    msg = EmailMessage()
    msg["From"] = GONDEREN
    msg["To"] = ALICI
    msg["Date"] = format_datetime(datetime.now().astimezone())
    onek = "[GÜNCELLEME] " if birlesti else ""
    msg["Subject"] = f"{onek}[SİMÜLASYON] Yol hasarı bildirimi #{b['id']} — öncelik: {b['oncelik']}"
    harita = f"https://www.openstreetmap.org/?mlat={b['lat']}&mlon={b['lon']}#map=19/{b['lat']}/{b['lon']}"
    msg.set_content(
        "Bu e-posta Yol Sağlık demo uygulaması tarafından SİMÜLE edilmiştir; gerçek bir kuruma gönderilmemiştir.\n\n"
        f"Bildirim no : {b['id']}\n"
        f"Tür         : {b['tur']}\n"
        f"Öncelik     : {b['oncelik']}  (Yol Sağlık Skoru: {b['skor']})\n"
        f"Doğrulama   : {'Yapay zekâ ile doğrulandı' if b['dogrulandi'] else 'Doğrulanmadı'}\n"
        f"Bildiren sayısı: {b['sayac']}\n"
        f"Konum       : {b['lat']:.6f}, {b['lon']:.6f}\n"
        f"Harita      : {harita}\n"
        f"Açıklama    : {b.get('aciklama') or '-'}\n"
        f"Bildiren    : {b.get('bildiren') or 'Anonim'} <{bildiren_eposta or '-'}>\n"
    )
    foto = FOTO_DIZIN / b["foto"] if b.get("foto") else None
    if foto and foto.exists():
        msg.add_attachment(foto.read_bytes(), maintype="image", subtype="jpeg", filename=foto.name)
    dosya = OUTBOX_DIZIN / f"{datetime.now():%Y%m%d_%H%M%S}_bildirim{b['id']}.eml"
    dosya.write_bytes(bytes(msg))
    return dosya.name


def _vatandasa(alici: str, konu: str, govde: str, bildirim_id: int) -> str:
    OUTBOX_DIZIN.mkdir(exist_ok=True)
    msg = EmailMessage()
    msg["From"] = ALICI
    msg["To"] = alici
    msg["Date"] = format_datetime(datetime.now().astimezone())
    msg["Subject"] = f"[SİMÜLASYON] {konu}"
    msg.set_content("Bu e-posta Yol Sağlık demo uygulaması tarafından SİMÜLE edilmiştir.\n\n" + govde)
    dosya = OUTBOX_DIZIN / f"{datetime.now():%Y%m%d_%H%M%S}_vatandas{bildirim_id}_{uuid.uuid4().hex[:4]}.eml"
    dosya.write_bytes(bytes(msg))
    return dosya.name


def bildirim_alindi(alici: str, ad: str, b: dict, takip_edilebilir: bool) -> str:
    """Bildirene alındı e-postası."""
    takip = ("Durumunu uygulamada 'Bildirimlerim' sayfasından takip edebilirsiniz."
             if takip_edilebilir else
             "Misafir olarak bildirdiniz. Çözüm durumunu uygulamada takip etmek için ücretsiz hesap oluşturabilirsiniz.")
    return _vatandasa(alici, f"Bildiriminiz alındı (#{b['id']})", (
        f"Merhaba {ad or ''},\n\n#{b['id']} numaralı {b['tur'].lower()} bildiriminiz belediyeye iletildi.\n"
        f"Konum: {b['lat']:.5f}, {b['lon']:.5f}\n\n{takip}\n\nTeşekkürler,\nYol Sağlık"), b["id"])


def durum_degisti(alici: str, ad: str, b: dict, aciklama: str = "") -> str:
    """Belediye durumu güncelleyince bildirene haber."""
    ek = f"\nBelediyenin açıklaması: {aciklama}\n" if aciklama else ""
    return _vatandasa(alici, f"Bildiriminizin durumu: {b['durum']} (#{b['id']})", (
        f"Merhaba {ad or ''},\n\n#{b['id']} numaralı {b['tur'].lower()} bildiriminizin durumu "
        f"'{b['durum']}' olarak güncellendi.\n{ek}\nYol Sağlık"), b["id"])


def gonderilenler() -> list[dict]:
    """outbox/ içindeki simüle e-postalar (yeniden eskiye)."""
    from email import policy
    from email.parser import BytesParser

    sonuc = []
    if not OUTBOX_DIZIN.exists():
        return sonuc
    for p in sorted(OUTBOX_DIZIN.glob("*.eml"), reverse=True):
        m = BytesParser(policy=policy.default).parsebytes(p.read_bytes())
        govde = m.get_body(preferencelist=("plain",))
        sonuc.append(
            {
                "dosya": p.name,
                "konu": str(m["Subject"]),
                "kime": str(m["To"]),
                "tarih": str(m["Date"]),
                "govde": govde.get_content() if govde else "",
            }
        )
    return sonuc
