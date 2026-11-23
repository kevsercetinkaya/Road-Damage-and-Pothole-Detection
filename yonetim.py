"""Yönetim komutları (sunucuyu çalıştıran bilgisayarda).

Belediye hesabı ekleme (belediye hesapları uygulama üzerinden AÇILAMAZ):
    python yonetim.py belediye-ekle --eposta yol@belediye.gov.tr --ad "Yol Bakım Müdürlüğü"
    (şifre sorulur; boş bırakılırsa güçlü bir şifre üretilip ekrana yazılır)

Unutulan şifreyi sıfırlama (vatandaş veya belediye):
    python yonetim.py sifre-sifirla --eposta yol@belediye.gov.tr

Hesapları listeleme:
    python yonetim.py hesaplar
"""
from __future__ import annotations

import argparse
import getpass
import secrets

from cekirdek import db, hesap


def belediye_ekle(eposta: str, ad: str, sifre: str | None) -> None:
    uretildi = False
    if not sifre:
        sifre = getpass.getpass("Şifre (boş bırakırsanız otomatik üretilir): ")
    if not sifre:
        sifre, uretildi = secrets.token_urlsafe(12), True
    h = hesap.hesap_olustur(eposta, ad, sifre, rol=hesap.BELEDIYE)
    print(f"Belediye hesabı oluşturuldu: {h['eposta']} ({h['ad']})")
    if uretildi:
        print(f"Üretilen şifre: {sifre}   (bir yere kaydedin; panelden değiştirebilirsiniz)")


def sifre_sifirla(eposta: str) -> None:
    """Unutulan şifre: yeni güçlü şifre üretir, ekrana yazar ve hesabın tüm oturumlarını kapatır."""
    import hashlib

    yeni = secrets.token_urlsafe(12)
    tuz = secrets.token_bytes(16)
    ozet = hashlib.pbkdf2_hmac("sha256", yeni.encode(), tuz, hesap._TUR).hex()
    with db.baglan() as c:
        r = c.execute("SELECT id FROM hesaplar WHERE eposta=?", (eposta.strip().lower(),)).fetchone()
        if r is None:
            raise SystemExit(f"Hesap bulunamadı: {eposta}")
        c.execute("UPDATE hesaplar SET sifre_ozeti=?, tuz=? WHERE id=?", (ozet, tuz.hex(), r["id"]))
        c.execute("DELETE FROM oturumlar WHERE hesap_id=?", (r["id"],))
    print(f"{eposta} için yeni şifre: {yeni}")


def hesaplari_listele() -> None:
    with db.baglan() as c:
        for r in c.execute("SELECT id, eposta, ad, rol, olusturma FROM hesaplar ORDER BY rol, id"):
            print(f"#{r['id']:<4} {r['rol']:<9} {r['eposta']:<35} {r['ad']}  ({r['olusturma']})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Yol Sağlık yönetim komutları")
    alt = p.add_subparsers(dest="komut", required=True)
    b = alt.add_parser("belediye-ekle", help="Belediye personeli hesabı ekle")
    b.add_argument("--eposta", required=True)
    b.add_argument("--ad", required=True)
    b.add_argument("--sifre", help="Verilmezse sorulur / üretilir")
    sf = alt.add_parser("sifre-sifirla", help="Unutulan şifreyi sıfırla (yeni şifre üretilir)")
    sf.add_argument("--eposta", required=True)
    alt.add_parser("hesaplar", help="Hesapları listele")
    a = p.parse_args()
    if a.komut == "belediye-ekle":
        belediye_ekle(a.eposta, a.ad, a.sifre)
    elif a.komut == "sifre-sifirla":
        sifre_sifirla(a.eposta)
    else:
        hesaplari_listele()
