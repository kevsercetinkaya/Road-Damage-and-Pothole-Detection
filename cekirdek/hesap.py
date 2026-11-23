"""Hesaplar ve oturumlar: vatandaş ve belediye kullanıcıları.

- Şifreler PBKDF2-SHA256 (200 000 tur, kullanıcıya özel tuz) ile saklanır; düz şifre hiçbir yerde tutulmaz.
- Oturum anahtarı tarayıcıda saklanır; veritabanında yalnızca SHA-256 özeti durur (çalınan DB ile oturum açılamaz).
- Belediye hesapları uygulamadan oluşturulamaz; `python yonetim.py belediye-ekle` ile eklenir.
"""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from datetime import datetime, timedelta

from .db import baglan

VATANDAS, BELEDIYE = "vatandas", "belediye"
OTURUM_SURESI = timedelta(days=30)
_TUR = 200_000
EPOSTA_DESENI = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _sifre_ozeti(sifre: str, tuz: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", sifre.encode(), tuz, _TUR).hex()


def _anahtar_ozeti(anahtar: str) -> str:
    return hashlib.sha256(anahtar.encode()).hexdigest()


def eposta_gecerli(eposta: str) -> bool:
    return bool(EPOSTA_DESENI.match((eposta or "").strip()))


def _hesap_dict(r) -> dict:
    return {"id": r["id"], "eposta": r["eposta"], "ad": r["ad"], "rol": r["rol"]}


def hesap_olustur(eposta: str, ad: str, sifre: str, rol: str = VATANDAS) -> dict:
    """Yeni hesap. Hata durumunda ValueError (Türkçe mesaj)."""
    eposta = (eposta or "").strip().lower()
    ad = (ad or "").strip()
    if not eposta_gecerli(eposta):
        raise ValueError("Geçerli bir e-posta adresi girin.")
    if len(ad) < 2:
        raise ValueError("Adınızı girin.")
    if len(sifre or "") < 8:
        raise ValueError("Şifre en az 8 karakter olmalı.")
    if rol not in (VATANDAS, BELEDIYE):
        raise ValueError("Geçersiz rol.")
    tuz = secrets.token_bytes(16)
    with baglan() as c:
        if c.execute("SELECT 1 FROM hesaplar WHERE eposta=?", (eposta,)).fetchone():
            raise ValueError("Bu e-posta ile zaten bir hesap var. Giriş yapmayı deneyin.")
        cur = c.execute(
            "INSERT INTO hesaplar(eposta, ad, sifre_ozeti, tuz, rol, olusturma) VALUES(?,?,?,?,?,?)",
            (eposta, ad, _sifre_ozeti(sifre, tuz), tuz.hex(), rol, datetime.now().isoformat(timespec="seconds")),
        )
        return {"id": cur.lastrowid, "eposta": eposta, "ad": ad, "rol": rol}


def dogrula(eposta: str, sifre: str, rol: str | None = None) -> dict | None:
    """E-posta + şifre doğruysa hesap; değilse None. rol verilirse yalnızca o roldeki hesaplar kabul edilir."""
    eposta = (eposta or "").strip().lower()
    with baglan() as c:
        r = c.execute("SELECT * FROM hesaplar WHERE eposta=?", (eposta,)).fetchone()
    if r is None:
        _sifre_ozeti(sifre or "", b"zamanlama-esitleme")  # var olmayan hesapta da aynı süre harca
        return None
    if not hmac.compare_digest(_sifre_ozeti(sifre or "", bytes.fromhex(r["tuz"])), r["sifre_ozeti"]):
        return None
    if rol and r["rol"] != rol:
        return None
    return _hesap_dict(r)


def sifre_degistir(hesap_id: int, eski: str, yeni: str) -> None:
    with baglan() as c:
        r = c.execute("SELECT * FROM hesaplar WHERE id=?", (hesap_id,)).fetchone()
    if r is None or not hmac.compare_digest(_sifre_ozeti(eski, bytes.fromhex(r["tuz"])), r["sifre_ozeti"]):
        raise ValueError("Mevcut şifre yanlış.")
    if len(yeni or "") < 8:
        raise ValueError("Yeni şifre en az 8 karakter olmalı.")
    tuz = secrets.token_bytes(16)
    with baglan() as c:
        c.execute("UPDATE hesaplar SET sifre_ozeti=?, tuz=? WHERE id=?", (_sifre_ozeti(yeni, tuz), tuz.hex(), hesap_id))
        c.execute("DELETE FROM oturumlar WHERE hesap_id=?", (hesap_id,))  # diğer cihazlardaki oturumları kapat


def oturum_ac(hesap_id: int) -> str:
    anahtar = secrets.token_urlsafe(32)
    simdi = datetime.now()
    with baglan() as c:
        c.execute("DELETE FROM oturumlar WHERE bitis < ?", (simdi.isoformat(),))
        c.execute(
            "INSERT INTO oturumlar(anahtar_ozeti, hesap_id, bitis) VALUES(?,?,?)",
            (_anahtar_ozeti(anahtar), hesap_id, (simdi + OTURUM_SURESI).isoformat(timespec="seconds")),
        )
    return anahtar


def oturum_hesabi(anahtar: str) -> dict | None:
    if not anahtar:
        return None
    with baglan() as c:
        r = c.execute(
            """SELECT h.* FROM oturumlar o JOIN hesaplar h ON h.id = o.hesap_id
               WHERE o.anahtar_ozeti = ? AND o.bitis > ?""",
            (_anahtar_ozeti(anahtar), datetime.now().isoformat()),
        ).fetchone()
    return _hesap_dict(r) if r else None


def oturum_kapat(anahtar: str) -> None:
    if anahtar:
        with baglan() as c:
            c.execute("DELETE FROM oturumlar WHERE anahtar_ozeti=?", (_anahtar_ozeti(anahtar),))


def belediye_hesabi_var_mi() -> bool:
    with baglan() as c:
        return c.execute("SELECT 1 FROM hesaplar WHERE rol=?", (BELEDIYE,)).fetchone() is not None
