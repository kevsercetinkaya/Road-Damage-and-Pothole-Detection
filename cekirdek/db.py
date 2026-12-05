"""SQLite bildirim veritabanı + 15 m içindeki tekrar bildirimleri birleştirme."""
from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timedelta

from .yardimci import ESKI_FOTO_DIZIN, KOK, mesafe_m

DB_YOLU = KOK / "data" / "bildirimler.db"
BIRLESTIRME_MESAFESI_M = 15.0
DURUMLAR = ["Alındı", "İnceleniyor", "Onarıldı"]
ONCELIK_SIRA = {"Düşük": 0, "Orta": 1, "Yüksek": 2}


def baglan() -> sqlite3.Connection:
    DB_YOLU.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_YOLU, timeout=15)
    c.row_factory = sqlite3.Row
    c.execute(
        """CREATE TABLE IF NOT EXISTS bildirimler(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lat REAL NOT NULL, lon REAL NOT NULL,
            olusturma TEXT NOT NULL,
            tur TEXT, oncelik TEXT, skor REAL,
            dogrulandi INTEGER NOT NULL DEFAULT 0,
            sayac INTEGER NOT NULL DEFAULT 1,
            durum TEXT NOT NULL DEFAULT 'Alındı',
            bildiren TEXT, aciklama TEXT,
            foto TEXT
        )"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS fotograflar(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            bildirim_id INTEGER NOT NULL, foto TEXT NOT NULL, olusturma TEXT NOT NULL
        )"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS foto_verileri(
            ad TEXT PRIMARY KEY, veri BLOB NOT NULL, olusturma TEXT NOT NULL
        )"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS durum_gecmisi(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            bildirim_id INTEGER NOT NULL, durum TEXT NOT NULL, aciklama TEXT, tarih TEXT NOT NULL
        )"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS hesaplar(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            eposta TEXT NOT NULL UNIQUE, ad TEXT NOT NULL,
            sifre_ozeti TEXT NOT NULL, tuz TEXT NOT NULL,
            rol TEXT NOT NULL CHECK (rol IN ('vatandas', 'belediye')),
            olusturma TEXT NOT NULL
        )"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS oturumlar(
            anahtar_ozeti TEXT PRIMARY KEY, hesap_id INTEGER NOT NULL, bitis TEXT NOT NULL
        )"""
    )
    # eski veritabanlarına yeni sütunları ekle (veri kaybı olmadan)
    for tablo, sutun, tip in [
        ("bildirimler", "kullanici", "TEXT"),
        ("bildirimler", "belediye_notu", "TEXT"),
        ("bildirimler", "guncelleme", "TEXT"),
        ("bildirimler", "ai_tur", "TEXT"),
        ("bildirimler", "ai_guven", "REAL"),
        ("bildirimler", "hesap_id", "INTEGER"),
        ("bildirimler", "eposta", "TEXT"),
        ("fotograflar", "kullanici", "TEXT"),
        ("fotograflar", "hesap_id", "INTEGER"),
        ("fotograflar", "eposta", "TEXT"),
    ]:
        if sutun not in {r[1] for r in c.execute(f"PRAGMA table_info({tablo})")}:
            c.execute(f"ALTER TABLE {tablo} ADD COLUMN {sutun} {tip}")
    global _ESKI_FOTOLAR_AKTARILDI
    if not _ESKI_FOTOLAR_AKTARILDI:
        _eski_fotolari_aktar(c)
        _ESKI_FOTOLAR_AKTARILDI = True
    return c


_ESKI_FOTOLAR_AKTARILDI = False


def _eski_fotolari_aktar(c: sqlite3.Connection) -> None:
    """Eski sürümde diske (data/fotograflar/) yazılan fotoğrafları veritabanına taşır (dosyalar silinmez)."""
    if not ESKI_FOTO_DIZIN.is_dir():
        return
    for yol in ESKI_FOTO_DIZIN.glob("*.jpg"):
        c.execute(
            "INSERT OR IGNORE INTO foto_verileri(ad, veri, olusturma) VALUES(?,?,?)",
            (yol.name, yol.read_bytes(), datetime.fromtimestamp(yol.stat().st_mtime).isoformat(timespec="seconds")),
        )
    c.commit()


def foto_kaydet(jpeg_bytes: bytes) -> str:
    """Fotoğrafı veritabanına (BLOB) kaydeder; bildirim kayıtlarında kullanılacak adı döndürür."""
    ad = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}.jpg"
    with baglan() as c:
        c.execute(
            "INSERT INTO foto_verileri(ad, veri, olusturma) VALUES(?,?,?)",
            (ad, sqlite3.Binary(jpeg_bytes), datetime.now().isoformat(timespec="seconds")),
        )
    return ad


def foto_getir(ad: str | None) -> bytes | None:
    """Adı verilen fotoğrafın JPEG baytları; yoksa None."""
    if not ad:
        return None
    with baglan() as c:
        r = c.execute("SELECT veri FROM foto_verileri WHERE ad=?", (ad,)).fetchone()
    return bytes(r["veri"]) if r else None


def yakin_bildirim(c, lat: float, lon: float, tur: str | None = None):
    """Onarılmamış ve (verildiyse) AYNI TÜRDEKİ bildirimler arasında 15 m içindeki en yakını.

    Aynı yerdeki çukur ile yol hasarı farklı sorunlardır; birleştirilmez.
    """
    en_iyi, en_d = None, 1e12
    sorgu, arg = "SELECT * FROM bildirimler WHERE durum != 'Onarıldı'", ()
    if tur:
        sorgu, arg = sorgu + " AND tur = ?", (tur,)
    for r in c.execute(sorgu, arg):
        d = mesafe_m(lat, lon, r["lat"], r["lon"])
        if d <= BIRLESTIRME_MESAFESI_M and d < en_d:
            en_iyi, en_d = r, d
    return en_iyi, en_d


def bildirim_ekle(lat, lon, tur, oncelik, skor, dogrulandi, bildiren, aciklama, foto_adi,
                  hesap_id: int | None = None, eposta: str | None = None,
                  ai_tur: str | None = None, ai_guven: float | None = None) -> dict:
    """Yeni bildirim ekler veya yakındakiyle birleştirir. Dönüş: {"id", "birlesti", "sayac"}

    hesap_id: giriş yapmış vatandaşın hesabı ("Bildirimlerim" takibi için); misafir bildiriminde None.
    eposta: bildirenin e-postası (misafirden formda alınır; yalnızca belediye görür, haritada gösterilmez).
    """
    simdi = datetime.now().isoformat(timespec="seconds")
    with baglan() as c:
        yakin, _ = yakin_bildirim(c, lat, lon, tur)
        if yakin is not None:
            yeni_oncelik = yakin["oncelik"]
            if ONCELIK_SIRA.get(oncelik, 0) > ONCELIK_SIRA.get(yakin["oncelik"], 0):
                yeni_oncelik = oncelik
            sayac = yakin["sayac"] + 1
            dog = 1 if (yakin["dogrulandi"] or dogrulandi) else 0
            c.execute(
                "UPDATE bildirimler SET sayac=?, oncelik=?, dogrulandi=? WHERE id=?",
                (sayac, yeni_oncelik, dog, yakin["id"]),
            )
            c.execute(
                "INSERT INTO fotograflar(bildirim_id, foto, olusturma, hesap_id, eposta) VALUES(?,?,?,?,?)",
                (yakin["id"], foto_adi, simdi, hesap_id, eposta),
            )
            return {"id": yakin["id"], "birlesti": True, "sayac": sayac}
        cur = c.execute(
            """INSERT INTO bildirimler(lat,lon,olusturma,tur,oncelik,skor,dogrulandi,bildiren,aciklama,foto,
                                       hesap_id,eposta,ai_tur,ai_guven,guncelleme)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (lat, lon, simdi, tur, oncelik, skor, int(dogrulandi), bildiren, aciklama, foto_adi,
             hesap_id, eposta, ai_tur, ai_guven, simdi),
        )
        c.execute(
            "INSERT INTO durum_gecmisi(bildirim_id, durum, aciklama, tarih) VALUES(?,?,?,?)",
            (cur.lastrowid, "Alındı", "Bildirim alındı ve belediyeye iletildi.", simdi),
        )
        return {"id": cur.lastrowid, "birlesti": False, "sayac": 1}


def hepsi() -> list[dict]:
    with baglan() as c:
        return [dict(r) for r in c.execute("SELECT * FROM bildirimler ORDER BY id DESC")]


def getir(bildirim_id: int) -> dict | None:
    with baglan() as c:
        r = c.execute("SELECT * FROM bildirimler WHERE id=?", (bildirim_id,)).fetchone()
        return dict(r) if r else None


def durum_guncelle(bildirim_id: int, durum: str, aciklama: str = "") -> None:
    """Belediyenin geri dönüşü: durum + (isteğe bağlı) vatandaşa açıklama. Geçmişe de yazılır."""
    simdi = datetime.now().isoformat(timespec="seconds")
    with baglan() as c:
        c.execute(
            "UPDATE bildirimler SET durum=?, belediye_notu=COALESCE(NULLIF(?, ''), belediye_notu), guncelleme=? WHERE id=?",
            (durum, aciklama.strip(), simdi, bildirim_id),
        )
        c.execute(
            "INSERT INTO durum_gecmisi(bildirim_id, durum, aciklama, tarih) VALUES(?,?,?,?)",
            (bildirim_id, durum, aciklama.strip() or None, simdi),
        )


def kullanici_bildirimleri(hesap_id: int) -> list[dict]:
    """Hesabın yaptığı (veya başka bir bildirime birleştirilen) bildirimler, yeniden eskiye.

    Her kayıtta "benim_tarihim" (kullanıcının bildirdiği an) ve "birlesik" (başkasının kaydına eklendi mi) bulunur.
    """
    if not hesap_id:
        return []
    with baglan() as c:
        satirlar = c.execute(
            """SELECT b.*, b.olusturma AS benim_tarihim, 0 AS birlesik FROM bildirimler b WHERE b.hesap_id = ?
               UNION ALL
               SELECT b.*, MIN(f.olusturma) AS benim_tarihim, 1 AS birlesik
                 FROM fotograflar f JOIN bildirimler b ON b.id = f.bildirim_id
                WHERE f.hesap_id = ? AND COALESCE(b.hesap_id, -1) != ?
                GROUP BY b.id""",
            (hesap_id, hesap_id, hesap_id),
        ).fetchall()
        return sorted((dict(r) for r in satirlar), key=lambda r: r["benim_tarihim"], reverse=True)


def bildirenler(bildirim_id: int) -> list[dict]:
    """Bir bildirimi yapan herkesin iletişim bilgisi (belediye e-posta bildirimi için).

    Dönüş: [{"eposta", "ad"}] — hesaplı kullanıcılar hesabındaki e-postayla, misafirler formdaki e-postayla.
    """
    with baglan() as c:
        satirlar = c.execute(
            """SELECT COALESCE(h.eposta, b.eposta) AS eposta, COALESCE(h.ad, b.bildiren) AS ad
                 FROM bildirimler b LEFT JOIN hesaplar h ON h.id = b.hesap_id WHERE b.id = ?
               UNION
               SELECT COALESCE(h.eposta, f.eposta), COALESCE(h.ad, 'Vatandaş')
                 FROM fotograflar f LEFT JOIN hesaplar h ON h.id = f.hesap_id WHERE f.bildirim_id = ?""",
            (bildirim_id, bildirim_id),
        ).fetchall()
    gorulen, sonuc = set(), []
    for r in satirlar:
        if r["eposta"] and r["eposta"] not in gorulen:
            gorulen.add(r["eposta"])
            sonuc.append(dict(r))
    return sonuc


def destek_ekle(bildirim_id: int) -> int:
    """"Ben de gördüm": bildiren sayısını 1 artırır, yeni sayıyı döndürür."""
    with baglan() as c:
        c.execute("UPDATE bildirimler SET sayac = sayac + 1 WHERE id=?", (bildirim_id,))
        return c.execute("SELECT sayac FROM bildirimler WHERE id=?", (bildirim_id,)).fetchone()["sayac"]


def istatistikler() -> dict:
    """Ana sayfa / panel özetleri."""
    simdi = datetime.now()
    hafta, ay = (simdi - timedelta(days=7)).isoformat(), (simdi - timedelta(days=30)).isoformat()
    with baglan() as c:
        aktif = c.execute("SELECT COUNT(*) n FROM bildirimler WHERE durum != 'Onarıldı'").fetchone()["n"]
        son7 = c.execute("SELECT COUNT(*) n FROM bildirimler WHERE olusturma >= ?", (hafta,)).fetchone()["n"]
        cozulen30 = c.execute(
            "SELECT COUNT(*) n FROM bildirimler WHERE durum = 'Onarıldı' AND guncelleme >= ?", (ay,)
        ).fetchone()["n"]
        cozulen_toplam = c.execute("SELECT COUNT(*) n FROM bildirimler WHERE durum = 'Onarıldı'").fetchone()["n"]
        sureler = [
            (datetime.fromisoformat(r["guncelleme"]) - datetime.fromisoformat(r["olusturma"])).total_seconds() / 86400
            for r in c.execute("SELECT olusturma, guncelleme FROM bildirimler WHERE durum='Onarıldı' AND guncelleme IS NOT NULL")
        ]
    return {
        "aktif": aktif,
        "son7": son7,
        "cozulen30": cozulen30,
        "cozulen_toplam": cozulen_toplam,
        "ort_cozum_gun": (sum(sureler) / len(sureler)) if sureler else None,
    }


def kullanici_istatistikleri(hesap_id: int | None) -> dict:
    """Ana sayfa için vatandaşın kendi sayıları: son 7 günde bildirdikleri, son 30 günde çözülen bildirimleri."""
    simdi = datetime.now()
    hafta, ay = (simdi - timedelta(days=7)).isoformat(), (simdi - timedelta(days=30)).isoformat()
    kayitlar = kullanici_bildirimleri(hesap_id)
    return {
        "son7": sum(k["benim_tarihim"] >= hafta for k in kayitlar),
        "cozulen30": sum(k["durum"] == "Onarıldı" and (k["guncelleme"] or "") >= ay for k in kayitlar),
    }


def gecmis(bildirim_id: int) -> list[dict]:
    with baglan() as c:
        return [dict(r) for r in c.execute(
            "SELECT * FROM durum_gecmisi WHERE bildirim_id=? ORDER BY tarih, id", (bildirim_id,)
        )]


def tumunu_sil() -> None:
    """Demo verisini sıfırlar (yalnızca veritabanı kayıtları)."""
    with baglan() as c:
        c.execute("DELETE FROM bildirimler")
        c.execute("DELETE FROM fotograflar")
        c.execute("DELETE FROM foto_verileri")
        c.execute("DELETE FROM durum_gecmisi")
