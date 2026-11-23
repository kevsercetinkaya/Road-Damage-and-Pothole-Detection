"""Sayfalar arası ortak yardımcılar."""
from __future__ import annotations

import threading
from datetime import datetime

import streamlit as st

from cekirdek import yolo_tespit
from cekirdek.yardimci import RENKLER

ONCELIK_EMOJI = {"Yüksek": "🔴", "Orta": "🟡", "Düşük": "🟢"}

# app.py her çalıştırmada doldurur: {"ana": st.Page, "bildir": st.Page, ...} — st.page_link için
SAYFALAR: dict = {}


@st.cache_resource(show_spinner=False)
def _yukleyici() -> dict:
    """Modeli sunucu sürecinde YALNIZCA BİR KEZ, arka plan iş parçacığında yükler.

    Sayfalar beklemeden açılır; modele ihtiyaç duyan adım (fotoğrafla bildirim) hazır olana kadar bekler.
    """
    durum = {"model": None, "bilgi": "Yükleniyor…", "hazir": threading.Event()}

    def is_():
        try:
            model, bilgi = yolo_tespit.model_yukle()
            if model is not None:
                yolo_tespit.isit(model)
            durum["model"], durum["bilgi"] = model, bilgi
        except Exception as e:  # beklenmeyen hata: kullanıcı türü elle seçerek bildirebilir
            durum["bilgi"] = f"Model yüklenemedi: {e}"
        finally:
            durum["hazir"].set()

    threading.Thread(target=is_, name="yolo-yukleyici", daemon=True).start()
    return durum


def model_on_yukle() -> None:
    """Yüklemeyi başlatır (beklemez). app.py her açılışta çağırır."""
    _yukleyici()


def model_bekle():
    """Model hazır olana kadar bekler ve modeli (veya None) döndürür."""
    d = _yukleyici()
    if not d["hazir"].is_set():
        with st.spinner("Yapay zekâ modeli hazırlanıyor (sunucu açıldıktan sonra yalnızca bir kez)…"):
            d["hazir"].wait()
    return d["model"]


def model_durumu() -> tuple[str, str]:
    """("hazir"|"yukleniyor"|"hata", açıklama) — yalnızca belediye panelinde gösterilir."""
    d = _yukleyici()
    if not d["hazir"].is_set():
        return "yukleniyor", "Yapay zekâ modeli arka planda yükleniyor…"
    if d["model"] is None:
        return "hata", d["bilgi"]
    notlar = "".join(f"  \n⚠ {n}" for n in d["model"].notlar)
    return "hazir", f"{d['bilgi']}  \nCihaz: {yolo_tespit.cihaz()}{notlar}"


def kenar_cubugu_modeli(gerekli: bool = True):
    """Geriye dönük uyumluluk: gerekli=True ise modeli bekler. Vatandaş ekranında teknik durum gösterilmez."""
    return model_bekle() if gerekli else _yukleyici()["model"]


def renk(oncelik: str):
    return RENKLER.get(oncelik, (220, 38, 38))


TUR_IKON = yolo_tespit.TUR_IKON
DURUM_ADIMLARI = ["Alındı", "İnceleniyor", "Onarıldı"]
DURUM_IKON = {"Alındı": "📨", "İnceleniyor": "🔧", "Onarıldı": "✅"}
DURUM_RENK = {"Alındı": "#f59e0b", "İnceleniyor": "#2563eb", "Onarıldı": "#16a34a"}  # FixMyStreet benzeri: açık/işlemde/çözüldü


def once(iso: str | None) -> str:
    """'3 saat önce' gibi göreli zaman."""
    if not iso:
        return ""
    try:
        fark = datetime.now() - datetime.fromisoformat(iso)
    except ValueError:
        return iso
    sn = int(fark.total_seconds())
    if sn < 60:
        return "az önce"
    if sn < 3600:
        return f"{sn // 60} dk önce"
    if sn < 86400:
        return f"{sn // 3600} saat önce"
    if sn < 86400 * 30:
        return f"{sn // 86400} gün önce"
    return iso[:10]


STIL = """
<style>
/* --- genel --- */
.block-container { padding-top: 1.6rem; max-width: 1280px; }
h1, h2, h3 { letter-spacing: -.02em; }
[data-testid="stMetric"] { background:#fff; border:1px solid #e2e8f0; border-radius:.9rem; padding:.8rem 1rem; }
[data-testid="stMetricLabel"] p { font-size:.82rem; color:#64748b; }
/* --- kenar çubuğu --- */
[data-testid="stSidebar"] .ys-hesap { background:#1e293b; border-radius:.8rem; padding:.75rem .9rem; margin:.3rem 0 .6rem; }
[data-testid="stSidebar"] .ys-hesap b { color:#fff; }
[data-testid="stSidebar"] .ys-hesap small { color:#94a3b8; }
/* --- üst bant (hero) --- */
.ys-hero { position:relative; overflow:hidden; padding:1.6rem 1.8rem; border-radius:1.1rem; margin-bottom:1rem; color:#fff;
  background: radial-gradient(circle at 85% 20%, rgba(96,165,250,.45), transparent 45%),
              linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #1d4ed8 100%); }
.ys-hero h1 { color:#fff; margin:0; padding:0; font-size:2.1rem; }
.ys-hero p { margin:.4rem 0 0; color:#cbd5e1; font-size:1.02rem; max-width:720px; }
.ys-hero .ys-istat { display:flex; gap:1.6rem; margin-top:1rem; flex-wrap:wrap; }
.ys-hero .ys-istat div { font-size:.8rem; color:#93c5fd; text-transform:uppercase; letter-spacing:.04em; }
.ys-hero .ys-istat b { display:block; font-size:1.6rem; color:#fff; letter-spacing:0; text-transform:none; }
/* --- rozetler / kartlar --- */
.ys-rozet { display:inline-block; padding:.12rem .55rem; border-radius:999px; font-size:.76rem; font-weight:600; margin:0 .3rem .2rem 0; }
.ys-Yüksek { background:#fee2e2; color:#b91c1c; }
.ys-Orta { background:#fef3c7; color:#b45309; }
.ys-Düşük { background:#dcfce7; color:#15803d; }
.ys-d-Alındı { background:#fef3c7; color:#92400e; }
.ys-d-İnceleniyor { background:#dbeafe; color:#1e40af; }
.ys-d-Onarıldı { background:#dcfce7; color:#166534; }
.ys-tur { background:#f1f5f9; color:#0f172a; }
.ys-adimlar { display:flex; gap:.25rem; margin:.45rem 0 .25rem; }
.ys-adim { flex:1; text-align:center; font-size:.74rem; padding:.3rem .2rem; border-radius:.45rem; background:#f1f5f9; color:#94a3b8; }
.ys-adim.tamam { background:#1d4ed8; color:#fff; }
.ys-adim.bitti { background:#16a34a; color:#fff; }
.ys-kucuk { font-size:.8rem; color:#64748b; }
.ys-baslik { font-weight:700; font-size:1rem; margin:.1rem 0 .15rem; }
.ys-not { border-left:3px solid #1d4ed8; background:#eff6ff; padding:.45rem .65rem; border-radius:.35rem; font-size:.88rem; margin-top:.4rem; }
.ys-adim-no { display:inline-flex; align-items:center; justify-content:center; width:1.6rem; height:1.6rem; border-radius:50%;
  background:#1d4ed8; color:#fff; font-weight:700; font-size:.85rem; margin-right:.45rem; }
.ys-bolum { font-weight:700; font-size:1.05rem; margin:.2rem 0 .5rem; display:flex; align-items:center; }
.ys-lejant { display:flex; gap:1rem; flex-wrap:wrap; font-size:.8rem; color:#475569; margin:.2rem 0 .4rem; }
.ys-lejant span::before { content:""; display:inline-block; width:.7rem; height:.7rem; border-radius:50%; margin-right:.3rem;
  vertical-align:-1px; background: var(--r); }
.ys-cta { background:#eff6ff; border:1px dashed #93c5fd; border-radius:.8rem; padding:.7rem .9rem; font-size:.9rem; }
.ys-giris-kart { max-width: 460px; margin: 1.5rem auto 0; }
</style>
"""


def rozetler(k: dict) -> str:
    return (f'<span class="ys-rozet ys-tur">{tur_etiketi(k.get("tur"))}</span>'
            f'<span class="ys-rozet ys-d-{k["durum"]}">{DURUM_IKON.get(k["durum"], "")} {k["durum"]}</span>'
            f'<span class="ys-rozet ys-{k["oncelik"]}">{k["oncelik"]} öncelik</span>')


def tur_etiketi(tur: str | None) -> str:
    tur = tur or "Bilinmiyor"
    return f"{TUR_IKON.get(tur, '⚠️')} {tur}"


def durum_adimlari(durum: str) -> str:
    """Alındı → İnceleniyor → Onarıldı ilerleme çubuğu (HTML)."""
    sira = DURUM_ADIMLARI.index(durum) if durum in DURUM_ADIMLARI else 0
    parcalar = []
    for i, ad in enumerate(DURUM_ADIMLARI):
        sinif = ("bitti" if durum == "Onarıldı" else "tamam") if i <= sira else ""
        parcalar.append(f'<div class="ys-adim {sinif}">{DURUM_IKON[ad]} {ad}</div>')
    return '<div class="ys-adimlar">' + "".join(parcalar) + "</div>"


def lejant() -> str:
    return ('<div class="ys-lejant">'
            + "".join(f'<span style="--r:{r}">{d}</span>' for d, r in DURUM_RENK.items())
            + "<span style=\"--r:#1d4ed8\">Siz</span></div>")


def bolum(no: int | str, baslik: str) -> None:
    st.markdown(f'<div class="ys-bolum"><span class="ys-adim-no">{no}</span>{baslik}</div>', unsafe_allow_html=True)
