"""Folium harita yardımcıları.

İşaretler FixMyStreet / SeeClickFix'teki gibi DURUMA göre renklenir (açık = turuncu, işlemde = mavi,
çözüldü = yeşil); içinde sorunun türünün simgesi bulunur. Bildiren kişinin e-postası haritada ASLA gösterilmez.
"""
from __future__ import annotations

import base64
import io
from html import escape

import folium
from PIL import Image

from .yardimci import FOTO_DIZIN

VARSAYILAN_MERKEZ = (39.0, 35.0)  # Türkiye
VARSAYILAN_ZOOM = 6
DURUM_RENK = {"Alındı": "#f59e0b", "İnceleniyor": "#2563eb", "Onarıldı": "#16a34a"}
TUR_SIMGE = {"Çukur": "🕳️", "Yol hasarı": "🧱", "Su birikintisi": "💧"}
TUR_RENK = {"Çukur": "#dc2626", "Yol hasarı": "#ea580c", "Su birikintisi": "#0284c7"}  # herkese açık haritada
ONCELIK_RENK = {"Yüksek": "#dc2626", "Orta": "#d97706", "Düşük": "#16a34a"}
KAROLAR = "OpenStreetMap"  # anahtarsız, herkese açık altlık


def _kucuk_foto_html(foto_adi: str | None, genislik: int = 240) -> str:
    if not foto_adi:
        return ""
    yol = FOTO_DIZIN / foto_adi
    if not yol.exists():
        return ""
    im = Image.open(yol)
    im.thumbnail((genislik, genislik))
    t = io.BytesIO()
    im.convert("RGB").save(t, "JPEG", quality=75)
    b64 = base64.b64encode(t.getvalue()).decode()
    return f'<img src="data:image/jpeg;base64,{b64}" style="width:100%;border-radius:8px;margin-bottom:6px"/>'


def isaret_ikonu(tur: str | None, durum: str, boyut: int = 34, detay: bool = True) -> folium.DivIcon:
    """detay=True: renk duruma göre (belediye/bildiren görünümü). detay=False: renk türe göre (herkese açık)."""
    renk = DURUM_RENK.get(durum, "#64748b") if detay else TUR_RENK.get(tur or "", "#64748b")
    simge = TUR_SIMGE.get(tur or "", "⚠️")
    html = (
        f'<div style="width:{boyut}px;height:{boyut}px;border-radius:50% 50% 50% 0;transform:rotate(-45deg);'
        f'background:{renk};border:3px solid #fff;box-shadow:0 2px 6px rgba(0,0,0,.35);'
        f'display:flex;align-items:center;justify-content:center;">'
        f'<span style="transform:rotate(45deg);font-size:{boyut * 0.5:.0f}px;line-height:1">{simge}</span></div>'
    )
    return folium.DivIcon(html=html, icon_size=(boyut, boyut), icon_anchor=(boyut // 2, boyut))


def _popup(k: dict, detay: bool = True) -> str:
    """detay=False (herkese açık): durum ve belediye yanıtı GÖSTERİLMEZ."""
    durum_renk = DURUM_RENK.get(k["durum"], "#64748b")
    not_ = "" if not detay else (f'<div style="border-left:3px solid #1d4ed8;background:#eff6ff;padding:4px 6px;margin-top:6px;'
            f'font-size:12px">🏛️ {escape(k["belediye_notu"])}</div>') if k.get("belediye_notu") else ""
    return (
        f'<div style="font-family:system-ui,sans-serif;width:240px">'
        f'{_kucuk_foto_html(k.get("foto"))}'
        f'<div style="font-weight:700;font-size:14px">{TUR_SIMGE.get(k["tur"] or "", "⚠️")} {escape(k["tur"] or "-")}'
        f' <span style="color:#64748b;font-weight:400">#{k["id"]}</span></div>'
        f'<div style="margin:4px 0">'
        + (f'<span style="background:{durum_renk};color:#fff;border-radius:999px;padding:1px 8px;font-size:11px">'
           f'{k["durum"]}</span> ' if detay else "") +
        f'<span style="color:{ONCELIK_RENK.get(k["oncelik"], "#334155")};font-size:12px;font-weight:600">{k["oncelik"]} öncelik</span>'
        f'</div>'
        f'<div style="font-size:12px;color:#475569">👥 {k["sayac"]} kişi bildirdi · '
        f'{"✔ yapay zekâ doğruladı" if k["dogrulandi"] else "doğrulanmadı"}<br>'
        f'{k["olusturma"].replace("T", " ")[:16]}</div>{not_}</div>'
    )


def bildirim_haritasi(kayitlar: list[dict], merkez=None, zoom=None, detay: bool = False) -> folium.Map:
    """detay=False: herkese açık görünüm (durum/yanıt yok). detay=True: belediye paneli."""
    if kayitlar and merkez is None:
        merkez = (sum(k["lat"] for k in kayitlar) / len(kayitlar), sum(k["lon"] for k in kayitlar) / len(kayitlar))
        zoom = zoom or 15
    m = folium.Map(location=merkez or VARSAYILAN_MERKEZ, zoom_start=zoom or VARSAYILAN_ZOOM,
                   control_scale=True, tiles=KAROLAR)
    for k in kayitlar:
        folium.Marker(
            [k["lat"], k["lon"]],
            popup=folium.Popup(_popup(k, detay), max_width=270),
            tooltip=f'{TUR_SIMGE.get(k["tur"] or "", "⚠️")} {k["tur"]}' + (f' · {k["durum"]}' if detay else ""),
            icon=isaret_ikonu(k["tur"], k["durum"], detay=detay),
        ).add_to(m)
    return m


def konum_isareti(m: folium.Map, konum, etiket: str = "Siz buradasınız", dogruluk: float | None = None) -> None:
    """Kullanıcının konumu: mavi nokta + doğruluk dairesi (Google Haritalar benzeri)."""
    if dogruluk:
        folium.Circle(konum, radius=dogruluk, color="#1d4ed8", weight=0, fill=True, fill_opacity=0.15).add_to(m)
    folium.CircleMarker(konum, radius=8, color="#fff", weight=3, fill=True, fill_color="#1d4ed8",
                        fill_opacity=1, tooltip=etiket).add_to(m)
