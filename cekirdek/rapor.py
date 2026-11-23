"""Belediyeye iletilecek PDF rapor (ReportLab, Türkçe karakter için DejaVu)."""
from __future__ import annotations

import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String

from .yardimci import FONT_KALIN, FONT_NORMAL, FOTO_DIZIN

pdfmetrics.registerFont(TTFont("DV", str(FONT_NORMAL)))
pdfmetrics.registerFont(TTFont("DV-B", str(FONT_KALIN)))

RENK = {"Yüksek": colors.HexColor("#dc2626"), "Orta": colors.HexColor("#eab308"), "Düşük": colors.HexColor("#22c55e")}
SIRA = {"Yüksek": 0, "Orta": 1, "Düşük": 2}


def _stil():
    return {
        "baslik": ParagraphStyle("b", fontName="DV-B", fontSize=20, leading=24, spaceAfter=6),
        "alt": ParagraphStyle("a", fontName="DV", fontSize=10, textColor=colors.HexColor("#555555"), leading=14),
        "h2": ParagraphStyle("h2", fontName="DV-B", fontSize=13, leading=16, spaceBefore=10, spaceAfter=4),
        "n": ParagraphStyle("n", fontName="DV", fontSize=9.5, leading=13),
        "kucuk": ParagraphStyle("k", fontName="DV", fontSize=8, leading=11, textColor=colors.HexColor("#666666")),
    }


def _sematik_harita(kayitlar: list[dict], genislik=16 * cm, yukseklik=7 * cm) -> Drawing:
    """İnternet gerektirmeyen şematik konum grafiği (arka plan harita karosu YOK)."""
    d = Drawing(genislik, yukseklik)
    d.add(Rect(0, 0, genislik, yukseklik, fillColor=colors.HexColor("#f3f4f6"), strokeColor=colors.HexColor("#9ca3af")))
    if not kayitlar:
        return d
    lats = [k["lat"] for k in kayitlar]
    lons = [k["lon"] for k in kayitlar]
    pad = 0.0005
    la0, la1 = min(lats) - pad, max(lats) + pad
    lo0, lo1 = min(lons) - pad, max(lons) + pad
    m = 22
    for i in range(1, 4):
        x = m + (genislik - 2 * m) * i / 4
        y = m + (yukseklik - 2 * m) * i / 4
        d.add(Line(x, m, x, yukseklik - m, strokeColor=colors.HexColor("#e5e7eb")))
        d.add(Line(m, y, genislik - m, y, strokeColor=colors.HexColor("#e5e7eb")))
    for i, k in enumerate(kayitlar, 1):
        x = m + (k["lon"] - lo0) / (lo1 - lo0) * (genislik - 2 * m)
        y = m + (k["lat"] - la0) / (la1 - la0) * (yukseklik - 2 * m)
        d.add(Circle(x, y, 7, fillColor=RENK.get(k["oncelik"], colors.grey), strokeColor=colors.white))
        d.add(String(x, y - 3, str(k["id"]), fontName="DV-B", fontSize=7, fillColor=colors.white, textAnchor="middle"))
    d.add(String(m, 6, f"Enlem {la0:.4f}–{la1:.4f}   Boylam {lo0:.4f}–{lo1:.4f}", fontName="DV", fontSize=7))
    return d


def pdf_olustur(kayitlar: list[dict], baslik_notu: str = "") -> bytes:
    kayitlar = sorted(kayitlar, key=lambda k: (SIRA.get(k["oncelik"], 9), -k["sayac"]))
    st = _stil()
    tampon = io.BytesIO()
    doc = SimpleDocTemplate(tampon, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="Yol Hasarı Bildirim Raporu")
    o = []
    o.append(Paragraph("Yol Hasarı ve Çukur Bildirim Raporu", st["baslik"]))
    o.append(Paragraph(f"Oluşturulma: {datetime.now():%d.%m.%Y %H:%M} &nbsp;•&nbsp; Kayıt sayısı: {len(kayitlar)}", st["alt"]))
    o.append(Paragraph("Bu rapor bir ders projesi (görüntü işleme) kapsamında demo olarak üretilmiştir; "
                       "gerçek bir kuruma iletilmemiştir.", st["kucuk"]))
    if baslik_notu:
        o.append(Spacer(1, 6))
        o.append(Paragraph(baslik_notu, st["n"]))

    sayim = {"Yüksek": 0, "Orta": 0, "Düşük": 0}
    for k in kayitlar:
        sayim[k["oncelik"]] = sayim.get(k["oncelik"], 0) + 1
    o.append(Paragraph("Özet", st["h2"]))
    ozet = Table([["Yüksek öncelik", "Orta öncelik", "Düşük öncelik"], [sayim["Yüksek"], sayim["Orta"], sayim["Düşük"]]],
                 colWidths=[5.6 * cm] * 3)
    ozet.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "DV"), ("FONTNAME", (0, 1), (-1, 1), "DV-B"), ("FONTSIZE", (0, 1), (-1, 1), 18),
        ("TEXTCOLOR", (0, 0), (0, 1), RENK["Yüksek"]), ("TEXTCOLOR", (1, 0), (1, 1), colors.HexColor("#a16207")),
        ("TEXTCOLOR", (2, 0), (2, 1), RENK["Düşük"]), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")), ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#e5e7eb")),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    o.append(ozet)

    o.append(Paragraph("Konum haritası (şematik)", st["h2"]))
    o.append(_sematik_harita(kayitlar))
    o.append(Paragraph("Numaralar bildirim numaralarıdır; renk önceliği gösterir. Gerçek harita için tablodaki bağlantıları kullanın.", st["kucuk"]))

    o.append(Paragraph("Öncelik tablosu", st["h2"]))
    satir = [["No", "Tür", "Öncelik", "Skor", "Bildiren", "Durum", "Konum"]]
    for k in kayitlar:
        link = f'<link href="https://www.openstreetmap.org/?mlat={k["lat"]}&amp;mlon={k["lon"]}#map=19/{k["lat"]}/{k["lon"]}" color="blue">{k["lat"]:.5f}, {k["lon"]:.5f}</link>'
        satir.append([k["id"], Paragraph(k["tur"] or "-", st["n"]), k["oncelik"], f'{k["skor"]:.0f}', k["sayac"], k["durum"], Paragraph(link, st["n"])])
    tablo = Table(satir, colWidths=[1.0 * cm, 3.6 * cm, 2.0 * cm, 1.3 * cm, 1.8 * cm, 2.4 * cm, 4.9 * cm], repeatRows=1)
    ts = [("FONTNAME", (0, 0), (-1, -1), "DV"), ("FONTNAME", (0, 0), (-1, 0), "DV-B"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
          ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f3f4f6")), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d1d5db")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    for i, k in enumerate(kayitlar, 1):
        ts.append(("TEXTCOLOR", (2, i), (2, i), RENK.get(k["oncelik"], colors.black)))
        ts.append(("FONTNAME", (2, i), (2, i), "DV-B"))
    tablo.setStyle(TableStyle(ts))
    o.append(tablo)
    o.append(Paragraph("“Bildiren” sütunu, aynı çukur için (15 m içinde) gelen toplam bildirim sayısıdır.", st["kucuk"]))

    o.append(Paragraph("Bildirim ayrıntıları", st["h2"]))
    for k in kayitlar:
        blok = []
        baslik = f'#{k["id"]} — {k["tur"] or "-"} — Öncelik: {k["oncelik"]} — {"Doğrulandı" if k["dogrulandi"] else "Doğrulanmadı"}'
        blok.append(Paragraph(baslik, ParagraphStyle("bb", parent=st["n"], fontName="DV-B")))
        metin = f'Tarih: {k["olusturma"].replace("T", " ")} • Yol Sağlık Skoru: {k["skor"]:.0f} • Bildiren sayısı: {k["sayac"]}'
        if k.get("aciklama"):
            metin += f'<br/>Açıklama: {k["aciklama"]}'
        blok.append(Paragraph(metin, st["n"]))
        foto = FOTO_DIZIN / k["foto"] if k.get("foto") else None
        if foto and foto.exists():
            blok.append(Spacer(1, 3))
            blok.append(Image(str(foto), width=8 * cm, height=8 * cm, kind="proportional", hAlign="LEFT"))
        blok.append(Spacer(1, 8))
        o.extend(blok)

    o.append(Paragraph("Yöntem notu", st["h2"]))
    o.append(Paragraph(
        "Hasar tespiti, önceden eğitilmiş bir YOLOv8 modeliyle yapılır; Yol Sağlık Skoru, tespit edilen hasarın "
        "görüntüdeki alan oranı ve hasar türü ağırlığına göre hesaplanan sezgisel bir göstergedir. Skor bir mühendislik "
        "ölçümü değildir; saha incelemesinin yerini tutmaz.", st["n"]))
    doc.build(o)
    return tampon.getvalue()
