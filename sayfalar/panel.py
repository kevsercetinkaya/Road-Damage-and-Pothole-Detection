"""Belediye Paneli — yalnızca belediye hesabıyla giriş yapan personel.

SeeClickFix / FixMyStreet yönetici ekranlarına benzer: iş listesi (duruma göre), harita, tek tıkla durum
güncelleme + vatandaşa yanıt (bildiren herkese e-posta), performans göstergeleri, PDF rapor.
"""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from cekirdek import db, eposta, harita, hesap, rapor
from cekirdek.yardimci import FOTO_DIZIN

from . import ortak, oturum

ORNEKLER = [
    (40.9903, 29.0290, "Çukur", "Yüksek", 22.0, 1, 4),
    (40.9911, 29.0312, "Yol hasarı", "Orta", 55.0, 1, 2),
    (40.9889, 29.0270, "Su birikintisi", "Düşük", 82.0, 1, 1),
    (40.9920, 29.0335, "Çukur", "Orta", 48.0, 1, 3),
]
HAZIR_YANITLAR = {
    "İnceleniyor": "Bildiriminiz ekiplerimize iletildi; yerinde inceleme planlandı.",
    "Onarıldı": "Ekiplerimiz onarımı tamamladı. Bildiriminiz için teşekkür ederiz.",
}
ONCELIK_SIRA = {"Yüksek": 0, "Orta": 1, "Düşük": 2}


def _giris_gerekli():
    st.title("🏛️ Belediye Paneli")
    st.warning("Bu sayfa yalnızca belediye personeli içindir. Lütfen belediye hesabınızla giriş yapın.", icon="🔒")
    if st.button("Belediye girişi", type="primary", icon=":material/login:"):
        st.switch_page(ortak.SAYFALAR["belediye_giris"])


def _guncelle(k: dict, yeni: str, yanit: str) -> int:
    db.durum_guncelle(k["id"], yeni, yanit)
    guncel = db.getir(k["id"])
    alicilar = db.bildirenler(k["id"])
    for a in alicilar:
        eposta.durum_degisti(a["eposta"], a["ad"], guncel, yanit.strip())
    return len(alicilar)


def _is_karti(k: dict):
    with st.container(border=True):
        foto_kol, bilgi_kol, islem_kol = st.columns([1, 1.8, 1.8], gap="medium")
        with foto_kol:
            foto = FOTO_DIZIN / k["foto"] if k.get("foto") else None
            if foto and foto.exists():
                st.image(str(foto), width="stretch")
            else:
                st.markdown(f"<div style='font-size:2.6rem;text-align:center'>{ortak.TUR_IKON.get(k['tur'], '⚠️')}</div>",
                            unsafe_allow_html=True)
        with bilgi_kol:
            st.markdown(
                f'<div class="ys-baslik">#{k["id"]} · {ortak.tur_etiketi(k["tur"])}</div>'
                + ortak.rozetler(k)
                + f'<div class="ys-kucuk">{ortak.once(k["olusturma"])} · 👥 {k["sayac"]} kişi · skor {k["skor"]:.0f}'
                f' · {"✔ YZ doğruladı" if k["dogrulandi"] else "doğrulanmadı"}</div>'
                f'<div class="ys-kucuk">📍 <a href="https://www.openstreetmap.org/?mlat={k["lat"]}&mlon={k["lon"]}#map=19/{k["lat"]}/{k["lon"]}" '
                f'target="_blank">{k["lat"]:.5f}, {k["lon"]:.5f}</a></div>',
                unsafe_allow_html=True,
            )
            if k.get("aciklama"):
                st.caption(f"Vatandaş notu: {k['aciklama']}")
            iletisim = db.bildirenler(k["id"])
            if iletisim:
                st.caption("İletişim: " + ", ".join(html.escape(a["eposta"]) for a in iletisim))
            if k.get("belediye_notu"):
                st.markdown(f'<div class="ys-not">Son yanıt: {html.escape(k["belediye_notu"])}</div>', unsafe_allow_html=True)
        with islem_kol:
            with st.form(f"is_{k['id']}", border=False, clear_on_submit=True):
                yeni = st.segmented_control("Durum", db.DURUMLAR, default=k["durum"], key=f"durum_{k['id']}")
                yanit = st.text_area("Vatandaşa yanıt", key=f"yanit_{k['id']}", height=80,
                                     placeholder=HAZIR_YANITLAR.get("Onarıldı"))
                hazir = st.checkbox("Hazır yanıtı kullan", key=f"hazir_{k['id']}",
                                    help="Yanıt boşsa seçilen duruma uygun hazır metin gönderilir.")
                if st.form_submit_button("Kaydet ve bildirene bildir", type="primary", use_container_width=True):
                    yeni = yeni or k["durum"]
                    if hazir and not yanit.strip():
                        yanit = HAZIR_YANITLAR.get(yeni, "")
                    n = _guncelle(k, yeni, yanit)
                    st.session_state["panel_mesaj"] = f"#{k['id']} → {yeni}. {n} bildirene e-posta gönderildi."
                    st.rerun()


def goster():
    h = oturum.belediye()
    if h is None:
        _giris_gerekli()
        return

    st.title("🏛️ Belediye Paneli")
    st.caption(f"{h['ad']} · {h['eposta']}")
    if "panel_mesaj" in st.session_state:
        st.toast(st.session_state.pop("panel_mesaj"), icon="✅")

    kayitlar = db.hepsi()
    ist = db.istatistikler()
    acik = [k for k in kayitlar if k["durum"] != "Onarıldı"]
    c = st.columns(5)
    c[0].metric("Açık iş", len(acik))
    c[1].metric("🔴 Yüksek öncelikli", sum(k["oncelik"] == "Yüksek" for k in acik))
    c[2].metric("🔧 İnceleniyor", sum(k["durum"] == "İnceleniyor" for k in kayitlar))
    c[3].metric("✅ Son 30 günde çözülen", ist["cozulen30"])
    c[4].metric("⏱ Ort. çözüm süresi", f"{ist['ort_cozum_gun']:.1f} gün" if ist["ort_cozum_gun"] is not None else "—")

    t_is, t_harita, t_tablo, t_eposta, t_rapor, t_ayar = st.tabs(
        ["📥 İş listesi", "🗺️ Harita", "📊 Tüm kayıtlar", "✉️ E-postalar (simülasyon)", "📄 PDF rapor", "⚙️ Ayarlar"]
    )

    with t_is:
        a, b, c2 = st.columns([1.4, 1.4, 1])
        durum_f = a.segmented_control("Durum", ["Alındı", "İnceleniyor", "Onarıldı"], default=["Alındı", "İnceleniyor"],
                                      selection_mode="multi", key="panel_durum_f")
        tur_f = b.segmented_control("Tür", ["Çukur", "Yol hasarı", "Su birikintisi"],
                                    default=["Çukur", "Yol hasarı", "Su birikintisi"], selection_mode="multi",
                                    key="panel_tur_f", format_func=ortak.tur_etiketi)
        siralama = c2.selectbox("Sıralama", ["Öncelik", "En yeni", "En çok bildirilen"], key="panel_sira")
        liste = [k for k in kayitlar if k["durum"] in (durum_f or []) and (k["tur"] in (tur_f or []) or k["tur"] not in
                 ("Çukur", "Yol hasarı", "Su birikintisi"))]
        if siralama == "Öncelik":
            liste.sort(key=lambda k: (ONCELIK_SIRA.get(k["oncelik"], 3), -k["sayac"]))
        elif siralama == "En çok bildirilen":
            liste.sort(key=lambda k: -k["sayac"])
        st.caption(f"{len(liste)} iş")
        if not liste:
            st.info("Bu filtrede iş yok.")
        for k in liste[:40]:
            _is_karti(k)

    with t_harita:
        st.markdown(ortak.lejant().replace('<span style="--r:#1d4ed8">Siz</span>', ""), unsafe_allow_html=True)
        st_folium(harita.bildirim_haritasi(kayitlar, detay=True), height=560, use_container_width=True,
                  returned_objects=[], key="panel_harita")

    with t_tablo:
        if not kayitlar:
            st.info("Bildirim yok.")
        else:
            df = pd.DataFrame(kayitlar)
            df["iletisim"] = df["id"].map(lambda i: ", ".join(a["eposta"] for a in db.bildirenler(i)))
            df = df[["id", "tur", "oncelik", "skor", "sayac", "durum", "belediye_notu", "dogrulandi", "bildiren",
                     "iletisim", "olusturma", "guncelleme"]]
            df.columns = ["No", "Tür", "Öncelik", "Skor", "Bildiren sayısı", "Durum", "Vatandaşa yanıt", "Doğrulandı",
                          "Bildiren", "İletişim", "Tarih", "Son güncelleme"]
            st.dataframe(df, hide_index=True, width="stretch")
            st.download_button("CSV indir", df.to_csv(index=False).encode("utf-8-sig"), "bildirimler.csv", "text/csv")

    with t_eposta:
        mailler = eposta.gonderilenler()
        st.caption("Bu e-postalar gerçek bir adrese gönderilmemiştir; `outbox/` klasöründe `.eml` olarak saklanır.")
        if not mailler:
            st.info("Henüz e-posta yok.")
        for m in mailler[:50]:
            with st.expander(f'{m["konu"]}  —  {m["kime"]}'):
                st.caption(f'{m["tarih"]}  •  Dosya: {m["dosya"]}')
                st.text(m["govde"])

    with t_rapor:
        if not kayitlar:
            st.info("Rapor için bildirim gerekli.")
        else:
            secenekler = {f'#{k["id"]} — {k["tur"]} ({k["oncelik"]}, {k["durum"]})': k["id"] for k in kayitlar}
            varsayilan = [e for e, i in secenekler.items() if i in {k["id"] for k in acik}]
            secim = st.multiselect("Rapora eklenecek bildirimler", list(secenekler), default=varsayilan)
            not_ = st.text_area("Rapor notu (isteğe bağlı)")
            if secim:
                ids = {secenekler[s] for s in secim}
                pdf = rapor.pdf_olustur([k for k in kayitlar if k["id"] in ids], not_)
                st.download_button("📄 PDF raporu indir", pdf, "yol_hasari_raporu.pdf", "application/pdf", type="primary")

    with t_ayar:
        durum, bilgi = ortak.model_durumu()
        {"hazir": st.success, "yukleniyor": st.info, "hata": st.error}[durum](
            {"hazir": "Yapay zekâ modeli hazır", "yukleniyor": "Model yükleniyor", "hata": "Model yüklenemedi"}[durum])
        st.caption(bilgi)

        with st.expander("🔑 Şifre değiştir"):
            with st.form("belediye_sifre", clear_on_submit=True):
                eski = st.text_input("Mevcut şifre", type="password")
                yeni = st.text_input("Yeni şifre (en az 8 karakter)", type="password")
                if st.form_submit_button("Değiştir"):
                    try:
                        hesap.sifre_degistir(h["id"], eski, yeni)
                    except ValueError as e:
                        st.error(str(e))
                    else:
                        oturum.cikis_yap()
                        st.switch_page(ortak.SAYFALAR["belediye_giris"])

        with st.expander("🧪 Demo verisi"):
            st.write("Sunum için örnek (sahte) bildirimler ekleyebilir veya tüm verileri sıfırlayabilirsiniz.")
            if st.button("Örnek bildirimleri ekle"):
                for lat, lon, tur, onc, skor_, dog, say in ORNEKLER:
                    r = db.bildirim_ekle(lat, lon, tur, onc, skor_, bool(dog), "Örnek veri", "Demo için eklenmiş örnek kayıt", None)
                    with db.baglan() as cn:
                        cn.execute("UPDATE bildirimler SET sayac=? WHERE id=?", (say, r["id"]))
                st.rerun()
            onay = st.checkbox("Tüm bildirim kayıtlarını silmek istediğimi onaylıyorum")
            if st.button("Veritabanını sıfırla", disabled=not onay, type="secondary"):
                db.tumunu_sil()
                st.rerun()
