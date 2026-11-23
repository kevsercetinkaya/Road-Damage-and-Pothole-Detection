"""Bildirimlerim: giriş yapmış vatandaşın bildirimleri ve belediyenin geri dönüşleri."""
from __future__ import annotations

import html

import streamlit as st

from cekirdek import db
from cekirdek.yardimci import FOTO_DIZIN

from . import ortak, oturum


def _tarih(iso: str | None) -> str:
    return (iso or "").replace("T", " ")[:16]


def _kart(k: dict) -> None:
    with st.container(border=True):
        sol, sag = st.columns([1, 2.6], gap="medium")
        with sol:
            foto = FOTO_DIZIN / k["foto"] if k.get("foto") else None
            if foto and foto.exists():
                st.image(str(foto), width="stretch")
            else:
                st.markdown(f"<div style='font-size:3rem;text-align:center'>{ortak.TUR_IKON.get(k['tur'], '⚠️')}</div>",
                            unsafe_allow_html=True)
        with sag:
            ek = " · aynı yerdeki başka bir bildirimle birleştirildi" if k.get("birlesik") else ""
            st.markdown(
                f'<div class="ys-baslik">{ortak.tur_etiketi(k["tur"])} <span class="ys-kucuk">#{k["id"]}</span></div>'
                f'<div class="ys-kucuk">{ortak.once(k["benim_tarihim"])} bildirdiniz{ek}</div>'
                + ortak.durum_adimlari(k["durum"]),
                unsafe_allow_html=True,
            )
            if k["durum"] == "Onarıldı":
                st.success(f"Sorun belediye tarafından **çözüldü** · {ortak.once(k.get('guncelleme'))}", icon="✅")
            elif k["durum"] == "İnceleniyor":
                st.info("Belediye bildirimi inceliyor / onarım planlanıyor.", icon="🔧")
            else:
                st.caption("📨 Belediyeye iletildi, henüz geri dönüş yapılmadı.")

            if k.get("belediye_notu"):
                st.markdown(f'<div class="ys-not"><b>🏛️ Belediyenin yanıtı:</b> {html.escape(k["belediye_notu"])}</div>',
                            unsafe_allow_html=True)
            st.caption(f"👥 {k['sayac']} kişi bildirdi · {ortak.ONCELIK_EMOJI.get(k['oncelik'], '')} {k['oncelik']} öncelik · "
                       f"📍 {k['lat']:.5f}, {k['lon']:.5f}")

            gecmis = db.gecmis(k["id"])
            if gecmis:
                with st.expander("Durum geçmişi"):
                    for g in gecmis:
                        satir = f"**{_tarih(g['tarih'])}** — {ortak.DURUM_IKON.get(g['durum'], '')} {g['durum']}"
                        if g.get("aciklama"):
                            satir += f": {html.escape(g['aciklama'])}"
                        st.markdown(satir)


def goster():
    st.title("📋 Bildirimlerim")
    h = oturum.vatandas()
    if h is None:
        st.markdown(
            '<div class="ys-cta"><b>Bildirimlerinizi takip etmek için giriş yapın.</b><br>'
            "Giriş yapmadan da bildirim yapabilirsiniz, ancak sorunun çözülüp çözülmediğini ve belediyenin yanıtlarını "
            "yalnızca hesabınızla yaptığınız bildirimler için görebilirsiniz.</div>",
            unsafe_allow_html=True,
        )
        st.write("")
        if st.button("Giriş yap / Hesap oluştur", type="primary", icon=":material/login:"):
            st.session_state["giris_sonrasi"] = "bildirimlerim"
            st.switch_page(ortak.SAYFALAR["giris"])
        return

    st.caption(f"{h['ad']} · {h['eposta']} — bildirdiğiniz sorunlar ve belediyenin geri dönüşleri")
    kayitlar = db.kullanici_bildirimleri(h["id"])
    if not kayitlar:
        st.info("Henüz bildiriminiz yok. Ana sayfadan fotoğraf yükleyerek ilk bildiriminizi yapabilirsiniz.")
        st.page_link(ortak.SAYFALAR["ana"], label="Sorun bildir", icon=":material/add_a_photo:")
        return

    c = st.columns(4)
    c[0].metric("Toplam bildirimim", len(kayitlar))
    c[1].metric("✅ Çözülen", sum(k["durum"] == "Onarıldı" for k in kayitlar))
    c[2].metric("🔧 İnceleniyor", sum(k["durum"] == "İnceleniyor" for k in kayitlar))
    c[3].metric("📨 Yanıt bekliyor", sum(k["durum"] == "Alındı" for k in kayitlar))

    filtre = st.segmented_control("Göster", ["Tümü", "Devam edenler", "Çözülenler"], default="Tümü",
                                  key="bildirimlerim_filtre") or "Tümü"
    if filtre == "Devam edenler":
        kayitlar = [k for k in kayitlar if k["durum"] != "Onarıldı"]
    elif filtre == "Çözülenler":
        kayitlar = [k for k in kayitlar if k["durum"] == "Onarıldı"]
    if not kayitlar:
        st.caption("Bu filtrede bildirim yok.")
    for k in kayitlar:
        _kart(k)
