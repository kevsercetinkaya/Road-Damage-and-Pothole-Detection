"""Vatandaş hesabı: giriş, kayıt ve hesabım."""
from __future__ import annotations

import streamlit as st

from cekirdek import db, hesap

from . import ortak, oturum


def _giris_sonrasi():
    hedef = st.session_state.pop("giris_sonrasi", "bildirimlerim")
    st.switch_page(ortak.SAYFALAR.get(hedef) or ortak.SAYFALAR["ana"])


def _giris_formu():
    with st.form("vatandas_giris"):
        eposta = st.text_input("E-posta", autocomplete="email")
        sifre = st.text_input("Şifre", type="password", autocomplete="current-password")
        hatirla = st.checkbox("Beni hatırla", value=True)
        if st.form_submit_button("Giriş yap", type="primary", use_container_width=True):
            h = hesap.dogrula(eposta, sifre)
            if h is None:
                st.error("E-posta veya şifre hatalı.")
            elif h["rol"] != hesap.VATANDAS:
                st.error("Bu bir belediye hesabı. Lütfen **Belediye Girişi** sayfasını kullanın.")
            else:
                oturum.giris_yap(h, hatirla)
                _giris_sonrasi()


def _kayit_formu():
    with st.form("vatandas_kayit"):
        ad = st.text_input("Ad Soyad", autocomplete="name")
        eposta = st.text_input("E-posta", autocomplete="email")
        sifre = st.text_input("Şifre (en az 8 karakter)", type="password", autocomplete="new-password")
        sifre2 = st.text_input("Şifre (tekrar)", type="password", autocomplete="new-password")
        kvkk = st.checkbox("E-posta adresimin yalnızca bildirimlerimle ilgili bilgilendirme için kullanılmasını kabul ediyorum.")
        if st.form_submit_button("Hesap oluştur", type="primary", use_container_width=True):
            if sifre != sifre2:
                st.error("Şifreler eşleşmiyor.")
            elif not kvkk:
                st.error("Devam etmek için onay kutusunu işaretleyin.")
            else:
                try:
                    h = hesap.hesap_olustur(eposta, ad, sifre, rol=hesap.VATANDAS)
                except ValueError as e:
                    st.error(str(e))
                else:
                    oturum.giris_yap(h, True)
                    _giris_sonrasi()


def _hesabim(h: dict):
    st.title("👤 Hesabım")
    kayitlar = db.kullanici_bildirimleri(h["id"])
    a, b, c = st.columns(3)
    a.metric("Bildirimim", len(kayitlar))
    b.metric("Çözülen", sum(k["durum"] == "Onarıldı" for k in kayitlar))
    c.metric("Desteklediğim kişi sayısı", sum(k["sayac"] for k in kayitlar))
    with st.container(border=True):
        st.markdown(f"**{h['ad']}**  \n{h['eposta']}")
        st.caption("Bildirimlerinizle ilgili durum güncellemeleri bu adrese gönderilir (demo: `outbox/` klasörüne yazılır).")
    with st.expander("🔑 Şifre değiştir"):
        with st.form("sifre_degistir", clear_on_submit=True):
            eski = st.text_input("Mevcut şifre", type="password")
            yeni = st.text_input("Yeni şifre (en az 8 karakter)", type="password")
            if st.form_submit_button("Şifreyi değiştir"):
                try:
                    hesap.sifre_degistir(h["id"], eski, yeni)
                except ValueError as e:
                    st.error(str(e))
                else:
                    st.success("Şifre değiştirildi. Diğer cihazlardaki oturumlar kapatıldı; lütfen yeniden giriş yapın.")
                    oturum.cikis_yap()
    if st.button("Çıkış yap", icon=":material/logout:"):
        oturum.cikis_yap()
        st.switch_page(ortak.SAYFALAR["ana"])


def goster():
    h = oturum.aktif()
    if h and h["rol"] == hesap.VATANDAS:
        _hesabim(h)
        return

    _, orta, _ = st.columns([1, 1.6, 1])
    with orta:
        st.markdown("## 👤 Vatandaş girişi")
        st.markdown(
            '<div class="ys-cta">Hesabınızla giriş yaparsanız bildirdiğiniz sorunların <b>çözülüp çözülmediğini</b> '
            "<b>Bildirimlerim</b> ekranından takip edebilir, belediyenin yanıtlarını görebilirsiniz. "
            "Giriş yapmadan da bildirim yapabilirsiniz; ancak takip edemezsiniz.</div>",
            unsafe_allow_html=True,
        )
        st.write("")
        giris, kayit = st.tabs(["Giriş yap", "Hesap oluştur"])
        with giris:
            _giris_formu()
        with kayit:
            _kayit_formu()
        st.caption("Belediye personeli misiniz? Soldaki menüden **Belediye Girişi**'ni kullanın.")
