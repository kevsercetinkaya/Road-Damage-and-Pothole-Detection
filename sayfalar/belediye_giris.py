"""Belediye personeli girişi (vatandaş girişinden ayrı modül)."""
from __future__ import annotations

import streamlit as st

from cekirdek import hesap

from . import ortak, oturum


def goster():
    _, orta, _ = st.columns([1, 1.4, 1])
    with orta:
        st.markdown(
            '<div class="ys-hero" style="padding:1.2rem 1.4rem"><h1 style="font-size:1.6rem">🏛️ Belediye Portalı</h1>'
            "<p>Yalnızca yetkili belediye personeli içindir. Bildirimleri yönetmek, durum güncellemek ve "
            "vatandaşlara yanıt vermek için giriş yapın.</p></div>",
            unsafe_allow_html=True,
        )
        if not hesap.belediye_hesabi_var_mi():
            st.warning("Henüz belediye hesabı tanımlanmamış. Sunucuyu çalıştıran bilgisayarda şu komutla ekleyin:")
            st.code('python yonetim.py belediye-ekle --eposta yol@belediye.gov.tr --ad "Yol Bakım Müdürlüğü"', language="bash")
        with st.form("belediye_giris"):
            eposta = st.text_input("Kurumsal e-posta", autocomplete="username")
            sifre = st.text_input("Şifre", type="password", autocomplete="current-password")
            hatirla = st.checkbox("Bu cihazda oturumu açık tut", value=False,
                                  help="Ortak kullanılan bilgisayarlarda işaretlemeyin.")
            if st.form_submit_button("Giriş yap", type="primary", use_container_width=True):
                h = hesap.dogrula(eposta, sifre, rol=hesap.BELEDIYE)
                if h is None:  # vatandaş hesabı da olsa aynı mesaj (rol bilgisini sızdırma)
                    st.error("E-posta veya şifre hatalı ya da bu hesabın belediye yetkisi yok.")
                else:
                    oturum.giris_yap(h, hatirla)
                    st.switch_page(ortak.SAYFALAR["panel"])
        st.caption("Hesap ve şifre işlemleri için bilgi işlem birimiyle görüşün.")
