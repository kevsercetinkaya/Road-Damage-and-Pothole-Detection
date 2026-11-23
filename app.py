"""Yol Sağlık — Çukur / Yol hasarı / Su birikintisi bildirim platformu (Streamlit)

İki ayrı modül:
  • Vatandaş: herkes (giriş yapmadan) haritaya bildirim yapabilir; hesabıyla giriş yapan,
    bildirimlerinin çözülüp çözülmediğini "Bildirimlerim" ekranından takip eder.
  • Belediye: yalnızca belediye hesabıyla giriş yapan personel paneli kullanır
    (hesaplar `python yonetim.py belediye-ekle` ile eklenir).

Çalıştırma:  streamlit run app.py   (ağdan erişim: --server.address 0.0.0.0)
"""
import streamlit as st

st.set_page_config(page_title="Yol Sağlık", page_icon="🛣️", layout="wide")

from sayfalar import belediye_giris, bildirimlerim, giris, harita_sayfa, hesap_sayfa, ortak, oturum, panel  # noqa: E402

ortak.model_on_yukle()  # model arka planda, sunucu başına bir kez yüklenir; sayfalar beklemez
st.html(ortak.STIL)
h = oturum.baslat()

# Tüm sayfalar kayıtlı (st.switch_page her zaman çalışsın); menüde yalnızca role uygun olanlar gösterilir.
ortak.SAYFALAR.clear()
ortak.SAYFALAR.update(
    ana=st.Page(giris.goster, title="Harita ve Bildir", icon=":material/add_location_alt:", url_path="ana", default=True),
    harita=st.Page(harita_sayfa.goster, title="Açık Sorunlar", icon=":material/map:", url_path="harita"),
    bildirimlerim=st.Page(bildirimlerim.goster, title="Bildirimlerim", icon=":material/assignment:", url_path="bildirimlerim"),
    giris=st.Page(hesap_sayfa.goster, title="Hesabım" if oturum.vatandas() else "Giriş / Kayıt",
                  icon=":material/person:", url_path="giris"),
    belediye_giris=st.Page(belediye_giris.goster, title="Belediye Girişi", icon=":material/account_balance:",
                           url_path="belediye-giris"),
    panel=st.Page(panel.goster, title="Belediye Paneli", icon=":material/dashboard:", url_path="panel"),
)
sayfa = st.navigation(list(ortak.SAYFALAR.values()), position="hidden")

with st.sidebar:
    st.markdown("### 🛣️ Yol Sağlık")
    if h and h["rol"] == "belediye":
        st.caption("BELEDİYE MODÜLÜ")
        menu = ["panel", "harita"]
    else:
        st.caption("VATANDAŞ")
        menu = ["ana", "harita", "bildirimlerim", "giris"]
    for anahtar in menu:
        st.page_link(ortak.SAYFALAR[anahtar])

    if h:
        rol = "Belediye personeli" if h["rol"] == "belediye" else "Vatandaş"
        st.markdown(f'<div class="ys-hesap"><b>{h["ad"]}</b><br><small>{rol} · {h["eposta"]}</small></div>',
                    unsafe_allow_html=True)
        if st.button("Çıkış yap", icon=":material/logout:", use_container_width=True):
            oturum.cikis_yap()
            st.switch_page(ortak.SAYFALAR["ana"])
    else:
        st.markdown('<div class="ys-hesap"><small>Giriş yapmadınız. Bildirim yapabilirsiniz; '
                    "çözüm durumunu takip etmek için giriş yapın.</small></div>", unsafe_allow_html=True)
        st.divider()
        st.page_link(ortak.SAYFALAR["belediye_giris"])

sayfa.run()
