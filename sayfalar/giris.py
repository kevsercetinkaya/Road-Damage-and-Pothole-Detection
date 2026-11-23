"""Ana sayfa (vatandaş): fotoğrafla bildirim + yakındaki açık sorunlar.

Tasarım, en çok kullanılan vatandaş bildirim uygulamalarındaki (FixMyStreet, SeeClickFix) kalıpları izler:
üstte topluluk istatistikleri, tek adımda "fotoğraf yükle" çağrısı, haritada türüne göre renkli işaretler,
yakındaki sorunların listesi ve "Ben de gördüm" desteği. Herkese açık görünümde yalnızca AÇIK sorunlar
gösterilir; çözüm durumu ve belediye yanıtları bildirenin "Bildirimlerim" ekranındadır.
"""
from __future__ import annotations

import folium
import streamlit as st
from streamlit_folium import st_folium

from cekirdek import db, harita
from cekirdek.yardimci import FOTO_DIZIN, mesafe_m

from . import bildir, konum_bileseni, ortak, oturum

KONUM = "kullanici_konum"  # session_state: {"lat", "lon", "dogruluk", "kaynak"}
YARICAPLAR_KM = [1, 3, 5, 10]
YARICAP_ZOOM = {1: 15, 3: 14, 5: 13, 10: 12}


def _mesafe_metni(m: float) -> str:
    return f"{m:.0f} m" if m < 1000 else f"{m / 1000:.1f} km"


def _hero():
    ist = db.istatistikler()
    ort = f"{ist['ort_cozum_gun']:.1f} gün" if ist["ort_cozum_gun"] is not None else "—"
    st.markdown(
        '<div class="ys-hero"><h1>Yolda bir sorun mu var?</h1>'
        "<p>Çukur, yol hasarı veya su birikintisinin fotoğrafını yükleyin. Yapay zekâ türünü belirlesin, "
        "bildiriminiz belediyeye iletilsin ve haritada herkesle paylaşılsın.</p>"
        '<div class="ys-istat">'
        f"<div><b>{ist['aktif']}</b>açık sorun</div>"
        f"<div><b>{ist['son7']}</b>son 7 günde bildirildi</div>"
        f"<div><b>{ist['cozulen30']}</b>son 30 günde çözüldü</div>"
        f"<div><b>{ort}</b>ortalama çözüm süresi</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )


def _son_bildirim_mesaji():
    son = st.session_state.pop("son_bildirim", None)
    if not son:
        return
    st.success(son["mesaj"], icon="✅")
    st.balloons()
    if son.get("takip"):
        st.page_link(ortak.SAYFALAR["bildirimlerim"], label="Bildirimlerimde takip et", icon=":material/assignment:")
    else:
        st.markdown('<div class="ys-cta">Bu bildirimin çözülüp çözülmediğini görmek ister misiniz? '
                    "Bir dahaki sefere <b>hesabınızla giriş yaparak</b> bildirin; tüm bildirimlerinizi "
                    "<b>Bildirimlerim</b> ekranından takip edin.</div>", unsafe_allow_html=True)
        st.page_link(ortak.SAYFALAR["giris"], label="Hesap oluştur / Giriş yap", icon=":material/person_add:")


def _destek_butonu(k: dict, anahtar_onek: str):
    desteklenen = st.session_state.setdefault("desteklenen", set())
    zaten = k["id"] in desteklenen
    if st.button("Desteklendi" if zaten else "Ben de gördüm", key=f"{anahtar_onek}_{k['id']}", disabled=zaten,
                 icon=":material/thumb_up:", help="Bu sorunu siz de gördüyseniz destekleyin; öncelik artar."):
        db.destek_ekle(k["id"])
        desteklenen.add(k["id"])
        st.toast("Desteğiniz eklendi, teşekkürler!", icon="👍")
        st.rerun()


def _kart(k: dict, anahtar_onek: str = "yakin") -> None:
    with st.container(border=True):
        sol, sag = st.columns([1, 2.1], gap="small", vertical_alignment="center")
        with sol:
            foto = FOTO_DIZIN / k["foto"] if k.get("foto") else None
            if foto and foto.exists():
                st.image(str(foto), width="stretch")
            else:
                st.markdown(f"<div style='font-size:2.4rem;text-align:center'>{ortak.TUR_IKON.get(k['tur'], '⚠️')}</div>",
                            unsafe_allow_html=True)
        with sag:
            mesafe = f" · <b>{_mesafe_metni(k['_mesafe'])}</b>" if "_mesafe" in k else ""
            st.markdown(
                f'<div class="ys-baslik">{ortak.tur_etiketi(k["tur"])}</div>'
                f'<div class="ys-kucuk">{ortak.once(k["olusturma"])}{mesafe} · 👥 {k["sayac"]} kişi</div>'
                f'<span class="ys-rozet ys-{k["oncelik"]}">{k["oncelik"]} öncelik</span>'
                + ('<span class="ys-rozet ys-tur">✔ doğrulandı</span>' if k["dogrulandi"] else ""),
                unsafe_allow_html=True,
            )
            _destek_butonu(k, anahtar_onek)


def _konumu_isle(geo: dict | None) -> None:
    if not geo:
        return
    if geo.get("hata"):
        mesaj = konum_bileseni.HATA_MESAJI.get(geo["hata"], "Konum alınamadı.")
        (st.info if geo.get("otomatik") else st.warning)(mesaj + " Haritaya dokunarak bölgenizi de seçebilirsiniz.")
        return
    st.session_state[KONUM] = {"lat": geo["lat"], "lon": geo["lon"], "dogruluk": geo.get("dogruluk"), "kaynak": "gps"}


def _yukleme_karti():
    with st.container(border=True):
        a, b = st.columns([1.3, 1], gap="large", vertical_alignment="center")
        with a:
            st.markdown("#### 📷 Sorun bildir")
            st.markdown(
                '<div class="ys-kucuk">'
                '<span class="ys-adim-no">1</span>Fotoğraf yükleyin &nbsp; '
                '<span class="ys-adim-no">2</span>Konumu doğrulayın &nbsp; '
                '<span class="ys-adim-no">3</span>Gönderin</div>',
                unsafe_allow_html=True,
            )
            h = oturum.vatandas()
            st.caption(f"{h['ad']} olarak bildiriyorsunuz; bildirimleriniz takip edilir." if h else
                       "Giriş yapmadan da bildirebilirsiniz. Çözüm durumunu takip etmek için giriş yapın.")
        with b:
            return st.file_uploader(
                "Fotoğraf seçin veya çekin", type=["jpg", "jpeg", "png", "webp"],
                key=f"bildir_foto_{st.session_state.get('bildir_tur', 0)}", label_visibility="collapsed",
            )


def goster():
    if oturum.belediye():  # belediye personeli vatandaş ekranı yerine panele
        st.switch_page(ortak.SAYFALAR["panel"])

    _hero()
    _son_bildirim_mesaji()
    dosya = _yukleme_karti()
    if dosya:
        bildir.akis(dosya)
        return

    # --- yakındaki açık sorunlar
    st.write("")
    bas, kontrol = st.columns([1.2, 2], vertical_alignment="bottom")
    bas.markdown("### Çevrenizdeki sorunlar")
    with kontrol:
        a, b = st.columns([1, 1.3], vertical_alignment="center")
        with a:
            geo = konum_bileseni.konum_al(key="dashboard_konum", otomatik=True, etiket="📍 Konumumu bul")
        with b:
            yaricap = st.segmented_control("Yarıçap", YARICAPLAR_KM, default=3, format_func=lambda x: f"{x} km",
                                           key="dashboard_yaricap", label_visibility="collapsed") or 3
    _konumu_isle(geo)

    konum = st.session_state.get(KONUM)
    acik = [k for k in db.hepsi() if k["durum"] != "Onarıldı"]
    if konum:
        for k in acik:
            k["_mesafe"] = mesafe_m(konum["lat"], konum["lon"], k["lat"], k["lon"])
        liste = sorted((k for k in acik if k["_mesafe"] <= yaricap * 1000), key=lambda k: k["_mesafe"])
    else:
        liste = acik  # en yeniler önce (db.hepsi id'ye göre azalan)

    harita_kol, liste_kol = st.columns([1.75, 1], gap="medium")
    with harita_kol:
        if konum:
            merkez = (konum["lat"], konum["lon"])
            m = harita.bildirim_haritasi(liste, merkez=merkez, zoom=YARICAP_ZOOM[yaricap])
            folium.Circle(merkez, radius=yaricap * 1000, color="#1d4ed8", weight=1.5, fill=True,
                          fill_opacity=0.03, dash_array="6").add_to(m)
            harita.konum_isareti(m, merkez, dogruluk=konum.get("dogruluk"))
        else:
            m = harita.bildirim_haritasi(acik)
        st.markdown(
            '<div class="ys-lejant">'
            + "".join(f'<span style="--r:{r}">{harita.TUR_SIMGE[t]} {t}</span>' for t, r in harita.TUR_RENK.items())
            + ('<span style="--r:#1d4ed8">Siz</span>' if konum else "") + "</div>",
            unsafe_allow_html=True,
        )
        cikti = st_folium(m, height=540, use_container_width=True, key="dashboard_harita", returned_objects=["last_clicked"])
        tik = cikti.get("last_clicked") if cikti else None
        if tik and (tik["lat"], tik["lng"]) != st.session_state.get("dashboard_son_tik"):
            st.session_state["dashboard_son_tik"] = (tik["lat"], tik["lng"])
            st.session_state[KONUM] = {"lat": tik["lat"], "lon": tik["lng"], "dogruluk": None, "kaynak": "harita"}
            st.rerun()
        if konum:
            kaynak = "GPS" if konum.get("kaynak") == "gps" else "haritadan seçildi"
            st.caption(f"📍 Konumunuz ({kaynak}) · başka bir bölge için haritaya dokunun")
        else:
            st.caption("Konum izni vermediyseniz haritaya dokunarak bölgenizi seçebilirsiniz.")

    with liste_kol:
        if konum:
            st.markdown(f"**{len(liste)} açık sorun · {yaricap} km içinde**")
        else:
            st.markdown("**Son bildirimler**")
        if not liste:
            st.success("Bu bölgede bildirilmiş açık sorun yok. 🎉")
            st.caption("Yarıçapı büyütebilir veya gördüğünüz bir sorunu yukarıdan bildirebilirsiniz.")
        else:
            with st.container(height=560, border=False):
                for k in liste[:30]:
                    _kart(k)

    with st.expander("ℹ️ Nasıl çalışır?"):
        st.markdown(
            "1. **Bildir:** Fotoğraf yükleyin. Yapay zekâ sorunun **🕳️ çukur**, **🧱 yol hasarı** veya **💧 su birikintisi** "
            "olduğunu belirler ve YOLO ile fotoğrafta işaretler.\n"
            "2. **Paylaş:** Bildirim belediyeye iletilir ve haritada herkese görünür. Aynı noktadaki aynı türden bildirimler "
            "birleşir; **Ben de gördüm** desteği önceliği artırır.\n"
            "3. **Takip et:** Hesabınızla giriş yaptıysanız **Bildirimlerim** ekranında belediyenin yanıtını ve sorunun "
            "çözülüp çözülmediğini görürsünüz; durum değişince e-posta alırsınız.\n\n"
            "_Ders demosudur: e-postalar simüle edilir ve `outbox/` klasörüne yazılır._"
        )
