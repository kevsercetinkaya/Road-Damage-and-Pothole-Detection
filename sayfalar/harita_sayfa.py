"""Açık Sorunlar: herkese açık harita (yalnızca çözülmemiş bildirimler; durum/yanıt gösterilmez)."""
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from cekirdek import db, harita

from . import ortak, oturum

TURLER = ["Çukur", "Yol hasarı", "Su birikintisi"]


def goster():
    belediye = oturum.belediye() is not None
    st.title("🗺️ Açık Sorunlar")
    st.caption("Şehirde bildirilmiş ve henüz çözülmemiş yol sorunları. İşaretlere dokunarak fotoğrafı görün.")

    acik = [k for k in db.hepsi() if k["durum"] != "Onarıldı"]
    if not acik:
        st.info("Şu an açık bir sorun yok. 🎉")
        return

    with st.container(border=True):
        c0, c1, c2 = st.columns([2, 2, 1], vertical_alignment="bottom")
        turler = c0.pills("Tür", TURLER, default=TURLER, selection_mode="multi", format_func=ortak.tur_etiketi)
        oncelik = c1.pills("Öncelik", ["Yüksek", "Orta", "Düşük"], default=["Yüksek", "Orta", "Düşük"],
                           selection_mode="multi", format_func=lambda o: f"{ortak.ONCELIK_EMOJI[o]} {o}")
        sadece_dogrulanan = c2.toggle("Yalnızca doğrulananlar")

    uygun = [k for k in acik if (k["tur"] in turler or k["tur"] not in TURLER)
             and k["oncelik"] in oncelik and (k["dogrulandi"] or not sadece_dogrulanan)]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Gösterilen", f"{len(uygun)} / {len(acik)}")
    for kol, tur in zip((m2, m3, m4), TURLER):
        kol.metric(ortak.tur_etiketi(tur), sum(k["tur"] == tur for k in uygun))

    st.markdown(
        '<div class="ys-lejant">'
        + "".join(f'<span style="--r:{r}">{harita.TUR_SIMGE[t]} {t}</span>' for t, r in harita.TUR_RENK.items())
        + "</div>",
        unsafe_allow_html=True,
    )
    st_folium(harita.bildirim_haritasi(uygun, detay=belediye), height=540, use_container_width=True,
              returned_objects=[], key="genel_harita")

    if uygun:
        df = pd.DataFrame(uygun)
        df["tur"] = df["tur"].map(ortak.tur_etiketi)
        df["oncelik"] = df["oncelik"].map(lambda o: f"{ortak.ONCELIK_EMOJI.get(o, '')} {o}")
        df["olusturma"] = df["olusturma"].map(ortak.once)
        df["dogrulandi"] = df["dogrulandi"].astype(bool)
        st.dataframe(
            df[["id", "tur", "oncelik", "sayac", "dogrulandi", "olusturma"]],
            hide_index=True, width="stretch",
            column_config={
                "id": st.column_config.NumberColumn("No", format="#%d"),
                "tur": "Tür", "oncelik": "Öncelik",
                "sayac": st.column_config.ProgressColumn("Bildiren", min_value=0, max_value=max(10, int(df["sayac"].max())),
                                                         format="%d kişi"),
                "dogrulandi": st.column_config.CheckboxColumn("Yapay zekâ doğruladı"),
                "olusturma": "Bildirildi",
            },
        )
