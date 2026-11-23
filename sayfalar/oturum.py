"""Oturum yönetimi: giriş/çıkış ve sayfa yenilense de oturumun korunması.

Oturum anahtarı tarayıcının localStorage'ında saklanır (st.session_state sayfa yenilenince sıfırlandığı için).
Sunucu tarafında anahtarın yalnızca özeti tutulur (bkz. cekirdek/hesap.py).
"""
from __future__ import annotations

import streamlit as st

from cekirdek import hesap

_JS = """
export default function(component) {
  const { setStateValue, data } = component;
  const ANAHTAR = 'yolSaglikOturum';
  const d = data || {};
  let deger = '';
  try {
    if (d.islem === 'yaz' && d.anahtar) window.localStorage.setItem(ANAHTAR, d.anahtar);
    if (d.islem === 'sil') window.localStorage.removeItem(ANAHTAR);
    deger = window.localStorage.getItem(ANAHTAR) || '';
  } catch (e) { return; }
  if (d.okunan !== deger) setStateValue('anahtar', deger);
}
"""

_bilesen = st.components.v2.component("yol_hasari_oturum", html="", js=_JS)


def baslat() -> dict | None:
    """app.py her çalıştırmada çağırır. Aktif hesabı (veya None) döndürür ve session_state['hesap']'a yazar."""
    islem = st.session_state.pop("_oturum_islem", None)  # ("yaz", anahtar) | ("sil", None)
    with st.sidebar:
        sonuc = _bilesen(
            key="oturum_deposu",
            data={"islem": islem[0] if islem else None, "anahtar": islem[1] if islem else None,
                  "okunan": st.session_state.get("_okunan_anahtar")},
            on_anahtar_change=lambda: None,
            height=0,
        )
    okunan = sonuc.get("anahtar") if sonuc else None
    if okunan is not None:
        st.session_state["_okunan_anahtar"] = okunan
    # Tarayıcıda saklı anahtar varsa ve henüz bu oturumda doğrulanmadıysa hesabı yükle
    if "hesap" not in st.session_state and okunan and not st.session_state.get("_cikis_yapildi"):
        h = hesap.oturum_hesabi(okunan)
        if h:
            st.session_state["hesap"], st.session_state["_anahtar"] = h, okunan
    return st.session_state.get("hesap")


def aktif() -> dict | None:
    return st.session_state.get("hesap")


def vatandas() -> dict | None:
    h = aktif()
    return h if h and h["rol"] == hesap.VATANDAS else None


def belediye() -> dict | None:
    h = aktif()
    return h if h and h["rol"] == hesap.BELEDIYE else None


def giris_yap(h: dict, beni_hatirla: bool = True) -> None:
    anahtar = hesap.oturum_ac(h["id"])
    st.session_state["hesap"], st.session_state["_anahtar"] = h, anahtar
    st.session_state.pop("_cikis_yapildi", None)
    if beni_hatirla:
        st.session_state["_oturum_islem"] = ("yaz", anahtar)


def cikis_yap() -> None:
    hesap.oturum_kapat(st.session_state.get("_anahtar") or st.session_state.get("_okunan_anahtar"))
    for k in ("hesap", "_anahtar"):
        st.session_state.pop(k, None)
    st.session_state["_cikis_yapildi"] = True
    st.session_state["_oturum_islem"] = ("sil", None)
