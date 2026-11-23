"""Tarayıcıdan anlık konum alan küçük Streamlit bileşeni (st.components.v2, ek paket gerektirmez).

Not: Tarayıcılar konum iznini yalnızca güvenli bağlamda (https:// veya http://localhost) verir.
"""
from __future__ import annotations

import streamlit as st

_HTML = """
<div class="konum-kutu">
  <button id="konum-btn" type="button">📍 Şu anki konumumu kullan</button>
  <span id="konum-durum"></span>
</div>
"""

_CSS = """
.konum-kutu { display: flex; align-items: center; gap: .75rem; font-family: var(--st-font); }
#konum-btn {
  background: var(--st-primary-color); color: #fff; border: none; border-radius: .5rem;
  padding: .45rem 1rem; font-size: .95rem; cursor: pointer;
}
#konum-btn:disabled { opacity: .6; cursor: wait; }
#konum-durum { font-size: .85rem; color: var(--st-text-color); opacity: .8; }
"""

_JS = """
export default function(component) {
  const { parentElement, setTriggerValue, data } = component;
  const ayar = data || {};
  const btn = parentElement.querySelector('#konum-btn');
  const durum = parentElement.querySelector('#konum-durum');
  if (!btn) return;
  if (ayar.etiket) btn.textContent = ayar.etiket;

  const bitir = (deger, otomatik) => {
    btn.disabled = false;
    durum.textContent = '';
    setTriggerValue('konum', Object.assign({ t: Date.now(), otomatik: !!otomatik }, deger));
  };

  const iste = (otomatik) => {
    if (!window.isSecureContext) { bitir({ hata: 'guvensiz' }, otomatik); return; }
    if (!navigator.geolocation) { bitir({ hata: 'desteklenmiyor' }, otomatik); return; }
    btn.disabled = true;
    durum.textContent = 'Konum alınıyor… (tarayıcı izin isteyebilir)';
    navigator.geolocation.getCurrentPosition(
      (p) => bitir({ lat: p.coords.latitude, lon: p.coords.longitude, dogruluk: p.coords.accuracy }, otomatik),
      (e) => bitir({ hata: e.code === 1 ? 'izin' : (e.code === 3 ? 'zaman' : 'alinamadi') }, otomatik),
      { enableHighAccuracy: true, timeout: 15000, maximumAge: 60000 }
    );
  };

  btn.onclick = () => iste(false);

  // Sayfa açılınca bir kez otomatik iste (bileşen her yeniden çizimde tekrar çağrılabildiği için bayrakla korunur)
  if (ayar.otomatik && ayar.anahtar) {
    window.__yolKonumIstendi = window.__yolKonumIstendi || {};
    if (!window.__yolKonumIstendi[ayar.anahtar]) {
      window.__yolKonumIstendi[ayar.anahtar] = true;
      iste(true);
    }
  }
}
"""

_bilesen = st.components.v2.component("yol_hasari_konum_al", html=_HTML, css=_CSS, js=_JS)

HATA_MESAJI = {
    "izin": "Konum izni reddedildi. Tarayıcının adres çubuğundaki kilit/konum simgesinden izin verip tekrar deneyin "
    "veya haritaya tıklayarak konumu elle seçin.",
    "zaman": "Konum zamanında alınamadı. Tekrar deneyin veya haritaya tıklayın.",
    "alinamadi": "Konum belirlenemedi (GPS/ağ konumu kapalı olabilir). Haritaya tıklayarak seçebilirsiniz.",
    "desteklenmiyor": "Bu tarayıcı konum paylaşımını desteklemiyor. Haritaya tıklayarak konum seçin.",
    "guvensiz": "Tarayıcılar konum iznini yalnızca güvenli bağlantıda (https:// veya localhost) verir. "
    "Uygulamayı https ile açın ya da haritaya tıklayarak konum seçin.",
}


def konum_al(key: str, otomatik: bool = False, etiket: str | None = None) -> dict | None:
    """Butonu gösterir. Konum geldiği çalıştırmada {'lat','lon','dogruluk'} veya {'hata'} döner, aksi halde None.

    otomatik=True: sayfa açıldığında (oturum başına bir kez) butona basılmasını beklemeden izin ister.
    """
    sonuc = _bilesen(key=key, data={"otomatik": otomatik, "anahtar": key, "etiket": etiket}, on_konum_change=lambda: None)
    return sonuc.konum if sonuc else None
