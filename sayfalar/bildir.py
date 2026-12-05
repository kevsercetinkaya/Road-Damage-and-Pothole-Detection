"""Fotoğrafla bildirim akışı (ana sayfada, fotoğraf yüklenince çalışır).

1) Yapay zekâ türü belirler  2) Konum seçilir  3) Bildirim gönderilir
- Giriş yapmış vatandaş: bildirim hesabına bağlanır, "Bildirimlerim"den takip edilir.
- Misafir: e-postası alınır (belediye iletişim için görür, kendisine "alındı" e-postası gider) ama takip edemez.
"""
import streamlit as st
from streamlit_folium import st_folium

from cekirdek import db, eposta, harita, hesap, skor, yolo_tespit
from cekirdek.yardimci import exif_gps, exifsiz_jpeg, kucult, kutulari_ciz, maskeleri_ciz, pil_oku

from . import konum_bileseni, ortak, oturum

TUR_RENK = {yolo_tespit.CUKUR: (220, 38, 38), yolo_tespit.HASAR: (234, 88, 12)}
TUR_ACIKLAMA = {
    yolo_tespit.CUKUR: "Yol yüzeyinde çukur / göçük",
    yolo_tespit.HASAR: "Çatlak, kırık veya bozulmuş asfalt",
}


def _analiz(dosya, im):
    """Aynı fotoğraf için modeli her yeniden çizimde tekrar çalıştırmamak üzere sonucu saklar."""
    anahtar = f"analiz_{dosya.name}_{dosya.size}"
    if anahtar not in st.session_state:
        model = ortak.model_bekle()
        if model is None:
            return None
        with st.spinner("Yapay zekâ fotoğrafı inceliyor…"):
            st.session_state[anahtar] = yolo_tespit.tespit_et(model, im, 0.30)
    return st.session_state[anahtar]


def _sonuc_karti(sonuc: dict):
    tur = sonuc["tur"]
    if tur == yolo_tespit.YOK:
        st.warning(f"**{ortak.tur_etiketi(tur)}**  \nFotoğrafta belirgin bir çukur veya yol hasarı görülmedi. "
                   "Sorunu yakından ve net gösteren başka bir fotoğraf yükleyin.")
    else:
        st.success(f"**{ortak.tur_etiketi(tur)}**  \n{TUR_ACIKLAMA[tur]}")
    if sonuc.get("hasarli_piksel_orani") is not None:
        st.caption(f"Hasarlı piksel oranı: fotoğrafın %{sonuc['hasarli_piksel_orani'] * 100:.2f}'i "
                   "(piksel oranıdır, gerçek alan ölçüsü değildir)")
    with st.expander("Tespit ayrıntıları"):
        if not sonuc["tespitler"]:
            st.caption("YOLO bu fotoğrafta kutu bulmadı.")
        for i, t in enumerate(sonuc["tespitler"], 1):
            maske = (f"{t['seg_model']} maskesi · %{t['piksel_orani'] * 100:.2f} piksel" if t.get("maske") is not None
                     else ("yalnızca kutu" if t["seg_gorevi"] is None else "maske yok (segmentasyon modeli yüklü değil)"))
            st.markdown(f"{i}. **{t['tur_tr']}** · {maske}")
        st.caption(f"Süre: toplam {sonuc['sure_ms']:.0f} ms (YOLO {sonuc['sure_yolo_ms']:.0f} ms, "
                   f"segmentasyon {sonuc['sure_seg_ms']:.0f} ms)")


def _konum_secimi(dosya, gps):
    anahtar = f"konum_{dosya.name}_{dosya.size}"
    dogruluk_anahtar = f"{anahtar}_dogruluk"
    if anahtar not in st.session_state:
        st.session_state[anahtar] = gps
        k = st.session_state.get("kullanici_konum")
        if gps is None and k:  # ana sayfada alınmış konum varsa başlangıç olarak kullan
            st.session_state[anahtar] = (k["lat"], k["lon"])
            st.session_state[dogruluk_anahtar] = k.get("dogruluk")
    if gps:
        st.success(f"Fotoğrafın GPS bilgisi kullanıldı ({gps[0]:.5f}, {gps[1]:.5f}). Haritadan değiştirebilirsiniz.")
    else:
        st.caption("Sorunun yanındaysanız konumunuzu paylaşın veya haritada tam yerine dokunun.")

    geo = konum_bileseni.konum_al(key=f"geo_{anahtar}")
    if geo:
        if geo.get("hata"):
            st.error(konum_bileseni.HATA_MESAJI.get(geo["hata"], "Konum alınamadı."))
        else:
            st.session_state[anahtar] = (geo["lat"], geo["lon"])
            st.session_state[dogruluk_anahtar] = geo.get("dogruluk")
    konum = st.session_state[anahtar]

    acik = [k for k in db.hepsi() if k["durum"] != "Onarıldı"]
    m = harita.bildirim_haritasi(acik, merkez=konum, zoom=17) if konum else harita.bildirim_haritasi(acik)
    if konum:
        harita.konum_isareti(m, konum, "Bildirilecek konum", st.session_state.get(dogruluk_anahtar))
    cikti = st_folium(m, height=380, use_container_width=True, key=f"bildir_harita_{anahtar}", returned_objects=["last_clicked"])
    tik = cikti.get("last_clicked") if cikti else None
    # yalnızca yeni bir tıklamayı işle (eski tıklama, butonla alınan konumu ezmesin)
    tik_anahtar = f"{anahtar}_son_tik"
    if tik and (tik["lat"], tik["lng"]) != st.session_state.get(tik_anahtar):
        st.session_state[tik_anahtar] = (tik["lat"], tik["lng"])
        st.session_state[anahtar] = (tik["lat"], tik["lng"])
        st.session_state.pop(dogruluk_anahtar, None)
        st.rerun()
    if konum:
        st.caption(f"📍 {konum[0]:.6f}, {konum[1]:.6f} · haritadaki diğer işaretler bölgedeki açık bildirimlerdir")
    else:
        st.warning("Henüz konum seçilmedi.")
    return konum


def akis(dosya):
    ham = dosya.getvalue()
    im = kucult(pil_oku(ham), 1600)
    gps = exif_gps(ham)
    sonuc = _analiz(dosya, im)
    vatandas = oturum.vatandas()

    # Konum seçimi ve gönderim yalnızca yapay zekâ fotoğrafta çukur / yol hasarı bulduktan sonra açılır.
    tespit_var = sonuc is not None and sonuc["tur"] in yolo_tespit.TURLER

    sol, sag = st.columns([1, 1], gap="large")
    with sol:
        ortak.bolum(1, "Yapay zekâ ne gördü?")
        if sonuc is None:
            st.error("Yapay zekâ modeli yüklenemedi, fotoğraf incelenemedi. Lütfen biraz sonra tekrar deneyin.")
            st.image(im, width="stretch")
            ai_tur, ai_guven, tespitler = None, None, []
        else:
            ai_tur, ai_guven, tespitler = sonuc["tur"], sonuc["guven"], sonuc["tespitler"]
            gorsel = kutulari_ciz(maskeleri_ciz(im, tespitler), tespitler, renk=TUR_RENK.get(ai_tur, (100, 116, 139)))
            alt = f"YOLO tespitleri · {len(tespitler)} bölge"
            if sonuc.get("segmentasyon_var"):
                alt += (" · renkli alanlar segmentasyon maskesi (turuncu: çatlak pikselleri, kırmızı: çukur; "
                        "çatlaklar kutusuz, yalnızca bulunan pikseller boyanır)")
            st.image(gorsel, width="stretch", caption=alt)
            _sonuc_karti(sonuc)

    with sag:
        ortak.bolum(2, "Nerede?")
        if not tespit_var:
            st.info("Konum seçimi, yapay zekâ fotoğrafta bir çukur veya yol hasarı tespit ettikten sonra açılır.",
                    icon=":material/lock:")
            return
        konum = _konum_secimi(dosya, gps)

    st.write("")
    ortak.bolum(3, "Gönder")
    if not vatandas:
        st.markdown(
            '<div class="ys-cta">Misafir olarak bildiriyorsunuz: bildiriminiz belediyeye iletilir ve e-postanıza '
            "alındı bilgisi gelir, ancak <b>çözülüp çözülmediğini uygulamada takip edemezsiniz</b>. "
            "Takip için önce <b>Giriş / Kayıt</b> sayfasından giriş yapın (fotoğrafı yeniden yüklemeniz gerekir).</div>",
            unsafe_allow_html=True,
        )
        st.write("")
    with st.form("bildirim_formu", border=True):
        turler = yolo_tespit.TURLER
        varsayilan = turler.index(ai_tur) if ai_tur in turler else 0
        secilen_tur = st.segmented_control("Sorunun türü", turler, default=turler[varsayilan],
                                           format_func=ortak.tur_etiketi,
                                           help="Yapay zekânın tahmini seçili gelir; yanlışsa değiştirin.")
        if vatandas:
            st.markdown(f"**Bildiren:** {vatandas['ad']} · {vatandas['eposta']}  \n"
                        "<span class='ys-kucuk'>Bildirim hesabınıza eklenecek; durumunu <b>Bildirimlerim</b>'den izleyebilirsiniz.</span>",
                        unsafe_allow_html=True)
            ad, e_posta = vatandas["ad"], vatandas["eposta"]
            aciklama = st.text_input("Açıklama (isteğe bağlı)", placeholder="Örn. Okul önünde, sağ şeritte")
        else:
            a, b = st.columns(2)
            e_posta = a.text_input("E-posta adresiniz *", placeholder="ornek@eposta.com", autocomplete="email",
                                   help="Belediye gerekirse sizinle iletişim kurar. Haritada gösterilmez.")
            ad = b.text_input("Adınız (isteğe bağlı)")
            aciklama = st.text_input("Açıklama (isteğe bağlı)", placeholder="Örn. Okul önünde, sağ şeritte")
        onay = st.checkbox(
            "Fotoğrafta tanınabilir yüz veya plaka bulunmadığını onaylıyorum. (Fotoğrafın konum dışındaki meta verileri silinir.)"
        )
        gonder = st.form_submit_button("Belediyeye bildir", type="primary", use_container_width=True,
                                       icon=":material/send:")

    if not gonder:
        return
    if not konum:
        st.error("Önce konumunuzu paylaşın veya haritadan bir konum seçin.")
        return
    if not secilen_tur:
        st.error("Sorunun türünü seçin.")
        return
    if not vatandas and not hesap.eposta_gecerli(e_posta):
        st.error("Geçerli bir e-posta adresi girin.")
        return
    if not onay:
        st.error("Devam etmek için onay kutusunu işaretleyin.")
        return

    e_posta = e_posta.strip().lower()
    ozet = skor.hesapla(tespitler, tur=secilen_tur)
    dogrulandi = ai_tur == secilen_tur and (ai_guven or 0) >= 0.5
    foto = db.foto_kaydet(exifsiz_jpeg(im))
    r = db.bildirim_ekle(
        konum[0], konum[1], secilen_tur, ozet["oncelik"], ozet["skor"], dogrulandi,
        (ad or "").strip() or "Anonim", aciklama.strip(), foto,
        hesap_id=vatandas["id"] if vatandas else None, eposta=None if vatandas else e_posta,
        ai_tur=ai_tur, ai_guven=ai_guven,
    )
    kayit = db.getir(r["id"])
    eposta.simule_gonder(kayit, birlesti=r["birlesti"], bildiren_eposta=e_posta)
    eposta.bildirim_alindi(e_posta, ad, kayit, takip_edilebilir=bool(vatandas))

    if r["birlesti"]:
        mesaj = (f"Bu noktada aynı türde bir bildirim (#{r['id']}) zaten vardı; sizinki onunla birleştirildi "
                 f"ve öncelik arttı ({r['sayac']} kişi bildirdi). ")
    else:
        mesaj = f"Bildirim #{r['id']} belediyeye iletildi ve haritada paylaşıldı. "
    mesaj += f"{e_posta} adresine alındı bilgisi gönderildi."
    st.session_state["son_bildirim"] = {"mesaj": mesaj, "id": r["id"], "takip": bool(vatandas)}
    st.session_state["bildir_tur"] = st.session_state.get("bildir_tur", 0) + 1  # yükleme alanını temizle
    st.rerun()
