# Road-Damage-and-Pothole-Detection
Road Surface Crack and Pothole Detection Using YOLO — Computer Vision for Road Maintenance.

## Yol Sağlık — Yol Hasarı ve Çukur Tespiti (Streamlit demo)

Görüntü işleme dersi projesi. Vatandaş yolda gördüğü sorunun fotoğrafını yükler; yapay zekâ sorunun
**çukur**, **yol hasarı** veya **su birikintisi** olduğunu belirleyip YOLO ile işaretler. Bildirim belediyeye
(simüle e-posta) iletilir, haritada herkesle paylaşılır; kullanıcı **Bildirimlerim** sayfasından belediyenin
geri dönüşünü ve sorunun çözülüp çözülmediğini takip eder.

## Kurulum (Windows, RTX 3050)

```powershell
python -m venv .venv
.venv\Scripts\activate
# 1) GPU'lu PyTorch (CUDA sürümünü https://pytorch.org/get-started/locally/ adresinden seçin), örn:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# 2) diğer paketler
pip install -r requirements.txt
```

## Çalıştırma

```powershell
streamlit run app.py --server.address 0.0.0.0
```

- Ev sahibi bilgisayar: http://localhost:8501
- Ekip arkadaşları (aynı Wi-Fi): `http://<ev-sahibinin-IP'si>:8501` (IP için `ipconfig`).
  Windows Güvenlik Duvarı izin isterse "Özel ağlar"a izin verin.
- Veriler (bildirimler, fotoğraflar) **ev sahibi bilgisayardaki** `data/` klasöründe tutulur.
- **"Şu anki konumumu kullan" butonu:** Tarayıcılar konum iznini yalnızca `https://` veya `http://localhost`
  üzerinden verir. `http://<IP>:8501` ile bağlanan cihazlarda buton uyarı verir, konum haritadan seçilebilir.
  Telefonda da kullanmak için uygulamayı https ile açın, örn.
  `streamlit run app.py --server.address 0.0.0.0 --server.sslCertFile cert.pem --server.sslKeyFile key.pem`.

## Modeller (hepsi hazır, ilk açılışta otomatik indirilir)

| Görev | Model | Kaynak |
|---|---|---|
| Çukur ve çatlakları kutulama | YOLOv8 (5 sınıf) | Hugging Face `vinothvikas1987/pothole-detection-yolov8` (yedek: `Samdutse/pothole-yolov8`) |
| Su birikintisini kutulama | YOLO-World v2 (s), sınıf metinle tanımlı | ultralytics `yolov8s-worldv2.pt` → `models/su_birikintisi_world.pt` |
| Türe karar (fotoğrafın bütünü) | CLIP ViT-B/32 | OpenAI CLIP (ultralytics çatalı) |

Hazır yol hasarı veri setlerinde (RDD2022 vb.) "su birikintisi" sınıfı olmadığından su birikintisi YOLO-World'e metinle tanımlanır.
Nihai tür = CLIP sahne olasılıkları + YOLO bulgularının katkısı (`cekirdek/yolo_tespit.py` → `tur_karari`).
29 açık lisanslı fotoğrafla yapılan denemede 24/29 doğru. Model emin değilse kullanıcı türü formda düzeltebilir.
`models/best.pt` koyarsanız hasar modeli olarak o kullanılır. Model lisans/kaynak bilgisini raporunuza yazın.

## Yapı

```
app.py                  Streamlit giriş (gezinme)
yonetim.py                Belediye hesabı ekleme / şifre sıfırlama (komut satırı)
.streamlit/config.toml    Tema (renkler, köşeler, kenar çubuğu)
sayfalar/giris.py         Harita ve Bildir (ana sayfa: istatistikler, fotoğrafla bildirim, yakındaki sorunlar)
sayfalar/bildir.py        Bildirim akışı (yapay zekâ → konum → gönder; misafir / vatandaş)
sayfalar/harita_sayfa.py  Açık Sorunlar (herkese açık harita + filtreler)
sayfalar/bildirimlerim.py Vatandaşın bildirimleri ve belediyenin geri dönüşü (giriş gerekli)
sayfalar/hesap_sayfa.py   Vatandaş giriş / kayıt / hesabım
sayfalar/belediye_giris.py Belediye personeli girişi (ayrı modül)
sayfalar/panel.py         Belediye paneli (iş listesi, durum + yanıt, harita, e-postalar, PDF rapor)
sayfalar/oturum.py        Oturum (sayfa yenilense de korunur)
cekirdek/hesap.py         Hesaplar, şifre özetleri, oturum anahtarları
cekirdek/yolo_tespit.py   YOLOv8 + YOLO-World + CLIP: tür kararı ve kutular
cekirdek/skor.py          Yol Sağlık Skoru ve öncelik
cekirdek/db.py            SQLite + 15 m içindeki bildirimleri birleştirme + durum geçmişi / belediye yanıtı
cekirdek/eposta.py        SİMÜLE e-posta (outbox/*.eml) — gerçek e-posta gönderilmez
cekirdek/rapor.py         PDF rapor
cekirdek/harita.py        Folium harita
```

## Kullanıcı rolleri

| | Misafir | Vatandaş (hesaplı) | Belediye personeli |
|---|---|---|---|
| Haritada açık sorunları görme | ✔ | ✔ | ✔ (durum + yanıtlarla) |
| Fotoğrafla bildirim | ✔ (e-posta zorunlu) | ✔ | – |
| "Alındı" e-postası | ✔ | ✔ | – |
| Çözüm durumunu takip (**Bildirimlerim**) | ✘ | ✔ | – |
| Durum değişince e-posta | ✘ (yalnızca alındı) | ✔ | – |
| Belediye Paneli | ✘ | ✘ | ✔ |

- Vatandaşlar uygulamadan **Giriş / Kayıt** sayfasıyla hesap açar.
- **Belediye hesapları uygulamadan açılamaz**; sunucu bilgisayarında:
  ```powershell
  python yonetim.py belediye-ekle --eposta yol@belediye.gov.tr --ad "Yol Bakım Müdürlüğü"
  python yonetim.py sifre-sifirla --eposta yol@belediye.gov.tr   # unutulan şifre
  python yonetim.py hesaplar
  ```
- Şifreler PBKDF2-SHA256 + tuz ile saklanır. "Beni hatırla" seçilirse oturum anahtarı tarayıcıda saklanır
  (30 gün); veritabanında yalnızca özeti tutulur.
- Herkese açık haritada yalnızca **çözülmemiş** sorunlar görünür; çözüm durumu ve belediye yanıtları yalnızca
  bildirenin **Bildirimlerim** ekranında ve belediye panelinde görünür. Bildirenin e-postası haritada gösterilmez.
