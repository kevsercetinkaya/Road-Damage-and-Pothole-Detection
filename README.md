# Road-Damage-and-Pothole-Detection
Road Surface Crack and Pothole Detection Using YOLO — Computer Vision for Road Maintenance.

## Yol Sağlık — Yol Hasarı ve Çukur Tespiti (Streamlit demo)

Görüntü işleme dersi projesi. Vatandaş yolda gördüğü sorunun fotoğrafını yükler; YOLOv8s hasarı kutular,
U-Net / DeepLabv3+ kutu içindeki **çatlak** ve **çukur** piksellerini maskeler. Bildirim belediyeye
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
- Veriler (bildirimler, fotoğraflar) **ev sahibi bilgisayardaki** `data/bildirimler.db` SQLite veritabanında tutulur; fotoğraflar diske ayrı dosya olarak yazılmaz, veritabanında BLOB olarak saklanır.
- **"Şu anki konumumu kullan" butonu:** Tarayıcılar konum iznini yalnızca `https://` veya `http://localhost`
  üzerinden verir. `http://<IP>:8501` ile bağlanan cihazlarda buton uyarı verir, konum haritadan seçilebilir.
  Telefonda da kullanmak için uygulamayı https ile açın, örn.
  `streamlit run app.py --server.address 0.0.0.0 --server.sslCertFile cert.pem --server.sslKeyFile key.pem`.

## Yöntem: YOLOv8s + U-Net + DeepLabv3+ (tek sistem)

```
fotoğraf → YOLO (RDD YOLOv8s: çatlak + çukur, Samdutse: ek çukur) → kutu + sınıf + güven
            ├─ çatlak → kutu %15 payla kırpılır → U-Net (proje, 320×320) ∪ hazır U-Net (tam çözünürlük)
            └─ çukur  → SAM 2.1 (tam fotoğraf + YOLO kutusu istem olarak)
          ← maskeler fotoğraftaki yerine geri konur
çıktı: tür, güven, kutular, maskeler, hasarlı piksel oranı (gerçek alan / cm² verilmez)
```

| Parça | Model | Kaynak |
|---|---|---|
| Hasar tespiti (kutu: çatlak + çukur) | YOLOv8s, RDD2022 sokak fotoğraflarıyla eğitilmiş 5 sınıflı model ("Other" sınıfı kullanılmaz) | Hugging Face `vinothvikas1987/pothole-detection-yolov8` (AGPL-3.0) |
| Ek çukur tespiti (kutu) | YOLOv8, tek sınıf (çukur); yalnızca güven ≥ 0.50 kutular alınır, ana modelin çukurlarıyla birleştirilir | Hugging Face `Samdutse/pothole-yolov8` → `models/cukur_yolo.pt` |
| Kutu içi segmentasyon (çatlak) | U-Net (ResNet34, `segmentation_models_pytorch`) | Bu projede eğitilir: `egitim/KAGGLE.md` |
| Çukur segmentasyonu | SAM 2.1 base: tam fotoğraf + YOLO kutusu "kutu istemi" olarak; dosya yoksa projede eğitilen DeepLabv3+ | Meta SAM 2.1 (Apache-2.0), ultralytics `sam2.1_b.pt` → `models/seg/sam2.1_b.pt` |
| Ek çatlak segmentasyonu | U-Net (ResNet34), tam çözünürlükte, eşik 0.3; maskesi projedeki çatlak U-Net'inin maskesiyle birleştirilir | Hugging Face `Dihao/crackevo-unet-r34` (MIT; CFD, CrackTree, DeepCrack) → `models/seg/catlak_hazir_unet.pt`, ayrıntı: `models/seg/catlak_hazir.json` |

- Bu projede ince ayarlanan YOLOv8s (`egitim/yolo_ince_ayar.py`) sokak fotoğraflarında çukur ile çatlağı karıştırdığı için uygulamadan çıkarıldı: proje dışında `../arsiv/2026-12-05_cikarilan_modeller/`.
- Tür doğrudan YOLO sınıfından gelir: çukur kutusu varsa **Çukur**, yoksa **Yol hasarı**.
- Hangi modelin hangi işte kullanılacağı `models/seg/secim.json`'da yazar (`{"catlak": "unet", "cukur": "sam"}`).
- Çukurda SAM 2.1'e geçiş ölçüme dayanır: eğitimde hiç görülmemiş 89 etiketli sokak fotoğrafında (Roboflow Pothole, CC BY 4.0) piksel IoU — DeepLabv3+ 0.516, U-Net 0.473, SAM 2.1 0.781. Tablo: `sonuclar/seg_karsilastirma_cukur.md`, betik: `egitim/seg_karsilastir.py`.
- Segmentasyon ağırlıkları yoksa uygulama çalışmaya devam eder, yalnızca kutuları gösterir.
- **Su birikintisi** sistemden tamamen çıkarıldı (önce CLIP / YOLO-World tespiti, sonra elle seçim seçeneği).
- Önceki sürümün dosyaları: `../arsiv/2026-12-05_clip_yoloworld/`; su birikintisi model ağırlıkları: `../arsiv/2026-12-05_su_birikintisi_modelleri/`.
- Testler: `python testler/test_sistem.py`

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
cekirdek/yolo_tespit.py   Sistem akışı: YOLO → çatlak: U-Net, çukur: SAM 2.1 → maske
cekirdek/segmentasyon.py  Kırpma, ön işleme, maske geri yerleştirme (eğitimle ortak)
egitim/                   Veri bölme, eğitim, değerlendirme betikleri (Kaggle/Colab: egitim/KAGGLE.md)
cekirdek/skor.py          Yol Sağlık Skoru ve öncelik
cekirdek/db.py            SQLite + 15 m içindeki bildirimleri birleştirme + durum geçmişi / belediye yanıtı
cekirdek/eposta.py        SİMÜLE e-posta (outbox/*.eml) — gerçek e-posta gönderilmez
cekirdek/rapor.py         PDF rapor
cekirdek/harita.py        Folium harita
testler/test_sistem.py    Sistem testleri
models/                   Uygulamanın kullandığı ağırlıklar (git'e girmez): YOLO'lar, seg/ altında U-Net'ler, SAM 2.1,
                          yedek çukur DeepLabv3+ ve secim.json
sonuclar/                 Hocaya kanıt: seg_karsilastirma_cukur.md (SAM seçimi), seg_dogrulama.md, egitim/, veri/ (bölünme)
sonuclar/eski/            Uygulamadan çıkarılan modellerin ölçümleri (ince ayarlı YOLO, ilk uçtan uca doğrulama)
data/bildirimler.db       Bildirimler, hesaplar ve fotoğraflar (SQLite)
outbox/                   Simüle e-postalar (.eml), panelde görünür
fonts/                    Türkçe karakterli etiketler için DejaVu fontları

../veri_test/             SAM karşılaştırmasında kullanılan 89 etiketli çukur fotoğrafı (Roboflow)
../arsiv/                 Proje dışı arşiv: çıkarılan modeller, su birikintisi modelleri, eski kod, kullanılmayan seg ağırlıkları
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
