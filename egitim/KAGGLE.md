# Kaggle'da eğitim: adım adım

Not defteri: `egitim/kaggle_egitim.ipynb` (zip'in içinde). Her oturumda **aynı not defterini baştan sona**
çalıştırırsınız: biten adımlar atlanır, yarım kalan eğitim kaldığı epoch'tan devam eder.

```
1 ayarlar+kurulum → 2 önceki durumu yükle → 3 veri setini indir+kontrol → 4 sabit bölme
→ 4b ek asfalt verisi (RDD2022 + eklenen çukur veri seti) → 5 U-Net/DeepLabv3+ eğitimi (4 model)
→ 6 YOLOv8s ince ayarı (ilk model) → 6b ikinci YOLO "yolo_asfalt" (Mendeley + ek veri)
→ 7 doğrulamada seçim (eski / yeni / asfalt) → 8 test (SON_OLCUM=True olunca, bir kez) → 9 çıktı zip'leri
```

## A. Bir kez yapılacaklar

1. **Kodu yükleyin.** kaggle.com → *Create → New Dataset* → `yol_hasari_kaggle.zip` dosyasını sürükleyin →
   ad: `yol-hasari-kod` → *Create*. Kaggle zip'i otomatik açar.
2. **Not defterini açın.** *Create → New Notebook* → *File → Import Notebook* → zip'teki
   `yol_hasari_kod/egitim/kaggle_egitim.ipynb` dosyasını seçin. (Zip'i önce kendi bilgisayarınızda açmanız gerekir;
   ya da dataset sayfasından bu dosyayı indirip içe aktarın.)
3. **Kodu not defterine ekleyin.** Sağ panel → *Input → Add Input* → *Your Work / Datasets* → `yol-hasari-kod`.
4. **Ayarlar (sağ panel → Settings):**
   - *Accelerator*: **GPU T4 x2** veya **GPU P100** (ikisi de olur).
   - *Internet*: **On**. İlk kez açmak için Kaggle telefon doğrulaması ister.
     İnternet şunlar için gerekir: Mendeley'den veri seti, pip paketleri, ImageNet ağırlıkları,
     Hugging Face'teki mevcut YOLO modeli.
   - *Persistence*: varsa **Files only** seçin (etkileşimli oturum yeniden başlarsa dosyalar kalır).

## B. Her oturumda

1. Uzun eğitim için önerilen yol: sağ üstte **Save Version → Save & Run All (Commit)** → *Save*.
   Bu, tarayıcıyı kapatsanız bile arka planda çalışır. Kaggle bir oturumu en fazla 12 saat çalıştırır;
   not defteri 11 saat dolunca eğitimi epoch sonunda **kendisi düzgünce durdurur** (`SURE_SAAT`) ve
   durumu kaydeder. Haftalık GPU kotası yaklaşık 30 saattir.
   (Etkileşimli denemek isterseniz hücreleri sırayla *Shift+Enter* ile de çalıştırabilirsiniz.)
2. Çalışma bitince sürümün **Output** sekmesinde şunlar olur: `durum.zip`, `proje_icin.zip`, `kod/` klasörü.
3. Hücre 7 "Eğitim sürüyor" diyorsa **devam oturumu** açın:
   - Not defterinde *Add Input → Your Work → Notebooks* → bu not defterinin **son sürümünün çıktısını** ekleyin
     (veya `durum.zip`'i indirip yeni bir dataset olarak yükleyip ekleyin).
   - Tekrar **Save & Run All**. Hücre 2 önceki durumu yükler; eğitim kaldığı yerden sürer.
     Aynı veri bölmesi (`sonuclar/veri/bolunme.csv`) kullanılmaya devam eder.
4. Hücre 7 tüm eğitimler bitince doğrulama tablolarını yazar:
   `sonuclar/seg_dogrulama.md` (U-Net / DeepLabv3+ seçimi), `sonuclar/eski/yolo_dogrulama.md`
   (eski / ince ayarlı YOLO seçimi), `sonuclar/eski/uctan_uca_dogrulama.md`.
   Bunlara bakın; ayar değiştirecekseniz **şimdi** değiştirin (yalnızca doğrulamaya bakarak).
5. **Son ölçüm:** hücre 1'de `SON_OLCUM = True` yapın, durum çıktısını ekleyip bir kez daha
   *Save & Run All*. Eğitimler atlanır, yalnızca test ölçülür. Test sonuçlarından sonra ayar değiştirmeyin;
   değiştirirseniz `sonuclar/TEST_KULLANILDI.txt` bunu kaydeder, raporda belirtin.

## C. Modelleri projeye koyma

1. Son sürümün Output sekmesinden **`proje_icin.zip`**'i indirin.
2. Zip'i proje klasörünün (`yol-hasari/`) içine açın; klasörler eşleşir:
   - `models/seg/*.pt` ve `models/seg/secim.json` → segmentasyon modelleri ve hangi işte hangisinin kullanılacağı
   - `models/yolo_ince_ayar.pt`, `models/yolo_secim.json`
   - `models/best.pt` → **yalnızca** ince ayarlı YOLO doğrulamada kazandıysa vardır; uygulama bunu otomatik kullanır.
     Yoksa uygulama eski Hugging Face modelini kullanır.
   - `sonuclar/` → rapor tabloları (`*.md`), eğitim günlükleri (`egitim/*.json`), örnek görseller (`gorseller/`)
   - `runs/yolo_ince_ayar/` (projede: `sonuclar/eski/yolo_ince_ayar/`) → YOLO eğitim grafikleri ve `results.csv` (rapor için)
3. Uygulamayı yeniden başlatın (`streamlit run app.py`). Fotoğraf yüklediğinizde maskeler renkli görünür.

## D. Notlar

- **Veri seti:** Passos vd. (2020), *Cracks and Potholes in Road Images*, Mendeley Data V4,
  DOI 10.17632/t576ydh9v8.4, **CC BY 4.0**. Raporda atıf verin. İndirme bağlantısı:
  `https://data.mendeley.com/public-api/zip/t576ydh9v8/download/4` (geçici bir S3 bağlantısına yönlenir;
  zip 230.282.117 bayt, SHA256 not defterinde kontrol edilir). Zip'in içinde asıl veri ikinci bir zip'tir,
  "Preview Images" klasörü veri setinden bir görüntünün kopyasıdır ve kullanılmaz.
- **Bölme (katmanlı gruplu bölme):** gruplar dosya adındaki eyalet_otoyol_kesim kodundan gelir
  (ör. `DF_070_070BDF0010`); bir grubun tüm kareleri aynı bölüme düşer. 3000 karıştırma denenir ve doğrulama/test
  bölümlerinde görüntü, çatlak ve çukur oranları %15 hedefine en yakın olan seçilir (yalnızca etiket sayılarına
  bakılır). Ayrıntı: `sonuclar/veri/bolunme_bilgi.json`, `sonuclar/veri/ozet.md`.
- **Kodu güncellemek:** dataset sayfasında *New Version* ile yeni zip'i yükleyin, not defterinde Input panelinden
  dataset'i güncelleyin. Hücre 1 kodu her çalıştırmada dataset'ten yeniler; eğitim durumu silinmez.
- **YOLO ince ayarı:** kutular maskelerden türetildiği için ince ayarlı model kutu metriklerinde (mAP)
  eski modele göre avantajlıdır. Adil karşılaştırma için `sonuclar/eski/uctan_uca_dogrulama.md`'deki piksel IoU'suna da bakın.
  İnce ayarlı modelde "Diğer" sınıfı yoktur.
- **Kısa deneme:** kodun Kaggle'da çalıştığını hızlıca görmek için hücre 5 ve 6'daki komutlara
  `--epoch 2 --en-fazla 64` ekleyebilirsiniz; ardından `models/seg/devam`, `runs`, `sonuclar/egitim` klasörlerini
  silip gerçek eğitime başlayın (bölme dosyası kalabilir).
- Colab: hücreler çoğunlukla aynıdır; `/kaggle/...` yollarını `/content/...` yapın, kodu ve `durum.zip`'i
  Google Drive'dan alın. Bu not defteri Colab'da denenmedi.

## E. İkinci YOLO: asfalt sokak fotoğrafları (yolo_asfalt)

**Neden:** İlk ince ayarlı model yalnızca Mendeley verisini (Brezilya otoyolu, yola tepeden bakan kamera) gördü.
Telefonla yakından/eğik çekilmiş asfalt çukurlarını bulamadı, ağaç dallarını çatlak sandı
(`sonuclar/eski/dis_kontrol/ilk_model.md`: Kevser'in 15 fotoğrafında türü doğru 4/15).

**Ne eklenir (yalnızca YOLO; segmentasyon modelleri aynı kalır):**
- **RDD2022** (Arya vd., CC BY-SA 4.0): Hindistan, Çekya, ABD, Japonya'dan araç/telefon kamerasıyla çekilmiş asfalt yol
  fotoğrafları. Figshare'deki 13 GB'lık zip'in tamamı İNMEZ: içindeki ülke zip'leri HTTP Range ile tek tek indirilir
  (Çekya 257 MB, Hindistan 527 MB, ABD 444 MB, Japonya 1073 MB ≈ 2.3 GB, her oturumda `/tmp`'ye; çıktıya girmez).
  D00/D10/D20 → çatlak, D40 → çukur. Hasarsız kareler "arka plan" olarak kalır (yanlış alarmı azaltır).
- **Annotated Potholes Dataset (Chitholian, Kaggle)**: sokakta çekilmiş, kutu etiketli çukur fotoğrafları.
  Not defteri `/kaggle/input` altındaki kutu etiketli (VOC .xml veya YOLO .txt) veri setlerini kendisi bulur.
- Kaynak başına en fazla 4000 eğitim, 600 doğrulama, 600 test görüntüsü. Bölme sabit (dosya adının özetinden,
  RDD'de 50 ardışık kare aynı grupta), `sonuclar/veri/ek_bolunme.csv`'ye **bir kez** yazılır.
  ⚠ Chitholian'ı **ilk çalıştırmadan önce** ekleyin; bölme yazıldıktan sonra eklenen veri seti kullanılmaz.

**Adımlar (bir oturum):**
1. Yeni `yol_hasari_kaggle.zip`'i kod dataset'ine **New Version** olarak yükleyin; not defterinde Input panelinden
   dataset'i en son sürüme güncelleyin.
2. *File → Import Notebook* ile zip'teki yeni `egitim/kaggle_egitim.ipynb`'yi içe aktarın (veya hücre 1/4b/6/7/8/9'daki
   değişiklikleri elle yapın). Hücre 1'de `SON_OLCUM = False`, `ASFALT = True` kalsın.
3. *Add Input → Datasets* → "Annotated Potholes Image Dataset" (chitholian) ekleyin.
4. *Add Input → Your Work → Notebooks* → önceki eğitimin çıktısı (durum: segmentasyon ve ilk YOLO bitmiş hâli) ekli olsun.
5. GPU T4, Internet On → **Save & Run All**. Segmentasyon ve ilk YOLO "tamamlanmış" diye atlanır; yalnızca 4b ve 6b
   çalışır. Tahmini süre: indirme birkaç dakika + eğitim yaklaşık 2–4 saat (ölçülmedi; 50 epoch üst sınır,
   10 epoch iyileşme olmazsa durur). 11 saat dolarsa kaldığı yerden devam eder.
6. Hücre 7 üç modeli (eski / yeni / asfalt) **doğrulamada** her kaynakta ayrı ölçer; kaynakların eşit ağırlıklı
   ortalama mAP50-95'i en yüksek olan `models/best.pt` olur. Tablo: `sonuclar/eski/yolo_dogrulama.md`.
7. Test **hâlâ kullanılmadı**. Doğrulama sonucuna bakıp karar verdikten sonra bir kez `SON_OLCUM = True`.

**Dürüstlük notları (rapora):** "eski" model RDD ile eğitildiği için RDD doğrulama/test sonuçları iyimser olabilir
(aynı kareleri görmüş olabilir); asfalt modeli de o ağırlıklardan başlar. Mendeley ve Chitholian kısımları bu
etkiden bağımsızdır. Kevser'in fotoğrafları eğitimde ve seçimde kullanılmaz; yalnızca önce/sonra kontrolüdür:
`python egitim/dis_kontrol.py --klasor <fotoğraf klasörü> --ad asfalt_model`.

## F. Hazır eğitilmiş çukur modeli (önerilen yol; eğitim yok)

Kendi eğitimimiz yerine Hugging Face'teki, sokakta çekilmiş asfalt çukur fotoğraflarıyla eğitilmiş hazır model
**doğrulamada** karşılaştırılır. Seçilen model yalnızca **çukur kutularını** verir; çatlaklar ana YOLO'dan, maskeler
yine U-Net (çatlak) / DeepLabv3+ (çukur) ile çizilir.

| Ad | Model | Not |
|---|---|---|
| `samdutse` | Samdutse/pothole-yolov8 (commit 80c43b9) | model kartı: mAP50 0.816, mAP50-95 0.518 (kendi verisinde) |

- Ağırlıklar commit'e sabit indirilir ve SHA256 ile denetlenir. İçlerindeki pickle çağrıları önceden tarandı
  (yalnızca torch / ultralytics / collections; builtins.set ve getattr(Detect, "forward")).
- Model kartlarında lisans belirtilmemiş; raporda kaynak olarak gösterin.
- Hücre 1: `ASFALT = False`, `CUKUR_KARSILASTIR = True`. Önceki çıktı (durum) input olarak ekli olmalı.
  Save & Run All → eğitimler atlanır; hücre 7 `yolo_degerlendir.py --gorev cukur --agirlik yeni samdutse`
  çalıştırır. Mendeley doğrulamasında çukur mAP50-95'i en yüksek olan seçilir:
  hazır model kazanırsa `models/cukur_yolo.pt` + `models/cukur_secim.json` yazılır (uygulama otomatik kullanır),
  "yeni" kazanırsa ana YOLO kalır. Tablo: `sonuclar/yolo_cukur_dogrulama.md`; ardından uçtan uca ölçüm bu
  birleşik akışla yapılır.
- Dikkat: Mendeley doğrulaması yola tepeden bakan otoyol görüntüleridir; hazır modeller telefon fotoğraflarıyla
  eğitildiği için burada dezavantajlı olabilir. Kevser'in fotoğrafları seçimde kullanılmaz (bağımsız kontrol için ayrılır).
- Test yine en sonda bir kez (`SON_OLCUM = True`); hücre 8 çukur modelini de ölçer.

