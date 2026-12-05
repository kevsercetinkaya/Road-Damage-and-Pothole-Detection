# Veri seti dışı kontrol — ilk_model

Yerel model: best.pt

Bileşenler: YOLOv8s (kutu), U-Net (catlak), DeepLabv3+ (cukur)

Güven eşiği 0.3. Türü beklenenle aynı: **4/15**. Görseller: `sonuclar/eski/dis_kontrol/ilk_model/`

| Fotoğraf | Beklenen | Sonuç | Güven | Kutular | Hasarlı piksel % | Skor | Öncelik |
|---|---|---|---|---|---|---|---|
| catlak_01.jpg | Yol hasarı | Sorun bulunamadı | 0.00 | - | 0 | 100 | Düşük |
| catlak_02.jpg | Yol hasarı | Yol hasarı | 0.36 | Çatlak 0.36 | 4.80 | 60.00 | Orta |
| catlak_03.jpg | Yol hasarı | Yol hasarı | 0.52 | Çatlak 0.52 | 5.30 | 60.00 | Orta |
| catlak_04.jpg | Yol hasarı | Çukur | 0.51 | Çukur 0.51 | 22.05 | 0.00 | Yüksek |
| catlak_05.jpg | Yol hasarı | Yol hasarı | 0.33 | Çatlak 0.33 | 0 | 60.00 | Orta |
| cukur_01.jpg | Çukur | Yol hasarı | 0.44 | Çatlak 0.44 | 0 | 60.00 | Orta |
| cukur_02.jpg | Çukur | Yol hasarı | 0.31 | Çatlak 0.31, Çatlak 0.31 | 1.05 | 29.50 | Yüksek |
| cukur_03.jpg | Çukur | Sorun bulunamadı | 0.00 | - | 0 | 100 | Düşük |
| cukur_04.jpg | Çukur | Yol hasarı | 0.41 | Çatlak 0.41 | 1.84 | 60.00 | Orta |
| cukur_05.jpg | Çukur | Sorun bulunamadı | 0.00 | - | 0 | 100 | Düşük |
| saglam_yol_01.jpg | Sorun bulunamadı | Çukur | 0.32 | Çukur 0.32 | 0 | 62.00 | Orta |
| saglam_yol_02.jpg | Sorun bulunamadı | Sorun bulunamadı | 0.00 | - | 0 | 100 | Düşük |
| saglam_yol_03.jpg | Sorun bulunamadı | Yol hasarı | 0.77 | Çatlak 0.77, Çatlak 0.56 | 1.25 | 20.00 | Yüksek |
| saglam_yol_04.jpg | Sorun bulunamadı | Yol hasarı | 0.45 | Çatlak 0.45, Çatlak 0.31 | 0.01 | 20.00 | Yüksek |
| saglam_yol_05.jpg | Sorun bulunamadı | Çukur | 0.34 | Çukur 0.34 | 0.95 | 92.90 | Orta |
