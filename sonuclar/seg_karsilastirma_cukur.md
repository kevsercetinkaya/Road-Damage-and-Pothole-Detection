# Segmentasyon karşılaştırması — cukur (eğitimde kullanılmamış sokak fotoğrafları)

Veri: 89 fotoğraf, 120 çukur poligonu (Roboflow Pothole Detection Dataset_90, CC BY 4.0, HF `keremberke/pothole-segmentation`@2f3f894). Projedeki ağlar ve SAM 2.1 bu veriyi görmedi.

Kutular gerçek poligonlardan alındı (YOLO hatası hariç; yalnızca maske kalitesi). Projedeki ağlar uygulamadaki kırpma kuralıyla (%15 pay, 320×320), SAM 2.1 kutu istemiyle çalıştı. Mikro piksel metrikleri.

| Yöntem | IoU | Dice | Precision | Recall |
|---|---|---|---|---|
| U-Net | 0.4731 | 0.6423 | 0.8385 | 0.5205 |
| DeepLabv3+ | 0.5155 | 0.6803 | 0.8059 | 0.5885 |
| SAM 2.1 | 0.7813 | 0.8772 | 0.8485 | 0.9080 |
| U-Net ∪ SAM 2.1 | 0.7559 | 0.8610 | 0.7993 | 0.9330 |
| DeepLabv3+ ∪ SAM 2.1 | 0.7452 | 0.8540 | 0.7789 | 0.9451 |

Fotoğraf başına ortalama süre (ms, cuda:0): U-Net 32, DeepLabv3+ 27, SAM 2.1 306

Örnek görseller: `sonuclar/gorseller/seg_karsilastirma_cukur/` (soldan: fotoğraf | gerçek maske | her yöntem).
