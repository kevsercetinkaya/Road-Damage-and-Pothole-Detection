# Uçtan uca sonuç — dogrulama (332 fotoğraf, YOLO güven eşiği 0.3)

YOLO'nun kaçırdığı hasar pikselleri yanlış negatif sayılmıştır.

| Görev | Model | IoU | Dice | Precision | Recall |
|---|---|---|---|---|---|
| catlak | U-Net | 0.4141 | 0.5857 | 0.6462 | 0.5356 |
| cukur | DeepLabv3+ | 0.3011 | 0.4629 | 0.7240 | 0.3402 |

## Fotoğraf başına süre (Tesla T4, ilk 3 fotoğraf ısınma, 329 ölçüm)

| Ölçüm | Ortalama ms | Medyan ms | p95 ms |
|---|---|---|---|
| Toplam | 47.0 | 43.2 | 90.3 |
| YOLO | 14.6 | 14.4 | 18.1 |
| Segmentasyon | 32.4 | 28.1 | 75.3 |
