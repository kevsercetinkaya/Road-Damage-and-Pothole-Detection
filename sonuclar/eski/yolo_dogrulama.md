# YOLO tespit sonuçları — dogrulama (332 görüntü)

Precision/Recall: güven ≥ 0.3, IoU ≥ 0.5. mAP: COCO tarzı 101 nokta.

| Model | Sınıf | Gerçek kutu | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|---|
| eski | Çukur | 145 | 0.0001 | 0.0000 | 0.0000 | 0.0000 |
| eski | Çatlak | 746 | 0.1065 | 0.0382 | 0.2368 | 0.1743 |
| eski | Ortalama | 891 | 0.0533 | 0.0191 | 0.1184 | 0.0871 |
| yeni | Çukur | 145 | 0.4299 | 0.1918 | 0.5596 | 0.4207 |
| yeni | Çatlak | 746 | 0.4130 | 0.1686 | 0.5938 | 0.3311 |
| yeni | Ortalama | 891 | 0.4214 | 0.1802 | 0.5767 | 0.3759 |

Not: gerçek kutular piksel maskelerinden türetilmiştir (veri setinde kutu etiketi yok).

**Seçilen (doğrulama ortalama mAP50-95):** yeni → models/best.pt
