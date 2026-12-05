# Segmentasyon sonuçları — dogrulama bölümü

| Görev | Model | Kırpıntı | IoU | Dice | Precision | Recall |
|---|---|---|---|---|---|---|
| catlak | U-Net | 902 | 0.5443 | 0.7050 | 0.7491 | 0.6657 |
| catlak | DeepLabv3+ | 902 | 0.4468 | 0.6176 | 0.6401 | 0.5967 |
| cukur | U-Net | 170 | 0.6710 | 0.8031 | 0.7814 | 0.8260 |
| cukur | DeepLabv3+ | 170 | 0.6763 | 0.8069 | 0.8264 | 0.7884 |

## Seçim (doğrulama IoU'su en yüksek olan)

- catlak: **U-Net**
- cukur: **DeepLabv3+**
