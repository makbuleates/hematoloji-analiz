# Hematoloji Analiz Sistemi

Mikroskop görüntülerindeki kan hücrelerini YOLOv8 ile tespit edip sayan masaüstü uygulaması. Alyuvar (RBC), akyuvar (WBC) ve trombositleri (Platelets) işaretler, sayılarını grafikle gösterir ve sonucu metin raporu olarak kaydeder.

*A desktop app that detects and counts red cells, white cells and platelets in microscope images, using a YOLOv8s model trained on the BCCD dataset (90.4% mAP@0.5 on a held-out test set of 72 images).*

![Uygulamanın ekran görüntüsü](ekran_goruntusu.png)

> Bu proje eğitim amaçlıdır, tıbbi tanı için kullanılamaz.

## Sonuçlar

Model, eğitimde hiç kullanılmayan 72 görüntü üzerinde değerlendirildi:

| Sınıf | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| WBC | %92,8 | %100 | %96,7 | %77,9 |
| RBC | %73,1 | %81,6 | %85,1 | %60,5 |
| Platelets | %77,2 | %93,3 | %89,5 | %47,8 |
| **Genel** | **%81,0** | **%91,6** | **%90,4** | **%62,1** |

En zor sınıf alyuvar. Hücreler sık sık üst üste biniyor ya da görüntünün kenarında kesiliyor.

### İlk sonuç neden değişti?

Projenin ilk sürümünde mAP@0.5 %98,8 çıkmıştı. Karışıklık matrisindeki hücre sayıları veri setinin tamamıyla aynıydı. Bu da modelin, eğitimde gördüğü görüntülerle de değerlendirildiğini gösteriyordu. Veri setinin hazır eğitim, doğrulama ve test ayrımı kullanılarak model yeniden eğitildi. Yukarıdaki sonuçlar bu yeni modele aittir.

## Kurulum

Python 3.11 ile Windows'ta denendi.

```
pip install -r requirements.txt
python arayuz.py
```

`best.pt` dosyası `arayuz.py` ile aynı klasörde olmalıdır.

## Kullanım

1. **BAŞLA** düğmesine basın.
2. **Görüntü Seç** ile bir görüntü açın. `veriseti/test` klasöründe 8 örnek var.
3. **Analiz Et** ile hücreleri tespit edin.
4. **Kaydet** ile raporu `.txt` olarak kaydedin.

## Eğitim

Eğitim adımları `kan_hucresi_temiz_egitim.ipynb` dosyasındadır ve Google Colab'de çalışır.

| | |
|---|---|
| Model | YOLOv8s, önceden eğitilmiş ağırlıklarla transfer öğrenme |
| Veri seti | BCCD, 364 görüntü |
| Ayrım | 205 eğitim, 87 doğrulama, 72 test |
| Ayarlar | 50 epoch, 640×640, batch 16 |

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `arayuz.py` | Masaüstü uygulaması |
| `best.pt` | Eğitilmiş model |
| `kan_hucresi_temiz_egitim.ipynb` | Eğitim ve test kodu |
| `veriseti/test/` | Örnek test görüntüleri |

## Kaynaklar

- Veri seti ve örnek görüntüler: [BCCD Dataset](https://github.com/Shenggan/BCCD_Dataset) (MIT, © 2017 shenggan)
- Model: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0)

**Makbule Ateş**, Konya Teknik Üniversitesi, Bilgisayar Mühendisliği
