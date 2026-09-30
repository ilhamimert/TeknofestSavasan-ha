# YOLO Tespit ve Veri Seti

> **Sahibi:** _(isim yazılacak)_

Kare üzerinde hedef (İHA) tespiti ve eğitim veri seti hazırlığı.

## Girdi
Kamera karesi (`numpy.ndarray`, BGR, HxWx3).

## Çıktı
`list[Detection]` (bkz. `common/messages.py`).

## Çalıştırma
```bash
python -m yolo_data.main
pytest yolo_data/tests
```

## Durum / Yapılacaklar
_(sahibi tarafından doldurulacak)_

## Notlar ve Kararlar
_(sahibi tarafından doldurulacak)_

## Model seçimi
`common/config.py` varsayılanı `yolo11s.pt`. Bu bir başlangıç noktası, karşılaştırılmış bir sonuç değil:
`n/s/m` boyutlarını kendi veri setimizde (mAP, CPU'da FPS, uzak/küçük hedef) deneyip karar verin,
sonra `detection.model_path` ayarını güncelleyin. Küçük hedefler için `imgsz` artırmayı da deneyin.
