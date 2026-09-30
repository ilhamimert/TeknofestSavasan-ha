# Durum Kestirimi (Kalman + GNSS füzyonu)

> **Sahibi:** _(isim yazılacak)_

Takip çıktısından ve GNSS/IMU verisinden hedef konum/hız kestirimi.

## Girdi
`Track` (görüntü düzlemi ölçümü), GNSS/IMU verisi.

## Çıktı
`TargetState`.

## Çalıştırma
```bash
python -m state_est.main
pytest state_est/tests
```

## Durum / Yapılacaklar
_(sahibi tarafından doldurulacak)_

## Notlar ve Kararlar
_(sahibi tarafından doldurulacak)_

## Şartnameden notlar
- Hedef GNSS'i kasıtlı bozuk (sıçrama, gürültü, kayıp), paketinde sadece skaler hız var. Bizim drone GNSS'i temiz.
- Bizim telemetri hızı ELRS ayarına bağlı (~3-50 Hz), zaman damgasına göre çalış, sabit dt varsayma.
- Görsel takip başladıktan sonra hedef konumu için GNSS'e güvenilmemeli. Ayrıntı: `docs/sartname-notlari.md`.
