# PID ve Güdüm

> **Sahibi:** _(isim yazılacak)_

Hedef durumundan uçak için kontrol komutu üretimi.

## Girdi
`TargetState`.

## Çıktı
`GuidanceCommand`.

## Çalıştırma
```bash
python -m guidance.main
pytest guidance/tests
```

## Durum / Yapılacaklar
_(sahibi tarafından doldurulacak)_

## Notlar ve Kararlar
_(sahibi tarafından doldurulacak)_

## Şartnameden notlar
- Drone Angle modda: çıktı roll/pitch açısı, yaw **hızı** ve gaz (`GuidanceCommand`). Donanım limiti 60°, `config.guidance` ile daha dar kırp.
- Hazır güdüm yazılımı yasak, algoritma özgün olmalı. Ayrıntı: `docs/sartname-notlari.md`.
