# Arayüz Sözleşmesi

Kaynak: [`common/messages.py`](../common/messages.py), [`common/config.py`](../common/config.py).
Alan adı/birim değişikliği PR ve tüm ekibin onayıyla yapılır, bu dosya aynı PR'da güncellenir.
Şartname kaynaklı gerekçeler: [sartname-notlari.md](sartname-notlari.md).

## Veri akışı

```
kare ─► yolo_data ─► Detection ─► tracking ─► Track ─► state_est ─► TargetState ─► guidance ─► GuidanceCommand ─► drone
                                     │                     ▲  ▲                                     │
                                     └─► LockStatus        │  └ OwnTelemetry (drone)              └─► yki (hepsini gösterir)
                                                           └ TargetGnss (sunucu, bozuk)
```

## Ortak kurallar

| Konu | Kural |
|---|---|
| Değişmezlik | Mesajlar `frozen` dataclass; güncelleme için `dataclasses.replace` |
| Zaman | `timestamp` saniye, UNIX epoch (`time.time()`). Kareyle ilgili mesajlarda karenin yakalanma zamanı |
| Görüntü ekseni | Piksel, orijin sol üst, x sağa, y aşağı |
| Dünya ekseni | NED, metre ve m/s |
| Açı | Radyan. Roll sağ kanat aşağı +, pitch burun yukarı +, yaw/heading kuzeyden saat yönünde + |
| Doğrulama | Geçersiz ya da sonlu olmayan (NaN/inf) alan `ValueError` fırlatır |

## Görüntü hattı

**`Detection`** (yolo_data → tracking) ve **`Track`** (tracking → state_est / yki)

| Alan | Tip | Birim | Açıklama |
|---|---|---|---|
| `track_id` (yalnız Track) | `int` | – | Kareler arası sabit kimlik, `>= 0` |
| `bbox` | `(x1, y1, x2, y2)` | piksel | Sol üst, sağ alt; `x2>=x1`, `y2>=y1` |
| `conf` | `float` | – | 0-1 |
| `class_id` | `int` | – | Model sınıfı |
| `timestamp` | `float` | s | Kare yakalama zamanı |

Yardımcılar: `center_px`, `size_px`.

**`LockStatus`** (tracking → yki / sunucu)

| Alan | Tip | Birim | Açıklama |
|---|---|---|---|
| `is_locked` | `bool` | – | Kilit var mı |
| `timestamp` | `float` | s | |
| `rect` | `(x1, y1, x2, y2)` veya `None` | piksel | Kilit dörtgeni; `is_locked` ise zorunlu |
| `track_id` | `int` veya `None` | – | Kilitlenilen iz |

Eşikler (boyut, vuruş alanı, kaplama, 10 sn/5 sn penceresi) `config.lock`'ta; kontrol tracking tarafında yapılır.

## Sensör ve kestirim

**`TargetGnss`** (sunucu → state_est). Bozuk hedef GNSS'i: sıçrama, gürültü, kayıp olabilir; kayıp paket mesaj olarak gelmez.

| Alan | Birim | Açıklama |
|---|---|---|
| `lat_deg`, `lon_deg` | derece | -90..90, -180..180 |
| `alt_m` | m | İrtifa |
| `speed_mps` | m/s | Skaler hız (paketinde yön yok) |
| `timestamp` | s | Ölçümün geldiği an |

**`OwnTelemetry`** (drone → state_est / guidance). Bizim GNSS'imiz bozulmuyor. Hız TX ayarına bağlı (~3-50 Hz), sabit varsayma.

| Alan | Birim | Açıklama |
|---|---|---|
| `lat_deg`, `lon_deg`, `alt_m` | derece, derece, m | Konum |
| `groundspeed_mps` | m/s | Yer hızı |
| `roll_rad`, `pitch_rad`, `yaw_rad` | rad | Duruş |
| `timestamp` | s | |

**`TargetState`** (state_est → guidance / yki). Bizim uçağa göre göreli, NED eksenlerinde.

| Alan | Tip | Birim | Açıklama |
|---|---|---|---|
| `position_ned_m` | `(n, e, d)` | m | Hedefin göreli konumu, `d>0` hedef aşağıda |
| `velocity_ned_mps` | `(vn, ve, vd)` | m/s | Hedefin yer eksenine göre hızı |
| `timestamp` | `float` | s | Kestirimin geçerli olduğu an |
| `covariance` | 6x6 veya `None` | m, m/s | Sıra `[pn, pe, pd, vn, ve, vd]` |
| `track_id` | `int` veya `None` | – | Dayanılan iz |

Yardımcı: `range_m`.

## Komut

**`GuidanceCommand`** (guidance → drone / yki). Drone **Angle modda** uçuyor: roll/pitch açı, yaw hız olarak girilir.

| Alan | Tip | Birim | Açıklama |
|---|---|---|---|
| `timestamp` | `float` | s | Üretim zamanı |
| `roll_rad` | `float` | rad | Sağ kanat aşağı +. Donanım limiti 60° |
| `pitch_rad` | `float` | rad | Burun yukarı +. Donanım limiti 60° |
| `yaw_rate_rps` | `float` | rad/s | Saat yönü + |
| `throttle` | `float` | – | 0-1 |
| `phase` | `MissionPhase` | – | `IDLE`, `SEARCH_GNSS`, `TRACK_VISUAL`, `ENGAGE` |

Guidance komutu `config.guidance` limitleriyle kırpmalı (varsayılan roll 45°, pitch 30°); 60° aşımı `ValueError`.
Komutun drone'a hangi formatta gideceği (CRSF) haberleşme dokümanı gelince `comms` tarafında netleşecek.

## Ayarlar (`common/config.py`)

`Config` bölümleri: `camera`, `detection`, `tracking`, `state_est`, `guidance`, `lock`, `comms`, `yki`.
`load_config("dosya.toml")` ya da `SAVASAN_CONFIG` ortam değişkeniyle TOML üzerinden ezilir; bilinmeyen anahtar hata verir.
Dosyada açılar derece (`_deg`), mesajlarda radyandır.

## Modül giriş noktaları

| Modül | İmza |
|---|---|
| `yolo_data.detector.Detector` | `Detector(config.detection).detect(frame, timestamp) -> list[Detection]` (piksel kutuları, güvene göre azalan; `warmup()` ilk çağrı gecikmesini alır) |
| `tracking.main` | `update(detections) -> list[Track]` |
| `state_est.estimator.StateEstimator` | `update(tracks, target_gnss=None, own=None) -> TargetState \| None` (durumlu sınıf; ayrıntı `state_est/README.md`) |
| `guidance.main` | `compute(state) -> GuidanceCommand \| None` |
