# Arayüz Sözleşmesi

Kaynak: [`common/messages.py`](../common/messages.py) ve [`common/config.py`](../common/config.py).
Bu dosya ekibin ortak sözleşmesidir; alan adı/birim değişikliği **PR + tüm ekibin onayı** ile yapılır ve bu tablo aynı PR'da güncellenir.

## Veri akışı

```
kare ─► yolo_data ─► list[Detection] ─► tracking ─► list[Track] ─► state_est ─► TargetState ─► guidance ─► GuidanceCommand
                                                    GNSS/IMU ────────────────────┘                              │
                                                                                               yki (hepsini gösterir) ◄┘
```

## Ortak kurallar

| Konu | Kural |
|---|---|
| Değişmezlik | Tüm mesajlar `frozen` dataclass; güncelleme için `dataclasses.replace` |
| Zaman | `timestamp` = saniye, UNIX epoch (`time.time()`), `float`. **Karenin yakalanma zamanı** taşınır (işlem zamanı değil) |
| Görüntü ekseni | Piksel; orijin sol-üst, x sağa, y aşağı |
| Dünya ekseni | NED (North-East-Down), metre ve m/s |
| Açı | Radyan. Roll: sağ kanat aşağı +; Pitch: burun yukarı +; Yaw/heading: kuzeyden saat yönünde + |
| Doğrulama | Geçersiz alan (bbox sırası, conf aralığı, kovaryans boyutu...) `ValueError` |

## `Detection` — yolo_data → tracking

| Alan | Tip | Birim | Açıklama |
|---|---|---|---|
| `bbox` | `(float, float, float, float)` | piksel | `(x1, y1, x2, y2)`, sol-üst ve sağ-alt köşe, `x2>=x1`, `y2>=y1` |
| `conf` | `float` | – | Güven, `[0, 1]` |
| `class_id` | `int` | – | Model sınıf indeksi |
| `timestamp` | `float` | s (epoch) | Kare yakalama zamanı |

Yardımcılar: `center_px`, `size_px`.

## `Track` — tracking → state_est / yki

| Alan | Tip | Birim | Açıklama |
|---|---|---|---|
| `track_id` | `int` | – | Kareler arası sabit kimlik, `>= 0` |
| `bbox` | `(float, float, float, float)` | piksel | `(x1, y1, x2, y2)` |
| `conf` | `float` | – | Güven, `[0, 1]` |
| `class_id` | `int` | – | Sınıf indeksi |
| `timestamp` | `float` | s (epoch) | Kare yakalama zamanı |

Yardımcılar: `center_px`, `size_px`.

## `TargetState` — state_est → guidance / yki

Konum/hız, **bizim uçağa göre göreli**, **NED eksenlerinde** (eksenler gövdeyle dönmez).

| Alan | Tip | Birim | Açıklama |
|---|---|---|---|
| `position_ned_m` | `(float, float, float)` | m | Hedefin göreli konumu `(north, east, down)`; `down>0` = hedef aşağıda |
| `velocity_ned_mps` | `(float, float, float)` | m/s | Hedefin yer eksenine göre hızı `(vn, ve, vd)` |
| `timestamp` | `float` | s (epoch) | Kestirimin geçerli olduğu an |
| `covariance` | `6x6 tuple` veya `None` | m², m²/s, (m/s)² | Sıra `[pn, pe, pd, vn, ve, vd]`, satır-öncelikli. `None` = bilinmiyor |
| `track_id` | `int` veya `None` | – | Dayanılan `Track.track_id` |

Yardımcı: `range_m` (hedefe uzaklık).

## `GuidanceCommand` — guidance → yki / uçak (MAVLink)

`mode` hangi alanların zorunlu olduğunu belirler. Kolay oluşturma: `GuidanceCommand.attitude(...)`, `GuidanceCommand.velocity(...)`.

| Alan | Tip | Birim | `ATTITUDE` | `VELOCITY` | Açıklama |
|---|---|---|---|---|---|
| `mode` | `CommandMode` | – | ✔ | ✔ | `ATTITUDE` veya `VELOCITY` |
| `timestamp` | `float` | s (epoch) | ✔ | ✔ | Komutun üretildiği an |
| `roll_rad` | `float` | rad | zorunlu | – | Sağ kanat aşağı + |
| `pitch_rad` | `float` | rad | zorunlu | – | Burun yukarı + |
| `yaw_rad` | `float` | rad | zorunlu | – | Kuzeyden saat yönünde + (heading) |
| `throttle` | `float` | – | zorunlu | – | `[0, 1]` |
| `vn_mps` | `float` | m/s | – | zorunlu | Kuzey hızı |
| `ve_mps` | `float` | m/s | – | zorunlu | Doğu hızı |
| `vd_mps` | `float` | m/s | – | zorunlu | Aşağı hız (`>0` = alçalma) |

## Ayarlar (`common/config.py`)

`Config` altında bölümler: `camera`, `detection`, `tracking`, `state_est`, `guidance`, `mavlink`, `yki`.
Varsayılanlar kodda; `load_config("dosya.toml")` veya `SAVASAN_CONFIG` ortam değişkeni ile TOML üzerinden ezilir. Bilinmeyen anahtar hata verir.

| Bölüm | Örnek alanlar (birim) |
|---|---|
| `camera` | `width_px`, `height_px`, `fps`, `hfov_deg` (derece) |
| `detection` | `model_path`, `conf_threshold`, `iou_threshold`, `imgsz_px`, `device`, `target_class_ids` |
| `tracking` | `track_high_thresh`, `track_low_thresh`, `new_track_thresh`, `track_buffer_frames`, `match_thresh` |
| `state_est` | `process_noise_accel_mps2`, `measurement_noise_pos_m`, `max_prediction_age_s` |
| `guidance` | `kp`, `ki`, `kd`, `max_roll_deg`, `max_pitch_deg`, `max_speed_mps` |
| `mavlink` | `connection_string`, `heartbeat_timeout_s` |
| `yki` | `window_name`, `video_source`, `max_display_fps` |

Ayar dosyasında açılar derece (`_deg`), mesajlarda radyandır.

## Modül fonksiyon imzaları (iskelet)

Her modül `main.py` içinde aşağıdaki giriş noktasını sunar; sahibi içini doldurur, imzayı korur.

| Modül | İmza |
|---|---|
| `yolo_data.main` | `detect(frame: np.ndarray, timestamp: float) -> list[Detection]` |
| `tracking.main` | `update(detections: list[Detection]) -> list[Track]` |
| `state_est.main` | `update(tracks: list[Track]) -> TargetState \| None` |
| `guidance.main` | `compute(state: TargetState \| None) -> GuidanceCommand \| None` |
