# TeknofestSavasan-ha

TEKNOFEST 2027 **Savaşan İHA** yarışması için yazılım yığını: **tespit → takip → durum kestirimi → güdüm**.
İHA'yı organizasyon sağlıyor; biz yalnızca yazılımı geliştiriyoruz. Hedef: Ocak 2027'ye kadar simülasyonda çalışan uçtan uca sistem.
Kurallar için **2026 şartnamesi (v1.2)** temel alınıyor; 2027 sürümünde büyük fark çıkarsa güncellenecek ([notlar](docs/sartname-notlari.md)).

## Klasör yapısı

| Klasör | İçerik | Sahibi |
|---|---|---|
| `yki/` | YKİ arayüzü, sistem entegrasyonu | Kişi 1 |
| `yolo_data/` | YOLO tespit, veri seti | Kişi 2 |
| `tracking/` | ByteTrack takip | Kişi 3 |
| `state_est/` | Kalman filtresi, GNSS füzyonu | Kişi 4 |
| `guidance/` | PID ve güdüm | Kişi 5 |
| `common/` | **Ortak sözleşme**: mesajlar, ayarlar, ortam kontrolü | Herkes (değişiklik = ekip kararı) |
| `docs/` | Kurulum, arayüz tablosu, [şartname notları](docs/sartname-notlari.md) | Herkes |

Veri akışı: `Kare → Detection → Track → TargetState → GuidanceCommand` (+ `LockStatus`, `TargetGnss`, `OwnTelemetry`) (ayrıntı: [docs/interfaces.md](docs/interfaces.md)).

## Kurulum (Python 3.11)

```bash
git clone https://github.com/ilhamimert/TeknofestSavasan-ha.git && cd TeknofestSavasan-ha
py -3.11 -m venv .venv && .venv\Scripts\activate      # Linux/macOS: python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m common.env_check                            # ortamı doğrula, çıktıyı ekiple karşılaştır
pytest                                                # tüm smoke testler
```

## Geliştirme

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check . && mypy && pytest --cov   # PR öncesi hepsi temiz olmalı
```

Araç ayarları `pyproject.toml`'da (ruff, mypy strict, coverage eşiği %80).

Aynı kontroller her push'ta GitHub Actions ile Ubuntu 22.04'te de çalışır (`.github/workflows/ci.yml`).

Yararlı araçlar:

| Komut | Ne yapar |
|---|---|
| `python -m common.env_check` | ortamı ve YOLO çıkarımını doğrular |
| `python -m state_est.evaluate [--plot runs/]` | bozuk GNSS senaryolarında filtre doğrulaması (tablo, grafik) |
| `python -m state_est.replay kayit.csv` | gerçek GNSS kaydını filtreden geçirir, tutarlılık raporu ve ayar önerisi verir |
| `python -m yolo_data.prepare extract/check/split` | veri seti: videodan kare, etiket doğrulama, sızıntısız bölme ([yolo_data/README.md](yolo_data/README.md)) |
| `python -m yolo_data.augment` | train bölmesine augmentation (analog bozulmalar, küçült-yapıştır), `--preview` ile önizleme |
| `python -m yolo_data.train --data .../data.yaml` | eğitimden önce veri setini doğrular, eğitir, `best.pt` + `best.json` yazar ([GPU'da nasıl](docs/egitim-colab.md)) |
| `python -m yolo_data.evaluation --model model/best.pt --dataset ...` | hedef boyutuna göre recall, yanlış alarm, gecikme; `--robustness` ile analog bozulma taraması |
| `python -m yki.main` | YKİ arayüzü (şimdilik sahte veriyle) |

Şartnamedeki video/kod teslim maddelerinin durumu: [docs/video-ve-kod-rehberi.md](docs/video-ve-kod-rehberi.md).

Sorun çıkarsa: [docs/setup.md](docs/setup.md) (CPU/CUDA farkı, `filterpy`/NumPy notu).

## Git kuralları

- **`main` korumalıdır: doğrudan push yok, her değişiklik Pull Request ile girer** ve en az 1 kişi onaylar.
- Branch adı: `modül/özellik` — örn. `tracking/bytetrack-baseline`, `yki/video-overlay`, `common/track-covariance`.
- `common/` değişiklikleri tüm ekibi etkiler: PR'da herkesi etiketle, `docs/interfaces.md`'yi de güncelle.
- Ayrıntılar: [CONTRIBUTING.md](CONTRIBUTING.md).

## Varsayılan kararlar (değiştirmek istersen PR aç)

- Arayüz: **OpenCV penceresi** (Tkinter'dan hafif, video karesi çizmek için doğal seçim).
- Tespit modeli: başlangıç olarak `yolo11s.pt` (`common/config.py`); karşılaştırma yapılmadı, `yolo_data` sahibi veri setiyle karar verir.
- Mesajlar: `frozen` dataclass (değişmez), zaman damgası = saniye cinsinden UNIX epoch (`time.time()`).
- Ayarlar: `common/config.py` içinde varsayılanlar; isteğe bağlı TOML ile ezilir.
- `main` için PR zorunluluğu şu an **ekip kuralı**. GitHub'ın branch protection özelliği ücretsiz planda private repoda açılamıyor (denendi, 403). Otomatik zorlama için repo sahibinin GitHub Pro'ya geçmesi gerekir (öğrenci paketiyle ücretsiz olabilir); o zamana kadar herkes doğrudan `main`'e push etmemeye dikkat eder.
