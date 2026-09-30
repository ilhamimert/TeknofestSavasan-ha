# Şartname Notları (2026, v1.2 ve ilgili dokümanlar)

Kaynak: Avcı Drone Şartnamesi, Drone Bilgilendirme Dokümanı, Simülasyon Kanıt Videosu ve Kod Teslim Esasları.
Bu dosya bir özet ve çıkarımdır; çelişkide resmi dokümanlar geçerlidir.

> Eksik: Şartnamenin 6.1.8'den sonrası (takvim, puanlama, ceza puanları, özel kurallar, ödüller) elimizde yok.
> Elimize geçince buraya eklenmeli. Haberleşme dokümanı da henüz yayınlanmadı.

## Sistem gerçekleri

- Drone: Angle mod, roll/pitch limiti 60°, F4 kontrol kartı, kumanda ELRS/CRSF. Kartın yazılımına müdahale yok.
- Tüm görüntü işleme ve karar yer istasyonunda; drone'a sadece güdüm komutu gider.
- Kamera: analog 1500 TVL, 125° FOV, öne 25° yukarı eğimli; görüntü analog verici ile geliyor (parazit, kopma olur).
- Gecikme: 10 ms + 7 ms alıcı gecikmesi.
- Hedef: X-UAV Talon EPO (1718 mm), beyaz-gri, V kuyruk, arkada itici pervane.
- Hedef GNSS'i kasıtlı bozuk (sıçrama, gürültü, kayıp); bizim drone'un GNSS'i bozulmuyor.
- Sunucuya 1-5 Hz telemetri ve kilit bilgisi gider, her veriye sunucu saati eklenir. Sunucu tüm takımlara 1 Hz telemetri verir.
- Müsabaka 10 dakika. Manuel müdahale, elle hedef seçme, hazır güdüm yazılımı yasak.

## Görev akışı (kod yapısına yansıması)

1. Bozuk hedef GNSS'iyle bölgeye git (`MissionPhase.SEARCH_GNSS`).
2. Görüntüde hedefi bul ve doğrula, tek kare yetmez (yolo_data, tracking).
3. Görsel kilit ve takip, hedef konumu için GNSS'e güvenme (`TRACK_VISUAL`).
4. Angajman kararı: son 3 sn aktif takipte olmalı, komutlar hedefe yönelik, çarpışma vektörü hedef doğrultusunda (`ENGAGE`).

## Kilit kuralları (6.1.4) ve karşılığı

| Kural | Nerede |
|---|---|
| 10 sn pencerede toplam en az 5 sn kilit (kesintili olabilir) | `config.lock.window_s`, `required_lock_s` |
| Hedef ekranın yatay ya da dikeyinde en az %5, göndermek için %6+ önerilir | `lock.min_target_fraction = 0.06` |
| Hedef merkezi vuruş alanında: ortada yatay %50, dikey %80 | `lock.strike_area_*` |
| Dörtgen hedefin en az %90'ını içerir, merkez farkı yatayda genişliğin, dikeyde yüksekliğin yarısından az | `lock.min_box_coverage` |
| Kilit dörtgeni #FF0000, çizgi en fazla 3 px | `lock.rect_color_bgr`, `rect_thickness_px`; `yki/overlay.py` |
| 5 sn'lik kilitte en fazla 200 ms eksik/hatalı kare toleransı (başta/sonda geçmez) | `lock.frame_loss_tolerance_s` |
| Kilit yokken "kilit var" göndermek ya da yanlış hedef işaretlemek eksi puan | tracking sahibi dikkat etmeli |

## Kayıt videosu (6.1.4)

Orijinal görüntü: zoom/çizim/işlem yok, sağ üstte ms'li sunucu saati, kilit süresince kırmızı dörtgen, 4:3 / 5:4 / 16:9,
H264 mp4, OpenCV 4.5 ve ffplay ile açılmalı, ad `MusabakaNo_TakimAdi_gg_aa_yyyy.mp4` (ASCII).
Uygulama: `yki/recorder.py` ve `yki/overlay.py`. Operatör ekranı ile kayıt karesi ayrı tutuluyor, kayıt karesine
yalnızca kilit dörtgeni ve saat çiziliyor.

**Çözüm:** pip'teki OpenCV'nin kendi yazıcısı H264 için Cisco'nun OpenH264 DLL'ine ihtiyaç duyuyor ve paketle gelmiyor.
Bu yüzden `imageio-ffmpeg` paketinin getirdiği ffmpeg (libx264) kullanılıyor; kareler ona pipe ediliyor (`yki/recorder.py`).
Ek kurulum yok, `pip install -r requirements.txt` yeterli. Testte çıktının `h264` olduğu ve OpenCV ile okunduğu doğrulanıyor.
Henüz denenmeyenler: OpenCV 4.5 ile açılma (bizde 5.0.0.93 kurulu) ve `ffplay`; yarışma öncesi bu iki araçla bir örnek dosya açılmalı.

## Menzil tahmini (kaba)

Varsayımlar: 1,718 m kanat açıklığı, 125° **yatay** FOV, piksel eşlemesi doğrusal, hedef karşıdan/yandan görünüyor.
Hedef ekran genişliğinin %5'ini yaklaşık **16 m**'de kaplar (%6 için ~13 m). 100 m'de yaklaşık 0,8%,
yani 640 px genişlikte ~5 px. Sonuçlar:
- Kilit için drone hedefe çok yaklaşmak zorunda; GNSS güdümü bu yaklaşmayı kaldıracak kadar iyi olmalı.
- Tespit uzaktan çok küçük hedefle çalışacak: model boyutu, `imgsz` ve olası tiling deneyi gerekli.
- 125° FOV'un yatay mı çapraz mı olduğu belirsiz, komiteden netleştirilmeli.

## Simülasyon videosu ve kod teslimi

- Video en fazla 6 dk: ilk 3 dk algoritma/kod anlatımı (hızlandırma yok, sesli), son 3 dk otonom uçuş kanıtı.
- Videoda görülmeli: bozuk GNSS ile bölgeye gidiş, otonom tespit, takip başlaması, GNSS'siz görsel takip, angajman.
- Elle hedef seçmek yok. Videoda gösterilen algoritma teslim edilen kodla uyumlu olmalı.
- Zip içeriği: `input.py`/SimulationInput, tespit kodu (TalonDetect), `best.pt`, tracking, füzyon/filtre, güdüm, ana çalıştırma dosyası,
  config, bağımlılık dosyası, README. Başka bilgisayarda doğrudan çalışmalı.
- Simülasyon ve girdi paket yapısı komite tarafından standartlaştırılmış; format elimize geçince yapılacak iş:
  teslim paketini üreten bir betik yazmak (`common/` ve modüllerden zip çıkarır).

## Özgünlük ve yapay zekâ

Yapay zekâ araçları yardımcı olarak serbest; ama görev yazılımının tamamının ona yazdırılması, özgün katkısız hazır çıktı,
açıklanamayan kod uygun değil. Komite benzerlik/intihal analizi yapabilir, kaynak gösterilmemiş dış kod değerlendirme dışı bırakılabilir.
Bu yüzden:
- Tespit hattı, tracking entegrasyonu, füzyon ve güdüm algoritmalarını ekip üyeleri kendisi yazmalı ve açıklayabilmeli.
- Kullanılan açık kaynaklar açıkça belirtilmeli: ultralytics (AGPL-3.0), filterpy, ByteTrack, OpenCV, PyTorch.
- Hazır güdüm yazılımı (PX4/ArduPilot güdümü gibi) kullanılamaz; guidance modülü özgün olmalı.

## Açık sorular

- [ ] 6.1.8 sonrası dokümanlar: takvim, puanlama, cezalar
- [ ] Haberleşme dokümanı: sunucu paketleri, drone komut formatı (CRSF), telemetri hızı
- [ ] Simülasyon ortamı ve `input.py` formatı (komite verecek)
- [ ] 125° FOV yatay mı çapraz mı? Yakalama kartı çözünürlüğü/FPS
- [ ] Simülasyon videosu teslim tarihi
