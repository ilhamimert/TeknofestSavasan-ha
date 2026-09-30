# Video ve Kod Teslimi Rehberi

Şartname (Simülasyon Kanıt Videosu ve Kod Teslim Esasları, 2026) iki şey ister: **6 dakikalık videoda kodun anlatılması**
(ilk 3 dk) ile **otonom uçuş kanıtı** (son 3 dk) ve **çalışır durumda kaynak kod zip'i**. Bu sayfa, şartnamenin istediği her
konunun bizde nerede karşılandığını, neyin hazır neyin eksik olduğunu ve anlatırken neyin söyleneceğini izler.
Teslim tarihi henüz açıklanmadı (Ocak civarı bekleniyor); açıklanınca buraya yazılacak.

> Şartname, yapay zekâ araçlarını yardımcı olarak serbest bırakır ama görev yazılımının tamamının yapay zekâya yazdırılmasını,
> özgün katkı olmayan kodu ve **açıklanamayan kodu** kabul etmez; benzerlik/intihal analizi yapılabilir.
> Bu yüzden her modülün sahibi kodunu satır satır açıklayabilmeli. Aşağıdaki "anlatım" metinleri başlangıç iskeletidir;
> kendi cümlelerinizle söyleyebilecek hâle gelene kadar kodu okuyun.

## 1. İlk 3 dakika: anlatılması istenen konular

| Şartnamedeki konu | Karşılığı | Durum |
|---|---|---|
| Genel sistem mimarisi (sim verileri, tespit, takip, füzyon, güdüm) | `README.md` veri akışı, `docs/interfaces.md` | iskelet hazır, modüller eksik |
| Bozuk GNSS verisinin sisteme girişi ve okunması | `common/messages.py: TargetGnss`; kayıt okuma `state_est/replay.py: load_gnss_log`; gerçek giriş `input.py` (komite formatı) | mesaj hazır, `input.py` bekliyor |
| Hatalı GNSS ölçümlerinin değerlendirilmesi | `state_est/gnss_fusion.py` (kapı, IMM, sıfırlama) | **hazır, testli** |
| Görsel takip başlayınca GNSS bağımlılığının bitirilmesi | görev fazı durum makinesi (`MissionPhase`) | **eksik** (pipeline) |
| Görüntü işleme ve hedef tespiti, tek kare yanlış tespitin önlenmesi | `yolo_data/` | **eksik** (veri seti, model) |
| Tracking (başlatma, hedef kaybı, sürdürme kriterleri) | `tracking/` | **eksik** |
| Sensör füzyonu / filtreleme | `state_est/` | **hazır** |
| Güdüm ve angajman kararı | `guidance/` | **eksik** |
| Kaynak kod dosyalarının tanıtımı, dış bağımlılıkların belirtilmesi | bu rehber + `requirements.txt` | kısmen |

### Anlatım iskeleti: durum kestirimi (`state_est`), ~60 sn

1. **Sorun.** Hedefin GNSS'i kasıtlı bozuk geliyor: gürültü, anlık sıçrama, veri kaybı. Doğrudan kullanırsak drone yanlış yere gider.
2. **Yaklaşım.** GNSS'i önce metreye çeviriyoruz (yerel NED), çünkü derece ölçeği enleme göre değişir ve Kalman doğrusal çalışır.
   Sonra bir Kalman filtresi hedefin konumunu ve hızını tahmin ediyor.
3. **Hedef manevra yapıyor.** Tek hareket modeli yetmiyor: düz giden hedef için sakin, sert manevra için geniş belirsizlikli, dönen hedef için
   sabit hızla dönüş modeli var. **IMM** bunları yarıştırıyor; hangisi veriye uyuyorsa olasılığı artıyor (grafikte alt panel).
4. **Bozuk ölçüm.** Her ölçümün filtre tahminine uzaklığını ki-kare testiyle ölçüyoruz. Eşik dışıysa sıçrama sayıp kullanmıyoruz.
   Üç ölçüm art arda reddedilirse ofsetin kalıcı olduğunu varsayıp konuma yeniden kilitleniyoruz.
5. **Veri kaybı.** Ölçüm gelmezse filtre modeli ileri taşıyor, belirsizlik büyüyor; çok eskiyse "kestirim yok" diyor.
6. **Kanıt.** Simülasyonda sıçramaların tamamı yakalandı, hata ham GNSS'e göre %76-85 azaldı; `python -m state_est.evaluate`.

Kodu anlatırken açılacak yerler: `state_est/gnss_fusion.py` (kapı ve sıfırlama), `state_est/imm.py` (dört adım),
`state_est/motion_models.py` (F ve Q), grafik `python -m state_est.evaluate --plot runs/`.

## 2. Son 3 dakika: otonom uçuş kanıtı

Videoda görülmesi istenenler ve bizdeki karşılıkları:

| İstenen çıktı | Durum |
|---|---|
| Drone'un otonom göreve başlaması | pipeline eksik |
| Bozuk GNSS ile hedef bölgeye yönelme, kullanıldığını gösteren çıktı | `state_est` hazır; görev akışı ve ekran çıktısı eksik |
| Görüntüyle tespit anı, sınırlayıcı kutu, merkez noktası, ID, takip durumu | `yki/overlay.py` çizim iskeleti hazır; tespit/takip eksik |
| Tracking aktif/pasif, hedef kaybı/yeniden tespit bilgisi | `LockStatus` mesajı hazır; `tracking/` eksik |
| Görsel takipte GNSS'in kullanılmadığı | faz durum makinesi eksik; `StateEstimator`'a `target_gnss` verilmemesi yeterli |
| Güdüm komutları, angajman kararı ve vuruş anı | `GuidanceCommand` hazır; `guidance/` eksik |
| Başarı durumu, insan müdahalesi olmadığı | kayıt/log altyapısı eksik |

Kurallar (özet): elle hedef seçilemez, hazır güdüm yazılımı kullanılamaz, kritik anlar hızlandırılamaz/kesilemez, sesli anlatım zorunlu.

## 3. Kaynak kod zip'i: kontrol listesi

Zip'te olması gerekenler ve durumları:

- [ ] `input.py` (komitenin simülasyon girdi formatı; format henüz bizde yok)
- [ ] Hedef tespit kodu + eğitilmiş `best.pt` (TalonDetect)
- [ ] Tracking kodları
- [x] Sensör füzyonu / filtreleme: `state_est/`
- [ ] Güdüm ve karar mekanizması
- [ ] Ana çalıştırma dosyası
- [x] Konfigürasyon: `common/config.py` (+ TOML)
- [x] Bağımlılıklar: `requirements.txt`
- [ ] Çalıştırma talimatı (teslim README'si; `README.md` geliştirme içindir, teslim için ayrı sadeleştirilmeli)

Zip başka bir bilgisayarda doğrudan çalışmalı: sürümler sabit, internet gerektirmemeli (model dosyası pakette olmalı), yollar göreli olmalı.
Videodaki algoritma ile teslim edilen kod birebir uyumlu olmalı.

## 4. Kullanılan açık kaynak bileşenler (kaynak belirtme zorunlu)

| Bileşen | Kullanım | Lisans |
|---|---|---|
| Ultralytics (YOLO) | tespit | AGPL-3.0 |
| PyTorch | Ultralytics'in altyapısı | BSD tarzı |
| OpenCV | görüntü, çizim | Apache-2.0 |
| NumPy, SciPy | sayısal hesap, ki-kare eşiği | BSD |
| Matplotlib | değerlendirme grafikleri | PSF tarzı |
| imageio-ffmpeg (FFmpeg/x264) | değerlendirme videosu kaydı (H264) | BSD (FFmpeg/x264 ikilisi GPL) |
| filterpy | yalnızca testlerde referans Kalman gerçeklemesi | MIT |

ByteTrack kullanılırsa (tracking) o da buraya eklenmeli. Lisans bilgileri özet niteliğindedir; teslimden önce doğrulayın.
Ultralytics AGPL-3.0 olduğundan, komiteye dağıtımın lisans koşullarını netleştirmek için komiteye sorulabilir.
