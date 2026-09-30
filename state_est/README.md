# Durum Kestirimi (Kalman + GNSS füzyonu)

> **Sahibi:** _(isim yazılacak)_

Sunucudan gelen **bozuk hedef GNSS'ini** ve bizim drone telemetrisini alıp hedefin **bizim uçağa göre** NED konumunu ve hızını (`TargetState`) üretir. Şartnamedeki "GNSS'i doğrudan doğru kabul etme; güvenilirliği değerlendir, hatalı ölçümleri ele" beklentisinin karşılığıdır.

## Girdi / çıktı
| | |
|---|---|
| Girdi | `TargetGnss` (bozuk, kayıp olabilir, ~1 Hz), `OwnTelemetry` (~3-50 Hz), `Track` listesi (şimdilik kullanılmıyor) |
| Çıktı | `TargetState`: göreli konum, hedefin yer hızı, 6x6 kovaryans. Veri yoksa ya da çok eskiyse `None` |

```python
from common.messages import OwnTelemetry, TargetGnss
from state_est.estimator import StateEstimator

estimator = StateEstimator()  # common.config.StateEstConfig ile ayarlanır
state = estimator.update(tracks=[], target_gnss=fix_or_none, own=telemetry_or_none)
if state is not None:
    print(state.position_ned_m, state.velocity_ned_mps, state.range_m)
print(estimator.last_fusion)  # son GNSS ölçümü kabul mü, reddedildi mi?
```

Her döngüde eldeki yeni verilerle çağrılır. Çıktı zamanı, verilen girdilerin en yenisidir; hedef ölçümü o döngüde gelmediyse filtre modeli ileri taşır (kayıp anında da kestirim verir).
**Şartname gereği** görsel takip başladıktan sonra hedef konumu için GNSS'e güvenilmemelidir: bu karar görev akışındadır; o fazda `target_gnss` verilmemelidir.

## Dosyalar
| Dosya | Görev |
|---|---|
| `geo.py` | WGS-84 jeodezik ↔ ECEF ↔ yerel NED dönüşümü (`LocalFrame`) |
| `gnss_fusion.py` | `TargetGnssFilter`: kapılı Kalman filtresi, yerel NED metre cinsinden |
| `estimator.py` | `StateEstimator`: filtreyi mesaj sözleşmesine (`TargetState`) bağlar |
| `gnss_sim.py` | Bozuk GNSS simülatörü (gürültü, sıçrama, kayıp, gecikme) |
| `trajectories.py` | Gerçek hedef yörüngeleri (daire, düz), simülasyonda "doğru" değer |
| `evaluate.py`, `plotting.py` | Senaryo doğrulaması: tablo ve grafik |

## Nasıl çalışıyor (kodu anlatmak için)

**1. Metre, derece değil.** GNSS (enlem, boylam, irtifa) önce sabit bir noktaya oturan yerel NED çerçevesine metre olarak çevrilir. Bir derece boylam enleme göre değişen uzunluktadır; bu, Kalman'ın doğrusal varsayımını bozar. (Sprint planındaki `[lat, lon, alt, ...]` durum vektörünün yerine bilinçli bir tercih.)

**2. Model.** Durum `x = [pn, pe, pd, vn, ve, vd]`, sabit hız modeli, ölçüm yalnızca konum:

```
tahmin:  x⁻ = F x,   P⁻ = F P Fᵀ + Q       F = [[I, dt·I], [0, I]]
ölçüm:   z = H x + gürültü,  H = [I 0],  R = diag(σh², σh², σv²)
```
`Q`, hedefin ivme belirsizliğini (`σa`) taşır: her `dt` aralığında ivme sabit ve `N(0, σa²)` kabul edilir (DWNA). Hedefin manevrası (dönüş) bu belirsizlikle karşılanır.

**3. Kapı (aykırı ölçüm reddi).** Her ölçüm için tahminden sapma `d² = yᵀ S⁻¹ y` hesaplanır (`y = z - H x⁻`, `S = H P⁻ Hᵀ + R`). Ölçüm doğruysa `d²` ki-kare(3) dağılır. `d²` bu dağılımın `gate_probability` (varsayılan %99,9) kantilini aşarsa ölçüm sıçrama sayılır, kullanılmaz; filtre yalnızca tahminle ilerler.

**4. Kalıcı ofset.** Art arda `max_consecutive_rejections` ölçüm reddedilirse ofsetin kalıcı olduğu varsayılır (uzun sapma, ya da uzun kayıp sonrası gerçek manevra): konum yeni ölçüme çekilir, hız korunur ama belirsizliği açılır. GNSS ile kalıcı sahte ofset ile gerçek hareket ayırt edilemez; bunu görüntü tabanlı takip çözmelidir.

**5. Veri kaybı.** `estimate(t)` modeli ileri taşır, kovaryans büyür. Son kabul edilen ölçümden `max_prediction_age_s` fazla geçtiyse kestirim `None` döner (eski veriyle güdüm yapılmaz). `estimate` filtre durumunu değiştirmez.

**6. Göreli vektör.** Filtre sabit çerçevede (hedefin hareketi yer eksenine göredir) çalışır; çıktıda hedef konumu, **bizim uçağın bulunduğu noktadaki** yerel NED'e çevrilir.

Filtre mekaniği (`predict`/`update`, Joseph formu, `Q` yardımcısı) `filterpy`'dan gelir; zamanlama, kapı, sıfırlama ve çerçeve mantığı bu modüldedir. Doğruluk için filtre, bağımsız elle yazılmış bir Kalman gerçeklemesiyle karşılaştıran bir testle (`test_matches_an_independent_reference_implementation`) sınanır.

## Ayarlar (`common/config.py` → `StateEstConfig`)
| Alan | Varsayılan | Anlamı |
|---|---|---|
| `process_noise_accel_mps2` | 3.0 | Hedefin yatay ivme belirsizliği σa [m/s²] |
| `process_noise_vertical_accel_mps2` | 0.5 | Dikey ivme belirsizliği [m/s²] |
| `measurement_noise_pos_m` | 5.0 | GNSS yatay gürültüsü σh [m] |
| `measurement_noise_alt_m` | 8.0 | GNSS irtifa gürültüsü σv [m] |
| `initial_velocity_sigma_mps` | 15.0 | İlk ölçümde hız belirsizliği [m/s] |
| `gate_probability` | 0.999 | Kapı güven düzeyi |
| `max_consecutive_rejections` | 3 | Bu kadar art arda ret → filtre yeni konuma çekilir |
| `max_prediction_age_s` | 10.0 | Son kabul edilen ölçümden sonra kestirimin geçerli kalma süresi |
| `max_own_telemetry_age_s` | 1.5 | Bizim telemetri bundan eskiyse göreli konum üretilmez |

**Varsayılanlar simülasyonda ayarlandı.** Gerçek GNSS bozukluğu ve hedefin gerçek uçuş profili görülünce yeniden ayarlanmalı.

### Ayar çalışması: `σa` seçimi
Dönen (daire, v=20 m/s, r=150 m; merkezcil ivme 2,7 m/s²) ve düz uçan hedefte, sadece gürültülü (sıçramasız) GNSS ile, 10 tohum ortalaması. Ham GNSS hatası 10,5 m:

| `σa` | Dönen hedef: filtre RMSE | yanlış ret / koşu | Düz hedef: filtre RMSE |
|---|---|---|---|
| 0.3 | 17.5 m | 37.4 | 5.4 m |
| 1.0 | 14.4 m | 24.0 | 6.0 m |
| 1.5 | 9.1 m | 3.2 | 6.2 m |
| 2.0 | 7.7 m | 0.4 | 6.4 m |
| **3.0** | **7.1 m** | **0.3** | **6.6 m** |
| 4.0 | 7.1 m | 0.1 | 6.8 m |

`σa` düşük tutulursa dönen hedefte filtre **kilitlenir**: geçerli ölçümleri "aykırı" sayar, hata ham veriden de kötü olur. Yüksek `σa` düz hedefte hafifçe daha az düzgünleştirir. 3.0 iki durumda da makul bir uzlaşmadır; sabit hız modelinin temel ödünleşimi budur.

## Doğrulama sonuçları
`python -m state_est.evaluate` (sabit tohumlar, tekrarlanabilir; `--plot runs/` ile grafik). Bozuk GNSS simülatörü, 1 Hz örnekleme, 200 sn:

```
senaryo            örnek kayıp  sıçrama yanlış ret  RMSE ham RMSE filtre iyileşme   coast    hold  yok
------------------------------------------------------------------------------------------------------
orbit_noise          201     0      0/0          1     10.7m        6.6m     39%      0m      0m    0
orbit_jumps          201     0    12/12          0     47.6m        8.4m     82%      0m      0m    0
orbit_dropouts       201    41      0/0          0     10.5m        7.3m     30%    177m    241m    4
orbit_all_faults     201    32    14/14          0     60.6m       13.2m     78%    197m    230m    2
line_all_faults      201    15      3/3          0     34.2m        6.8m     80%     20m    111m    0
sıçrama: reddedilen/enjekte. RMSE: 3B konum hatası. Kayıpta en büyük hata:
coast = filtre tahmini, hold = son ölçümü sabit tutma.
yok = kestirim verilemeyen adım sayısı.
```

- Bütün sıçramalar (29/29) kapıya takıldı. Temiz ölçümlerde yanlış ret nadir: 10 tohum ortalamasında 200 örnekte 0,3 (kapı %99,9 için beklenen 0,2); tek koşuda (orbit_noise) 1 oldu.
- Sıçramalı senaryolarda hata ham veriye göre %78-82 düşüyor.
- Veri kaybında filtre tahmini, son ölçümü tutmaktan iyi: düz hedefte çok (20 m / 111 m), dönen hedefte az (177 m / 241 m).

## Bilinen sınırlar ve sonraki işler
- **Sabit hız modeli dönen hedefte kayıpta zayıf.** Hata ≈ ½·(v²/r)·t²: 6 sn'de ~50 m, 12 sn'de ~190 m. Hedefin uçuş profili (daire mi, düz hat mı) netleşince IMM (sabit hız + dönüş modeli) düşünülebilir.
- **Ölçüm gürültüsü bağımsız (i.i.d.) varsayılıyor**; gerçek GNSS hataları zamanla ilişkili olabilir.
- **Bizim telemetri ekstrapole edilmiyor**: son paketin konumu kullanılır. 15 m/s ve 0,3 sn eskilikte ~5 m hata.
- **İrtifa referansı:** hedef ve bizim irtifa aynı datumdan (MSL ya da elipsoid) gelmezse dikey ofset oluşur.
- Sunucu paketindeki **skaler hız** kullanılmıyor (yön bilgisi yok); doğrusal olmayan bir ölçüm olarak eklenebilir.
- `tracks` henüz kestirime katılmıyor; görüntü tabanlı kestirim sonraki iş.
- Simülasyon sonuçları gerçek veriyle doğrulanmadı.
