# Durum Kestirimi (IMM Kalman + GNSS füzyonu)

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

Her döngüde eldeki yeni verilerle çağrılır. Çıktı zamanı, verilen girdilerin en yenisidir; hedef ölçümü o döngüde gelmediyse filtre modelleri ileri taşır (kayıp anında da kestirim verir).
**Şartname gereği** görsel takip başladıktan sonra hedef konumu için GNSS'e güvenilmemelidir: bu karar görev akışındadır; o fazda `target_gnss` verilmemelidir.

## Dosyalar
| Dosya | Görev |
|---|---|
| `geo.py` | WGS-84 jeodezik ↔ ECEF ↔ yerel NED dönüşümü (`LocalFrame`) |
| `motion_models.py` | Hareket modelleri: sakin/manevralı düz uçuş ve sabit hızla dönüş (F ve Q matrisleri) |
| `imm.py` | IMM'in matematiksel çekirdeği: karıştırma, öngörü, düzeltme, birleştirme (saf fonksiyonlar) |
| `gnss_fusion.py` | `TargetGnssFilter`: kapılı IMM filtresi, yerel NED metre cinsinden |
| `estimator.py` | `StateEstimator`: filtreyi mesaj sözleşmesine (`TargetState`) bağlar |
| `gnss_sim.py`, `trajectories.py` | Bozuk GNSS simülatörü (gürültü, sıçrama, kayıp, gecikme) ve gerçek yörüngeler (düz, daire, hipodrom) |
| `evaluate.py`, `plotting.py` | Senaryo doğrulaması: tablo ve grafik |
| `replay.py` | **Gerçek** GNSS kaydını filtreden geçirir, tutarlılık (NIS) raporu ve ayar önerisi üretir |

## Nasıl çalışıyor (kodu anlatmak için)

**1. Metre, derece değil.** GNSS (enlem, boylam, irtifa) önce sabit bir noktaya oturan yerel NED çerçevesine metre olarak çevrilir. Bir derece boylam enleme göre değişen uzunluktadır; bu, Kalman'ın doğrusal varsayımını bozar. (Sprint planındaki `[lat, lon, alt, ...]` durum vektörünün yerine bilinçli bir tercih.)

**2. Durum ve ölçüm.** `x = [pn, pe, pd, vn, ve, vd]` (konum m, hız m/s). Ölçüm yalnızca konum: `z = H x + gürültü`, `H = [I 0]`, `R = diag(σh², σh², σv²)`.

**3. Hareket: tek model yetmez → IMM.** Hedef bazen düz gider, bazen döner. Tek bir hareket modeli ya düz hatta gürültüyü yeterince süzemez ya da dönüşte geride kalır. Bu yüzden dört model birlikte çalışır, her birinin kendi Kalman filtresi vardır:

| Model | Fikir |
|---|---|
| `quiet` | sabit hız, küçük ivme belirsizliği (σa = 0,5 m/s²): düz uçuşta düzgün kestirim |
| `maneuver` | sabit hız, geniş belirsizlik (σa = 8 m/s²): ani/sert manevrada filtre geride kalmasın |
| `turn+0.15`, `turn-0.15` | yatayda sabit hız büyüklüğüyle sağa/sola 0,15 rad/s dönüş (yarıçap ≈ 130 m @ 20 m/s) |

Her adımda IMM (1) modellerin durumlarını geçiş olasılıklarıyla **karıştırır**, (2) her modeli kendi `F` ve `Q`'suyla **ilerletir**, (3) ölçümle **günceller**; modelin ölçümü ne kadar iyi açıkladığı (olabilirlik) o modelin **olasılığını** artırır/azaltır, (4) modelleri olasılıkla **birleştirip** tek kestirim verir. Hangi modelin baskın olduğu grafikte görülür (`--plot`, alt panel): düz hatta `quiet`, dönüşte `turn±`.
Model geçiş hızını `model_dwell_time_s` (hedef bir modelde ortalama bu kadar kalır) belirler; kapalı biçimli sürekli zamanlı Markov zinciri kullanılır, yani düzensiz `dt` doğru işlenir.

**4. Kapı (aykırı ölçüm reddi).** Her ölçüm için, modellerin birleşik öngörüsünden sapma `d² = yᵀ S⁻¹ y` hesaplanır (`y = z - H x⁻`, `S = H P⁻ Hᵀ + R`). Ölçüm doğruysa `d²` ki-kare(3) dağılır. `d²`, `gate_probability` (varsayılan %99,9) kantilini aşarsa ölçüm sıçrama sayılır, kullanılmaz; filtre yalnızca öngörüyle ilerler.

**5. Kalıcı ofset.** Art arda `max_consecutive_rejections` ölçüm reddedilirse ofsetin kalıcı olduğu varsayılır: konum yeni ölçüme çekilir, hız korunur ama belirsizliği açılır. GNSS ile kalıcı sahte ofset ile gerçek hareket ayırt edilemez; bunu görüntü tabanlı takip çözmelidir. (Kalıcı bir ofset hem girerken hem biterken birer yeniden başlatma tetikler.)

**6. Veri kaybı.** `estimate(t)` modelleri ileri taşır, kovaryans büyür. Son kabul edilen ölçümden `max_prediction_age_s` fazla geçtiyse kestirim `None` döner (eski veriyle güdüm yapılmaz). `estimate` filtre durumunu değiştirmez.

**7. Göreli vektör.** Filtre sabit çerçevede (hedefin hareketi yer eksenine göredir) çalışır; çıktıda hedef konumu, **bizim uçağın bulunduğu noktadaki** yerel NED'e çevrilir.

Kalman denklemleri `imm.py`'de saf NumPy ile yazıldı (çalışma zamanında `filterpy` gerekmez; eski bir paket, kurulum riski var). Doğruluk için `filterpy`'nin `KalmanFilter` ve `IMMEstimator`'ıyla adım adım (1e-6 toleransla) karşılaştıran testler var (`tests/test_imm.py`); dönüş modelinin `OrbitTrajectory`'yi birebir yeniden ürettiği de test edilir.

## Ayarlar (`common/config.py` → `StateEstConfig`)
| Alan | Varsayılan | Anlamı |
|---|---|---|
| `quiet_accel_mps2` | 0.5 | Sakin model: yatay ivme belirsizliği σa [m/s²] |
| `maneuver_accel_mps2` | 8.0 | Manevra modeli σa [m/s²]; 0 = model yok |
| `turn_rates_rps` | (0.15,) | Her değer için +ω ve -ω dönüş modeli [rad/s]; () = dönüş modeli yok |
| `turn_accel_mps2` | 1.0 | Dönüş modellerinin σa'sı [m/s²] |
| `model_dwell_time_s` | 12.0 | Hedef bir modelde ortalama bu kadar kalır [s] |
| `process_noise_vertical_accel_mps2` | 0.5 | Dikey ivme belirsizliği [m/s²] |
| `measurement_noise_pos_m` / `_alt_m` | 5.0 / 8.0 | GNSS yatay / irtifa gürültüsü σ [m] |
| `initial_velocity_sigma_mps` | 15.0 | İlk ölçümde hız belirsizliği [m/s] |
| `gate_probability` | 0.999 | Kapı güven düzeyi |
| `max_consecutive_rejections` | 3 | Bu kadar art arda ret → filtre yeni konuma çekilir |
| `max_prediction_age_s` | 10.0 | Son kabul edilen ölçümden sonra kestirimin geçerli kalma süresi |
| `max_own_telemetry_age_s` | 1.5 | Bizim telemetri bundan eskiyse göreli konum üretilmez |

Saf tek modele (eski davranış) dönmek için: `maneuver_accel_mps2 = 0`, `turn_rates_rps = []`, `quiet_accel_mps2 = 3.0`.
**Varsayılanlar simülasyonda ayarlandı.** Gerçek GNSS bozukluğu ve hedefin gerçek uçuş profili görülünce yeniden ayarlanmalı (aşağıda `replay`).

## Doğrulama sonuçları
`python -m state_est.evaluate` (sabit tohumlar, tekrarlanabilir; `--plot runs/` ile grafik; `--single-model` ile tek modelli karşılaştırma). Bozuk GNSS simülatörü, 1 Hz örnekleme.

**IMM (varsayılan):**
```
senaryo            örnek kayıp  sıçrama yanlış ret  RMSE ham RMSE filtre iyileşme   coast    hold  yok
------------------------------------------------------------------------------------------------------
orbit_noise          201     0      0/0          0     10.7m        5.6m     47%      0m      0m    0
orbit_jumps          201     0    12/12          0     47.6m        7.3m     85%      0m      0m    0
orbit_dropouts       201    41      0/0          0     10.5m        6.4m     39%     81m    241m    4
orbit_all_faults     201    32    14/14          0     60.6m       11.6m     81%     93m    230m    2
line_all_faults      201    15      3/3          0     34.2m        6.1m     82%     14m    111m    0
race_all_faults      301     9      4/4          0     26.3m        6.2m     76%     21m     46m    0
orbit_aggressive     201     0      0/0          0     10.2m        7.7m     24%      0m      0m    0
sıçrama: reddedilen/enjekte. RMSE: 3B konum hatası. Kayıpta en büyük hata:
coast = filtre tahmini, hold = son ölçümü sabit tutma.
yok = kestirim verilemeyen adım sayısı.
```

**Tek sabit-hız modeli (σa = 3), aynı senaryolar:**
```
senaryo            örnek kayıp  sıçrama yanlış ret  RMSE ham RMSE filtre iyileşme   coast    hold  yok
------------------------------------------------------------------------------------------------------
orbit_noise          201     0      0/0          1     10.7m        6.6m     39%      0m      0m    0
orbit_jumps          201     0    12/12          0     47.6m        8.4m     82%      0m      0m    0
orbit_dropouts       201    41      0/0          0     10.5m        7.3m     30%    177m    241m    4
orbit_all_faults     201    32    14/14          0     60.6m       13.2m     78%    197m    230m    2
line_all_faults      201    15      3/3          0     34.2m        6.8m     80%     20m    111m    0
race_all_faults      301     9      4/4          0     26.3m        6.9m     74%     36m     46m    0
orbit_aggressive     201     0      0/0         43     10.2m       25.9m   -155%      0m      0m    0
```

- **Sert manevra (`orbit_aggressive`, merkezcil ivme ~10 m/s²):** tek model ölçümleri "aykırı" sayıp **kilitlenir** (43 yanlış ret, hata ham veriden de kötü: 25,9 m); IMM'de 0 yanlış ret, 7,7 m. Bu, IMM'in asıl gerekçesidir: hedefin manevra şiddeti önceden bilinmiyor.
- Bütün sıçramalar (33/33) iki filtrede de kapıya takıldı; sıçramalı senaryolarda hata ham veriye göre %76-85 düşüyor.
- IMM her senaryoda tek modelden iyi: RMSE %10-15 düşük, kayıpta coast hatası belirgin düşük (177→81 m, 197→93 m).

**Dönüş çıkışındaki zayıflık (dürüst sonuç).** Hipodromda 8 sn'lik veri kaybının başlangıcı tur boyunca taranınca (25 başlangıç × 5 tohum), kayıpta en büyük konum hatası:

| | ortalama | medyan | p90 | en kötü |
|---|---|---|---|---|
| IMM | 46 m | 34 m | 77 m | 138 m |
| Tek model | 66 m | 41 m | 139 m | 149 m |

IMM ortalamada %30, p90'da %44 daha iyi ve başlangıçların %72'sinde önde. Ama kayıp tam **bir dönüşün bitişinde** başlarsa IMM kötüleşebilir (en kötü örnekler 56-80 m, tek model 18-41 m; 25 başlangıcın 7'sinde IMM geride kalıyor): dönüş bitince birkaç saniye boyunca "hâlâ dönüyor" hipotezi 5 m'lik ölçüm gürültüsüyle ayırt edilemez. Bu yapısal bir belirsizliktir, ayarla ortadan kalkmaz.

**Ayara duyarlılık düşük.** `model_dwell_time_s` (6/12/20) × `turn_accel_mps2` (1/2,5) × dönüş hızı (0,12/0,15/0,20) için 18 kombinasyonda: RMSE düz 6,0-6,5 m, daire 6,4-7,2 m, hipodrom 6,3-6,7 m, sert dairede 8,1-8,3 m; kayıp taraması ortalaması 39-50 m. Yani ince ayar gerekmiyor; varsayılan `12 sn` yanlış ret sayısını azaltan makul bir değerdir.

## Gerçek veriyle ayar: `replay`
Gerçek yarışmada hedefin gerçek konumu bilinmez, yalnızca bozuk GNSS vardır. `replay`, kayıtlı GNSS'i (CSV: `timestamp,lat_deg,lon_deg,alt_m[,speed_mps]`) filtreden geçirir ve gerçek değer gerektirmeyen bir tutarlılık testi yapar: **NIS** (normalize edilmiş innovation karesi). Filtre doğru ayarlıysa kabul edilen ölçümlerin ortalama `d²`'si ≈ 3'tür.

```bash
python -m state_est.replay --simulate ornek.csv    # biçimi görmek için sahte kayıt üret
python -m state_est.replay kayit.csv               # analiz et (--config ayar.toml)
```

Doğru ayarlı (NIS 2,49) ve gürültüyü 2 m varsayan (NIS 6,86) filtrenin aynı kayıttaki raporu:
```
NIS (beklenen ≈ 3): ortalama 2.49, kabul aralığı 1.50-3.29
tutarlı: gürültü varsayımları veriyle uyumlu
---
NIS (beklenen ≈ 3): ortalama 6.86, kabul aralığı 1.50-3.33
TUTARSIZ: filtre gerekenden fazla güveniyor (ölçüm gürültüsü ya da manevra küçük varsayılmış)
öneri: measurement_noise_pos_m ≈ 4.5 (şimdi 2.0), measurement_noise_alt_m ≈ 7.2 (şimdi 3.2)   # gerçek: 5 / 8
```
Öneri, basit bir formülle değil, NIS'i 3'e getiren gürültü ölçeğini **kaydı tekrar oynatarak** (ikili arama) bulur; çünkü `S` içinde gürültüden bağımsız (süreç gürültüsü) terimler de vardır. Rapor ayrıca model kullanım oranlarını (hedef ne kadar döndü), ret/yeniden başlatma sayısını ve veri boşluklarını verir. Geçersiz satırlar (imkânsız enlem, sayı olmayan alan) çökertmez, sayılır.
Kabul aralığı: alt sınır `0,5 × 3` (filtre bilerek biraz temkinli; doğru ayarlıda NIS ≈ 2,4-2,6), üst sınır NIS ortalamasının ki-kare %97,5 kantili.

## Bilinen sınırlar ve sonraki işler
- **Dönüş çıkışında IMM kayıpta kötüleşebilir** (yukarıda). Dönüş modelinin hızı (0,15 rad/s) hedefin gerçek profiline bağlı: çok farklıysa (ör. 0,4 rad/s) faydası azalır; `turn_rates_rps` birden çok değer alabilir.
- **Ölçüm gürültüsü bağımsız (i.i.d.) varsayılıyor**; gerçek GNSS hataları zamanla ilişkili olabilir.
- **Bizim telemetri ekstrapole edilmiyor**: son paketin konumu kullanılır. 15 m/s ve 0,3 sn eskilikte ~5 m hata.
- **İrtifa referansı:** hedef ve bizim irtifa aynı datumdan (MSL ya da elipsoid) gelmezse dikey ofset oluşur.
- Sunucu paketindeki **skaler hız** kullanılmıyor (yön bilgisi yok); doğrusal olmayan bir ölçüm olarak eklenebilir.
- `tracks` henüz kestirime katılmıyor; görüntü tabanlı kestirim sonraki iş.
- **Simülasyon sonuçları gerçek veriyle doğrulanmadı**; gerçek kayıt gelince `replay` ile ayarlanmalı.
