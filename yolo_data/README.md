# YOLO Tespit ve Veri Seti

> **Sahibi:** _(isim yazılacak)_

Kare üzerinde hedef (X-UAV Talon EPO) tespiti ve eğitim veri seti hazırlığı.

## Girdi / çıktı
| | |
|---|---|
| Girdi | Kamera karesi (`numpy.ndarray`, BGR, HxWx3) |
| Çıktı | `list[Detection]` (bkz. `common/messages.py`), güvene göre azalan sırada |

```python
from common.config import load_config
from yolo_data.detector import Detector

detector = Detector(load_config().detection)  # model dosyası yoksa FileNotFoundError
detector.warmup()  # ilk çağrının gecikmesini baştan al
detections = detector.detect(frame, timestamp)
```
Kutular piksel cinsindendir ve kare sınırına kırpılır; tamamen dışarıda kalan kutu atılır. Kare `HxWx3 uint8` değilse `ValueError` verir.

## Dosyalar
| Dosya | Görev |
|---|---|
| `detector.py` | Çalışma zamanı tespiti: `Detector` (Ultralytics'i sarar, `Detection` döndürür) |
| `train.py` | Eğitim: veri setini önce doğrular, eğitir, `best.pt` + `best.json` yazar |
| `evaluation.py` | Değerlendirme: hedef boyutuna göre recall, yanlış alarm, gecikme, bozulma taraması |
| `prepare.py` | Komut satırı: video → kare (`extract`), etiket doğrulama (`check`), sızıntısız bölme ve `data.yaml` (`split`) |
| `frames.py` | Videodan kare çıkarma (bulanık ve tekrar eden kareleri eler) |
| `dataset.py` | YOLO etiket ayrıştırma/doğrulama, veri seti istatistiği, sızıntısız bölme, `data.yaml` |
| `augment.py`, `augment_ops.py` | Train bölmesine augmentation: analog video bozulmaları, küçült-yapıştır (uzak hedef), önizleme |
| `images.py` | Türkçe karakterli yollarda güvenli görüntü okuma/yazma (OpenCV'nin `imread`/`imwrite`'ı `Masaüstü` gibi yollarda sessizce başarısız olabilir) |

## Veri seti iş akışı

Hedefler (sprint planı): tek sınıf `talon`, **800+ etiketli görsel**, bölme %70/%20/%10, eğitim sonrası augmentation ile 2000+.

**1. Toplama.** Videolar ve fotoğraflar (YouTube, rcgroups, helifreak vb.). Kaynağın adresini ve kullanım iznini kaydedin; teslim paketine görsel girmez, yalnızca eğitilmiş model girer. Çeşitliliği bilerek sağlayın:

| Boyut | Kapsanacak durumlar |
|---|---|
| Arka plan | mavi gökyüzü, bulutlu, gün batımı |
| Mesafe | yakın, orta, **uzak** (uzak/küçük hedef en zor durum; kilit için hedef kare genişliğinin %5-6'sını aşmalı, bu yüzden küçük hedefler eğitimde bol olmalı) |
| Açı | alttan, yandan, önden |
| Görüntü | analog parazit, kopma, düşük kalite (augmentation ayrıca ekler ama gerçek örnek daha değerli) |

**2. Kare çıkarma.** Her 30 karede bir kare (hedef ≥300 kare bu kaynaktan):
```bash
python -m yolo_data.prepare extract klip1.mp4 klip2.mp4 --out yolo_data/data/raw --every 30
```
Dosya adı `klip1_000120.jpg` biçiminde olur: **aynı videonun kareleri bölme aşamasında birlikte tutulur** (aksi halde ardışık benzer kareler hem eğitime hem doğrulamaya girer ve mAP olduğundan yüksek çıkar). Fotoğraflar için ad serbest; her fotoğraf tek başına sayılır. Bulanıklık eşiği analog görüntüde gürültü yüzünden yanıltıcı olabilir: atlanan kare sayısı çoksa `--min-sharpness 0` deneyin.

**3. Etiketleme.** LabelImg, bilinen bir sorun yüzünden **Python 3.9'lu ayrı bir ortamda** kurulmalı (3.10+ sürümlerinde kutu çizerken çöktüğü bildiriliyor; 3.9'da kurulum ve pencere oluşturma bu makinede doğrulandı):
```bash
py -3.9 -m venv .venv-labelimg
.venv-labelimg\Scripts\activate
pip install labelImg
labelImg yolo_data\data\raw
```
Ayarlar: sol menüde biçimi **YOLO** yapın (PascalVOC değil), View → *Auto Save mode*, ilk kutuda sınıf adını `talon` yazın (sınıf 0 olmalı). Kısayollar: `W` kutu çiz, `D` sonraki, `A` önceki. Kutu hedefin gövdesini tam sarsın; uzaktaki küçük hedefleri de etiketleyin. LabelImg görüntülerin yanına `.txt` ve bir `classes.txt` yazar. Hedefin **görünmediği** kareler (boş gökyüzü, bulut) negatif örnektir: etiketlemeyin, 5. adımdaki seçenekle negatif say.

**4. Doğrulama.** Etiket hatalarını, yetim/eksik dosyaları, sınıf sırasını ve kutu boyutu dağılımını raporlar (kutuların kaçı şartnamedeki %5 eşiğinden dar):
```bash
python -m yolo_data.prepare check --images yolo_data/data/raw
```

**5. Bölme.** Sızıntısız train/val/test ve `data.yaml` (etiketlerde sorun varsa çalışmaz):
```bash
python -m yolo_data.prepare split --images yolo_data/data/raw --out yolo_data/data/dataset --unlabeled-as-negative
```
`--unlabeled-as-negative` yalnızca hedefsiz kareleri etiketlemeden bıraktığınızda kullanın; aksi halde etiketlemeyi unuttuğunuz kareler sessizce negatife dönerdi (bu yüzden varsayılan kapalı). Bölme birden çok grup gerektirir: çok az video/görsel varsa val boş kalır ve araç hata verir.

**6. Augmentation (yalnız train bölmesine).** Önce önizlemeye bakın, sonra üretin:
```bash
python -m yolo_data.augment --dataset yolo_data/data/dataset --preview onizleme.jpg   # orijinal | augmentation, kutular yeşil
python -m yolo_data.augment --dataset yolo_data/data/dataset --target 2000            # veri seti toplamı 2000 olana kadar
python -m yolo_data.augment --dataset yolo_data/data/dataset --target 2000 --clean    # önceki üretimi silip yeniden
```
- Yalnızca **train**'e yeni görüntü eklenir (`<ad>_aug01.jpg`); val/test dokunulmaz, yoksa değerlendirme sahte olur. Üretilen klasör yeniden bölünmemeli.
- Analog FPV bozulmaları (Ultralytics'in kendi augmentation'ında yok): kar gürültüsü, satır çizgileri, satır kayması, renk taşması, sinyal kopması bantları, JPEG artefaktı; ayrıca bulanıklık, parlaklık/kontrast, yatay çevirme.
- **Küçült-yapıştır**: hedef küçültülüp karenin başka yerine konur (uzak hedef taklidi), eski yeri silinir; kutu içeriği takip eder (testle doğrulanır). Bütün sahneyi küçültmek yerine bunu seçtik: o "resim içinde resim" görünümü ve keskin bir sınır bırakıp detektöre yapay ipucu verir. Sınır: kırpma çevresinde çok hafif bir iz ve eski yerde silik bir leke kalabilir (sonraki gürültü/bulanıklıkla maskelenir); yalnızca tek hedefli karelere uygulanır.
- Ultralytics eğitimde mozaik, ölçek, HSV, çevirme gibi kendi augmentation'ını zaten uygular; buradaki asıl değer analog bozulmalardır.

**7. Eğitim.** GPU'lu bir ortamda (Colab/Kaggle, bkz. [docs/egitim-colab.md](../docs/egitim-colab.md)):
```bash
python -m yolo_data.train --data yolo_data/data/dataset/data.yaml --model yolo11s.pt --epochs 100
```
- Eğitimden **önce** `data.yaml` ile train/val doğrulanır: etiket hatası, boş val, `nc` ile sınıf adı sayısı uyuşmazlığı hata verir ve eğitim başlamaz (bozuk etiketle saatlerce GPU yakmamak için).
- `--device auto`: GPU varsa `0`, yoksa CPU (uyarı verir). `--batch -1` otomatik batch seçer.
- Çıktı `runs/train/<ad>/weights/best.pt`; ayrıca `model/best.pt` ve yanında `model/best.json` (temel model, epoch, sınıflar, veri sayıları, metrikler, kütüphane sürümleri, git commit). Var olan `model/best.pt` ezilmez, `best.<zaman>.pt` olarak yedeklenir. Kopyalamayı `--no-export` kapatır.
- Model boyutu (n/s) ve `imgsz` (480/640) için aynı veriyle birkaç eğitim yapıp aşağıdaki değerlendirmeyle karşılaştırın; seçimi küçük hedef recall'u ve hız belirler, genel mAP değil.

**8. Değerlendirme.** Yarışmada mAP'ten çok şunlar önemli, araç bunları verir:
```bash
python -m yolo_data.evaluation --model model/best.pt --dataset yolo_data/data/dataset            # test bölmesi
python -m yolo_data.evaluation --model model/best.pt --dataset yolo_data/data/dataset --robustness
```
- precision / recall / F1 (IoU ≥ 0,5) ve **hedef boyutuna göre recall** (kutu genişliği / görüntü genişliği: `<%2`, `%2-5`, `%5-10`, `>%10`). Kilit için hedef kare genişliğinin en az %5'ini kaplamalı; tespit başarısı bu eşik civarında çökerse uzak hedef kaybedilir.
- **Hedefsiz görüntülerde yanlış alarm**: bulut, gökyüzü, kuş karesinde kutu çıkıyorsa yanlış kilit riski vardır.
- Kare başına **gecikme** (ortalama, p95) ve buna karşılık gelen FPS.
- `--robustness`: aynı kareleri kar, bulanıklık, satır gürültüsü, JPEG ve "analog karma" ile bozup yeniden ölçer. Temiz veride iyi, bozulmada çöken model analog görüntüde de çöker. Aynı `--seed` aynı bozulmayı üretir.

Not: test bölmesini model/eşik seçimi için kullanmayın; seçimi val'de yapın, test'e son kontrol için bir kez bakın. Test kümesi küçükse (800 görüntünün %10'u ≈ 80) recall'daki birkaç puanlık farklar gürültüdür.

Veri setleri `yolo_data/data/` altında durur ve Git'e girmez.

## Model seçimi ve hız (CPU)
Bu makinede (Intel, 8 çekirdek, **GPU yok**), 640x480 kare, ısınma sonrası medyan çıkarım süresi (hedefsiz kare; gerçek sahnede NMS biraz ekler):

| Model | imgsz | Süre | FPS |
|---|---|---|---|
| YOLO11n | 416 | 69 ms | 14,5 |
| YOLO11n | 480 | 78 ms | 12,8 |
| YOLO11n | 640 | 95 ms | 10,5 |
| YOLO11n | 960 | 224 ms | 4,5 |
| YOLO11s | 416 | 107 ms | 9,3 |
| YOLO11s | 480 | 142 ms | 7,0 |
| YOLO11s | 640 | 229 ms | 4,4 |
| YOLO11s | 960 | 440 ms | 2,3 |

Analog video ~25 FPS geliyor; CPU'da hiçbir seçenek her kareyi işleyemiyor. Sonuçlar:
- Mimari **yavaş dedektör + hızlı takipçi** olmalı (kilit dörtgeni şartname gereği her karede çizilmeli).
- Model boyutunu (n/s) ve `imgsz`'i **kendi veri setinizde mAP ve hızla birlikte** karşılaştırarak seçin; varsayılan `yolo11s.pt` yalnızca başlangıç.
- Yer istasyonu bilgisayarında NVIDIA GPU varsa hız sorunu büyük ölçüde kalkar. OpenVINO/ONNX dışa aktarma CPU'da denenecek bir hızlandırmadır (henüz denenmedi).
- Uzak hedefler çok küçük kalır (kaba hesap: hedef kare genişliğinin %5'ini ~16 m'de kaplar); büyük `imgsz` küçük hedefi iyileştirir ama hızı düşürür. Bu ödünleşim de ölçülmeli.

## Sıradaki işler
- Gerçek veriyle eğitim (GPU'lu ortamda) ve model/`imgsz` karşılaştırması; `best.pt` → `model/`
- Takipçiyle entegrasyon: yavaş dedektör ayrı iş parçacığında, hızlı takipçi her karede
- OpenVINO/ONNX dışa aktarma ile CPU hız denemesi
