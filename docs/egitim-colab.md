# GPU'da eğitim (Colab / Kaggle)

Bu makinede GPU yok; yolo11s'in tek kare çıkarımı bile 640'ta 4,4 FPS ([ölçümler](../yolo_data/README.md#model-seçimi-ve-hız-cpu)), eğitim CPU'da pratik değil. Eğitim ücretsiz bir bulut GPU'sunda yapılır, çıkan `best.pt` bu makineye getirilir. Yarışmada model yine yer istasyonu bilgisayarında çalışır.

## Hazırlık (bu makinede)

1. Veri setini hazırlayın: `extract` → etiketleme → `check` → `split` → `augment` ([yolo_data/README.md](../yolo_data/README.md)). Augmentation'ı burada yapıp sonra paketleyin.
2. Veri setini tek dosyaya sıkıştırın. `data.yaml` göreli yol içerir, bu yüzden klasör başka makineye taşınınca çalışır:
   ```bash
   python -c "import shutil; shutil.make_archive('dataset', 'zip', 'yolo_data/data/dataset')"
   ```
   (PowerShell 5.1'in `Compress-Archive`'ı yol ayracı olarak `\` yazabilir; Linux'ta sorun çıkarır. Python'la üretilen zip güvenlidir.)
3. `dataset.zip`'i Google Drive'a yükleyin (ya da Kaggle'da özel bir Dataset olarak).

## Google Colab

Çalışma zamanı türünü **GPU (T4)** yapın (Çalışma zamanı → Çalışma zamanı türünü değiştir). Ücretsiz katmanda GPU kullanım limitlidir ve oturum kopabilir; bu yüzden çıktıyı Drive'a yazdırıyoruz.

```python
# 1) Drive'ı bağla, GPU'yu doğrula
import torch
from google.colab import drive

drive.mount("/content/drive")
print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
```

```python
# 2) Kodu al. Depo özel: GitHub'da yalnızca bu depoyu okuyabilen, süreli bir "fine-grained" token
#    üretip Colab'ın Secrets panelinde GITHUB_TOKEN adıyla saklayın. Hücreye yapıştırmayın.
from google.colab import userdata
token = userdata.get("GITHUB_TOKEN")
!git clone -q https://{token}@github.com/ilhamimert/TeknofestSavasan-ha.git /content/repo
%cd /content/repo
!pip install -q ultralytics
```

Token kullanmak istemezseniz `common/` ve `yolo_data/` klasörlerini zipleyip Drive'dan açabilirsiniz; her kod değişikliğinde yeniden yüklemek gerekir.

```python
# 3) Veri setini aç
!mkdir -p /content/dataset && unzip -q /content/drive/MyDrive/savasan/dataset.zip -d /content/dataset
```

```python
# 4) Eğit. Çıktılar Drive'a gider; oturum kopsa da last.pt/best.pt kaybolmaz.
!python -m yolo_data.train \
    --data /content/dataset/data.yaml \
    --model yolo11s.pt --epochs 100 --imgsz 640 --batch -1 --workers 2 \
    --project /content/drive/MyDrive/savasan/runs \
    --export-dir /content/drive/MyDrive/savasan/model
```

Betik eğitimden önce veri setini doğrular; etiket hatası varsa GPU süresi harcamadan durur. Bitince `best.pt` ve `best.json` Drive'daki `savasan/model/` klasöründedir.

Oturum eğitim ortasında koparsa Ultralytics'in kendi komutuyla devam edilir (`--project` Drive olduğu için `last.pt` durur):
```python
!yolo train resume model=/content/drive/MyDrive/savasan/runs/talon/weights/last.pt
```
Bu yolla biten eğitimde `best.pt`'yi `model/`'e kendiniz kopyalayın; `best.json` yazılmaz.

## Kaggle

- Hesabı telefonla doğrulayın, Notebook ayarlarında **Internet: On** ve **Accelerator: GPU** seçin (haftalık GPU kotası vardır, değerini Kaggle belirler).
- `dataset.zip`'i özel bir Dataset olarak yükleyin; `/kaggle/input/<ad>/` altında görünür.
- Kod için yukarıdaki `git clone`'u kullanın (token'ı Kaggle'ın *Add-ons → Secrets* bölümünde saklayın), sonra aynı `pip install` ve `python -m yolo_data.train` komutları çalışır; `--project /kaggle/working/runs --export-dir /kaggle/working/model` verin. Çıktıyı not defterinin *Output* sekmesinden indirirsiniz.
- Tek GPU yeterlidir. Çoklu GPU (`--device 0,1`) denenmedi; Ultralytics bu modda metrik döndürmeyebilir, betik o zaman `best.json`'a boş metrik yazıp devam eder.

## Sonucu bu makineye alma

1. `best.pt` ve `best.json`'u indirip **`model/`** klasörüne koyun (`model/best.pt`). `*.pt` dosyaları Git'e girmez: **Drive'daki kopyayı silmeyin**, modelin tek yedeği odur.
2. Bu makinede doğrulayın (CPU, gerçek hız dahil):
   ```bash
   python -m yolo_data.evaluation --model model/best.pt --dataset yolo_data/data/dataset --robustness
   ```
3. Model boyutu/`imgsz` seçimi için farklı ayarlarla birkaç eğitim yapıp aynı raporu karşılaştırın (n ve s, 480 ve 640). Karar ölçütü: uzak (küçük) hedef recall'u, hedefsiz karelerde yanlış alarm ve CPU'daki FPS. Genel mAP tek başına yanıltır.

## Tuzaklar

- **Etiket sızıntısı:** Bölme video bazında yapılır. Sonradan elle görüntü taşımayın; `augment` çıktısını yeniden `split`'e sokmayın.
- **Test bölmesi:** Model/eşik seçimini val üzerinde yapın; test'e en sonda bir kez bakın.
- **Sürüm farkı:** `best.json` eğitimde kullanılan `ultralytics` ve `torch` sürümlerini kaydeder. Yarışma ortamında farklı sürümle çıkarım alıyorsanız sonuçları yeniden ölçün.
- **Hız:** Colab GPU'sunda eğitimin hızı yer istasyonunun çıkarım hızı hakkında bilgi vermez; çıkarım hızı her zaman yarışmada kullanılacak bilgisayarda ölçülmelidir.
