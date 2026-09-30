# Ortam Kurulumu

Hedef ortam: **Python 3.11**. Sürümleri sabit `requirements.txt` ile herkes aynı ortamı kurar.

## Kurulum

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate            # Linux/macOS: python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m common.env_check
pytest
```

`env_check` sonundaki "SÜRÜM ÖZETİ" bloğunu ekip kanalına atın, sürümleri karşılaştırın.
İlk çalıştırmada `yolo11s.pt` internetten iner (repoya girmez, `.gitignore`'da). İndirme başarısız olursa
`env_check` çökmez, YOLO adımını "ATLANDI" diye raporlar; dosyayı elle proje köküne koyabilirsiniz.

## CPU ve CUDA (PyTorch)

`ultralytics` PyTorch'u kendisi çeker. Hangi sürümün geldiği makineye bağlı:

| Durum | Ne olur |
|---|---|
| Windows, `pip install` | PyPI'dan **CPU** derlemesi gelir (`torch 2.x.x+cpu`). GPU olsa bile kullanılmaz |
| Linux, `pip install` | PyPI'dan varsayılan olarak **CUDA** derlemesi gelir (büyük indirme, NVIDIA kütüphaneleriyle) |
| NVIDIA GPU + Windows | Önce torch'u CUDA'lı kurun: pytorch.org/get-started/locally adresindeki `pip install torch torchvision --index-url ...` komutunu çalıştırın, sonra `pip install -r requirements.txt` |

`requirements.txt` şu an **Windows + CPU** ortamından dondurulmuş sürümleri içerir (`torch==2.14.0`).
CUDA kullanan biri torch'u kendi kurar; sürüm numarası aynı kalırsa `requirements.txt` ile çakışmaz.
CUDA'nın çalıştığını `python -m common.env_check` çıktısındaki `cuda` satırından görün, sonra
`detection.device` ayarını `cuda:0` yapın (`common/config.py`, TOML ile).

Bu projenin ana geliştirme ortamı CPU. Hız gerektiren eğitim için GPU'lu makine/Colab kullanılabilir.

## Bilinen sorunlar

### `filterpy` kurulumu / NumPy sürümü
`filterpy 1.4.5` eski bir pakettir (2018). Yeni `setuptools`/NumPy ile kurulumda ya da import'ta hata verdiği
bildiriliyor. **Bu projenin ortamında hata oluşmadı**: pip 24.0, setuptools 84, NumPy 2.4.6 ile kuruldu;
`KalmanFilter`, `UnscentedKalmanFilter`, `ExtendedKalmanFilter`, `IMMEstimator` çalıştı. Bu yüzden NumPy'ı
ayrıca sabitlemedik (zaten `requirements.txt` tüm sürümleri kilitliyor).

Sizde hata çıkarsa sırayla deneyin:
1. `pip install --upgrade pip setuptools wheel`, sonra tekrar `pip install -r requirements.txt`
2. `pip install --no-build-isolation filterpy==1.4.5`
3. `pip install "numpy<2"` (NumPy 2 ile eski API'lerin kalkması sorunsa). Bu durumda `requirements.txt`'teki
   `numpy` satırını da değiştirip ekibe haber verin, çünkü `opencv-python` ve `torch` sürümleri etkilenebilir.

Hatanın metnini ve çözümü buraya ekleyin.

### Türkçe karakterli yol
Proje klasörü veya kullanıcı adı `ş, ı, ö` gibi karakter içeriyorsa (`D:\Masaüstü\...`) bazı araçlar yolu
bozuk gösterebilir. Testlerimizde kurulum ve testler çalıştı, ama terminal çıktısı bozuk görünebilir.
Konsolda `PYTHONIOENCODING=utf-8` ayarlamak işe yarar. Sorun çıkarsa projeyi ASCII bir yola taşıyın.

### `.venv` taşınamaz
Sanal ortam klasörü kopyalanınca çalışmaz; her makinede yeniden kurun.

### H264 kaydı ve OpenCV
`pip install opencv-python` ile gelen OpenCV çoğu zaman H264 (`avc1`) yazamaz (Windows'ta `openh264` DLL'i eksik olur),
`yki/recorder.py` bu durumda `mp4v`'ye düşüp uyarı verir. Şartname H264 mp4 istiyor; çözüm yolları `docs/sartname-notlari.md`'de.

### `pymavlink`
Drone kumandası CRSF/ELRS üzerinden; MAVLink kullanılacağı kesin değil. Haberleşme dokümanı gelene kadar pakette kalıyor.

## Doğrulama kaydı

Bu kurulum, temiz ikinci bir venv'de `pip install -r requirements.txt` ile sıfırdan denendi:
`pip check` temiz, `pytest` geçti, `env_check` tüm paketleri ve çıkarımı doğruladı
(Windows 11, Python 3.11.9, CPU).
