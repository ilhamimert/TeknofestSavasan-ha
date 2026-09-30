# YKİ (Yer Kontrol İstasyonu) ve Entegrasyon

> **Sahibi:** _(isim yazılacak)_

Operatör arayüzü ve diğer modüllerin çıktılarını birleştiren katman. Şimdilik sahte veriyle çalışıyor.

## Girdi
`Track`, `TargetState`, `GuidanceCommand` (bkz. `common/messages.py`). Video/kamera karesi.

## Çıktı
Ekranda kare + izler + durum yazısı.

## Dosyalar
- `main.py`: OpenCV penceresi ve ana döngü. `q` veya `ESC` ile çıkılır.
- `integration.py`: **diğer modüllerin bağlanacağı yer.** `get_tracks`, `get_target_state`,
  `get_guidance_command` şu an sahte veri üretiyor; modüller hazır oldukça gövdeleri gerçek çağrılarla değişecek.
  `FrameSource` kare kaynağı: `yki.video_source` boşsa sentetik gökyüzü, doluysa video dosyası ya da kamera indeksi.
- `overlay.py`: kutu ve yazı çizimi (kareyi değiştirmez, kopya döndürür).

## Çalıştırma
```bash
python -m yki.main                             # sahte veriyle pencere
python -m yki.main --frames 30 --no-window     # pencere açmadan deneme
python -m yki.main --config config.local.toml  # video_source vb. için
pytest yki
```

## Kararlar
- Arayüz olarak OpenCV penceresi seçildi (Tkinter'dan hafif, kare çizmek için doğrudan). Gerekirse sonra değişir.
- `integration.py` fonksiyon imzaları diğer modül imzalarıyla aynı mantıkta; bkz. `docs/interfaces.md`.

## Yapılacaklar
_(sahibi tarafından doldurulacak)_

## Şartnameden notlar
- `recorder.py` değerlendirme videosunu yazar: kayıt karesine sadece kırmızı kilit dörtgeni ve sunucu saati çizilir,
  operatör ekranındaki izler/yazılar kayda girmez. Kayıt için `yki.record_dir` ayarını doldurun.
- H264 için imageio-ffmpeg (libx264) kullanılıyor; OpenCV'nin kendi yazıcısı H264 yazamıyor. Ayrıntı `docs/sartname-notlari.md`.
