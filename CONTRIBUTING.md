# Katkı Rehberi

## Kim nereye yazar?

| Klasör | Yazma yetkisi | Not |
|---|---|---|
| `yki/` | Kişi 1 | Diğerleri yalnızca `yki/integration.py` arayüzüne dokunmadan kullanır |
| `yolo_data/` | Kişi 2 | |
| `tracking/` | Kişi 3 | |
| `state_est/` | Kişi 4 | |
| `guidance/` | Kişi 5 | |
| `common/`, `docs/` | Herkes | `common/messages.py` ve `config.py` **ekip sözleşmesidir**: alan adı/birim değişikliği tüm ekibe haber verilerek, `docs/interfaces.md` ile birlikte yapılır |

Başkasının klasörüne değişiklik gerekiyorsa doğrudan düzenlemek yerine sahibine PR/issue aç.

## Branch

`modül/özellik` biçimi, küçük harf, tire ile: `guidance/pid-tuning`, `state_est/kalman-cv`.
`main`'e doğrudan push yapılmaz.

## Commit mesajı

```
<tür>(<modül>): <kısa açıklama>

<isteğe bağlı gövde: neden?>
```

Türler: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`, `ci`.
Örnek: `feat(tracking): ByteTrack baseline eklendi`

## Pull Request

1. `main`'den güncel branch aç, küçük ve tek amaçlı tut.
2. `ruff check .`, `ruff format --check .`, `mypy` ve `pytest --cov` yerelde temiz geçmeli; yeni işlev için test ekle.
3. Kişisel dosyalar (`.pt`, `.onnx`, veri setleri, `.env`) commit'e girmemeli (`.gitignore` engeller).
4. PR açıklamasında: ne değişti, nasıl test edildi. `common/` değişiyorsa herkesi etiketle.
5. En az 1 onay sonrası **squash merge**.

## Kod stili

- Python 3.11, tip ipuçları, mesajlar için `common/messages.py` tipleri.
- Mesaj nesneleri değişmezdir (`frozen`); değiştirmek için `dataclasses.replace` kullan.
- Birimleri isimde veya docstring'de yaz (`_m`, `_mps`, `_rad`, `_px`).
