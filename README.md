# Hücre çekirdeklerinden görüntü sekansını belirleme

Görüntü İşleme final projesi. Fluo-N2DH-GOWT1 karelerindeki çekirdekleri iki yöntemle ayırıyorum: vizedeki klasik yöntem (A) ve sıfırdan eğittiğim U-Net (B). Her çekirdekten 24 öznitelik çıkarıp çekirdeğin ve karenin Sekans 01'den mi 02'den mi geldiğini en yakın merkez kuralıyla tahmin ediyorum.

Vize projesi: [gowt1-hucre-sayimi](https://github.com/EmircanDemirTR/gowt1-hucre-sayimi)

## Çalıştırma

1. [CTC eğitim arşivini](https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip) aç ve `Fluo-N2DH-GOWT1/` klasörünü defterlerle aynı dizine yerleştir.
2. Python 3.14 sanal ortamında `python -m pip install -r requirements.txt` çalıştır. Ekran kartı yoksa ilk satırdaki CUDA dizini gerekmez.
3. Defterleri temiz bir oturumda şu sırayla çalıştır.

| Sıra | Defter | Ürettiği dosyalar |
|---|---|---|
| 1 | `UNet_Starter.ipynb` | `best_model.pth`, `training.csv`, `final/11032/` |
| 2 | `main.ipynb` | `split.csv`, `cells.csv`, `frames.csv`, `selection.csv`, `predictions.csv`, `config.json`, `lock.json` |
| 3 | ayarlar, tahminler ve `lock.json` için commit | |
| 4 | `test_evaluation.ipynb` | `segmentation.csv` ve `metrics.csv` test satırları, kontrol ve bonus tabloları |

Eğitilmiş ağırlıklar ve eğitim ayarları depoda. Eğitimi yinelemeden doğrudan `main.ipynb` ile başlanabilir.

Defteri komut satırından çalıştırmak için:

```
python -m nbconvert --to notebook --execute main.ipynb --output-dir outputs
```

`python -m unittest discover -s tests` birim testlerini çalıştırır.

Raporu yeniden üretmek için `outputs/` şekilleri gerekir. Defterlerden sonra:

```
python -m pip install -r rapor/requirements.txt
python rapor/teknik_rapor.py
```

Rapor Windows'taki Cambria yazı tipini kullanıyor.

## Seed ve donanım

Seed, öğrenci numaramın son beş hanesi + 2026: `09006 + 2026 = 11032`. Eğitim, karıştırma ve örnek seçimi bu değeri kullanıyor. Eğitimi Google Colab yerine kendi bilgisayarımda, `UNet_Starter.ipynb` defteriyle NVIDIA GeForce GTX 1650 (4 GB) üzerinde yaptım. Defterdeki Colab bölümleri duruyor. Seçilen epoch `config.json` içinde (`method_B.best_epoch`), süre `training.csv` dosyasının son satırında.

## Kod

| Dosya | İçerik |
|---|---|
| `dataset.py` | Envanter, zaman blokları, iz kesişimi, GT kapsam bölgesi |
| `classical.py` | A yönteminin ikili maskesi |
| `unet.py` | B yönteminin tahmin tarafı |
| `objects.py` | İki yöntemin ortak son işlemi ve kenar kuralı |
| `postprocess_search.py` | Son işlem ayarlarının doğrulamada karşılaştırılması |
| `seg_metrics.py`, `segmentation.py` | Piksel, sayım ve eşleştirme ölçütleri |
| `features.py` | 24 öznitelik, GLCM, D15 normalizasyonu |
| `selection.py`, `classify.py` | Öznitelik seçimi, D01–D16, ölçütler |
| `controls.py`, `visual_guess.py` | Üç kontrol incelemesi ve B1–B4 |
| `lock.py`, `plot_style.py` | Test kilidi, grafik biçimi |
| `rapor/` | `Rapor.pdf` üretimi. Tablolar CSV dosyalarından okunur. `kenar_pikseli.py` ve `oy_farki.py` metindeki iki ek ölçümü yazdırır |

## Sonuç dosyaları

- `split.csv` her karenin veri grubu, boyutu, yoğunluk aralığı, GT, ST ve TRA kapsamı, vizedeki kullanımı.
- `training.csv` epoch bazlı kayıp, Dice ve süre.
- `postprocess_trials.csv`, `glcm_trials.csv` son işlem ve GLCM ayar denemeleri.
- `segmentation.csv` kare bazlı ST, GT ve sayım ölçütleri, süre. `stage` son işlemden önce veya sonra. `segmentation_summary.csv` özet.
- `timing.csv` doğrulama karelerinde yöntem ve donanım başına ortalama süre.
- `cells.csv` çekirdek başına 24 öznitelik ve D15 dokusu (`norm_` önekli). `valid = 0` olan nesneler kenara değiyor ve sınıflandırmaya girmiyor.
- `frames.csv` kare başına 72 öznitelik.
- `selection.csv` sınıf istatistikleri, Fisher puanı, Cohen d, sıralama ve seçim durumu.
- `predictions.csv` doğrulama ve test tahminleri. D15 için uzaklıklar, D12 ve D16 için oy sayıları, ortalama uzaklıklar ve karar gerekçesi. `predicted = -1` karar yok demek.
- `metrics.csv` 32 deneyin doğrulama ve test ölçütleri.
- `control_*.csv`, `bonus_*.csv` kontrol incelemeleri ve isteğe bağlı deneyler.
- `figures/` sayısal grafikler.

CSV dosyalarında `sequence` sütununu metin olarak oku (`dtype={"sequence": str}`). `NA` tanımsız değer demek.

Ham görüntü, maske ve bunları içeren şekiller depoda yok. Defterler onları yereldeki `outputs/` klasörüne yazıyor. Depodaki defterlerin çıktıları temizlendi.

## Test kaydı

Ayarlar ve test tahminleri `d9cda20`, test ölçütleri `8bbe3c6` commit'inde. `lock.json` bu dosyaların, nesne etiketlerinin ve ilgili kodun SHA-256 özetlerini tutuyor. `test_evaluation.ipynb` özetleri ve kilidin commit'lendiğini doğrulamadan test referanslarını okumuyor.

### Yeniden üretim

- **Test sonuçları:** Depodaki dosyalar ve özel teslimdeki `outputs/objects_A.npz`, `outputs/objects_B.npz` ile doğrudan `test_evaluation.ipynb` çalıştırılır. Temiz bir klonda bütün CSV dosyaları ve grafikler aynı çıktı. Etiket dosyaları maske içerdiği için depoda yok.
- **Baştan koşu:** `main.ipynb` U-Net maskelerini piksel piksel aynı üretiyor. OpenCV'nin hızlandırılmış uzaklık dönüşümü ise her süreçte son basamakta farklı sonuç verebiliyor ve B'nin watershed çizgisi birkaç piksel kayıyor. Denemede 164 karenin 17'sinde 1–17 piksel yer değiştirdi. Nesne sayıları ve test tahminleri aynı kaldı, doğrulamada iki çekirdeğin tahmini değişti. Bunu test ölçütlerinden sonra fark ettiğim için kilitli kodu değiştirmedim.
- Baştan koşudan sonra `test_evaluation.ipynb` kilit farkı nedeniyle durur. Yeni sonuçlarla devam etmek için `lock.json` silinip aynı sıra izlenmeli. Sıfırdan eğitim ağırlıkları da biraz değiştirebilir.

Veri kaynağı [Cell Tracking Challenge](https://celltrackingchallenge.net/2d-datasets/). Başlangıç defteri dersin öğretim elemanından.
