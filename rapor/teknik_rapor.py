"""Rapor.pdf dosyasını depodaki CSV'lerden, figures/ ve outputs/ şekillerinden üretir."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.platypus import HRFlowable, PageBreak, SimpleDocTemplate, Spacer

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from belge import A4, INK, MINUS, ROOT, SIDE_MARGIN, ParallelDiagram, dec, figure, link, p, page_number, section, story, sub, table
from features import FEATURES
from plot_style import turkish_name

PDF = ROOT / "Rapor.pdf"
REPO = "https://github.com/EmircanDemirTR/gowt1-sekans-tahmini"
MIDTERM_REPO = "https://github.com/EmircanDemirTR/gowt1-hucre-sayimi"
LOCK_COMMIT, RESULT_COMMIT = "d9cda20", "8bbe3c6"
TITLE = "Hücre çekirdeklerinden görüntü sekansını belirleme"
ORDER = [f"D{n:02d}" for n in range(1, 17)]
GROUP_NAMES = {"train": "Geliştirme", "val": "Doğrulama", "test": "Test"}


def read(name):
    return pd.read_csv(ROOT / name, dtype={"sequence": str})


def num(value, places=3, sign=False):
    return "NA" if pd.isna(value) else dec(value, places, sign)


def commit(identity):
    return link(f"{REPO}/commit/{identity}", identity)


split, cells, segmentation, selection = (read(f"{n}.csv") for n in ("split", "cells", "segmentation_summary", "selection"))
metrics, trials, glcm, timing, training = (read(f"{n}.csv") for n in ("metrics", "postprocess_trials", "glcm_trials", "timing", "training"))
preprocessing, boundary = read("control_preprocessing.csv"), read("control_boundary.csv")
b1, b2, agreement, b3, b4 = (read(f"bonus_{n}.csv") for n in ("b1", "b2", "b2_agreement", "b3", "b4"))
config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
score = metrics.set_index(["split", "method", "experiment"])

# Başlık
p(TITLE, "title")
p("Emircan Demir (264309006)", "meta")
p("Görüntü İşleme, Yüksek Lisans Final Projesi, 2026–2027 Güz", "meta")
p(f"Kaynak kod ve deney kayıtları: {link(REPO, REPO.removeprefix('https://'))}", "meta")
p(f"Test tahminleri: {commit(LOCK_COMMIT)}. Test ölçütleri: {commit(RESULT_COMMIT)}.", "meta")
story.append(Spacer(1, 8))
story.append(HRFlowable(width="100%", thickness=0.5, color=INK, spaceAfter=4))

section("1. Amaç")
p("Bir mikroskop karesinin hangi kayıttan geldiği tek çekirdekten anlaşılabilir mi, aynı karedeki bütün çekirdekler birlikte değerlendirilince karar nasıl değişir? Bu soruları Fluo-N2DH-GOWT1 veri setinin 01 ve 02 sekanslarında inceledim. Çekirdekleri iki yöntemle ayırdım: vizede seçtiğim klasik işlem hattı (A) ve sıfırdan eğittiğim U-Net (B). Her çekirdekten 24 öznitelik çıkardım ve sekansı en yakın sınıf merkeziyle tahmin ettim.")
p(f"Birincil sonuç, her çekirdeğin parlaklık aralığı eşitlendikten sonra şekil ve dokunun ne kadar ayırt ettiğini ölçen D15. Testte dengeli doğruluğu A için {num(score.loc[('test', 'A', 'D15'), 'balanced_accuracy'])}, B için {num(score.loc[('test', 'B', 'D15'), 'balanced_accuracy'])}. Aynı tahminler kare düzeyinde oylandığında (D16) A {num(score.loc[('test', 'A', 'D16'), 'balanced_accuracy'])}, B {num(score.loc[('test', 'B', 'D16'), 'balanced_accuracy'])} veriyor. Bu farkın büyük bölümü klasik yöntemin Sekans 02’de kaçırdığı soluk çekirdeklerden, kalanı iki yöntemin aynı çekirdeğe farklı karar vermesinden geliyor.")

section("2. Veri ve Bölünme")
p("Veri, GFP ile işaretlenmiş fare kök hücresi çekirdeklerinin floresan görüntüleri [1, 2]. İki sekans da 92 adet 1024×1024, tek kanallı 8 bit kare içeriyor. Sekans 01 sınıf 0, Sekans 02 sınıf 1. Seed 09006 + 2026 = 11032. Resmî yarışma test arşivini kullanmadım.")
p("Kareleri zamana göre üç bloğa ayırdım: 000–016 test, 022–037 doğrulama, 043–091 geliştirme. 017–021 ve 038–042 tampon olarak dışarıda kaldı. Yamaları ve çekirdekleri bu bölünmeden sonra çıkardım. İki yöntem aynı <i>split.csv</i> dosyasını kullanıyor.")
rows = []
for group in ("train", "val", "test"):
    for s in ("01", "02"):
        part = split[(split["split"] == group) & (split["sequence"] == s)]
        used = cells[(cells["split"] == group) & (cells["sequence"] == s)]
        counts = [f"{int((used[used['method'] == m]['valid'] == 1).sum())} / {int((used['method'] == m).sum())}" for m in ("A", "B")]
        rows.append((GROUP_NAMES[group], s, len(part), part["tra_count"].sum(), part["st_count"].sum(),
                     f"{part['gt_count'].sum()} ({part['gt_seg'].sum()} kare)", *counts))
table(1, "Veri grupları, referans çekirdek sayıları ve iki yöntemin bulduğu nesneler.",
      ["Grup", "Sekans", "Kare", "TRA", "ST", "GT/SEG", "A geçerli / tüm", "B geçerli / tüm"], rows,
      [0.14, 0.09, 0.08, 0.09, 0.09, 0.17, 0.17, 0.17], rules_after=(1, 3), size=8.8,
      foot="Geçerli nesne görüntü kenarına değmez. Kenara değenler sayımda kalır, sınıflandırmaya girmez.")
figure(1, "outputs/ham_inceleme.png", "Aynı gösterim aralığında iki sekanstan birer geliştirme karesi ve geliştirme karelerinin gri seviye dağılımı.", width=400)
p("Şekil 1’de Sekans 02 belirgin biçimde daha soluk. Geliştirme karelerinde piksellerin en parlak binde biri Sekans 01’de 144, Sekans 02’de 52 seviyesinin üstünde. İki sekansın histogramındaki aralıklı seviyeler, kaynak verinin daha dar bir aralıktan gerilmiş olabileceğini düşündürüyor.")
sub("Bağımsızlık")
p("Tampon kareler aynı çekirdeğin iki grupta birden görünmesini engellemiyor. TRA kimliklerine göre Sekans 01’in 23 test izinin 22’si, Sekans 02’nin 32 izinin 21’i geliştirmede de var. Doğrulama ile test arasında iki sekansta da 22, geliştirme ile doğrulama arasında 24 ve 26 ortak iz bulunuyor. 34 test karesinin 14’ü vizede de kullandığım kareler (Sekans 01’den 4, Sekans 02’den 10). Bu nedenle test, aynı iki kaydın başka bir zaman aralığını ölçüyor. Yeni kayıtlara genelleme iddiam yok.")
sub("Anotasyon kapsamı")
p("Bir kareyi, TRA ve ST’de görülen her nesnenin ayrı bir GT/SEG karşılığı varsa tam işaretli saydım. Tampon dışında yalnız 01/t031 ve 01/t033 bu koşulu sağlıyor ve ikisi de doğrulamada. Testteki 12 GT karesinin hepsi kısmi. Kısmi karelerde GT ölçütünü, işaretli çekirdeklerin en çok 20 piksel çevresinde kalan ve GT’si olmayan bir nesneye daha yakın olmayan piksellerde hesapladım. Bu bölge mesafeye dayalı bir seçim, çevredeki arka planı bir uzman ayrıca doğrulamadı.")
p("Sekans 01’in testteki 19 GT çekirdeği yalnız üç izden geliyor: birbirine değen soluk bir çift ve bölünmekte olan bir çekirdek. ST de eksiksiz değil. Sekans 02’nin geliştirme karelerinde TRA 1455, ST 1306 çekirdek içeriyor. U-Net bu 149 soluk çekirdeği eğitimde arka plan olarak görüyor.")

section("3. Yöntem")
p("İki yöntem aynı karelerde paralel çalışıyor. Maskeler elde edildikten sonra iki tarafta da aynı fonksiyonları kullandım (Şekil 2).")
sub("A: vizedeki klasik yöntem ve değişiklikler")
p(f"Başlangıç noktam vizede doğrulama karelerinde seçtiğim E67 ({link(MIDTERM_REPO, 'vize deposu')}, kilit commit’i 2b75459): CLAHE, Gaussian 5×5, adaptif Gaussian eşik (151×151, C = {MINUS}8), 5×5 eliptik closing ve 50 piksel² alan sınırı. Vizede E67’nin sayım hatası düşük kalmış, ama kaçan ve bölünen çekirdekler birbirini dengelemişti. Bu kez yalnız sayıya değil, tek tek çekirdeklere bakan bir ölçüt kullandım.")
p("Bir TRA işaretini, tek bir nesneyle örtüşüyor ve o nesneyi başka işaretle paylaşmıyorsa doğru saydım. İşaret F1 = 2 × doğru işaret / (işaret + nesne). Delik doldurma, closing (0, 9, 15), opening (0, 5), alan sınırı (50, 300 piksel²) ve watershed (yok, 1,5, 3 piksel) seçeneklerini iki yöntem için aynı ızgarada, 32 doğrulama karesinde denedim. A’da ayrıca C için −8 ve −5’i karşılaştırdım. Eşitlikte ST Dice değerine baktım.")
story.append(ParallelDiagram(
    [("A1. CLAHE", "clip limit 2,0, 8×8 karo"), ("A2. Gaussian filtre", "5×5, sigma otomatik"),
     ("A3. Adaptif Gaussian eşik", f"151×151, C = {MINUS}5"), ("A4. Closing", "5×5 elips, bir uygulama"),
     ("A5. Temizleme ve etiketleme", "delik doldurma, closing 9×9, alan ≥ 300 px²")],
    [("B1. Ölçekleme ve yama", "[0, 255] → [0, 1], 256×256, adım 256"), ("B2. U-Net", "4 seviye, 16–128 filtre, darboğaz 256"),
     ("B3. Olasılık ≥ 0,50", "logit üzerinde bir sigmoid"), ("B4. Yamaları birleştirme", "satır sırasıyla tam kare"),
     ("B5. Temizleme ve etiketleme", "closing 15, opening 5, ≥ 300 px², watershed 3 px")],
    ("Ham kareler ve ortak zaman blokları", "geliştirme 98, doğrulama 32, test 34 kare"),
    [("Çekirdek başına 24 öznitelik", "8 yoğunluk, 8 şekil, 8 doku. D15 için çekirdek içi normalize doku"),
     ("Geliştirmede analiz ve seçim", "Fisher sırası, |ρ| ≥ 0,90 erteleme, z puanı. A ve B ayrı"),
     ("Karar", "çekirdek: D01–D11, D15. Kare: D12–D14, D16")]))
p("<b>Şekil 2.</b> İki yöntemin işlem hattı. Segmentasyondan sonraki adımlar iki yöntemde aynı kodla, ayrı tablolarla çalışıyor.", "caption")
rows = []
for m in ("A", "B"):
    part = trials[trials["method"] == m]
    for name, r in ((f"{m}, vize son işlemi", part[part["midterm"]].iloc[0]), (f"{m}, seçilen", part.iloc[0])):
        rows.append((name, num(r["marker_f1"]), num(r["f1_01"]), num(r["f1_02"]), num(r["st_dice"]), num(r["mae"], 2),
                     int(r["missed"]), int(r["split_markers"]), int(r["merged"]), int(r["spurious"])))
table(2, "Son işlem öncesindeki ve seçilen ayarların aynı 32 doğrulama karesindeki sonucu (785 TRA işareti).",
      ["Ayar", "İşaret F1", "F1, 01", "F1, 02", "ST Dice", "MAE", "Kaçan", "Bölünen", "Birleşen", "Fazladan"], rows,
      [0.2, 0.095, 0.085, 0.085, 0.09, 0.075, 0.085, 0.095, 0.095, 0.095], bold_rows=(1, 3), rules_after=(1,), size=8.6,
      foot="Vize son işlemi yalnız 50 piksel² alan sınırı. A’nın vize satırında C = −8. Bütün ayarlar postprocess_trials.csv dosyasında.")
p("A’da C −5 olunca soluk çekirdekler de eşiği geçiyor. Delik doldurma ve 9×9 closing parçaları birleştiriyor, 300 piksel² sınırı kalan kırıntıları eliyor. Kaçan işaret 132’den 63’e, bölünen 49’dan 13’e indi. Sayım MAE’si ise 1,69’dan 1,66’ya, neredeyse aynı kaldı. Maskedeki büyük iyileşme sayım hatasında görünmüyor.")
p("B’nin maskesinde 17 birleşme ve 35 fazladan nesne vardı. Uzaklık dönüşümüne dayalı watershed [3] birleşmelerin tümünü ayırdı. İşaretçi olarak, çevresinden en az 3 piksel yükselen uzaklık tepelerini kullandım. Temizleme iki soluk çekirdeği de götürdü, kaçan işaret 26’dan 28’e çıktı. A’nın seçilen maskesinde birleşen çekirdek kalmadığı için watershed’e gerek olmadı. Ayarlar yönteme göre farklı, sekansa göre aynı.")
sub("B: U-Net eğitimi")
last = training.iloc[-1]
p(f"Öğretim elemanının başlangıç defterindeki mimariyi [4] değiştirmedim: tek kanallı girdi, 16, 32, 64 ve 128 filtreli dört seviye, 256 filtreli darboğaz, tek logit çıkışı. Kayıp BCEWithLogits ile yumuşak Dice kaybının toplamı, optimizasyon Adam [5], öğrenme oranı 0,001, batch 8. Eğitimde iki sekansın 98 geliştirme karesinden 1568 yama var. Ölçekleme sınırları (0 ve 255) yalnız geliştirme karelerinden geliyor. Etiket, ST maskesinin sıfırdan büyük pikselleri.")
figure(3, "figures/egitim_egrileri.png", "Eğitim kaydı. Noktalı çizgi seçilen epoch’u gösteriyor.", width=400)
p(f"Beş epoch iyileşme olmayınca eğitim 26. epoch’ta durdu. En yüksek ortalama kare Dice değeri ({num(config['method_B']['val_dice'], 4)}) 21. epoch’ta ve <i>best_model.pth</i> bu epoch’un ağırlıkları. Eğitimi Google Colab yerine kendi bilgisayarımda, <i>UNet_Starter.ipynb</i> defteriyle yaptım. Ekran kartı NVIDIA GeForce GTX 1650 (4 GB), süre {num(last['seconds'] / 60, 0)} dakika. Batch boyutunu küçültmem gerekmedi. Doğrulama eğrisindeki inişler (örneğin 11. epoch) tek epoch sürüyor. Geliştirme ve doğrulama kaybı arasında kalıcı bir açılma yok.")
sub("Nesne kaydı ve kenar kuralı")
p("Birleştirilmiş karede 8 komşulukla etiketlediğim her nesneye kare içinde benzersiz bir kimlik verdim. Kenara değen çekirdeğin alanı ve şekli kesik olduğu için bu nesneleri sayımda tuttum, sınıflandırmadan çıkardım. Şekli bozuk ama kenara değmeyen nesneleri elemedim, çünkü bunlar yöntemin kendi hatası. Kural iki yöntemde aynı.")
sub("Öznitelikler")
p("Sekiz yoğunluk ölçüsünü ham görüntüde yalnız çekirdek maskesi içinden, sekiz şekil ölçüsünü maskeden, sekiz doku ölçüsünü GLCM’den [6] hesapladım. Tanım ve formüller Ek A’da. Yoğunluk ve GLCM aralığı geliştirme karelerinin ortak sınırları [0, 255]. GLCM’ye yalnız iki ucu da aynı çekirdekte olan çiftler giriyor. Matris simetrik ve toplamı 1. Dört yönün geçerli ölçülerini eşit ağırlıkla ortaladım.")
p("Gri düzey ve uzaklık seçimini geliştirmeden sekans başına üç karede denedim (Tablo 3). İki piksellik uzaklıkta çapraz komşu (2, 2) kaymasıdır.")
rows = [(r["method"], r["levels"], r["distance"], f"{r['usable']} / {r['objects']}", num(r["contrast_01"], 2), num(r["contrast_02"], 2),
         num(r["contrast_d"], 2), num(r["homogeneity_01"]), num(r["homogeneity_02"]), num(r["homogeneity_d"], 2)) for _, r in glcm.iterrows()]
table(3, "GLCM ayarlarının altı geliştirme karesindeki karşılaştırması.",
      ["Yöntem", "L", "Uzaklık", "Kullanılabilir", "Kontrast 01", "Kontrast 02", "d", "Homojenlik 01", "Homojenlik 02", "d"], rows,
      [0.09, 0.05, 0.09, 0.14, 0.12, 0.12, 0.08, 0.12, 0.12, 0.07], left=(), rules_after=(3,), size=8.6)
p("Gri düzey 16’dan 32’ye çıkınca kontrast yaklaşık dört katına çıkıyor, çünkü düzey farkının karesi büyüyor. Bu yüzden ayarları Cohen d ile karşılaştırdım. Kontrastta 1 piksel, 2 pikselden daha iyi ayırıyor (A’da |d| 1,41 ve 1,13). Homojenlikte ayarlar birbirine yakın. 16 düzeyde B’nin bir çekirdeği tek gri düzeye düştü ve korelasyonu tanımsız kaldı. İki yöntem için ortak önerim 32 düzey ve 1 piksel. Ana deneyler de bu ayarı kullanıyor. Ana tablolardaki geçerli çekirdeklerin hiçbirinde tanımsız öznitelik yok.")
sub("Seçim ve karar kuralları")
p("Bütün istatistikler geliştirme çekirdeklerinden ve A ile B için ayrı. Fisher puanına göre azalan sırada ilerledim, seçilmiş bir özellikle mutlak Spearman korelasyonu 0,90 veya üstünde olan sütunu sona erteledim. Sütunları geliştirme ortalaması ve sapmasıyla z puanına çevirdim. D01–D10 ve D15’te örnek, Öklid uzaklığı küçük olan sınıf merkezine gidiyor. D11’in eşiği iki sınıf ortalamasının ortası. D12 ve D16 çekirdek oylarını sayıyor, eşitlikte ortalama uzaklığı küçük olan sınıfı seçiyor. D13 karedeki 24 ölçünün ortalama, standart sapma ve medyanını (72 sütun), D14 bunlardan seçilen 10’unu kullanıyor.")
p("D15 için her çekirdeğin piksellerini kendi en küçük ve en büyük değeriyle [0, 1] aralığına taşıyıp sekiz doku ölçüsünü yeniden hesapladım. Model yalnız sekiz şekil ve bu sekiz doku ölçüsünü görüyor. Bütün pikselleri aynı değerde olan çekirdek iki yöntemde de çıkmadı.")

section("4. Bulgular")
sub("4.1 Segmentasyon ve sayım")
p(f"B, 34 test karesinin tamamında ST Dice bakımından önde (Tablo 4). A’nın kesinliği 0,989, duyarlılığı 0,829: klasik maske çekirdeğin içinde kalıyor, kenarı ve soluk bölgeyi eksik bırakıyor. Sayım MAE’si ise 1,09 ve 1,03 ile birbirine çok yakın. A 58 işareti kaçırıp 17’sini bölerken B 10 işaret kaçırdı ve 1’ini böldü. A’daki kayıplar, bölünen parçalar ve fazladan nesnelerle dengeleniyor. B’nin 45 fazladan nesnesinin 37’si görüntü kenarında.")
rows = []
for stage in ("önce", "sonra"):
    for s in ("01", "02", "toplam"):
        for m in ("A", "B"):
            if stage == "önce" and s != "toplam":
                continue
            r = segmentation.query("split == 'test' and stage == @stage and sequence == @s and method == @m").iloc[0]
            rows.append((f"{m}, {stage}" if stage == "önce" else m, s, r["n_frames"], num(r["st_dice"]), num(r["st_iou"]),
                         f"{num(r['gt_dice'])} ({r['n_gt_frames']})", num(r["mae"], 2), num(r["rmse"], 2), num(r["bias"], 2, True),
                         num(r["exact"], 2), num(r["ms"], 0)))
table(4, "Test karelerinde segmentasyon, sayım ve süre.",
      ["Yöntem", "Sekans", "Kare", "ST Dice", "ST IoU", "GT Dice (kare)", "MAE", "RMSE", "Yanlılık", "Tam eşl.", "ms"], rows,
      [0.1, 0.085, 0.065, 0.085, 0.08, 0.14, 0.08, 0.08, 0.095, 0.105, 0.085], rules_after=(1, 3, 5), size=8.4,
      foot="Dice ve IoU kare başına hesaplanıp ortalandı. ST ve TRA bütün karelerde, GT yalnız parantezdeki karelerin doğrulanmış bölgesinde. “Önce” satırları son işlemden önceki maske. ms, kare başına süre. Tam eşl., sayım hatası sıfır olan karelerin oranı. Kesinlik ve duyarlılık segmentation.csv dosyasında.")
cpu = timing[(timing["method"] == "B") & (timing["device"] == "CPU")]["ms"].iloc[0]
p(f"Süre ön işleme, tahmin ve son işlemi kapsıyor, diskten okumayı kapsamıyor. A işlemcide, B ekran kartında ölçüldü. U-Net aynı işlemcide (Intel Core i5-9300H) kare başına yaklaşık {num(cpu, 0)} ms sürüyor.")
figure(4, "outputs/maske_karsilastirmasi.png", "GT/SEG bulunan iki test karesi. Turuncu çizgi GT ile işaretli çekirdekler. n, son işlemden sonraki nesne sayısı.")
p("Şekil 4’te iki yöntemin farkı soluk çekirdeklerde. 01/t016’nın sağındaki değen çifti A dağınık parçalar olarak buluyor. B çifti dolu buluyor ve son işlem ikiye ayırıyor. Sekans 01’in 0,457’lik A-GT Dice değeri bu zor çekirdeklere ait, karenin geneline değil.")
figure(5, "figures/sayim.png", "Kareye göre gerçek (TRA) ve tahmin edilen çekirdek sayısı.", width=430)
p("Sekans 02’nin doğrulama bloğunda iki yöntem de eksik sayıyor. Buradaki soluk çekirdeklerin bir kısmı ST’de de yok, yani U-Net onları çekirdek olarak öğrenmedi. Test bloğunda B genellikle bir fazla sayıyor ve fazlalık kenardaki kesik bölgelerden geliyor.")

sub("4.2 Sınıfların ayrışması")
picked = {"A": ["homogeneity", "dissimilarity", "contrast", "mean", "skewness", "circularity", "area"]}
rows = []
cell_level = selection[selection["level"] == "çekirdek"].set_index(["method", "feature"])
for f in picked["A"]:
    for m in ("A", "B"):
        r = cell_level.loc[(m, f)]
        digits = 0 if f == "area" else 1 if f == "mean" else 2
        rows.append((m, turkish_name(f), f"{num(r['mean_0'], digits)} ± {num(r['std_0'], digits)}", f"{num(r['mean_1'], digits)} ± {num(r['std_1'], digits)}",
                     num(r["fisher"]), num(r["cohen_d"], 2), int(r["fisher_rank"])))
table(5, "Geliştirme çekirdeklerinde yedi özniteliğin sınıflara göre ayrışması.",
      ["Yöntem", "Öznitelik", "01 ort. ± ss", "02 ort. ± ss", "Fisher", "Cohen d", "Sıra"], rows,
      [0.1, 0.2, 0.2, 0.2, 0.1, 0.11, 0.09], left=(1,), rules_after=(1, 3, 5, 7, 9, 11), size=8.8,
      foot="A: 985 ve 1302 çekirdek. B: 984 ve 1303 çekirdek. 24 ölçünün tamamı Ek B’de. Ardışık karelerdeki aynı çekirdekler bağımsız örnek değil.")
figure(6, "figures/ikili_sacilim.png", "Her yöntemde seçim sırasının ilk iki özelliği.", width=400)
figure(7, "figures/sinif_dagilimlari.png", "Bir yoğunluk, bir şekil ve bir doku ölçüsünün geliştirme dağılımı. Histogramların son kutusu 99,5 yüzdeliğin üstünü topluyor.", max_height=390)
p("Şekil 7’de ortalama yoğunluk ve kontrast sınıfları kısmen ayırıyor, alan ayırmıyor. Sekans 01’in dağılımı geniş. Ortalaması 100’e yaklaşan iki çekirdek ayrı bir öbek oluşturuyor ve kutu grafiğinde uç değer olarak görünüyor. Örtüşme soluk uçta toplanıyor: ortalaması 15’in altında olan çekirdeklerin oranı Sekans 01’de %20, Sekans 02’de %59–61.")
figure(8, "figures/korelasyon.png", "Geliştirme çekirdeklerinde öznitelikler arası Spearman korelasyonu. Çizgiler yoğunluk, şekil ve doku gruplarını ayırıyor.", width=430)
p("<b>Doku, parlaklığı taşıyor.</b> Fisher sırasının başında A’da homojenlik, B’de farklılık var. Ortak aralıkta kuantalanan parlak bir çekirdek daha çok gri düzeye yayılıyor. Bu nedenle homojenliğin ortalama yoğunlukla korelasyonu −0,99, farklılığın 0,99. Şekil 8’deki koyu bloklar bu tekrarı gösteriyor. Şekil 6’da ikinci özellik (çarpıklık) sınıfları ayrı kümelere bölmüyor.")
p("<b>Şekil iki yöntemde aynı şeyi ölçmüyor.</b> Dairesellik, A’da ortalama yoğunlukla 0,71, B’de 0,17 korelasyonlu. A’da soluk çekirdeklerin (ortalama < 15) daireselliği 0,65, diğerlerinin 0,85. B’de ikisi de 0,88–0,89. Klasik yöntem soluk çekirdeğin sınırını bozduğu için A’daki dairesellik farkının (d = −0,46) bir kısmı segmentasyon hatası. B’de fark −0,32.")
figure(9, "figures/fisher_siralamasi.png", "Fisher sırasında ilk 10 özellik. Gri olanlar korelasyon nedeniyle seçilen 10’a girmedi.", width=430)
names = lambda m, d: ", ".join(turkish_name(f).lower() for f in config["experiments"][m][d])
p(f"Seçilen 10 özellik sırayla A’da {names('A', 'D08')}. B’de {names('B', 'D08')}. İlk 5, 3 ve 1 özellik bu sıraların başından alınıyor. A’da ertelenmeyen dokuz sütun kaldığı için farklılık onuncu olarak geri eklendi. B’de geri ekleme olmadı. Korelasyon sınırı yoğunluk ve doku ölçülerinin çoğunu eleyince listeye tek başına zayıf şekil ölçüleri giriyor.")

sub("4.3 Otuz iki ana deney")
rows = []
for d in ORDER:
    cell = [score.loc[(g, m, d)] for m in ("A", "B") for g in ("val", "test")]
    size = [int(score.loc[("test", m, d), "dimension"]) for m in ("A", "B")]
    rows.append((d, cell[0]["unit"], size[0] if size[0] == size[1] else f"{size[0]} / {size[1]}",
                 *(num(v) for r in cell for v in (r["balanced_accuracy"], r["f1"]))))
table(6, "A ve B için D01–D16 sonuçları. DD dengeli doğruluk.",
      ["Deney", "Birim", "Boyut", "A doğr. DD", "F1", "A test DD", "F1", "B doğr. DD", "F1", "B test DD", "F1"], rows,
      [0.08, 0.11, 0.08, 0.105, 0.075, 0.105, 0.075, 0.105, 0.075, 0.105, 0.075], left=(0, 1), bold_rows=(14,), rules_after=(10, 13), size=8.4,
      foot="Çekirdek sayısı (01 / 02): A doğrulama 366 / 365, test 380 / 369. B doğrulama 375 / 374, test 390 / 396. Kare sayısı doğrulamada 16 / 16, testte 17 / 17. D13’te minimumun medyanı geliştirmede sabit olduğu için 72 sütunun 71’i kullanıldı. Bütün kareler için karar üretildi, kapsam 1,0. Doğruluk, kesinlik ve duyarlılık metrics.csv dosyasında.")
figure(10, "figures/karisiklik_matrisleri.png", "Altı deneyin test karışıklık matrisleri. Satır gerçek, sütun tahmin edilen sekans. Kare deneylerinde “yok” sütunu karar verilemeyen kareler.")
p("Çekirdek düzeyinde testte en iyi sonuç A’da tek eşikli D11 (0,693), B’de 10 özellikli D08 (0,709). 24 özellikli D07 0,614 ve 0,615’te kaldı. En yakın merkez kuralı her sütuna eşit ağırlık veriyor. Ayırt etmeyen sütunlar uzaklığı seyreltiyor, aynı parlaklık bilgisini tekrarlayanlar da onu fazla sayıyor. Yalnız şekil (D02) şans düzeyinde: 0,488 ve 0,503.")
p("D12 için D08, D09 ve D10 doğrulamadaki kare oylamasında 1,0 ile eşitti, kural gereği üç özellikli D10 seçildi. Testte D12, D13 ve D14 iki yöntemde de 34 karenin tamamını doğru bildi. Doğrulamada D13 yalnız B’de bir kare kaçırdı.")
sub("4.4 D15 ve D16")
rows = []
for g in ("val", "test"):
    for m in ("A", "B"):
        r = {d: score.loc[(g, m, d)] for d in ("D06", "D07", "D15")}
        gain = lambda first: num(100 * (r[first]["balanced_accuracy"] - r["D06"]["balanced_accuracy"]), 1, True)
        rows.append((GROUP_NAMES[g], m, *(num(r[d]["balanced_accuracy"]) for d in r), *(num(r[d]["f1"]) for d in r), gain("D15"), gain("D07")))
table(7, "Aynı çekirdeklerde D06, D07 ve D15. Farklar dengeli doğrulukta yüzde puan.",
      ["Grup", "Yöntem", "D06 DD", "D07 DD", "D15 DD", "D06 F1", "D07 F1", "D15 F1", "D15 − D06", "D07 − D06"], rows,
      [0.12, 0.09, 0.085, 0.085, 0.085, 0.085, 0.085, 0.085, 0.14, 0.14], rules_after=(1,), size=8.6)
p("Çekirdek içi normalizasyon testte 6,3 ve 6,6 puan kaybettirdi. D15 yine de şansın üstünde. Birinci derece ölçüler de katkı sağlamadı: D07, D06’nın 2,2 ve 4,9 puan gerisinde. Ortak aralıkta ölçülen doku parlaklığı zaten taşıyor, sekiz yoğunluk sütunu aynı bilgiyi tekrarlıyor.")
p("Hataların dağılımı kararın neye dayandığını gösteriyor. Testte D07, ortalama yoğunluğu 15’in altındaki bütün çekirdeklere 02 dedi: soluk 01 çekirdeklerinin (A 113, B 126) hiçbiri, soluk 02 çekirdeklerinin (201 ve 242) hepsi doğru. D15’te soluk 01 çekirdeklerinin yine hiçbiri doğru değil, soluk 02 çekirdeklerinin %84–86’sı doğru. Parlak 02 çekirdeklerinde ise doğruluk %4 ve %10. D15 ortalama parlaklığı görmüyor ama onun izini görüyor. Soluk çekirdekte gürültünün sinyale oranı yüksek ve birkaç gri seviye 32 düzeye geriliyor. Bu yüzden geliştirmede normalize korelasyon ve ortak entropi, ortalama yoğunlukla hâlâ 0,90–0,96 korelasyonlu. Maske sınırı da bilgi taşıyor. Geliştirmeden sekans başına dokuz karede, B’nin en küçük değerli piksellerinin %47’si alanın %18’ini kaplayan 3 piksellik kenar şeridindeydi. Yani m değerini kısmen maskenin ne kadar geniş çizildiği belirliyor. A’nın daha dar maskesinde böyle bir yoğunlaşma yok (%24 ve %23), ama soluk çekirdeğin bozuk sınırı şekil ölçülerine geçiyor.")
p("<b>Kare oyu.</b> D16, B’de 34 karenin 33’ünü, A’da 22’sini doğru bildi. A’nın 12 hatasının hepsi Sekans 02’de. Çekirdek kararı soluk çekirdeğe 02 dediği için kare oyu, soluk çekirdeklerin karedeki payına bağlı. A, Sekans 02’de 39 işareti kaçırdı, B 9. Kaçan işaretlerin altındaki ortalama yoğunluk en çok 6,3. Kaçanların hepsi 02 oyu verseydi A’nın 12 yanlış karesinin 7’si düzelir, 2’si eşit oya gelir, 3’ü yanlış kalırdı. İkinci neden ortak çekirdekler: iki yöntemin de bulduğu 15 çekirdeğe A 01, B 02 dedi. Bunun tersi 2 çekirdekte görüldü.")
p("02/t011 iki nedeni birlikte gösteriyor. A 12’ye 8 oyla 01 dedi. Kaçırdığı iki çekirdek 02 oyu olarak eklenince sonuç 12–10 olur ve karar değişmez. Ortak iki çekirdeğin kararı da B’deki gibi 02 olunca B’nin 10–12’lik oyu çıkıyor. 02/t007’de A’nın oyları 11–11 eşit kaldı. Ortalama uzaklıklar 3,652 ve 3,666 olduğu için kural sınıf 0’ı seçti ve karar yanlış oldu.")
f1 = lambda m, d: num(score.loc[("test", m, d), "f1"])
p(f"D12 aynı karelerde iki yöntemde de 1,0 dengeli doğruluk ve F1 veriyor. D16’nın F1 değeri A’da {f1('A', 'D16')}, B’de {f1('B', 'D16')}. 02/t011’de D12 oyları 7–13 ve 7–15, yani ayrım daha geniş. Bu karşılaştırmada öznitelikler de değişiyor, fark yalnız oylamadan gelmiyor. D15 ile D16 ise aynı tahminleri farklı birimlerde ölçüyor. B-D16’nın 0,971’i, çekirdek başına 0,598 doğruluğun az farkla kazanılan oylara dönüşmesinden geliyor. 17 Sekans 02 karesinin 9’unda fark en çok iki oy.")

section("5. Kontrol İncelemeleri")
sub("5.1 Görsel tahmin")
p("Doğrulamadan seed ile sekans başına beş kare seçildi, adları gizlenip sırası karıştırıldı. Kareler, geliştirmeden birer etiketli örnekle karşılaştırılarak sayısal sonuçlardan önce görsel olarak incelendi ve on tahmin kaydedildi. Tahminlerin 10’u da doğru. D12 aynı karelerde iki yöntemle de 10/10. Ayırt edici ipuçları Sekans 01’de iki çok parlak çekirdek, Sekans 02’de üst kısımdaki loplu büyük çekirdek ve genel solukluktu. Bu ipuçlarının ikisi belirli çekirdeklerin konumu ve biçimi. Algoritma konum bilgisini görmüyor. On kare iki sürekli kayıttan geldiği için sonuç yalnız küçük bir gözlem sayılmalı.")
sub("5.2 Ön işlemenin etkisi")
rows = []
for g in ("val", "test"):
    for m in ("A", "B"):
        part = preprocessing[(preprocessing["split"] == g) & (preprocessing["method"] == m)].set_index("version")
        raw = part.loc["ham", "balanced_accuracy"]
        rows.append((GROUP_NAMES[g], m, f"{int(part['n0'].iloc[0])} / {int(part['n1'].iloc[0])}",
                     *(f"{num(part.loc[v, 'balanced_accuracy'])} ({num(part.loc[v, 'f1'])})" for v in ("ham", "min–maks", "CLAHE")),
                     *(num(100 * (part.loc[v, "balanced_accuracy"] - raw), 1, True) for v in ("min–maks", "CLAHE"))))
table(8, "D07’nin sabit maskelerle üç ön işleme sürümü. Dengeli doğruluk (F1) ve ham sürüme göre yüzde puan fark.",
      ["Grup", "Yöntem", "01 / 02", "Ham", "Min–maks", "CLAHE", "Δ min–m.", "Δ CLAHE"], rows,
      [0.12, 0.1, 0.11, 0.145, 0.145, 0.145, 0.12, 0.115], rules_after=(1,), size=8.6)
p("Kare bazlı min–maks ölçekleme ve ardından CLAHE [7] (clip limit 2,0, 8×8 karo) her durumda 5–9 puan düşürdü. Her kare kendi en parlak pikseline göre ölçeklenince iki sekans arasındaki parlaklık farkının bir kısmı siliniyor. Bu sonuç, D07’nin ağırlıkla parlaklığa dayandığını destekliyor.")
sub("5.3 Sınır hatasının etkisi")
rows = []
labels = {"area": "Alan (px²)", "perimeter": "Çevre (px)", "circularity": "Dairesellik", "mean": "Ortalama yoğunluk", "contrast": "Kontrast",
          "entropy": "Yoğunluk entropisi (bit)", "joint_entropy": "Ortak entropi (bit)"}
for f, name in labels.items():
    row = [name]
    for g in ("val", "test"):
        part = boundary[(boundary["split"] == g) & (boundary["feature"] == f)]
        digits = 1 if f in ("area", "perimeter") else 3
        row += [num(part["gt_value"].mean(), digits), num(part["A_abs_diff"].mean(), digits), num(part["B_abs_diff"].mean(), digits)]
    rows.append(row)
n_val, n_test = (int((boundary[boundary["feature"] == "area"]["split"] == g).sum()) for g in ("val", "test"))
table(9, "İki yöntemin de IoU ≥ 0,50 ile eşleştiği GT çekirdeklerinde ortalama mutlak sapma (doğrulama n = " + f"{n_val}, test n = {n_test}).",
      ["Ölçü", "Doğr. GT ort.", "A", "B", "Test GT ort.", "A", "B"], rows,
      [0.27, 0.17, 0.1, 0.1, 0.17, 0.1, 0.09], size=8.8)
p("Testteki 20 ortak çekirdeğin 19’u tek bir Sekans 02 karesinden (02/t001). A, Sekans 01’in 19 GT çekirdeğinin yalnız 2’siyle, B 16’sıyla eşleşti. Yani bu tablo iki yöntemin de kolay bulduğu çekirdekleri karşılaştırıyor. En belirgin fark testte dairesellikte: A 0,061, B 0,021 sapıyor. A’nın girintili sınırı çevreyi, çevrenin karesi de daireselliği etkiliyor. Doğrulamada ise iki yöntem daireselliği benzer hatayla ölçtü. Yoğunluk, kontrast ve entropi sapmaları iki yöntemde de GT ortalamasının yüzde birkaçı.")
sub("5.4 Hata galerisi")
table(10, "Test karelerinde TRA’ya göre nesne hataları ve D07 ile yanlış sınıflanan çekirdekler (791 işaret).",
      ["Yöntem", "Kaçan", "Bölünen", "Birleşen", "Fazladan", "D07 yanlış sınıf"],
      [("A", 58, 17, 0, 24, "290 / 749"), ("B", 10, 1, 1, 45, "302 / 786")], [0.15, 0.15, 0.15, 0.15, 0.15, 0.25])
figure(11, "outputs/hata_galerisi.png", "Test karelerinden hata örnekleri. Kalın çizgi örneğin konusu olan nesne, kesik turuncu çizgi TRA işareti. Her kırpım kendi parlaklığına göre gösteriliyor.", width=405)
p("<b>Kaçan.</b> 02/t005’teki çekirdek arka plana çok yakın ve yerel eşiği geçmiyor. <b>Bölünen.</b> 02/t014’te A çekirdeğin yalnız çevresini tutuyor ve iki parça bırakıyor. B’deki tek örnekte (01/t007) watershed çizgisi TRA işaretinin ucundan geçiyor. <b>Birleşen.</b> A’da gözlenmedi. B’deki tek kayıt aynı çizginin öbür tarafı, iki çekirdek gerçekte ayrılmış. <b>Fazladan.</b> A’da 24’ün 23’ü, B’de 45’in 37’si görüntü kenarında kesilmiş ve TRA’da işaretlenmemiş bölge. <b>Yanlış sınıf.</b> İki örnek de 01/t016’dan. B’deki değen çiftin bir çekirdeği, A’daki başka bir soluk çekirdek. Parlaklıkları (ortalama 5 ve 7) Sekans 02’nin soluk çekirdekleri düzeyinde.")

section("6. İsteğe Bağlı Deneyler")
p("Bu bölüm 32 ana deneyin ve 100 puanın dışında. Dört ek deneyi de yaptım.")
sub("B1. Referans maskelerle sınıflandırma")
rows = [(r["mask"], *(f"{r[f'{g}_cells_{c}']} ({r[f'{g}_frames_{c}']})" for g in ("train", "test") for c in (0, 1)),
         num(r["balanced_accuracy"]), num(r["f1"])) for _, r in b1.iterrows()]
table(11, "Aynı açıklamalı karelerde D07. Hücrelerde çekirdek sayısı ve parantez içinde kare sayısı.",
      ["Maske", "Gel. 01", "Gel. 02", "Test 01", "Test 02", "DD", "F1"], rows, [0.13, 0.15, 0.15, 0.15, 0.15, 0.13, 0.13])
p("A ve B’den yalnız bütün pikselleri doğrulanmış GT bölgesinde kalan nesneleri aldım. GT maskesi üstünlük sağlamadı. Yüksek değerler ana deneylerle karşılaştırılamaz: Sekans 01’in geliştirme merkezi iki izin 8 görüntüsünden geliyor, testte de aynı iki iz var. Sekans 02 testi tek kare. Bu örneklem, daha iyi sınırın sınıflandırmaya katkısını ölçmeye yetmiyor.")
sub("B2. Aynı çekirdeklerde karşılaştırma")
rows = [(r["method"], r["scope"], f"{r['n0']} / {r['n1']}", num(r["accuracy"]), num(r["balanced_accuracy"]), num(r["f1"])) for _, r in b2.iterrows()]
table(12, "Kayıtlı D07 test tahminleri, bütün nesnelerde ve iki yöntemin de bulduğu GT çekirdeklerinde.",
      ["Yöntem", "Kapsam", "01 / 02", "Doğruluk", "DD", "F1"], rows, [0.12, 0.34, 0.15, 0.13, 0.13, 0.13], left=(0, 1), rules_after=(1,))
total = agreement[agreement["group"] == "toplam"].iloc[0]
p(f"Ortak 20 çekirdekte iki yöntem de {total['both_correct']} çekirdeği doğru, {total['both_wrong']} çekirdeği yanlış bildi. Yalnız A’nın veya yalnız B’nin doğru bildiği çekirdek yok. Bu küçük örnekte maske farkı kararı değiştirmedi. Bölüm 4.4’teki D15 örnekleri bunun genel bir kural olmadığını gösteriyor. Sekans 01’den tek örnek olduğu için dengeli doğruluğun yarısı bu çekirdeğe bağlı.")
sub("B3. Arka planın ayırt ediciliği")
wide = b3.pivot_table(index="input", columns="split", values=["balanced_accuracy", "f1"], sort=False)
rows = [(name, int(b3[b3["input"] == name]["dimension"].iloc[0]), *(num(r[k, g]) for g in ("val", "test") for k in ("balanced_accuracy", "f1")))
        for name, r in wide.iterrows()]
table(13, "Kare düzeyinde üç girdi ve D13 (doğrulama 16 / 16, test 17 / 17 kare).",
      ["Girdi", "Boyut", "Doğr. DD", "F1", "Test DD", "F1"], [(n[0].upper() + n[1:], *rest) for n, *rest in rows], [0.36, 0.12, 0.13, 0.13, 0.13, 0.13])
p("Tek bir sayı, karenin ortalama yoğunluğu, bütün test karelerini ayırıyor. İki maskenin birleşimini 3 piksel genişletip çıkardığımda arka plan da 0,912 veriyor. Test karelerinde arka plan ortalaması Sekans 01’de 1,55, Sekans 02’de 1,01. Sekans bilgisi çekirdeklerle sınırlı değil. Olası nedenler kazanç veya lazer ayarı, odak dışı ışık ve iki yöntemin de bulamadığı soluk çekirdekler. Eldeki veri bunları ayırmaya yetmiyor.")
sub("B4. Tekrarlayan çekirdek izleri")
rows = [(r["method"], r["scope"], f"{r['unmatched_markers']} / {r['markers']}", f"{r['n0']} / {r['n1']}", num(r["accuracy"]), num(r["balanced_accuracy"]), num(r["f1"]))
        for _, r in b4.iterrows()]
table(14, "Sabit D07 tahminleri, ortak izler çıkarılmadan ve çıkarıldıktan sonra.",
      ["Yöntem", "Kapsam", "Eşleşmeyen işaret", "01 / 02", "Doğruluk", "DD", "F1"], rows, [0.1, 0.28, 0.18, 0.13, 0.11, 0.1, 0.1], left=(0, 1), rules_after=(1,))
p("Test izlerinin Sekans 01’de %95,7’si (22/23), Sekans 02’de %65,6’sı (21/32) geliştirmede de görülüyor. Ortak izler çıkarılınca sonuç yükseldi. Bu, tekrarın zararsız olduğunu göstermiyor: Sekans 01’de geriye tek bir iz kalıyor ve onun 16–17 görüntüsü ölçülüyor. Yeni izlerdeki başarı bu bölünmeyle ölçülemiyor.")

section("7. Tartışma")
p("<b>1. Hangi segmentasyon daha başarılı, daha iyi maske daha iyi tahmin sağladı mı?</b> Dice’ta B açık ara önde (0,964 ve 0,902), sayımda fark küçük (MAE 1,03 ve 1,09). Çekirdek düzeyinde katkı sınırlı: D07’de 0,1, D15’te 2,5 puan. Her karede B’nin Dice değeri daha yüksek olduğu halde D15 doğruluğu 34 karenin 19’unda A’dan yüksek. Kare düzeyinde ise maske belirleyici oldu. 02/t011’de A’nın Dice değeri 0,920, B’nin 0,955. A iki soluk çekirdeği kaçırdı, iki ortak çekirdeğe de B’den farklı karar verdi. D16 oyu A’da 12–8 ile yanlış, B’de 10–12 ile doğru sınıfa gitti. Soluk çekirdeklerin bulunması en büyük payı taşıyor, ama tek başına bu kareyi düzeltmeye yetmiyor.")
p("<b>2. Hangi öznitelik grubu en ayırt ediciydi?</b> Tek başına doku (D03: 0,611 ve 0,641) testte yoğunluğu (0,577 ve 0,580) ve şekli (0,488 ve 0,503) geçti. Ancak ortak aralıktaki doku büyük ölçüde parlaklık bilgisi taşıyor. Tek eşik 0,693 ve 0,682, 3 özellik 0,644 ve 0,657, 24 özellik 0,614 ve 0,615 verdi. Özellik eklemek bu karar kuralında başarıyı artırmadı. A ve B farklı özelliklerle başladı (homojenlik ve farklılık), fakat ikisi birbirinin neredeyse aynısı. İlk 10’un dokuzu ortak, kalan özellik A’da homojenlik, B’de doluluk.")
p("<b>3. Çekirdek ve kare kararları nasıl farklılaştı?</b> Çekirdek düzeyinde 0,57–0,71 olan doğruluk kare düzeyinde D12, D13 ve D14 ile 1,0’a çıktı. Çoğunluk oyu ve istatistiksel özetler testte eşit. Doğrulamada B-D13 bir kare kaçırdı, D12 ve D14 kaçırmadı. Oylama, zayıf ama sistematik bir çekirdek farkını kare içinde topluyor. Fark küçük olduğunda kırılgan: aynı kural D15 oylarıyla A’da 0,647’de kaldı.")
p("<b>4. Ön işleme, sınır ve görüntüleme koşulları neyi değiştirdi?</b> Kare bazlı ölçekleme ve CLAHE D07’yi 5–9 puan düşürdü. Sınır farkı en çok A’nın daireselliğini etkiledi, yoğunluk ölçülerini az. Arka planın da sekansı ayırması, kararın hücrelerden bağımsız görüntüleme koşullarına dayanabileceğini gösteriyor. Zaman da karışan bir etken. Test bloğu kayıtların başından, geliştirme sonundan geliyor ve Sekans 02’nin çekirdek ortalaması testte geliştirmeden yüksek (A’da 16,8 ve 15,4). D07’nin doğrulamadan teste 3–4 puan düşmesinde bunun payı olabilir.")
p("<b>5. Görsel tahminle algoritmanın hataları örtüştü mü, yeni veri nasıl toplanmalı?</b> Seçilen on karede ikisi de hata yapmadı, bu yüzden örtüşme ölçülemedi. Görsel tahmin belirli çekirdeklerin yerine ve biçimine, algoritma parlaklık dağılımına dayandı. Genellemeyi sınamak için her koşuldan birden çok bağımsız kayıt toplardım: aynı gün, aynı lazer ve kazanç ayarıyla, kayıt sırası karıştırılmış olarak. Her oturuma sabit parlaklıkta kalibrasyon boncuğu eklerdim. Bölünmeyi kareye göre değil kayda göre yapar, bütün bir kaydı testte tutardım.")

section("8. Sonuç ve Sınırlılıklar")
p("İki sekans kare düzeyinde kolayca, tek çekirdekten ise zayıf biçimde ayrılıyor. Ayrımın kaynağı büyük ölçüde parlaklık. Parlaklık aralığı eşitlendiğinde çekirdek başına dengeli doğruluk 0,573 ve 0,598’e iniyor, kalan bilgi de gürültü üzerinden parlaklıkla ilişkili. U-Net klasik yöntemden daha iyi maske üretiyor. Bunun sınıflandırmadaki karşılığı D16’da görülüyor (0,971 ve 0,647).")
p("Sonuçlar iki kayıtla sınırlı ve test çekirdeklerinin çoğu geliştirmede de var. Sekans etiketi cihaz, hücre tipi veya hastalık anlamına gelmiyor. Test GT’si az ve kısmi, ST bazı soluk çekirdekleri içermiyor. Ardışık kareler bağımsız olmadığı için güven aralığı veya anlamlılık testi vermedim. Süreler tek bir bilgisayarda ölçüldü. Baştan koşuda B’nin watershed çizgisi birkaç piksel kayabiliyor (Ek C).")

section("9. Kaynakça")
for reference in (
    f"[1] Cell Tracking Challenge. <i>2D+Time Datasets</i>, Fluo-N2DH-GOWT1. {link('https://celltrackingchallenge.net/2d-datasets/', 'Veri seti açıklaması')}; {link('https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip', 'eğitim arşivi')}.",
    f"[2] Maška, M., Ulman, V., Delgado-Rodriguez, P. vd. (2023). The Cell Tracking Challenge: 10 years of objective benchmarking. <i>Nature Methods</i>, 20, 1010–1020. {link('https://doi.org/10.1038/s41592-023-01879-y', 'doi:10.1038/s41592-023-01879-y')}.",
    f"[3] van der Walt, S. vd. (2014). scikit-image: image processing in Python. <i>PeerJ</i>, 2, e453. {link('https://doi.org/10.7717/peerj.453', 'doi:10.7717/peerj.453')}.",
    f"[4] Ronneberger, O., Fischer, P., Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. <i>MICCAI 2015</i>. {link('https://arxiv.org/abs/1505.04597', 'arXiv:1505.04597')}.",
    f"[5] Kingma, D. P., Ba, J. (2015). Adam: A Method for Stochastic Optimization. <i>ICLR 2015</i>. {link('https://arxiv.org/abs/1412.6980', 'arXiv:1412.6980')}.",
    f"[6] Haralick, R. M., Shanmugam, K., Dinstein, I. (1973). Textural Features for Image Classification. <i>IEEE Transactions on Systems, Man, and Cybernetics</i>, SMC-3(6), 610–621. {link('https://doi.org/10.1109/TSMC.1973.4309314', 'doi:10.1109/TSMC.1973.4309314')}.",
    f"[7] Pizer, S. M. vd. (1987). Adaptive histogram equalization and its variations. <i>Computer Vision, Graphics, and Image Processing</i>, 39(3), 355–368. {link('https://doi.org/10.1016/S0734-189X(87)80186-X', 'doi:10.1016/S0734-189X(87)80186-X')}.",
):
    p(reference, "reference")
p("<b>Haricî kod.</b> <i>UNet_Starter.ipynb</i> dersin öğretim elemanının başlangıç defteri. Klasik yöntem kendi vize projemden. Projede PyTorch, OpenCV, scikit-image, SciPy, NumPy, pandas, Matplotlib ve ReportLab kitaplıkları kullanıldı.")

story.append(PageBreak())
section("Ek A. Öznitelik tanımları")
p("x çekirdek içi piksel değeri, n piksel sayısı, p 256 kutulu histogram olasılığı, p(i, j) normalize GLCM olasılığı, μ ve σ GLCM’nin kenar dağılımının ortalaması ve sapması.")
definitions = [
    ("Ortalama", "Σx / n", "gri seviye", "Çekirdeğin genel parlaklığı"),
    ("Medyan", "sıralı değerlerin ortası", "gri seviye", "Uç piksellere dayanıklı parlaklık"),
    ("Standart sapma", "√(Σ(x − ort.)² / n), ddof = 0", "gri seviye", "Parlaklığın çekirdek içi yayılımı"),
    ("Minimum", "min x", "gri seviye", "En koyu bölge, çekirdekçik veya kenar"),
    ("Maksimum", "max x", "gri seviye", "En parlak piksel"),
    ("Çarpıklık", "üçüncü standart moment, yansız", "birimsiz", "Dağılımın parlak veya koyu uca uzaması"),
    ("Basıklık", "dördüncü standart moment − 3, yansız", "birimsiz", "Uç değerlerin ağırlığı, normal dağılımda 0"),
    ("Entropi", "−Σ p log₂ p", "bit", "Kullanılan gri seviyelerin çeşitliliği"),
    ("Alan", "maskedeki piksel sayısı", "piksel²", "Çekirdeğin büyüklüğü"),
    ("Çevre", "regionprops perimeter, 4 komşuluklu sınır", "piksel", "Sınır uzunluğu"),
    ("Dairesellik", "4π × alan / çevre²", "birimsiz", "Daireye yakınlık, girintili sınırda düşer"),
    ("Dış merkezlik", "eş momentli elipsin odak uzaklığı / büyük eksen", "birimsiz", "0 daire, 1’e yakın uzamış"),
    ("Doluluk", "alan / dışbükey zarf alanı", "birimsiz", "Girinti ve lopların azlığı"),
    ("Büyük eksen", "eş momentli elipsin uzun ekseni", "piksel", "En uzun boyut"),
    ("Küçük eksen", "eş momentli elipsin kısa ekseni", "piksel", "En kısa boyut"),
    ("Eksen oranı", "büyük eksen / küçük eksen", "birimsiz", "Uzama"),
    ("Kontrast", "Σ p(i, j)(i − j)²", "düzey²", "Komşu piksellerin büyük farkları"),
    ("Farklılık", "Σ p(i, j)|i − j|", "düzey", "Komşuların ortalama farkı"),
    ("Homojenlik", "Σ p(i, j) / (1 + (i − j)²)", "birimsiz", "Komşuların benzerliği"),
    ("Enerji", "√ASM", "birimsiz", "Dokunun tekdüzeliği"),
    ("ASM", "Σ p(i, j)²", "birimsiz", "Az sayıda çiftin baskınlığı"),
    ("Korelasyon", "Σ p(i, j)(i − μ)(j − μ) / σ²", "birimsiz", "Komşu değerlerin doğrusal ilişkisi"),
    ("Ortak entropi", "−Σ p(i, j) log₂ p(i, j)", "bit", "Çift çeşitliliği"),
    ("En yüksek olasılık", "max p(i, j)", "birimsiz", "En sık görülen gri düzey çifti"),
]
assert [d[0] for d in definitions] == [turkish_name(f) for f in FEATURES]
table("A1", "24 özniteliğin tanımı. Sıfır paydada ve tek gri düzeyli korelasyonda NA kaydedilir.",
      ["Ölçü", "Formül", "Birim", "Görüntüde temsil ettiği"], definitions, [0.17, 0.35, 0.12, 0.36], left=(0, 1, 2, 3), rules_after=(7, 15), size=8.6)

section("Ek B. Özniteliklerin sınıflara göre ayrışması")
for number, m in (("B1", "A"), ("B2", "B")):
    rows = []
    for f, r in cell_level.loc[m].sort_values("fisher_rank").iterrows():
        digits = lambda v: 0 if abs(v) >= 1000 else 1 if abs(v) >= 100 else 2 if abs(v) >= 1 else 3
        pair = lambda c: f"{num(r[f'mean_{c}'], digits(r[f'mean_{c}']))} ± {num(r[f'std_{c}'], digits(r[f'mean_{c}']))}"
        state = "geri eklendi" if r["readded"] == 1 else "seçildi" if r["top_10"] == 1 else "ertelendi"
        rows.append((turkish_name(f), pair(0), pair(1), num(r["median_0"], digits(r["mean_0"])), num(r["median_1"], digits(r["mean_1"])),
                     num(r["fisher"], 3), num(r["cohen_d"], 2), int(r["order"]), state))
    n0, n1 = (int(cell_level.loc[m][f"n_valid_{c}"].min()) for c in (0, 1))
    table(number, f"{m} yöntemi, geliştirme (01: {n0}, 02: {n1} çekirdek, ölçülerin hepsinde aynı).",
          ["Öznitelik", "01 ort. ± ss", "02 ort. ± ss", "01 medyan", "02 medyan", "Fisher", "d", "Seçim sırası", "Durum"], rows,
          [0.17, 0.15, 0.15, 0.09, 0.09, 0.08, 0.07, 0.08, 0.12], size=7.9)

section("Ek C. Yeniden çalıştırma")
p(f"Depo: {link(REPO)}. Eğitim arşivi açılıp <i>Fluo-N2DH-GOWT1/</i> klasörü defterlerle aynı dizine konur, <i>python -m pip install -r requirements.txt</i> çalıştırılır. Sıra: <i>UNet_Starter.ipynb</i>, <i>main.ipynb</i>, <i>test_evaluation.ipynb</i>. Python 3.14, PyTorch 2.14.1 (CUDA 13.0), OpenCV 5.0.0.93, scikit-image 0.26.0, SciPy 1.18.1 ve NumPy 2.5.3 kullandım.")
p(f"Ayarlar ve test tahminleri {commit(LOCK_COMMIT)}, test ölçütleri {commit(RESULT_COMMIT)} commit’inde. <i>lock.json</i> ilk commit’teki tahminlerin, ağırlıkların, nesne etiketlerinin ve ilgili kodun SHA-256 özetlerini tutuyor. Test defteri bu özetler ve commit doğrulanmadan referansları okumuyor. Veri seti görüntüsü içeren şekiller, nesne etiketleri ve bu PDF depoda yok, özel teslimde.")
p("Temiz bir klonda, kilitli nesne etiketleriyle <i>test_evaluation.ipynb</i> bütün CSV dosyalarını ve grafikleri aynı üretti. <i>main.ipynb</i> baştan koşulduğunda U-Net maskeleri de piksel piksel aynı çıktı. OpenCV’nin hızlandırılmış uzaklık dönüşümü ise her süreçte son basamakta farklı sonuç veriyor ve watershed çizgisi kayabiliyor. Denemede 164 karenin 17’sinde 1–17 piksel yer değiştirdi. Nesne sayıları ve test tahminleri aynı kaldı, doğrulamada iki çekirdeğin tahmini (B-D09 ve B-D11’de birer) değişti. Bunu test ölçütlerinden sonra fark ettiğim için kilitli kodu değiştirmedim.")

document = SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=SIDE_MARGIN - 6, rightMargin=SIDE_MARGIN - 6, topMargin=58, bottomMargin=56,
                             title=TITLE, author="Emircan Demir", subject="Görüntü İşleme, Yüksek Lisans Final Projesi")
document.build(story, onFirstPage=page_number, onLaterPages=page_number)
print(PDF)
