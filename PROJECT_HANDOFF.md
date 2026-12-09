# SENG 460 — Wildlife Camera-Trap Classification: Proje Durumu ve Devir Notu (Handoff)

> **Amaç:** Bu dosya, projenin şu ana kadar yapılan tüm adımlarını, elde edilen ilk (v1) sonuçları, hata analizini ve bir sonraki aşama (v2) planını özetler. Okulda Mac üzerinden başka bir oturumda projeyi incelemek, defense (savunma) notlarını hazırlamak ve evde RTX 5060 Ti üzerinde v2 eğitimine geçmek için tek referans noktasıdır.

---

## 1. Proje ve Yarışma Özeti

- **Ders:** Çankaya Üniversitesi — SENG 460 (Introduction to Deep Learning)
- **Format:** Kaggle Private Community Competition (6 sınıflı fotokapan görüntü sınıflandırması)
- **Değerlendirme Metriği:** **Macro F1** (tüm 6 sınıfın F1 ortalaması — tek bir zayıf sınıf genel skoru ciddi düşürür)
- **Kalan Süre:** ~5 gün (10 Aralık 2026 itibarıyla; kapanış ~15 Aralık)
- **Teslim Limitleri:** Günde en fazla **5 submission** (UTC 00:00 / TR 03:00'te sıfırlanır), final için **2 submission** seçilecek.
- **Notlandırma Notu:** Yapay zeka kullanımı serbest; ancak asıl puan **sözlü savunmadan (defense)** verilecek. Bu yüzden her mimari, augmentation, loss ve doğrulama kararının gerekçesini net bilmek gerekiyor.

### Kesin Kurallar
- **Harici veri:** Sadece **herkese açık pretrained ağırlıklar** (ImageNet-1K / ImageNet-22K vb.) serbest. Başka Snapshot Serengeti / Snapshot Safari görselleri veya etiketleri **kesinlikle yasak**.
- **Test setini elle etiketlemek (hand-labeling) yasak.**
- **Veri güvenliği (Kaggle 4b):** Yarışma verileri (`train.csv`, `sample_submission.csv`, `train/` ve `test/` `.jpg` görselleri) GitHub'a veya dışarıya **paylaşılmamalı**. `.gitignore` bu dosyaları otomatik engeller.

---

## 2. Veri Seti Gerçekleri

- **Kaynak:** Snapshot Serengeti (LILA BC, CDLA-Permissive-1.0)
- **Eğitim seti (`train.csv` + `all data/train`):** 6.000 görüntü — **6 sınıf × 1.000 görüntü** (tamamen dengeli)
- **Test seti (`sample_submission.csv` + `all data/test`):** 1.800 görüntü — **6 sınıf × 300 görüntü** (resmi kurallara göre test seti de tamamen dengeli!)
- **Sınıflar:** `empty`, `gazellegrants`, `gazellethomsons`, `hartebeest`, `impala`, `wildebeest`
- **Çözünürlük:** İncelenen tüm görseller **384 × 288** (4:3 yatay oran).
- **En Kritik Zorluk — Farklı Kameralar (Domain Shift):**
  - Test seti, **eğitimde hiç görülmemiş kameralardan** geliyor.
  - Public Leaderboard (~%33 test) ile Private Leaderboard (~%67 test) de **farklı kameralardan** geliyor.
  - Model arka planı (ağaç, kaya, ışık açısı) ezberlerse lokal doğrulamada çok yüksek, Kaggle'da (özellikle Private LB'de) düşük skor alır.
- **Etiket Gürültüsü (Label Noise):**
  - Etiketler citizen-science sekans oylamasıyla üretildiği için az miktarda gürültü var (ör. hayvanın kadrajdan tam çıktığı kareler). Bu nedenle `label_smoothing` kullanmak doğrudan verinin doğasına uygun bir önlemdir.

---

## 3. Çalışma Ortamı ve Dosya Yapısı

### Yerel Eğitim Ortamı (Evdeki PC)
- **Donanım:** NVIDIA GeForce **RTX 5060 Ti (16 GB VRAM)** + **32 GB RAM** (Windows)
- **Ortam:** Proje klasöründeki `.venv` — **Python 3.12.10**
- **Kurulu Paketler:** `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`, `keras 3.16.0` (`KERAS_BACKEND=torch`), `h5py 3.16.0`, `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `pillow`, `tqdm`, `jupyter`, `ipykernel`
- **Jupyter Kernel:** `Python 3.12 (SENG460-HW)`
- **Hız:** RTX 5060 Ti (`bfloat16`) üzerinde 6.000 görüntü ile 1 epoch ~**60 saniye** (10 epoch ≈ 10 dakika).

### Repodaki Dosyalar
- `README.md` — Proje özeti (Türkçe)
- `.gitignore` — Yarışma görselleri (`all data/`), `train.csv`, `sample_submission.csv`, `.venv/`, `.pt`/`.h5` ağırlıklarını GitHub'dan hariç tutar
- `baseline_wildlife.ipynb` — **v1 PyTorch baseline notebook** (çalıştırıldı, çıktıları kayıtlı!)
- `baseline_wildlife_keras.ipynb` — **Keras 3 (`KERAS_BACKEND=torch`) baseline notebook** (iki aşamalı transfer learning: freeze warmup → unfreeze fine-tuning; smoke-test edildi, henüz tam eğitilmedi)
- `submission.csv` — v1 modelinin 1.800 test görüntüsü için ürettiği ilk Kaggle tahmin dosyası (Public LB: `0.766`)
- `PROJECT_HANDOFF.md` — Bu dosya

---

## 4. v1 Baseline Deney Sonuçları (10 Aralık 2026)

### Kurulum (`baseline_wildlife.ipynb`)
- **Model:** `torchvision.models.efficientnet_v2_s` (ImageNet-1K pretrained, 20.2M parametre)
- **Girdi boyutu:** `300 × 300` (4:3 görsel kareye sıkıştırıldı)
- **Split:** Tek `%85 / %15` stratified split (5.100 train / 900 val)
- **Eğitim:** 10 epoch, `batch_size=32`, `AdamW(lr=3e-4, weight_decay=0.01)`, `CosineAnnealingLR`, `label_smoothing=0.05`, `bfloat16` mixed precision
- **Augmentation:** `RandomResizedCrop(0.65..1.0)`, `HorizontalFlip`, `ColorJitter`, `RandomGrayscale(0.1)` (RandomErasing / Mixup yok)
- **Inference:** Horizontal Flip TTA

### Eğitim Özeti
- Epoch 1: `loss 1.0347` → `val Macro F1 0.7890` (80s)
- Epoch 5: `loss 0.5347` → `val Macro F1 0.8480` (59s)
- Epoch 9 (en iyi): `loss 0.3391` → `val Macro F1 0.8586` (61s)
- **En iyi Val Macro F1 (TTA ile):** **`0.8608`**
- **Kaggle Public Leaderboard Macro F1:** **`0.766`**

### Sınıf Bazlı Doğrulama Raporu (Val = 900, her sınıf 150)
| Sınıf | Precision | Recall | F1-Score | Yorum |
| :--- | :---: | :---: | :---: | :--- |
| `wildebeest` | 0.952 | 0.920 | **0.936** | Çok güçlü |
| `hartebeest` | 0.925 | 0.907 | **0.916** | Çok güçlü |
| `empty` | 0.872 | 0.907 | **0.889** | İyi |
| `gazellethomsons` | 0.859 | 0.893 | **0.876** | İyi |
| `impala` | **0.753** | 0.893 | **0.817** | Precision düşük (yanlış pozitif çok) |
| `gazellegrants` | 0.831 | **0.653** | **0.731** | **En zayıf halka** (%35'i kaçmış) |

### Test Tahmin Dağılımı (`submission.csv` — Gerçek Test: Her Sınıftan 300)
| Sınıf | Tahmin Sayısı | Gerçek Sayı (Kural) | Fark |
| :--- | :---: | :---: | :---: |
| `hartebeest` | 335 | 300 | +35 |
| `gazellegrants` | 319 | 300 | +19 |
| `wildebeest` | 303 | 300 | +3 |
| `empty` | 292 | 300 | -8 |
| `gazellethomsons` | 286 | 300 | -14 |
| `impala` | 265 | 300 | -35 |

### Güncel Leaderboard Referansı (10 Aralık 2026)
1. Tuna Deniz: **0.884** (9 deneme)
2. Oğuzhan Tarhan: **0.864** (3 deneme)
3. Göktuğ Tabak #2: **0.862** (2 deneme)
4. Yigit Hosta: **0.851** (2 deneme — `ConvNeXt-Tiny`, LayerNorm, `wd=0.05`, `ls=0.1`, `RandomErasing`)
5. ...
- Hamza KARAMANLI (v1 baseline): **0.766** (1 deneme)

---

## 5. Kök Neden Analizi: Neden Val `0.861` → Kaggle LB `0.766` Düştü?

Yaklaşık **9.5 puanlık** düşüşün arkasında 3 temel teknik sebep var:

1. **BatchNorm Domain Shift (En Büyük Etken):**
   - `EfficientNetV2-S`, çok sayıda `BatchNorm2d` katmanı içerir. BatchNorm'un running mean/variance değerleri **eğitim kameralarının** ışık ve arka plan dağılımına kilitlenir. Test seti hiç görülmemiş kameralardan geldiğinde bu istatistikler uyuşmaz ve skor sert düşer.
   - Buna karşılık **LayerNorm** tabanlı modern mimariler (`ConvNeXt`, `Swin Transformer`, `EVA-02`) her görüntüyü kendi içinde normalize ettiği için yeni kameralara çok daha dayanıklıdır.
2. **Zayıf Regularization & Arka Plan Ezberi:**
   - Eğitim loss'u `0.33`'e kadar düşmüş (`weight_decay=0.01`, `label_smoothing=0.05`, `RandomErasing` ve `Mixup/CutMix` yok).
   - Model, eğitimdeki belirli kameraların arka planını hayvanla ilişkilendirip ezberlemiş.
3. **Rastgele Stratified Split'te Kamera/Sekans Sızıntısı:**
   - Fotokapanlar aynı hayvanı saniyeler içinde arka arkaya çeker. Rastgele split yapıldığında aynı sekansın/kameranın kareleri hem train hem val'e düşer; bu da lokal Val skorunu gerçekte olduğundan iyimser gösterir.
   - Çözüm fikri: Görüntü arka plan embedding'leri veya perceptual hash ile benzer kamera/sekansları kümeleyip **GroupKFold** benzeri bir doğrulama kurmak (hem CV-LB uyumunu düzeltir hem savunmada çok etkileyici olur!).

---

## 6. Bir Sonraki Aşama (v2) Yol Haritası

### A) Okulda Mac'te Yapılacaklar (İnceleme & Tasarım)
1. `baseline_wildlife.ipynb` ve `baseline_wildlife_keras.ipynb` dosyalarını baştan sona okuyup her adımın mantığını oturtmak.
2. v2 deney tasarımını ve hiperparametrelerini netleştirmek (aşağıdaki maddeler).
3. Savunma (defense) için kısa soru-cevap notları çıkarmak.

### B) Evde RTX 5060 Ti'da Çalıştırılacak v2 Planı
1. **`timm` kurulumu** (`.venv\Scripts\python.exe -m pip install timm`) — ImageNet-22K pretrained modern mimarilere erişim için.
2. **LayerNorm Tabanlı Güçlü Mimariler (2 farklı aile → Ensemble):**
   - **Model A:** `convnext_small.fb_in22k_ft_in1k_384` (ImageNet-22K pretrained, LayerNorm, CNN ailesi)
   - **Model B:** `swin_small_patch4_window7_224` veya `eva02_base_patch14_448` / `swinv2` (Transformer ailesi)
3. **Doğal Çözünürlük:** `300×300` yerine **`288×384`** (veya modelin desteklediği yüksek çözünürlük) — ince boynuz/kuyruk detaylarını koruyarak `gazellegrants` vs `impala` ayrımını güçlendirmek.
4. **Arka Plan Ezberini Kıran Regularization & Augmentation:**
   - `weight_decay = 0.05`, `label_smoothing = 0.1`
   - `RandomErasing(p=0.25)`, `RandomGrayscale(p=0.15)`, güçlü `ColorJitter`, `RandomResizedCrop(scale=(0.55, 1.0))`
   - `Mixup / CutMix` + `DropPath` (stochastic depth) + `OneCycleLR` / Cosine warmup
5. **5-Fold Cross Validation + Multi-Model Ensemble:**
   - Her mimari için 5-fold eğitip (tüm 6.000 veriyi kullanarak) OOF (out-of-fold) Macro F1 takibi yapmak.
   - İki farklı mimarinin 5-fold olasılıklarını (TTA ile) birleştirmek.
6. **Son Adım — Balanced Test Prior / Post-Processing (Opsiyonel):**
   - Resmi kurallardan test setinde her sınıftan tam 300 örnek olduğunu bildiğimiz için, OOF olasılıkları üzerinde kalibrasyon / sınıf dengeleme deneyip sadece CV'de tutarlı iyileşme verirse kullanmak.

---

## 7. Savunma (Defense) İçin Hazır Tutulacak Kilit Sorular

1. **Neden sıfırdan CNN değil de Transfer Learning kullandın?**
   - 6.000 görüntü derin bir ağı sıfırdan eğitmek için az; ImageNet-1K/22K'da öğrenilmiş genel kenar/doku/hayvan temsillerini alıp kendi 6 sınıfımıza fine-tune etmek hem çok daha yüksek genelleme sağlar hem de hızlı yakınsar.
2. **Neden Macro F1 kullanıyoruz, Accuracy neden yetmez?**
   - Macro F1 her sınıfın F1 skorunu eşit ağırlıkla ortalar; tek bir zor sınıfta (`gazellegrants` gibi) düşük recall doğrudan skoru aşağı çeker.
3. **v1'de Val 0.861 iken Kaggle LB neden 0.766 geldi, bunu nasıl çözdün?**
   - Test seti hiç görülmemiş kameralardan geliyor (domain shift). v1'deki `EfficientNetV2-S` BatchNorm istatistikleri ve düşük regularization yüzünden eğitim kameralarının arka planını ezberledi. LayerNorm tabanlı mimarilere (`ConvNeXt` / `Swin`), daha güçlü augmentation/regularization'a (`weight_decay`, `label_smoothing`, `RandomErasing`, `Mixup`) ve K-Fold ensemble'a geçerek bu farkı kapattık.
4. **Neden `label_smoothing` kullandın?**
   - Veri açıklamasında etiketlerin citizen-science sekans oylamasıyla üretildiği ve küçük miktarda gürültü içerdiği belirtiliyor; label smoothing modelin gürültülü etiketlere aşırı özgüvenle (overconfident) ezber yapmasını önler.
5. **Public LB'ye bakıp neden her şeyi ona göre optimize etmedin?**
   - Public LB testin sadece ~%33'ü ve Private LB (~%67) farklı kameralardan oluşuyor; Public LB'ye aşırı uyum (overfitting) Private'ta sıralama kaybettirir. Bu yüzden kararları düzenli CV ve model çeşitliliği (ensemble) üzerine kurduk.
