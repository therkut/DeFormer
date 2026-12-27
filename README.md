# DeFormer — Unofficial Windows CUDA & FL Studio Adaptation

> **Attribution / Kaynak Bildirimi**
>
> This repository is **NOT** the original DeFormer project and claims **no authorship** over the model, architecture, training code, benchmarks, or pretrained weights.
>
> All credit belongs to **Meta Platforms, Inc.** and the paper authors **Or Tal & Yossi Adi**:
> - **Original Repository:** <https://github.com/facebookresearch/DeFormer>
> - **Pretrained Checkpoints (Hugging Face):** <https://huggingface.co/facebook/DeFormer>
> - **Project Page:** <https://facebookresearch.github.io/DeFormer/>
> - **Paper:** <https://arxiv.org/pdf/2612.27220>
> - **License:** CC-BY-NC 4.0 (preserved in [LICENSE](LICENSE))
>
> Bu depo, Meta AI tarafından geliştirilen orijinal **[facebookresearch/DeFormer](https://github.com/facebookresearch/DeFormer)** projesinin **resmi olmayan (unofficial)** bir Windows CUDA ve FL Studio iş akışı uyarlamasıdır. Model, mimari, eğitim kodu ve ağırlıklar tamamen orijinal projeye aittir; burada yalnızca Windows ortamında sorunsuz çalıştırma, 12 GB gibi tüketici sınıfı GPU'larda bellek/hız optimizasyonu ve FL Studio için kanal dışa aktarma arayüzü eklenmiştir.

---

## Bu Uyarlamada Neler Değişti?

Orijinal proje Linux / H100 / `pixi` ortamı için tasarlanmıştır. Bu uyarlama üzerine şunlar eklenmiştir:

1. **Windows 10/11 Uyumluluğu**
   - `deformer/train/distributed.py`: Windows'ta `nccl` yerine `gloo` arka ucu ve CUDA yokken CPU geri dönüşü.
   - `deformer/model/deformer.py`: Triton / MSVC `cl` derleyicisi bulunmadığında `torch.compile` için güvenli eager-mode geri dönüşü.
   - `deformer/train/separation.py`, `deformer/evaluate.py`: `num_workers=0` / `workers<=1` için güvenli `DataLoader` ve tek süreçli skorlama desteği.
   - `deformer/train/async_eval.py`, `tests/test_async_eval.py`: Ters eğik çizgi (`\`) içeren Windows yolları için güvenli komut ayrıştırma.
   - Manifest/JSON/log okumalarında açık `encoding="utf-8"` ve POSIX yol normalizasyonu (Türkçe Windows `cp1254` locale hatalarını önler).

2. **Düşük VRAM (< 24 GB GPU) ve Çıkarım Hızlandırmaları**
   - `deformer/model/blocks.py`: `AxialJointBlock` ve `JointFusionLayer` için `torch.no_grad()` altında otomatik in-place parçalama (`chunk=32`). `DeFormer-M` modelinin 12 GB RTX 3060 üzerinde Windows WDDM paylaşımlı belleğine (RAM) taşmasını engeller (`7867 MB` -> `5113 MB` VRAM, `-%35`). Sayısal doğruluk korunur (`DEFORMER_INFER_CHUNK=0` ile kapatılabilir).
   - `deformer/model/layers.py`: `RotaryEmbedding` için çıkarım sırasında `(cos, sin)` önbellekleme.
   - `deformer/model/deformer.py`, `deformer/inference.py`: Seçili kanal çözme (`slot_indices`) ile kullanılmayan decoder kanallarını atlama ve CUDA için TF32 etkinleştirme.
   - Saf `bf16` ağırlık dönüşümü ses kalitesini (SNR) düşürdüğü için bilinçli olarak uygulanmamıştır; referans hassasiyeti korunmuştur.

3. **FL Studio Pro Masaüstü Arayüzü ve Dışa Aktarıcı**
   - `FL_DeFormer_Baslat.bat`: Çift tıklayarak konsol penceresi olmadan masaüstü arayüzünü başlatır.
   - `run_separate.py`: Türkçe `Tkinter` masaüstü arayüzü (dosya/model/mod/enstrüman seçimi, canlı ilerleme çubuğu, tahmini kalan süre, iptal, ayar kalıcılığı `configs/gui_settings.json`) ve komut satırı desteği. Sistem Python'u ile çalıştırıldığında otomatik olarak `.venv\Scripts\python.exe` ortamına geçer.
   - `fl_export.py`:
     - **4 çıktı modu:** `custom` (12 kanaldan özel seçim + isteğe bağlı `99_Residual_Other`), `fl4` (Vocals / Drums / Bass / Other), `fl5` (Vocals / Drums / Bass / Guitars+Strings / Other), `acapella` (Vocals / Instrumental).
     - **Sessiz kanal eleme** (`-55 / -50 / -60 dBFS`): boş kanalları eler, Residual açıkken enerjilerini toplam korunumu için `99_Residual_Other` içine aktarır.
     - **Eşit true-peak klip koruması:** `24-bit WAV` / `FLAC` çıktılarında `0.99` üstü pik olursa tüm kanallar aynı kazançla kısılır (miks dengesi bozulmaz).
     - **Otomatik BPM tahmini:** tercihen `drums` kanalı üzerinden tempo tahmini (`FL_Studio_Kullanim.txt` içinde raporlanır).
     - **Örnekleme hızı:** `Orijinal`, `44100 Hz` veya `48000 Hz`.
     - **Çıktı paketi:** `separated/<parca>_FL/` klasörü + isteğe bağlı `separated/<parca>_FL.zip`.

---

## Orijinal 12 Kanal (Stem)

Çıktı kanalları orijinal [facebookresearch/DeFormer](https://github.com/facebookresearch/DeFormer) modelinin desteklediği 12 enstrüman ailesidir:

`drums, bass, vocals, piano, ac_guitar, e_guitar, wind, pitched_perc, keys, sitar, sfx, strings`

Model ağırlıkları ve resmi değerlendirme skorları için doğrudan orijinal depoya ve Hugging Face sayfasına bakın: <https://huggingface.co/facebook/DeFormer>.

---

## Windows + NVIDIA CUDA Kurulumu

### Gereksinimler
- Windows 10/11
- NVIDIA GPU (RTX 3060 12 GB üzerinde test edildi)
- Python 3.10+ (test edilen: Python 3.14.7)
- Git

### Adımlar (PowerShell)

```powershell
git clone https://github.com/therkut/DeFormer.git
cd DeFormer
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cu132 torchaudio==2.11.1+cu132 --index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python.exe -m pip install -e ".[train,dev]"
```

> Farklı bir CUDA sürümü kullanıyorsanız `download.pytorch.org/whl/` altından sürücünüzle uyumlu `torch` ve `torchaudio` paketlerini kurun.

### Model Ağırlıklarını İndirme

Model ağırlıkları bu depoda barındırılmaz ve doğrudan Meta AI'ın resmi Hugging Face deposundan indirilir:

<https://huggingface.co/facebook/DeFormer>

| Dosya | Parametre | Boyut | Açıklama |
|---|---:|---:|---|
| `deformer_m.pt` | 152.5M | 581.8 MB | Yüksek kalite (varsayılan) |
| `deformer_s.pt` | 46.0M | 175.6 MB | Hızlı mod (~2.7×–3.4× daha hızlı) |
| `deformer_paper.pt` | 155.8M | 594.4 MB | Makale modeli |
| `deformer_paper_adv.pt` | 155.8M | 594.4 MB | Makale + adversarial ince ayar |

İndirdiğiniz `.pt` dosyalarını `checkpoints/` klasörüne yerleştirin:
```text
DeFormer/
  checkpoints/
    deformer_m.pt
    deformer_s.pt
```

---

## Kullanım

### 1. Masaüstü Arayüzü (Önerilen)
- `FL_DeFormer_Baslat.bat` dosyasına çift tıklayın **veya** PowerShell'den:
  ```powershell
  python .\run_separate.py
  ```

### 2. Komut Satırı (FL Studio Paketi)
```powershell
# Hızlı FL Studio 4-Stem + ZIP (Vokal / Davul / Bas / Diğer)
python .\run_separate.py data\sarki.wav --model s --mode fl4 --fl-zip

# 5-Stem (Gitarlar + Yaylılar ayrı)
python .\run_separate.py data\sarki.wav --model m --mode fl5 --fl-zip

# Özel 12 kanal: sessiz kanalları ele, %100 toplam korunumu (residual), 48 kHz
python .\run_separate.py data\sarki.wav --model m --mode custom --prune-db -55 --residual --sample-rate 48000 --fl-zip

# En hızlı Akapella + Enstrümantal
python .\run_separate.py data\sarki.wav --model s --mode acapella --fl-zip
```

### 3. FL Studio'ya Aktarma
1. `Options -> Audio Settings -> Sample rate` ayarını çıktı ile eşleştirin (`44100 Hz` veya `48000 Hz`).
2. `separated\<parca>_FL\` klasöründeki ses dosyalarını seçip Playlist'in solundaki boş Track başlıklarına sürükleyip bırakın; hepsi `0:00` noktasında örnek hizalı ayrı Audio Track olarak açılır.
3. Gerekirse `FL_Studio_Kullanim.txt` dosyasındaki tahmini BPM değerini proje temposu olarak girin.

### 4. Python API (Orijinal `deformer` Arayüzü)
```python
from deformer import Separator, load_model, read_audio, write_audio

separator = Separator(load_model("checkpoints/deformer_m.pt", device="cuda"))
wav, sr = read_audio("song.wav")
for name, stem in separator.separate(wav, sr, stems=["vocals", "drums", "bass"]).items():
    write_audio(f"separated/{name}.wav", stem, sr)
```

---

## RTX 3060 (12 GB) Çıkarım Ölçümleri

Bu uyarlama ile tek bir 4 saniyelik pencere üzerinde ölçülen süre ve tepe VRAM değerleri:

| Model / Mod | 4 sn Pencere | Gerçek Zaman | Tepe VRAM |
|---|---:|---:|---:|
| `DeFormer-M` (12 kanal — `custom`) | 19.99 sn | 0.20× | 5113 MB |
| `DeFormer-M` (3 slot — `fl4`) | 16.76 sn | 0.24× | 5102 MB |
| `DeFormer-M` (1 slot — `acapella`) | 15.64 sn | 0.26× | 5100 MB |
| `DeFormer-S` (12 kanal — `custom`) | **7.50 sn** | **0.53×** | **3103 MB** |
| `DeFormer-S` (3 slot — `fl4`) | **6.22 sn** | **0.64×** | **3091 MB** |
| `DeFormer-S` (1 slot — `acapella`) | **5.83 sn** | **0.69×** | **3089 MB** |

*(Optimizasyon öncesi `DeFormer-M` 7867 MB VRAM kullanıyordu; orijinal değerlendirme skorları ve H100 sonuçları için [facebookresearch/DeFormer](https://github.com/facebookresearch/DeFormer) deposuna bakın.)*

---

## Doğrulama ve Testler

```powershell
.\.venv\Scripts\python.exe tools\check_headers.py
.\.venv\Scripts\python.exe -m pytest -v
```

Eğitim (`scripts/train.py`), veri hazırlama (`scripts/prepare_moisesdb.py`, `scripts/prepare_stems.py`) ve değerlendirme (`scripts/evaluate.py`) akışlarının tamamı için orijinal [facebookresearch/DeFormer](https://github.com/facebookresearch/DeFormer) belgelerine başvurun.

---

## Atıf (Citation)

Bu projeyi veya DeFormer modelini kullanıyorsanız lütfen orijinal makaleye atıf yapın:

```bibtex
@inproceedings{deformer2027,
  title     = {DeFormer: Latent-Based Music Source Separation Beyond Four Stems},
  author    = {Tal, Or and Adi, Yossi},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.27220}
}
```

## Lisans

Orijinal [facebookresearch/DeFormer](https://github.com/facebookresearch/DeFormer) projesiyle aynı **CC-BY-NC 4.0** lisansı altındadır. Ayrıntılar için [LICENSE](LICENSE) dosyasına bakın.
