# DeFormer — Windows CUDA & FL Studio Pro Edition

Bu depo, Meta AI'ın [facebookresearch/DeFormer](https://github.com/facebookresearch/DeFormer) projesinin (**CC-BY-NC 4.0** lisanslı) Windows 10/11 + NVIDIA CUDA GPU uyumlu, düşük VRAM optimizasyonlu ve **FL Studio Pro masaüstü arayüzü** eklenmiş sürümüdür.

## English Summary
- **Upstream:** [facebookresearch/DeFormer](https://github.com/facebookresearch/DeFormer) (CC-BY-NC 4.0 license preserved in `LICENSE` and upstream file headers).
- **Windows compatibility:** `gloo` distributed fallback, safe `torch.compile` guard when Triton/MSVC is absent, `DataLoader` `num_workers=0` / `workers<=1` handling, Windows backslash-safe command splitting, explicit UTF-8 file I/O, and POSIX manifest paths.
- **Low-VRAM (< 24 GB) & inference speedups:** in-place row chunking (`AxialJointBlock` / `JointFusionLayer`), `RotaryEmbedding` `cos/sin` caching under `torch.no_grad()`, selective decoder slot execution (`slot_indices`), and CUDA TF32 acceleration — keeping full reference fp32/bf16-autocast fidelity.
- **FL Studio Pro exporter & GUI:** `FL_DeFormer_Baslat.bat`, `run_separate.py`, and `fl_export.py` provide grouped export presets (`custom`, `fl4`, `fl5`, `acapella`), automatic BPM estimation, silent-stem pruning with lossless residual summing, uniform true-peak clipping protection, optional 44.1 / 48 kHz resampling, and `.zip` packaging.

## Kurulum (Windows + NVIDIA CUDA)

```powershell
git clone https://github.com/therkut/DeFormer.git
cd DeFormer
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cu132 torchaudio==2.11.1+cu132 --index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python.exe -m pip install -e ".[train,dev]"
```

### Model Ağırlıklarını İndirme
Model dosyaları depoya dahil edilmez. [Hugging Face: facebook/DeFormer](https://huggingface.co/facebook/DeFormer) adresinden indirip `checkpoints/` klasörüne koyun:
- `checkpoints/deformer_m.pt` (581,8 MB — Stüdyo kalite, 152,5M parametre)
- `checkpoints/deformer_s.pt` (175,6 MB — Hızlı mod, ~2,7×–3,4× daha hızlı, 46,0M parametre)

## FL Studio Arayüzü ve Kullanım

- **Masaüstü Arayüzü:** `FL_DeFormer_Baslat.bat` dosyasına çift tıklayın veya terminalde çalıştırın:
  ```powershell
  python .\run_separate.py
  ```
  *(Sistem Python'u ile çalıştırıldığında otomatik olarak `.venv\Scripts\python.exe` ortamına geçer.)*

- **Komut Satırı Örnekleri:**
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

## RTX 3060 (12 GB) Ölçümleri (4 sn pencere)

| Model / Mod | Süre | Gerçek Zaman | Tepe VRAM |
|---|---:|---:|---:|
| `DeFormer-M` (12 kanal — `custom`) | 19,99 sn | 0,20× | 5113 MB |
| `DeFormer-M` (3 slot — `fl4`) | 16,76 sn | 0,24× | 5102 MB |
| `DeFormer-M` (1 slot — `acapella`) | 15,64 sn | 0,26× | 5100 MB |
| `DeFormer-S` (12 kanal — `custom`) | **7,50 sn** | **0,53×** | **3103 MB** |
| `DeFormer-S` (3 slot — `fl4`) | **6,22 sn** | **0,64×** | **3091 MB** |
| `DeFormer-S` (1 slot — `acapella`) | **5,83 sn** | **0,69×** | **3089 MB** |

*(In-place parçalama öncesinde `DeFormer-M` 7867 MB VRAM kullanıyordu; optimizasyonla `%35` düşürüldü.)*

## FL Studio'ya Aktarma
1. `Options -> Audio Settings -> Sample rate` değerini çıktı dosyasıyla eşleştirin (`44100 Hz` veya `48000 Hz`).
2. `separated\<parca>_FL\` klasöründeki ses dosyalarını seçip Playlist'in solundaki boş Track başlıklarına sürükleyip bırakın (`0:00` hizalı ayrı Audio Track).
3. İsterseniz `FL_Studio_Kullanim.txt` içindeki tahmini BPM değerini proje temposu olarak girin.

## Testler
```powershell
.\.venv\Scripts\python.exe tools\check_headers.py
.\.venv\Scripts\python.exe -m pytest -v
```

## Lisans
Bu çalışma üst kaynak olan `facebookresearch/DeFormer` ile aynı **CC-BY-NC 4.0** lisansı altındadır. Ayrıntılar için [LICENSE](LICENSE) dosyasına bakın.
