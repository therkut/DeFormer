"""FL Studio icin profesyonel kanal gruplama, BPM tahmini, klip korumasi ve ZIP paketleme modulu."""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# FL Studio Playlist icin numaralandirilmis sira ve Turkce etiketler:
# (slot_adi, dosya_adi_koku, turkce_etiket)
STEM_META: List[Tuple[str, str, str]] = [
    ("vocals", "01_Vocals", "Vokal"),
    ("drums", "02_Drums", "Davul / Ritim"),
    ("bass", "03_Bass", "Bas"),
    ("piano", "04_Piano", "Piyano"),
    ("ac_guitar", "05_Acoustic_Guitar", "Akustik Gitar / Bağlama"),
    ("e_guitar", "06_Electric_Guitar", "Elektro Gitar"),
    ("strings", "07_Strings", "Yaylılar"),
    ("keys", "08_Keys", "Klavye / Synth"),
    ("wind", "09_Wind", "Üflemeliler"),
    ("pitched_perc", "10_Pitched_Perc", "Melodik Perküsyon"),
    ("sitar", "11_Sitar", "Sitar / Telli"),
    ("sfx", "12_SFX", "Efektler (SFX)"),
]
STEM_FILENAME: Dict[str, str] = {slot: fname for slot, fname, _ in STEM_META}
STEM_LABEL: Dict[str, str] = {slot: label for slot, _, label in STEM_META}
ORDERED_SLOTS: List[str] = [slot for slot, _, _ in STEM_META]

FORMAT_SPECS: Dict[str, Tuple[str, str, str]] = {
    # key -> (ext, soundfile subtype, GUI label)
    "wav24": ("wav", "PCM_24", "24-bit WAV (FL Studio - Önerilen)"),
    "wav32": ("wav", "FLOAT", "32-bit Float WAV (Kayıpsız)"),
    "flac": ("flac", "PCM_24", "24-bit FLAC"),
}

OVERLAP_OPTIONS: List[Tuple[float, str]] = [
    (0.50, "0.50 (Standart)"),
    (0.75, "0.75 (Yüksek Kalite - Daha Yavaş)"),
    (0.25, "0.25 (Hızlı)"),
]

SAMPLE_RATE_OPTIONS: List[Tuple[int, str]] = [
    (0, "Orijinal (Kaynakla Aynı)"),
    (44100, "44100 Hz (CD / Standart)"),
    (48000, "48000 Hz (Stüdyo / Video)"),
]

SILENCE_PRUNE_OPTIONS: List[Tuple[Optional[float], str]] = [
    (-55.0, "-55 dBFS Altını Ele (Önerilen)"),
    (-50.0, "-50 dBFS Altını Ele (Agresif)"),
    (-60.0, "-60 dBFS Altını Ele (Hafif)"),
    (None, "Kapalı (Tüm Kanalları Yaz)"),
]

# key -> (kisa etiket, aciklama)
EXPORT_MODES: Dict[str, Tuple[str, str]] = {
    "custom": (
        "Özel 12 Kanal Seçimi",
        "Aşağıda işaretlediğiniz enstrümanlar ayrı ayrı çıkar (isteğe bağlı Residual ile %100 toplam korunumu).",
    ),
    "fl4": (
        "FL Studio 4-Stem Klasik",
        "01_Vocals, 02_Drums, 03_Bass, 04_Instruments_Other (sadece 3 slot çözülür — hızlı).",
    ),
    "fl5": (
        "FL Studio 5-Stem (Gitar/Telli Ayrı)",
        "01_Vocals, 02_Drums, 03_Bass, 04_Guitars_Strings (akustik/elektro gitar + sitar + yaylılar), 05_Other_Keys_Wind.",
    ),
    "acapella": (
        "Akapella + Enstrümantal",
        "01_Vocals, 02_Instrumental (orijinal - vokal; sadece 1 slot çözülür — en hızlı mod).",
    ),
}

_FL4_SLOTS = ["vocals", "drums", "bass"]
_FL5_GUITAR_STRINGS = ["ac_guitar", "e_guitar", "sitar", "strings"]
_FL5_SLOTS = ["vocals", "drums", "bass", *_FL5_GUITAR_STRINGS]
_ACAPELLA_SLOTS = ["vocals"]

TRUE_PEAK_CEILING = 0.99


@dataclass
class ExportReport:
    bundle_dir: Path
    zip_path: Optional[Path]
    sample_rate: int
    n_samples: int
    duration_sec: float
    estimated_bpm: Optional[float]
    clip_gain_db: float
    stats_rows: List[Tuple[str, float, float, Path]]  # (label_key, rms_db, peak_db, path)
    pruned_slots: List[Tuple[str, float]]             # (slot, rms_db)


def format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def required_slots_for_mode(mode: str, selected_slots: Sequence[str]) -> List[str]:
    """Verilen disari aktarma modu icin DeFormer'dan cozulmesi gereken minimum kanal listesi."""
    if mode == "fl4":
        return list(_FL4_SLOTS)
    if mode == "fl5":
        return list(_FL5_SLOTS)
    if mode == "acapella":
        return list(_ACAPELLA_SLOTS)
    # custom
    ordered = [s for s in ORDERED_SLOTS if s in selected_slots]
    for s in selected_slots:
        if s not in ordered:
            ordered.append(s)
    return ordered


def _signal_stats(np_mod, tensor) -> Tuple[float, float]:
    arr = tensor.detach().float().cpu().numpy()
    rms = float(np_mod.sqrt(np_mod.mean(arr ** 2)))
    peak = float(np_mod.max(np_mod.abs(arr))) if arr.size else 0.0
    rms_db = 20.0 * float(np_mod.log10(max(rms, 1e-12)))
    peak_db = 20.0 * float(np_mod.log10(max(peak, 1e-12)))
    return rms_db, peak_db


def estimate_bpm(wav_tensor, sr: int, min_bpm: float = 65.0, max_bpm: float = 180.0) -> Optional[float]:
    """Hizli onset-strength otokorelasyonu ile BPM tahmini (tercihen drums kanali uzerinden)."""
    import numpy as np
    from scipy.signal import butter, filtfilt

    arr = wav_tensor.detach().float().cpu().numpy()
    mono = arr.mean(axis=0) if arr.ndim == 2 else arr.reshape(-1)
    if mono.size < sr * 4:
        return None

    # Dusuk-orta vurma enerjisine odaklanmak icin hafif high-pass (40 Hz)
    try:
        b, a = butter(2, min(40.0 / (sr * 0.5), 0.99), btype="highpass")
        mono = filtfilt(b, a, mono)
    except Exception:
        pass

    hop = max(128, int(round(sr * 0.01)))  # ~100 Hz zarf
    n_frames = mono.size // hop
    if n_frames < 200:
        return None

    rms = np.sqrt(np.mean(mono[:n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12)
    onset = np.maximum(0.0, np.diff(np.log1p(rms * 50.0)))
    onset -= onset.mean()
    if float(np.std(onset)) < 1e-6:
        return None

    env_sr = sr / float(hop)
    min_lag = max(1, int(round(env_sr * 60.0 / max_bpm)))
    max_lag = min(onset.size - 1, int(round(env_sr * 60.0 / min_bpm)))
    if max_lag <= min_lag:
        return None

    n_fft = 1 << int(np.ceil(np.log2(onset.size * 2)))
    spec = np.fft.rfft(onset, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:max_lag + 1]
    ac_slice = ac[min_lag:max_lag + 1]
    if ac_slice.size == 0 or float(np.max(ac_slice)) <= 0.0:
        return None

    # 90-140 BPM civarini hafifce tercih eden yumusak Gaussian oncelik
    lags = np.arange(min_lag, max_lag + 1, dtype=np.float64)
    bpms = 60.0 * env_sr / lags
    prior = np.exp(-0.5 * ((np.log2(bpms / 115.0)) / 0.65) ** 2)
    weighted = ac_slice * prior
    best_idx = int(np.argmax(weighted))

    # Parabolik interpolasyon ile alt-ornek hassasiyeti
    lag = float(lags[best_idx])
    if 0 < best_idx < weighted.size - 1:
        y0, y1, y2 = float(weighted[best_idx - 1]), float(weighted[best_idx]), float(weighted[best_idx + 1])
        denom = (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-12:
            lag += 0.5 * (y0 - y2) / denom

    bpm = 60.0 * env_sr / lag
    while bpm < min_bpm:
        bpm *= 2.0
    while bpm > max_bpm:
        bpm *= 0.5
    return round(float(bpm), 1)


def _match_channels(orig_wav, target_channels: int):
    orig = orig_wav.detach().float().cpu().reshape(-1, orig_wav.shape[-1])
    if orig.shape[0] == 1 and target_channels == 2:
        orig = orig.repeat(2, 1)
    return orig[:target_channels]


def export_fl_bundle(
    song_path: Path,
    orig_wav,
    sr: int,
    separated_stems: Dict[str, object],
    selected_slots: Sequence[str],
    out_root: Path,
    mode: str = "custom",
    audio_format: str = "wav24",
    target_sr: int = 0,
    include_residual: bool = True,
    silence_threshold_db: Optional[float] = None,
    make_zip: bool = True,
) -> ExportReport:
    """Secili kanallari FL Studio icin hizali, klip korumali, BPM raporlu klasor + .zip olarak disari aktar."""
    import numpy as np
    import torch
    import torchaudio
    from deformer import write_audio

    if audio_format not in FORMAT_SPECS:
        raise ValueError(f"Gecersiz cikti formati: {audio_format}")
    if mode not in EXPORT_MODES:
        raise ValueError(f"Gecersiz disari aktarma modu: {mode}")

    ext, subtype, fmt_label = FORMAT_SPECS[audio_format]
    bundle_dir = out_root / f"{song_path.stem}_FL"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # Hedef sample rate donusumu (tum kanallara ve orijinale esit uygulanir)
    out_sr = int(target_sr) if target_sr and target_sr > 0 else int(sr)
    orig_cpu = orig_wav.detach().float().cpu().reshape(-1, orig_wav.shape[-1])
    stems_cpu: Dict[str, torch.Tensor] = {
        k: v.detach().float().cpu() for k, v in separated_stems.items()
    }
    first_stem = next(iter(stems_cpu.values()))
    target_ch = first_stem.shape[0]
    orig_cpu = _match_channels(orig_cpu, target_ch)

    if out_sr != sr:
        orig_cpu = torchaudio.functional.resample(orig_cpu, sr, out_sr)
        stems_cpu = {
            k: torchaudio.functional.resample(v, sr, out_sr) for k, v in stems_cpu.items()
        }

    # Tum tensörleri ayni ornek uzunluguna hizala
    n_samples = min([orig_cpu.shape[-1]] + [v.shape[-1] for v in stems_cpu.values()])
    orig_cpu = orig_cpu[:, :n_samples]
    stems_cpu = {k: v[:, :n_samples] for k, v in stems_cpu.items()}

    # BPM tahmini (tercihen drums kanali uzerinden)
    bpm_source = stems_cpu.get("drums")
    if bpm_source is not None:
        rms_d, _ = _signal_stats(np, bpm_source)
        if rms_d < -50.0:
            bpm_source = orig_cpu
    else:
        bpm_source = orig_cpu
    bpm = estimate_bpm(bpm_source, out_sr)

    # Cikti parcalarini moda gore olustur: list of (dosya_koku, label, tensor)
    tracks: List[Tuple[str, str, torch.Tensor]] = []
    pruned_slots: List[Tuple[str, float]] = []

    if mode == "fl4":
        v, d, b = stems_cpu["vocals"], stems_cpu["drums"], stems_cpu["bass"]
        other = orig_cpu - (v + d + b)
        tracks = [
            ("01_Vocals", "Vokal", v),
            ("02_Drums", "Davul / Ritim", d),
            ("03_Bass", "Bas", b),
            ("04_Instruments_Other", "Diğer Enstrümanlar (Kayıpsız Kalan)", other),
        ]
    elif mode == "fl5":
        v, d, b = stems_cpu["vocals"], stems_cpu["drums"], stems_cpu["bass"]
        gs = sum(stems_cpu[s] for s in _FL5_GUITAR_STRINGS)
        other = orig_cpu - (v + d + b + gs)
        tracks = [
            ("01_Vocals", "Vokal", v),
            ("02_Drums", "Davul / Ritim", d),
            ("03_Bass", "Bas", b),
            ("04_Guitars_Strings", "Gitarlar / Telli / Yaylılar", gs),
            ("05_Other_Keys_Wind", "Klavye / Üflemeli / Diğer (Kayıpsız)", other),
        ]
    elif mode == "acapella":
        v = stems_cpu["vocals"]
        inst = orig_cpu - v
        tracks = [
            ("01_Vocals", "Vokal (Akapella)", v),
            ("02_Instrumental", "Enstrümantal (Altyapı)", inst),
        ]
    else:
        ordered_sel = required_slots_for_mode("custom", selected_slots)
        stem_sum = torch.zeros_like(orig_cpu)
        for slot in ordered_sel:
            sig = stems_cpu[slot]
            rms_db, _ = _signal_stats(np, sig)
            if silence_threshold_db is not None and rms_db < silence_threshold_db:
                pruned_slots.append((slot, rms_db))
                continue
            tracks.append((STEM_FILENAME.get(slot, slot), STEM_LABEL.get(slot, slot), sig))
            stem_sum = stem_sum + sig

        if include_residual:
            residual = orig_cpu - stem_sum
            tracks.append(("99_Residual_Other", "Kalan Sesler (Orijinal - Seçili)", residual))
        elif not tracks and pruned_slots:
            # Kullanici tum kanallari secmisse ama hepsi sessizse en azindan Residual yaz
            tracks.append(("99_Residual_Other", "Kalan Sesler (Tüm Kanallar Sessiz)", orig_cpu))

    # Esit true-peak clipping korumasi (tamsayi formatlar icin dengeli kazanc kisimi)
    clip_gain_db = 0.0
    if audio_format in ("wav24", "flac") and tracks:
        global_peak = max(float(t.abs().max().item()) for _, _, t in tracks)
        if global_peak > TRUE_PEAK_CEILING:
            gain = TRUE_PEAK_CEILING / global_peak
            clip_gain_db = 20.0 * float(np.log10(gain))
            tracks = [(fn, lbl, t * gain) for fn, lbl, t in tracks]

    exported_files: List[Path] = []
    stats_rows: List[Tuple[str, float, float, Path]] = []
    for fname_stem, label, tensor in tracks:
        out_path = bundle_dir / f"{fname_stem}.{ext}"
        write_audio(out_path, tensor, out_sr, subtype)
        rms_db, peak_db = _signal_stats(np, tensor)
        stats_rows.append((label, rms_db, peak_db, out_path))
        exported_files.append(out_path)

    duration_sec = n_samples / float(out_sr)
    readme_path = bundle_dir / "FL_Studio_Kullanim.txt"
    bpm_str = f"~{bpm:.1f} BPM (otomatik tahmin — gerekirse FL Studio'da elle doğrulayın)" if bpm else "Belirlenemedi"
    gain_str = f"{clip_gain_db:.2f} dB (tüm kanallara eşit uygulandı, klip önlendi)" if clip_gain_db < 0 else "0.00 dB (klip yok)"

    lines = [
        "DeFormer FL Studio Kanal Paketi",
        "===============================",
        f"Kaynak dosya     : {song_path.name}",
        f"Mod              : {EXPORT_MODES[mode][0]}",
        f"Örnekleme hızı   : {out_sr} Hz" + (f" (kaynak: {sr} Hz)" if out_sr != sr else ""),
        f"Tahmini tempo    : {bpm_str}",
        f"Süre             : {duration_sec:.2f} sn ({format_duration(duration_sec)})",
        f"Örnek sayısı     : {n_samples}",
        f"Çıktı formatı    : {fmt_label}",
        f"Headroom koruması: {gain_str}",
        f"Residual dahil   : {'Evet (tüm kanalların toplamı = orijinal parça)' if (mode != 'custom' or include_residual) else 'Hayır'}",
        "",
        "Dışa Aktarılan Kanallar (RMS / Peak):",
    ]
    for label, rms_db, peak_db, fpath in stats_rows:
        lines.append(f"  - {fpath.name:28s} | {label:36s} | RMS: {rms_db:7.2f} dBFS | Peak: {peak_db:7.2f} dBFS")

    if pruned_slots:
        lines.append("")
        lines.append(f"Sessiz olduğu için elenen kanallar (eşik: {silence_threshold_db:.0f} dBFS):")
        for slot, rms_db in pruned_slots:
            lines.append(f"  - {STEM_LABEL.get(slot, slot)} ({slot}): {rms_db:.2f} dBFS")
        if include_residual:
            lines.append("  (Enerjileri toplam korunumu için 99_Residual_Other içine dahil edildi.)")

    lines.extend([
        "",
        "FL Studio'da Kullanma Adımları:",
        f"1. FL Studio'da yeni bir proje açın ve sample rate değerini eşleştirin:",
        f"   Options -> Audio Settings -> Sample rate: {out_sr} Hz",
        f"2. İsterseniz proje temposunu (yaklaşık {bpm:.1f} BPM) üst panelden ayarlayın." if bpm else "2. Gerekirse proje temposunu üst panelden ayarlayın.",
        "3. Bu klasördeki ses dosyalarını seçip doğrudan Playlist'in sol tarafındaki boş",
        "   Track başlıklarının üzerine sürükleyip bırakın. Tüm kanallar 0:00 noktasında",
        "   tam örnek (sample) hizalı olarak açılacaktır.",
        "4. Her kanalı ayrı Mixer kanalına bağlamak için Playlist başlığına sağ tık ->",
        "   Track mode -> Audio track seçeneğini kullanabilirsiniz.",
        "5. Bu klasördeki FL_Studio_Kullanim.txt dosyasını Playlist'e sürüklemeyin.",
    ])
    readme_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    exported_files.append(readme_path)

    zip_path: Optional[Path] = None
    if make_zip:
        zip_path = out_root / f"{song_path.stem}_FL.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for fpath in exported_files:
                zf.write(fpath, arcname=f"{bundle_dir.name}/{fpath.name}")

    return ExportReport(
        bundle_dir=bundle_dir,
        zip_path=zip_path,
        sample_rate=out_sr,
        n_samples=n_samples,
        duration_sec=duration_sec,
        estimated_bpm=bpm,
        clip_gain_db=clip_gain_db,
        stats_rows=stats_rows,
        pruned_slots=pruned_slots,
    )
