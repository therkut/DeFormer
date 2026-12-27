"""DeFormer FL Studio kanal ayirici — masaustu arayuzu (Tkinter) ve komut satiri araci.

Kullanim ornekleri (PowerShell):
    # Masaustu arayuzunu ac (sistem Python'u veya .venv fark etmez):
    python .\\run_separate.py

    # FL Studio 4-Stem Klasik (Vokal / Davul / Bas / Diger):
    python .\\run_separate.py data\\telliturnam.wav --mode fl4 --fl-zip

    # Akapella + Enstrumantal (en hizli mod):
    python .\\run_separate.py data\\telliturnam.wav --mode acapella --model s --fl-zip
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
VENV_PYTHON = VENV_DIR / "Scripts" / "python.exe"
DEFAULT_CKPT_DIR = ROOT / "checkpoints"
DEFAULT_CKPT_M = DEFAULT_CKPT_DIR / "deformer_m.pt"
DEFAULT_CKPT_S = DEFAULT_CKPT_DIR / "deformer_s.pt"
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_OUT_DIR = ROOT / "separated"
SETTINGS_FILE = ROOT / "configs" / "gui_settings.json"
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".aiff", ".aif"}


def _ensure_venv() -> None:
    if (
        os.environ.get("DEFORMER_REEXEC") != "1"
        and VENV_PYTHON.is_file()
        and Path(sys.prefix).resolve() != VENV_DIR.resolve()
    ):
        env = dict(os.environ)
        env["DEFORMER_REEXEC"] = "1"
        sys.exit(subprocess.call([str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]], env=env))


def _require_deps():
    try:
        import torch
        from deformer import SLOT_NAMES, Separator, load_model, read_audio
        from fl_export import (
            EXPORT_MODES,
            FORMAT_SPECS,
            ORDERED_SLOTS,
            OVERLAP_OPTIONS,
            SAMPLE_RATE_OPTIONS,
            SILENCE_PRUNE_OPTIONS,
            STEM_LABEL,
            STEM_META,
            export_fl_bundle,
            format_duration,
            required_slots_for_mode,
        )
        return (
            torch,
            SLOT_NAMES,
            Separator,
            load_model,
            read_audio,
            EXPORT_MODES,
            FORMAT_SPECS,
            ORDERED_SLOTS,
            OVERLAP_OPTIONS,
            SAMPLE_RATE_OPTIONS,
            SILENCE_PRUNE_OPTIONS,
            STEM_LABEL,
            STEM_META,
            export_fl_bundle,
            format_duration,
            required_slots_for_mode,
        )
    except ImportError as exc:
        print(
            f"Gerekli paket bulunamadi ({exc}).\n"
            f"Lutfen proje sanal ortami ile calistirin:\n"
            f"  {VENV_PYTHON} {Path(__file__).name} ...",
            file=sys.stderr,
        )
        sys.exit(1)


def _model_presets() -> List[Tuple[str, str]]:
    presets: List[Tuple[str, str]] = []
    if DEFAULT_CKPT_M.is_file():
        presets.append(("DeFormer-M (Stüdyo Kalite — 152.5M)", str(DEFAULT_CKPT_M)))
    if DEFAULT_CKPT_S.is_file():
        presets.append(("DeFormer-S (Hızlı — ~3.5x, 46M)", str(DEFAULT_CKPT_S)))
    if DEFAULT_CKPT_DIR.is_dir():
        known = {p for _, p in presets}
        for pt in sorted(DEFAULT_CKPT_DIR.glob("*.pt")):
            if str(pt) not in known:
                presets.append((pt.name, str(pt)))
    if not presets:
        presets.append(("DeFormer-M (varsayılan)", str(DEFAULT_CKPT_M)))
    return presets


def _load_settings() -> dict:
    if SETTINGS_FILE.is_file():
        try:
            return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_settings(data: dict) -> None:
    try:
        SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _collect_inputs(raw_inputs: Sequence[Path]) -> List[Path]:
    targets = list(raw_inputs) if raw_inputs else [DEFAULT_DATA_DIR]
    files: List[Path] = []
    for item in targets:
        if item.is_dir():
            found = sorted(p for p in item.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
            files.extend(found)
        elif item.is_file():
            files.append(item)
        else:
            print(f"Uyari: bulunamadi, atlaniyor -> {item}", file=sys.stderr)
    return files


def _launch_gui() -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    (
        torch,
        _,
        Separator,
        load_model,
        read_audio,
        EXPORT_MODES,
        FORMAT_SPECS,
        ORDERED_SLOTS,
        OVERLAP_OPTIONS,
        SAMPLE_RATE_OPTIONS,
        SILENCE_PRUNE_OPTIONS,
        _,
        STEM_META,
        export_fl_bundle,
        format_duration,
        required_slots_for_mode,
    ) = _require_deps()

    saved = _load_settings()
    model_presets = _model_presets()
    preset_label_to_path = {lbl: p for lbl, p in model_presets}
    path_to_preset_label = {p: lbl for lbl, p in model_presets}

    class DeFormerApp:
        def __init__(self, root: tk.Tk):
            self.root = root
            self.root.title("DeFormer — FL Studio Kanal Ayırıcı (Pro)")
            self.root.geometry("860x810")
            self.root.minsize(760, 700)

            style = ttk.Style(self.root)
            for theme in ("vista", "xpnative", "clam"):
                if theme in style.theme_names():
                    style.theme_use(theme)
                    break

            self.files: List[Path] = []
            self.msg_queue: queue.Queue = queue.Queue()
            self.cancel_event = threading.Event()
            self.worker: Optional[threading.Thread] = None
            self.model_cache: Dict[Tuple[str, str], object] = {}
            self.last_output_dir: Path = Path(saved.get("out_dir") or str(DEFAULT_OUT_DIR))
            self.stem_checks: Dict[str, ttk.Checkbutton] = {}

            self.out_var = tk.StringVar(value=str(self.last_output_dir))
            default_ckpt = saved.get("ckpt") or model_presets[0][1]
            self.ckpt_var = tk.StringVar(value=path_to_preset_label.get(default_ckpt, default_ckpt))

            saved_mode = saved.get("mode", "custom")
            if saved_mode not in EXPORT_MODES:
                saved_mode = "custom"
            self.mode_key_by_label = {v[0]: k for k, v in EXPORT_MODES.items()}
            self.mode_label_var = tk.StringVar(value=EXPORT_MODES[saved_mode][0])
            self.mode_desc_var = tk.StringVar(value=EXPORT_MODES[saved_mode][1])

            saved_fmt = saved.get("audio_format", "wav24")
            if saved_fmt not in FORMAT_SPECS:
                saved_fmt = "wav24"
            self.fmt_label_var = tk.StringVar(value=FORMAT_SPECS[saved_fmt][2])

            saved_overlap = float(saved.get("overlap", 0.50))
            ov_label = next((l for v, l in OVERLAP_OPTIONS if abs(v - saved_overlap) < 1e-3), OVERLAP_OPTIONS[0][1])
            self.overlap_label_var = tk.StringVar(value=ov_label)

            saved_sr = int(saved.get("target_sr", 0))
            sr_label = next((l for v, l in SAMPLE_RATE_OPTIONS if v == saved_sr), SAMPLE_RATE_OPTIONS[0][1])
            self.sr_label_var = tk.StringVar(value=sr_label)

            saved_prune = saved.get("silence_threshold_db", -55.0)
            pr_label = next((l for v, l in SILENCE_PRUNE_OPTIONS if v == saved_prune), SILENCE_PRUNE_OPTIONS[0][1])
            self.prune_label_var = tk.StringVar(value=pr_label)

            self.zip_var = tk.BooleanVar(value=bool(saved.get("make_zip", True)))
            self.residual_var = tk.BooleanVar(value=bool(saved.get("include_residual", True)))
            self.status_var = tk.StringVar(value="Hazır. Dosya, mod ve enstrüman seçip 'Ayrıştırmayı Başlat'a tıklayın.")
            self.progress_var = tk.DoubleVar(value=0.0)

            self.device_map: Dict[str, str] = {}
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                cuda_label = f"GPU (CUDA) — {gpu_name}"
                self.device_map[cuda_label] = "cuda"
                default_dev = cuda_label
            else:
                default_dev = "CPU"
            self.device_map["CPU"] = "cpu"
            self.device_var = tk.StringVar(value=default_dev)

            saved_slots = set(saved.get("selected_slots", ORDERED_SLOTS))
            self.stem_vars: Dict[str, tk.BooleanVar] = {
                slot: tk.BooleanVar(value=(slot in saved_slots)) for slot in ORDERED_SLOTS
            }

            self._build_ui()
            self._on_mode_changed()
            self.root.protocol("WM_DELETE_WINDOW", self._on_close)
            self.root.after(100, self._poll_queue)

        def _build_ui(self) -> None:
            main = ttk.Frame(self.root, padding=12)
            main.pack(fill=tk.BOTH, expand=True)

            # 1. Dosya Secimi
            files_box = ttk.LabelFrame(main, text="1. Ses Dosyaları", padding=8)
            files_box.pack(fill=tk.X, pady=(0, 8))

            list_row = ttk.Frame(files_box)
            list_row.pack(fill=tk.X)

            self.file_list = tk.Listbox(list_row, height=4, selectmode=tk.EXTENDED, font=("Segoe UI", 9))
            file_scroll = ttk.Scrollbar(list_row, orient=tk.VERTICAL, command=self.file_list.yview)
            self.file_list.configure(yscrollcommand=file_scroll.set)
            self.file_list.pack(side=tk.LEFT, fill=tk.X, expand=True)
            file_scroll.pack(side=tk.LEFT, fill=tk.Y)

            btn_col = ttk.Frame(list_row, padding=(8, 0, 0, 0))
            btn_col.pack(side=tk.LEFT, fill=tk.Y)
            ttk.Button(btn_col, text="Dosya Ekle...", width=15, command=self.add_files).pack(pady=(0, 4))
            ttk.Button(btn_col, text="Seçiliyi Çıkar", width=15, command=self.remove_selected_files).pack(pady=(0, 4))
            ttk.Button(btn_col, text="Listeyi Temizle", width=15, command=self.clear_files).pack()

            # 2. Cikti ve Model
            paths_box = ttk.LabelFrame(main, text="2. Çıktı Klasörü ve Model", padding=8)
            paths_box.pack(fill=tk.X, pady=(0, 8))
            paths_box.columnconfigure(1, weight=1)

            ttk.Label(paths_box, text="Çıktı Klasörü:").grid(row=0, column=0, sticky=tk.W, padx=(0, 8), pady=2)
            ttk.Entry(paths_box, textvariable=self.out_var).grid(row=0, column=1, sticky=tk.EW, pady=2)
            ttk.Button(paths_box, text="Seç...", width=10, command=self.choose_out_dir).grid(row=0, column=2, padx=(6, 0), pady=2)

            ttk.Label(paths_box, text="Model:").grid(row=1, column=0, sticky=tk.W, padx=(0, 8), pady=2)
            self.ckpt_combo = ttk.Combobox(
                paths_box,
                textvariable=self.ckpt_var,
                values=[lbl for lbl, _ in model_presets],
            )
            self.ckpt_combo.grid(row=1, column=1, sticky=tk.EW, pady=2)
            ttk.Button(paths_box, text="Gözat...", width=10, command=self.choose_ckpt).grid(row=1, column=2, padx=(6, 0), pady=2)

            # 3. Mod ve Enstruman Secimi
            stems_box = ttk.LabelFrame(main, text="3. FL Studio Çıktı Modu ve Enstrümanlar", padding=8)
            stems_box.pack(fill=tk.X, pady=(0, 8))

            mode_row = ttk.Frame(stems_box)
            mode_row.pack(fill=tk.X, pady=(0, 4))
            ttk.Label(mode_row, text="Çıktı Modu:").pack(side=tk.LEFT, padx=(0, 8))
            self.mode_combo = ttk.Combobox(
                mode_row,
                textvariable=self.mode_label_var,
                values=[v[0] for v in EXPORT_MODES.values()],
                state="readonly",
                width=34,
            )
            self.mode_combo.pack(side=tk.LEFT)
            self.mode_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_mode_changed())

            ttk.Label(stems_box, textvariable=self.mode_desc_var, foreground="#444444", font=("Segoe UI", 8)).pack(
                anchor=tk.W, pady=(0, 6)
            )

            self.preset_row = ttk.Frame(stems_box)
            self.preset_row.pack(fill=tk.X, pady=(0, 6))
            self.preset_btns = [
                ttk.Button(self.preset_row, text="Tümünü Seç", command=lambda: self.apply_preset("all")),
                ttk.Button(self.preset_row, text="Hiçbirini Seçme", command=lambda: self.apply_preset("none")),
                ttk.Button(self.preset_row, text="Vokal + Davul + Bas", command=lambda: self.apply_preset("vdb")),
                ttk.Button(self.preset_row, text="Sadece Vokal", command=lambda: self.apply_preset("vocals")),
            ]
            for b in self.preset_btns:
                b.pack(side=tk.LEFT, padx=(0, 6))

            grid = ttk.Frame(stems_box)
            grid.pack(fill=tk.X)
            for idx, (slot, _, label) in enumerate(STEM_META):
                r, c = divmod(idx, 3)
                grid.columnconfigure(c, weight=1)
                cb = ttk.Checkbutton(grid, text=f"{label} ({slot})", variable=self.stem_vars[slot])
                cb.grid(row=r, column=c, sticky=tk.W, padx=6, pady=2)
                self.stem_checks[slot] = cb

            # 4. FL Studio ve DSP Ayarlari
            opts_box = ttk.LabelFrame(main, text="4. FL Studio ve DSP Ayarları", padding=8)
            opts_box.pack(fill=tk.X, pady=(0, 8))
            opts_box.columnconfigure(1, weight=1)
            opts_box.columnconfigure(3, weight=1)

            ttk.Label(opts_box, text="Ses Formatı:").grid(row=0, column=0, sticky=tk.W, padx=(0, 6), pady=3)
            ttk.Combobox(
                opts_box,
                textvariable=self.fmt_label_var,
                values=[spec[2] for spec in FORMAT_SPECS.values()],
                state="readonly",
            ).grid(row=0, column=1, sticky=tk.EW, padx=(0, 12), pady=3)

            ttk.Label(opts_box, text="Örnekleme Hızı:").grid(row=0, column=2, sticky=tk.W, padx=(0, 6), pady=3)
            ttk.Combobox(
                opts_box,
                textvariable=self.sr_label_var,
                values=[lbl for _, lbl in SAMPLE_RATE_OPTIONS],
                state="readonly",
            ).grid(row=0, column=3, sticky=tk.EW, pady=3)

            ttk.Label(opts_box, text="Örtüşme (Overlap):").grid(row=1, column=0, sticky=tk.W, padx=(0, 6), pady=3)
            ttk.Combobox(
                opts_box,
                textvariable=self.overlap_label_var,
                values=[lbl for _, lbl in OVERLAP_OPTIONS],
                state="readonly",
            ).grid(row=1, column=1, sticky=tk.EW, padx=(0, 12), pady=3)

            ttk.Label(opts_box, text="Sessiz Kanal Eleme:").grid(row=1, column=2, sticky=tk.W, padx=(0, 6), pady=3)
            self.prune_combo = ttk.Combobox(
                opts_box,
                textvariable=self.prune_label_var,
                values=[lbl for _, lbl in SILENCE_PRUNE_OPTIONS],
                state="readonly",
            )
            self.prune_combo.grid(row=1, column=3, sticky=tk.EW, pady=3)

            ttk.Label(opts_box, text="Cihaz:").grid(row=2, column=0, sticky=tk.W, padx=(0, 6), pady=3)
            ttk.Combobox(
                opts_box,
                textvariable=self.device_var,
                values=list(self.device_map.keys()),
                state="readonly",
            ).grid(row=2, column=1, sticky=tk.EW, padx=(0, 12), pady=3)

            checks = ttk.Frame(opts_box)
            checks.grid(row=3, column=0, columnspan=4, sticky=tk.W, pady=(6, 0))
            ttk.Checkbutton(checks, text="FL Studio için .zip paketi de oluştur", variable=self.zip_var).pack(
                side=tk.LEFT, padx=(0, 16)
            )
            self.residual_cb = ttk.Checkbutton(
                checks,
                text="Kalan sesleri '99_Residual_Other' olarak ekle (%100 toplam korunumu)",
                variable=self.residual_var,
            )
            self.residual_cb.pack(side=tk.LEFT)

            # 5. Kontrol ve Ilerleme
            ctrl_row = ttk.Frame(main)
            ctrl_row.pack(fill=tk.X, pady=(0, 6))

            self.start_btn = ttk.Button(ctrl_row, text="Ayrıştırmayı Başlat", command=self.start_job)
            self.start_btn.pack(side=tk.LEFT, padx=(0, 8))
            self.cancel_btn = ttk.Button(ctrl_row, text="İptal", command=self.cancel_job, state=tk.DISABLED)
            self.cancel_btn.pack(side=tk.LEFT, padx=(0, 8))
            self.open_btn = ttk.Button(ctrl_row, text="Çıktı Klasörünü Aç", command=self.open_output_dir)
            self.open_btn.pack(side=tk.RIGHT)

            self.progress_bar = ttk.Progressbar(main, variable=self.progress_var, maximum=100.0, mode="determinate")
            self.progress_bar.pack(fill=tk.X, pady=(0, 4))
            ttk.Label(main, textvariable=self.status_var, font=("Segoe UI", 9)).pack(anchor=tk.W, pady=(0, 6))

            # 6. Log
            log_box = ttk.LabelFrame(main, text="İşlem Günlüğü", padding=6)
            log_box.pack(fill=tk.BOTH, expand=True)

            self.log_text = tk.Text(log_box, height=10, wrap=tk.WORD, state=tk.DISABLED, font=("Consolas", 9))
            log_scroll = ttk.Scrollbar(log_box, orient=tk.VERTICAL, command=self.log_text.yview)
            self.log_text.configure(yscrollcommand=log_scroll.set)
            self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            log_scroll.pack(side=tk.LEFT, fill=tk.Y)

        def _selected_mode(self) -> str:
            return self.mode_key_by_label.get(self.mode_label_var.get(), "custom")

        def _resolve_ckpt(self) -> str:
            val = self.ckpt_var.get().strip()
            return preset_label_to_path.get(val, val)

        def _on_mode_changed(self) -> None:
            mode = self._selected_mode()
            self.mode_desc_var.set(EXPORT_MODES[mode][1])
            is_custom = mode == "custom"
            state = tk.NORMAL if is_custom else tk.DISABLED
            for cb in self.stem_checks.values():
                cb.configure(state=state)
            for b in self.preset_btns:
                b.configure(state=state)
            self.residual_cb.configure(state=state)
            self.prune_combo.configure(state="readonly" if is_custom else tk.DISABLED)

        def _collect_settings(self) -> dict:
            return {
                "out_dir": self.out_var.get().strip() or str(DEFAULT_OUT_DIR),
                "ckpt": self._resolve_ckpt(),
                "mode": self._selected_mode(),
                "audio_format": self._selected_format_key(),
                "overlap": self._selected_overlap(),
                "target_sr": self._selected_sr(),
                "silence_threshold_db": self._selected_prune_db(),
                "make_zip": bool(self.zip_var.get()),
                "include_residual": bool(self.residual_var.get()),
                "selected_slots": [s for s in ORDERED_SLOTS if self.stem_vars[s].get()],
            }

        def _on_close(self) -> None:
            _save_settings(self._collect_settings())
            self.root.destroy()

        def _append_log(self, text: str) -> None:
            self.log_text.configure(state=tk.NORMAL)
            self.log_text.insert(tk.END, text + "\n")
            self.log_text.see(tk.END)
            self.log_text.configure(state=tk.DISABLED)

        def add_files(self) -> None:
            init_dir = str(DEFAULT_DATA_DIR if DEFAULT_DATA_DIR.is_dir() else ROOT)
            selected = filedialog.askopenfilenames(
                title="Ses dosyası seç",
                initialdir=init_dir,
                filetypes=[
                    ("Ses Dosyaları", "*.wav *.flac *.mp3 *.ogg *.aiff *.aif"),
                    ("Tüm Dosyalar", "*.*"),
                ],
            )
            existing = {p.resolve() for p in self.files}
            for item in selected:
                p = Path(item)
                if p.resolve() not in existing:
                    self.files.append(p)
                    existing.add(p.resolve())
                    self.file_list.insert(tk.END, str(p))

        def remove_selected_files(self) -> None:
            for idx in reversed(self.file_list.curselection()):
                self.file_list.delete(idx)
                del self.files[idx]

        def clear_files(self) -> None:
            self.file_list.delete(0, tk.END)
            self.files.clear()

        def choose_out_dir(self) -> None:
            chosen = filedialog.askdirectory(title="Çıktı klasörünü seç", initialdir=self.out_var.get() or str(ROOT))
            if chosen:
                self.out_var.set(chosen)

        def choose_ckpt(self) -> None:
            chosen = filedialog.askopenfilename(
                title="Model checkpoint (.pt) seç",
                initialdir=str(DEFAULT_CKPT_DIR if DEFAULT_CKPT_DIR.is_dir() else ROOT),
                filetypes=[("PyTorch Checkpoint", "*.pt *.pth"), ("Tüm Dosyalar", "*.*")],
            )
            if chosen:
                self.ckpt_var.set(path_to_preset_label.get(chosen, chosen))

        def apply_preset(self, preset: str) -> None:
            if preset == "all":
                chosen = set(ORDERED_SLOTS)
            elif preset == "none":
                chosen = set()
            elif preset == "vdb":
                chosen = {"vocals", "drums", "bass"}
            elif preset == "vocals":
                chosen = {"vocals"}
            else:
                return
            for slot, var in self.stem_vars.items():
                var.set(slot in chosen)

        def open_output_dir(self) -> None:
            target = self.last_output_dir if self.last_output_dir.exists() else Path(self.out_var.get())
            if not target.exists():
                target.mkdir(parents=True, exist_ok=True)
            try:
                os.startfile(str(target))
            except OSError as exc:
                messagebox.showerror("Klasör açılamadı", str(exc))

        def _selected_format_key(self) -> str:
            lbl = self.fmt_label_var.get()
            for key, spec in FORMAT_SPECS.items():
                if spec[2] == lbl:
                    return key
            return "wav24"

        def _selected_overlap(self) -> float:
            lbl = self.overlap_label_var.get()
            for val, opt_lbl in OVERLAP_OPTIONS:
                if opt_lbl == lbl:
                    return val
            return 0.50

        def _selected_sr(self) -> int:
            lbl = self.sr_label_var.get()
            for val, opt_lbl in SAMPLE_RATE_OPTIONS:
                if opt_lbl == lbl:
                    return val
            return 0

        def _selected_prune_db(self) -> Optional[float]:
            lbl = self.prune_label_var.get()
            for val, opt_lbl in SILENCE_PRUNE_OPTIONS:
                if opt_lbl == lbl:
                    return val
            return -55.0

        def _set_running(self, running: bool) -> None:
            self.start_btn.configure(state=tk.DISABLED if running else tk.NORMAL)
            self.cancel_btn.configure(state=tk.NORMAL if running else tk.DISABLED)

        def start_job(self) -> None:
            if self.worker is not None and self.worker.is_alive():
                return
            if not self.files:
                messagebox.showwarning("Dosya seçilmedi", "Lütfen en az bir ses dosyası ekleyin.")
                return
            mode = self._selected_mode()
            selected_slots = [s for s in ORDERED_SLOTS if self.stem_vars[s].get()]
            if mode == "custom" and not selected_slots:
                messagebox.showwarning("Enstrüman seçilmedi", "Lütfen ayrıştırılacak en az bir enstrüman işaretleyin.")
                return
            ckpt = self._resolve_ckpt()
            if not ckpt or (not ckpt.startswith(("http://", "https://")) and not Path(ckpt).is_file()):
                messagebox.showerror("Model bulunamadı", f"Checkpoint dosyası bulunamadı:\n{ckpt}")
                return

            settings = self._collect_settings()
            _save_settings(settings)

            params = {
                **settings,
                "files": list(self.files),
                "out_dir": Path(settings["out_dir"]),
                "device": self.device_map.get(self.device_var.get(), "cpu"),
                "required_slots": required_slots_for_mode(mode, selected_slots),
            }

            self.cancel_event.clear()
            self.progress_var.set(0.0)
            self.status_var.set("Model hazırlanıyor...")
            self._set_running(True)
            self.worker = threading.Thread(target=self._run_worker, args=(params,), daemon=True)
            self.worker.start()

        def cancel_job(self) -> None:
            if self.worker is not None and self.worker.is_alive():
                self.cancel_event.set()
                self.status_var.set("İptal isteniyor (mevcut pencere bitince duracak)...")
                self.cancel_btn.configure(state=tk.DISABLED)

        def _run_worker(self, params: dict) -> None:
            q = self.msg_queue
            try:
                ckpt = params["ckpt"]
                device = params["device"]
                cache_key = (ckpt, device)
                if cache_key in self.model_cache:
                    model = self.model_cache[cache_key]
                    q.put(("log", f"Model önbellekten alındı ({device})."))
                else:
                    q.put(("log", f"Model yükleniyor: {Path(ckpt).name} | cihaz: {device}"))
                    t_load = time.perf_counter()
                    model = load_model(ckpt, device)
                    self.model_cache[cache_key] = model
                    q.put(("log", f"Model hazır ({time.perf_counter() - t_load:.2f} sn)."))

                separator = Separator(model, overlap=params["overlap"], batch_size=1)
                files: List[Path] = params["files"]
                total_files = len(files)
                req_slots: List[str] = params["required_slots"]

                for f_idx, song_path in enumerate(files, start=1):
                    if self.cancel_event.is_set():
                        raise InterruptedError("Cancelled")

                    wav, sr = read_audio(song_path)
                    dur = wav.shape[-1] / float(sr)
                    q.put(("log", f"\n[{f_idx}/{total_files}] {song_path.name} ({dur:.2f} sn, {sr} Hz) — mod: {EXPORT_MODES[params['mode']][0]} ({len(req_slots)}/12 slot çözülüyor)"))
                    t_song = time.perf_counter()

                    def on_progress(done: int, total: int, _idx: int = f_idx, _name: str = song_path.name, _t0: float = t_song):
                        pct = ((_idx - 1) + (done / max(1, total))) / total_files * 100.0
                        elapsed = time.perf_counter() - _t0
                        eta = (elapsed / done) * (total - done) if done > 0 else 0.0
                        status = f"[{_idx}/{total_files}] {_name} — Pencere {done}/{total} (%{pct:.0f}) — Tahmini kalan: {format_duration(eta)}"
                        q.put(("progress", (pct, status)))

                    separated = separator.separate(
                        wav,
                        sr,
                        req_slots,
                        progress_cb=on_progress,
                        cancel_check=self.cancel_event.is_set,
                    )

                    report = export_fl_bundle(
                        song_path=song_path,
                        orig_wav=wav,
                        sr=sr,
                        separated_stems=separated,
                        selected_slots=params["selected_slots"],
                        out_root=params["out_dir"],
                        mode=params["mode"],
                        audio_format=params["audio_format"],
                        target_sr=params["target_sr"],
                        include_residual=params["include_residual"],
                        silence_threshold_db=params["silence_threshold_db"],
                        make_zip=params["make_zip"],
                    )
                    self.last_output_dir = report.bundle_dir
                    song_elapsed = time.perf_counter() - t_song
                    bpm_info = f" | Tahmini tempo: ~{report.estimated_bpm:.1f} BPM" if report.estimated_bpm else ""
                    gain_info = f" | Klip koruması: {report.clip_gain_db:.2f} dB" if report.clip_gain_db < 0 else ""
                    q.put(("log", f"Tamamlandı ({song_elapsed:.2f} sn){bpm_info}{gain_info} -> {report.bundle_dir}"))
                    if report.zip_path is not None:
                        q.put(("log", f"ZIP paketi -> {report.zip_path}"))
                    if report.pruned_slots:
                        pruned_txt = ", ".join(f"{s} ({db:.1f} dB)" for s, db in report.pruned_slots)
                        q.put(("log", f"Sessiz olduğu için elendi: {pruned_txt}"))
                    for _label, rms_db, peak_db, fpath in sorted(report.stats_rows, key=lambda r: r[1], reverse=True):
                        q.put(("log", f"  {fpath.name:28s} | RMS: {rms_db:7.2f} dBFS | Peak: {peak_db:7.2f} dBFS"))

                q.put(("done", (True, f"Tamamlandı! Çıktılar hazır: {self.last_output_dir}")))
            except InterruptedError:
                q.put(("done", (False, "İşlem kullanıcı tarafından iptal edildi.")))
            except Exception as exc:
                q.put(("error", str(exc)))

        def _poll_queue(self) -> None:
            try:
                while True:
                    kind, payload = self.msg_queue.get_nowait()
                    if kind == "log":
                        self._append_log(payload)
                    elif kind == "progress":
                        pct, status = payload
                        self.progress_var.set(pct)
                        self.status_var.set(status)
                    elif kind == "done":
                        ok, msg = payload
                        self._set_running(False)
                        if ok:
                            self.progress_var.set(100.0)
                        self.status_var.set(msg)
                        self._append_log(msg)
                        if ok:
                            messagebox.showinfo("Ayrıştırma Tamamlandı", msg)
                    elif kind == "error":
                        self._set_running(False)
                        self.status_var.set("Hata oluştu.")
                        self._append_log(f"HATA: {payload}")
                        messagebox.showerror("Ayrıştırma Hatası", payload)
            except queue.Empty:
                pass
            self.root.after(100, self._poll_queue)

    root = tk.Tk()
    DeFormerApp(root)
    root.mainloop()


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DeFormer FL Studio kanal ayirici (argumansiz calistirilirsa masaustu arayuzu acilir).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("inputs", nargs="*", type=Path, help="Ses dosyalari veya klasorler")
    p.add_argument("--gui", action="store_true", help="Masaustu arayuzunu ac")
    p.add_argument("--model", choices=["s", "m"], default=None, help="Hazir model secimi: s (hizli) veya m (kalite)")
    p.add_argument("--ckpt", default=None, help="Ozel model checkpoint yolu veya URL")
    p.add_argument("-o", "--out", type=Path, default=DEFAULT_OUT_DIR, help="Cikti klasoru (varsayilan: separated)")
    p.add_argument("--mode", choices=["custom", "fl4", "fl5", "acapella"], default="custom", help="FL Studio cikti modu")
    p.add_argument("--stems", default=None, help="custom modda virgulle ayrilmis kanal alt kumesi (or. vocals,drums,bass)")
    p.add_argument("--overlap", type=float, default=0.5, help="Pencere ortusme orani [0, 1) (varsayilan: 0.5)")
    p.add_argument("--batch-size", type=int, default=1, help="Her ileri gecisteki pencere sayisi (varsayilan: 1)")
    p.add_argument("--sample-rate", type=int, choices=[0, 44100, 48000], default=0, help="Hedef sample rate (0 = orijinal)")
    p.add_argument("--prune-db", type=float, default=None, help="custom modda bu RMS dBFS altindaki sessiz kanallari ele")
    p.add_argument("--device", default=None, help="Cihaz: cuda veya cpu (varsayilan: otomatik)")
    p.add_argument("--format", default="wav24", choices=["wav24", "wav32", "flac", "wav"], help="Cikti formati")
    p.add_argument("--residual", action="store_true", help="custom modda kalan sesleri 99_Residual_Other olarak kaydet")
    p.add_argument("--fl-zip", action="store_true", help="FL Studio icin .zip paketi de olustur")
    p.add_argument("--skip-existing", action="store_true", help="Cikti klasoru zaten varsa dosyayi atla")
    return p.parse_args(argv)


def _run_cli(args: argparse.Namespace) -> None:
    (
        torch,
        SLOT_NAMES,
        Separator,
        load_model,
        read_audio,
        EXPORT_MODES,
        _,
        ORDERED_SLOTS,
        _,
        _,
        _,
        _,
        _,
        export_fl_bundle,
        _,
        required_slots_for_mode,
    ) = _require_deps()

    if not 0.0 <= args.overlap < 1.0:
        sys.exit(f"Hata: --overlap [0, 1) araliginda olmali, verilen: {args.overlap}")

    ckpt = args.ckpt
    if not ckpt:
        if args.model == "s":
            ckpt = str(DEFAULT_CKPT_S)
        else:
            ckpt = str(DEFAULT_CKPT_M)

    audio_format = "wav32" if args.format == "wav" else args.format
    stems: Optional[List[str]] = None
    if args.stems:
        stems = [s.strip() for s in args.stems.split(",") if s.strip()]
        invalid = [s for s in stems if s not in SLOT_NAMES]
        if invalid:
            sys.exit(f"Hata: gecersiz kanal adi: {', '.join(invalid)}\nGecerli kanallar: {', '.join(SLOT_NAMES)}")
    selected_slots = stems or list(ORDERED_SLOTS)
    req_slots = required_slots_for_mode(args.mode, selected_slots)

    inputs = _collect_inputs(args.inputs)
    if not inputs:
        print("Islenecek ses dosyasi bulunamadi.")
        return

    todo: List[Path] = []
    for path in inputs:
        bundle_dir = args.out / f"{path.stem}_FL"
        readme = bundle_dir / "FL_Studio_Kullanim.txt"
        zip_ok = (not args.fl_zip) or (args.out / f"{path.stem}_FL.zip").exists()
        if args.skip_existing and readme.exists() and zip_ok:
            print(f"[atlandi] {path} (mevcut: {bundle_dir})")
        else:
            todo.append(path)

    if not todo:
        print("Tum dosyalar zaten ayrilmis.")
        return

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device_label = f"{device} ({torch.cuda.get_device_name(0)})" if (device.startswith("cuda") and torch.cuda.is_available()) else device
    print(f"Model yukleniyor: {ckpt} | cihaz: {device_label}", flush=True)
    t_load = time.perf_counter()
    model = load_model(ckpt, device)
    separator = Separator(model, overlap=args.overlap, batch_size=args.batch_size)
    print(f"Model hazir ({time.perf_counter() - t_load:.2f} sn)", flush=True)

    for idx, path in enumerate(todo, start=1):
        wav, sr = read_audio(path)
        duration = wav.shape[-1] / float(sr)
        print(f"\n[{idx}/{len(todo)}] {path} ({duration:.2f} sn, {sr} Hz) — mod: {EXPORT_MODES[args.mode][0]} ({len(req_slots)}/12 slot)", flush=True)
        t0 = time.perf_counter()
        result = separator.separate(
            wav,
            sr,
            req_slots,
            progress_cb=lambda d, t: print(f"  Pencere {d}/{t} (%{d/max(1,t)*100:.0f})", end="\r", flush=True),
        )
        print()
        report = export_fl_bundle(
            song_path=path,
            orig_wav=wav,
            sr=sr,
            separated_stems=result,
            selected_slots=selected_slots,
            out_root=args.out,
            mode=args.mode,
            audio_format=audio_format,
            target_sr=args.sample_rate,
            include_residual=args.residual,
            silence_threshold_db=args.prune_db,
            make_zip=args.fl_zip,
        )
        elapsed = time.perf_counter() - t0
        bpm_str = f" | ~{report.estimated_bpm:.1f} BPM" if report.estimated_bpm else ""
        gain_str = f" | Klip korumasi: {report.clip_gain_db:.2f} dB" if report.clip_gain_db < 0 else ""
        print(f"Tamamlandi ({elapsed:.2f} sn){bpm_str}{gain_str} -> {report.bundle_dir}", flush=True)
        if report.zip_path is not None:
            print(f"ZIP paketi -> {report.zip_path}", flush=True)
        if report.pruned_slots:
            print("Sessiz elenenler: " + ", ".join(f"{s} ({db:.1f} dB)" for s, db in report.pruned_slots))
        for _lbl, rms_db, peak_db, fpath in sorted(report.stats_rows, key=lambda r: r[1], reverse=True):
            print(f"  {fpath.name:28s} | RMS: {rms_db:7.2f} dBFS | Peak: {peak_db:7.2f} dBFS")


def main(argv: Optional[List[str]] = None) -> None:
    if argv is None:
        _ensure_venv()
    raw = sys.argv[1:] if argv is None else argv
    if not raw:
        _launch_gui()
        return
    args = _parse_args(raw)
    if args.gui:
        _launch_gui()
        return
    _run_cli(args)


if __name__ == "__main__":
    main()
