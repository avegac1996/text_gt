"""Transcriptor en tiempo real: graba el audio de la PC (lo que suena en los
parlantes/audífonos) y/o el micrófono, y lo pasa a texto con Whisper local.

Botones: Play (empieza), Stop (termina y guarda el .txt) y Guardar (guarda el
.txt en cualquier momento). Los archivos quedan en la carpeta transcripciones/.
"""

from __future__ import annotations

import datetime as dt
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyaudiowpatch as pyaudio

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "transcripciones"
TARGET_RATE = 16000  # Whisper trabaja a 16 kHz mono

# Parámetros de segmentación por silencio
SILENCE_RMS = 0.006       # por debajo de esto se considera silencio
SILENCE_TO_CUT = 0.7      # segundos de silencio para cerrar una frase
MAX_CHUNK = 12.0          # corte forzado (segundos) aunque no haya silencio
MIN_SPEECH = 0.4          # descarta fragmentos con menos voz que esto

SOURCE_PC = "PC"
SOURCE_MIC = "Mic"


def to_mono_16k(data: np.ndarray, channels: int, rate: int) -> np.ndarray:
    """Convierte int16 intercalado a float32 mono 16 kHz."""
    audio = data.astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != TARGET_RATE and len(audio):
        n_out = int(round(len(audio) * TARGET_RATE / rate))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
    return audio


@dataclass
class Segment:
    when: dt.datetime
    source: str
    text: str


class Capture:
    """Abre un dispositivo de entrada y corta el audio en frases por silencio."""

    def __init__(self, pa: pyaudio.PyAudio, device: dict, source: str, out_q: queue.Queue):
        self.device = device
        self.source = source
        self.out_q = out_q
        self.channels = max(1, int(device["maxInputChannels"]))
        self.rate = int(device["defaultSampleRate"])
        self.raw_q: queue.Queue[np.ndarray] = queue.Queue()
        self.level = 0.0  # volumen actual (RMS), para el medidor de la interfaz
        self._running = threading.Event()
        self._stream = pa.open(
            format=pyaudio.paInt16,
            channels=self.channels,
            rate=self.rate,
            input=True,
            input_device_index=int(device["index"]),
            frames_per_buffer=int(self.rate * 0.1),
            stream_callback=self._callback,
            start=False,
        )
        self._thread = threading.Thread(target=self._segmenter, daemon=True)

    def _callback(self, in_data, frame_count, time_info, status):
        self.raw_q.put(np.frombuffer(in_data, dtype=np.int16).copy())
        return (None, pyaudio.paContinue)

    def start(self):
        self._running.set()
        self._stream.start_stream()
        self._thread.start()

    def stop(self):
        self._running.clear()
        try:
            self._stream.stop_stream()
            self._stream.close()
        except Exception:
            pass
        self._thread.join(timeout=5)

    def _segmenter(self):
        buf: list[np.ndarray] = []
        buf_len = 0.0
        speech_len = 0.0
        silence_len = 0.0
        started_at = None
        last_data = time.monotonic()

        def flush():
            nonlocal buf, buf_len, speech_len, silence_len, started_at
            if buf and speech_len >= MIN_SPEECH:
                self.out_q.put((self.source, started_at or dt.datetime.now(), np.concatenate(buf)))
            buf, buf_len, speech_len, silence_len, started_at = [], 0.0, 0.0, 0.0, None

        while self._running.is_set() or not self.raw_q.empty():
            try:
                raw = self.raw_q.get(timeout=0.2)
            except queue.Empty:
                # El loopback no entrega datos cuando no suena nada:
                # si pasó tiempo sin audio, cerramos la frase pendiente.
                self.level = 0.0
                if buf and time.monotonic() - last_data > SILENCE_TO_CUT:
                    flush()
                continue
            last_data = time.monotonic()
            chunk = to_mono_16k(raw, self.channels, self.rate)
            if not len(chunk):
                continue
            dur = len(chunk) / TARGET_RATE
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            self.level = rms
            if rms >= SILENCE_RMS:
                if started_at is None:
                    started_at = dt.datetime.now()
                speech_len += dur
                silence_len = 0.0
            else:
                silence_len += dur
            if speech_len == 0.0:
                # aún no hay voz: no acumulamos silencio inicial
                continue
            buf.append(chunk)
            buf_len += dur
            if silence_len >= SILENCE_TO_CUT or buf_len >= MAX_CHUNK:
                flush()
        flush()


def find_loopback(pa: pyaudio.PyAudio) -> dict:
    """Dispositivo loopback de los parlantes/audífonos por defecto (WASAPI)."""
    wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
    speakers = pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
    if speakers.get("isLoopbackDevice"):
        return speakers
    for lb in pa.get_loopback_device_info_generator():
        if speakers["name"] in lb["name"]:
            return lb
    raise RuntimeError("No se encontró el dispositivo loopback de la salida de audio.")


def find_mic(pa: pyaudio.PyAudio) -> dict:
    return pa.get_default_input_device_info()


class Engine:
    """Captura + transcripción. Sin interfaz, para poder probarlo solo."""

    def __init__(self, on_segment, on_status=lambda s: None):
        self.on_segment = on_segment
        self.on_status = on_status
        self.model = None
        self.model_name = None
        self.segments: list[Segment] = []
        self.started_at: dt.datetime | None = None
        self._pa: pyaudio.PyAudio | None = None
        self._captures: list[Capture] = []
        self._chunks: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self._running = threading.Event()
        self._prompts: dict[str, str] = {}
        self._transcribing = False
        self.language: str | None = "es"

    def reset(self):
        """Empieza una transcripción en blanco (solo con la captura detenida)."""
        self.segments = []
        self.started_at = None
        self._prompts = {}

    def levels(self) -> dict[str, float]:
        return {c.source: c.level for c in list(self._captures)}

    def pending(self) -> int:
        """Fragmentos de audio esperando a ser transcritos."""
        return self._chunks.qsize() + (1 if self._transcribing else 0)

    # ---------- modelo ----------
    def load_model(self, name: str):
        if self.model is not None and self.model_name == name:
            return
        from faster_whisper import WhisperModel

        self.on_status(f"Cargando modelo '{name}' (la primera vez se descarga)...")
        self.model = WhisperModel(name, device="cpu", compute_type="int8",
                                  cpu_threads=max(1, (os.cpu_count() or 4) - 1))
        self.model_name = name

    # ---------- ciclo ----------
    def start(self, use_pc: bool, use_mic: bool, model_name: str, language: str | None):
        if not (use_pc or use_mic):
            raise RuntimeError("Elige al menos una fuente: audio de la PC o micrófono.")
        self.language = language
        self.load_model(model_name)
        self.segments = []
        self._prompts = {}
        self.started_at = dt.datetime.now()
        self._chunks = queue.Queue()
        self._pa = pyaudio.PyAudio()
        self._captures = []
        if use_pc:
            self._captures.append(Capture(self._pa, find_loopback(self._pa), SOURCE_PC, self._chunks))
        if use_mic:
            self._captures.append(Capture(self._pa, find_mic(self._pa), SOURCE_MIC, self._chunks))
        self._running.set()
        self._worker = threading.Thread(target=self._transcribe_loop, daemon=True)
        self._worker.start()
        for c in self._captures:
            c.start()
        names = ", ".join(f"{c.source}: {c.device['name']}" for c in self._captures)
        self.on_status(f"Grabando... ({names})")

    def stop(self):
        """Detiene la captura y espera a que termine de transcribir lo pendiente."""
        self.on_status("Deteniendo y terminando de transcribir lo pendiente...")
        for c in self._captures:
            c.stop()
        self._captures = []
        self._running.clear()
        if self._worker:
            self._worker.join()
            self._worker = None
        if self._pa:
            self._pa.terminate()
            self._pa = None

    def _transcribe_loop(self):
        while self._running.is_set() or not self._chunks.empty():
            try:
                source, when, audio = self._chunks.get(timeout=0.2)
            except queue.Empty:
                continue
            self._transcribing = True
            try:
                segs, _ = self.model.transcribe(
                    audio,
                    language=self.language,
                    beam_size=1,
                    vad_filter=True,
                    condition_on_previous_text=False,
                    initial_prompt=self._prompts.get(source) or None,
                )
                text = " ".join(s.text.strip() for s in segs).strip()
            except Exception as e:  # no cortar la grabación por un fragmento fallido
                self.on_status(f"Error transcribiendo: {e}")
                continue
            finally:
                self._transcribing = False
            if text:
                seg = Segment(when, source, text)
                self.segments.append(seg)
                self._prompts[source] = text[-200:]
                self.on_segment(seg)

    # ---------- guardado ----------
    def default_path(self) -> Path:
        start = self.started_at or dt.datetime.now()
        return OUT_DIR / f"transcripcion_{start:%Y-%m-%d_%H-%M-%S}.txt"

    def save(self, path: Path | None = None) -> Path:
        OUT_DIR.mkdir(exist_ok=True)
        start = self.started_at or dt.datetime.now()
        path = Path(path) if path else self.default_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"Transcripción - inicio {start:%Y-%m-%d %H:%M:%S}",
            f"Guardado {dt.datetime.now():%Y-%m-%d %H:%M:%S}",
            "",
        ]
        lines += [f"[{s.when:%H:%M:%S}] [{s.source}] {s.text}" for s in list(self.segments)]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path


# ======================= Interfaz =======================

CONFIG_FILE = BASE_DIR / "config.json"

LANGS = {"Español": "es", "Inglés": "en", "Portugués": "pt", "Francés": "fr", "Detectar": None}
MODELS = {"Rápido (base)": "base", "Equilibrado (small)": "small",
          "Preciso (medium)": "medium", "Muy preciso (large-v3)": "large-v3"}

# Colores
BG = "#f4f5f7"
CARD = "#ffffff"
INK = "#1d2330"
MUTED = "#6b7280"
GREEN = "#2e9d4f"
RED = "#d64545"
BLUE = "#2f6fd6"
GREY = "#c9ced6"
PC_COLOR = "#1f5fbf"
MIC_COLOR = "#1a7f37"


def load_config() -> dict:
    try:
        import json
        return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_config(cfg: dict):
    try:
        import json
        CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def run_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    cfg = load_config()
    root = tk.Tk()
    root.title("Transcriptor")
    root.geometry("820x620")
    root.minsize(600, 460)
    root.configure(bg=BG)

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    style.configure("TCombobox", padding=4)

    ui_q: queue.Queue = queue.Queue()
    engine = Engine(on_segment=lambda s: ui_q.put(("seg", s)),
                    on_status=lambda s: ui_q.put(("status", s)))
    state = {"recording": False, "busy": False, "t0": None, "words": 0,
             "save_path": None, "placeholder": True}

    # ---------------- encabezado ----------------
    head = tk.Frame(root, bg=BG, padx=18, pady=(14))
    head.pack(fill="x")
    tk.Label(head, text="Transcriptor", bg=BG, fg=INK,
             font=("Segoe UI", 16, "bold")).pack(side="left")
    pill = tk.Label(head, text="Listo", bg="#e2e4e8", fg=INK,
                    font=("Segoe UI", 10, "bold"), padx=12, pady=4)
    pill.pack(side="right")
    timer = tk.Label(head, text="", bg=BG, fg=MUTED, font=("Consolas", 12))
    timer.pack(side="right", padx=10)

    # ---------------- botones ----------------
    bar = tk.Frame(root, bg=BG, padx=18)
    bar.pack(fill="x")

    def big_button(parent, label, color, small=False):
        return tk.Button(parent, text=label, bg=color, fg="white", activebackground=color,
                         activeforeground="white", disabledforeground="#f0f0f0",
                         font=("Segoe UI", 10 if small else 13, "bold"), relief="flat", bd=0,
                         padx=12 if small else 22, pady=6 if small else 10, cursor="hand2")

    btn_play = big_button(bar, "▶  Play", GREEN)
    btn_stop = big_button(bar, "■  Stop", RED)
    btn_save = big_button(bar, "💾  Guardar", BLUE)
    btn_new = big_button(bar, "＋  Nuevo", "#6b5bd6")
    for b in (btn_play, btn_stop, btn_save, btn_new):
        b.pack(side="left", padx=(0, 10))
    btn_copy = tk.Button(bar, text="Copiar texto", relief="flat", bg="#e2e4e8", fg=INK,
                         activebackground="#d5d8de", padx=12, pady=6, cursor="hand2",
                         font=("Segoe UI", 10))
    btn_copy.pack(side="right")

    # ---------------- fuentes + opciones ----------------
    card = tk.Frame(root, bg=CARD, padx=14, pady=10, highlightthickness=1,
                    highlightbackground="#e3e6ea")
    card.pack(fill="x", padx=18, pady=(14, 0))

    var_pc = tk.BooleanVar(value=cfg.get("pc", True))
    var_mic = tk.BooleanVar(value=cfg.get("mic", False))
    meters: dict[str, tk.Canvas] = {}
    checks = []
    src_row = tk.Frame(card, bg=CARD)
    src_row.pack(fill="x")
    for source, label, var, color in ((SOURCE_PC, "Audio de la PC", var_pc, PC_COLOR),
                                      (SOURCE_MIC, "Micrófono", var_mic, MIC_COLOR)):
        box = tk.Frame(src_row, bg=CARD)
        box.pack(side="left", padx=(0, 24))
        cb = tk.Checkbutton(box, text=label, variable=var, bg=CARD, activebackground=CARD,
                            fg=INK, font=("Segoe UI", 11), cursor="hand2")
        cb.pack(side="left")
        checks.append(cb)
        m = tk.Canvas(box, width=90, height=8, bg="#eceef1", highlightthickness=0)
        m.pack(side="left", padx=(6, 0))
        m.create_rectangle(0, 0, 0, 8, fill=color, width=0, tags="bar")
        meters[source] = m

    opt_row = tk.Frame(src_row, bg=CARD)
    opt_row.pack(side="right")
    lang_name = next((k for k, v in LANGS.items() if v == cfg.get("lang", "es")), "Español")
    model_name = next((k for k, v in MODELS.items() if v == cfg.get("model", "small")),
                      "Equilibrado (small)")
    var_lang = tk.StringVar(value=lang_name)
    var_model = tk.StringVar(value=model_name)
    tk.Label(opt_row, text="Idioma", bg=CARD, fg=MUTED).pack(side="left", padx=(0, 4))
    cmb_lang = ttk.Combobox(opt_row, textvariable=var_lang, width=9, state="readonly",
                            values=list(LANGS))
    cmb_lang.pack(side="left")
    tk.Label(opt_row, text="Calidad", bg=CARD, fg=MUTED).pack(side="left", padx=(12, 4))
    cmb_model = ttk.Combobox(opt_row, textvariable=var_model, width=20, state="readonly",
                             values=list(MODELS))
    cmb_model.pack(side="left")

    # ---------------- aviso de guardado ----------------
    banner = tk.Frame(root, bg="#e6f4ea", padx=14, pady=8, highlightthickness=1,
                      highlightbackground="#b7dfc3")
    banner_msg = tk.Label(banner, text="", bg="#e6f4ea", fg="#14532d",
                          font=("Segoe UI", 10, "bold"), anchor="w", justify="left")
    banner_msg.pack(side="left", fill="x", expand=True)
    tk.Button(banner, text="✕", relief="flat", bg="#e6f4ea", fg="#14532d", bd=0,
              cursor="hand2", command=lambda: banner.pack_forget()).pack(side="right")
    btn_open_folder = tk.Button(banner, text="Abrir carpeta", relief="flat", bg="#cdebd6",
                                fg="#14532d", padx=10, cursor="hand2")
    btn_open_folder.pack(side="right", padx=(6, 8))
    btn_open_file = tk.Button(banner, text="Abrir archivo", relief="flat", bg="#cdebd6",
                              fg="#14532d", padx=10, cursor="hand2")
    btn_open_file.pack(side="right")

    # ---------------- texto ----------------
    text_box = tk.Frame(root, bg=CARD, highlightthickness=1, highlightbackground="#e3e6ea")
    text_box.pack(fill="both", expand=True, padx=18, pady=12)
    text = tk.Text(text_box, wrap="word", font=("Segoe UI", 12), relief="flat", bd=0,
                   padx=14, pady=12, bg=CARD, fg=INK, spacing3=6)
    scroll = ttk.Scrollbar(text_box, command=text.yview)
    text.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    text.pack(side="left", fill="both", expand=True)
    text.tag_config(SOURCE_PC, foreground=PC_COLOR, font=("Segoe UI", 11, "bold"))
    text.tag_config(SOURCE_MIC, foreground=MIC_COLOR, font=("Segoe UI", 11, "bold"))
    text.tag_config("time", foreground="#9aa0a8", font=("Consolas", 10))
    text.tag_config("hint", foreground="#9aa0a8", font=("Segoe UI", 12, "italic"))

    # ---------------- pie ----------------
    foot = tk.Frame(root, bg=BG, padx=18)
    foot.pack(fill="x", pady=(0, 12))
    status = tk.StringVar(value="")
    tk.Label(foot, textvariable=status, bg=BG, fg=MUTED, anchor="w").pack(side="left", fill="x", expand=True)
    tk.Label(foot, text="F5 Play/Stop  ·  Ctrl+S Guardar  ·  Ctrl+N Nuevo", bg=BG, fg="#a0a6ae").pack(side="right")

    # ---------------- lógica ----------------
    def show_hint(msg):
        text.config(state="normal")
        text.delete("1.0", "end")
        text.insert("end", msg, "hint")
        state["placeholder"] = True

    def set_pill(label, color, fg="white"):
        pill.config(text=label, bg=color, fg=fg)

    def set_controls():
        busy, rec = state["busy"], state["recording"]
        btn_play.config(state="disabled" if (busy or rec) else "normal",
                        bg=GREY if (busy or rec) else GREEN)
        btn_stop.config(state="normal" if (rec and not busy) else "disabled",
                        bg=RED if (rec and not busy) else GREY)
        can_save = not busy and bool(engine.segments)
        btn_save.config(state="normal" if can_save else "disabled", bg=BLUE if can_save else GREY)
        can_new = not busy and (rec or bool(engine.segments))
        btn_new.config(state="normal" if can_new else "disabled", bg="#6b5bd6" if can_new else GREY)
        lock = "disabled" if (busy or rec) else "normal"
        for cb in checks:
            cb.config(state=lock)
        for cmb in (cmb_lang, cmb_model):
            cmb.config(state="disabled" if (busy or rec) else "readonly")

    def remember():
        save_config({"pc": var_pc.get(), "mic": var_mic.get(),
                     "lang": LANGS[var_lang.get()], "model": MODELS[var_model.get()]})

    def show_saved(path: Path, auto: bool):
        banner_msg.config(text=("Guardado automáticamente: " if auto else "Guardado: ") + str(path))
        btn_open_file.config(command=lambda: os.startfile(path))
        btn_open_folder.config(command=lambda: os.startfile(path.parent))
        state["saved"] = True
        banner.pack(fill="x", padx=18, pady=(12, 0), before=text_box)
        status.set(f"Guardado en {path}")

    def do_save(auto=False):
        if state["busy"] and not auto:
            return
        if not engine.segments:
            if not auto:
                messagebox.showinfo("Guardar", "Todavía no hay texto para guardar.\n"
                                    "El texto aparece unos segundos después de que alguien habla.")
            return
        if auto:
            try:
                show_saved(engine.save(state["save_path"]), auto=True)
            except Exception as e:
                messagebox.showerror("Error al guardar", str(e))
            return
        default = Path(state["save_path"]) if state["save_path"] else engine.default_path()
        OUT_DIR.mkdir(exist_ok=True)
        chosen = filedialog.asksaveasfilename(
            title="Guardar transcripción", initialdir=str(default.parent),
            initialfile=default.name, defaultextension=".txt", filetypes=[("Texto", "*.txt")])
        if not chosen:
            return
        try:
            path = engine.save(Path(chosen))
        except Exception as e:
            messagebox.showerror("Error al guardar", str(e))
            return
        state["save_path"] = str(path)
        show_saved(path, auto=False)

    def play():
        if state["busy"] or state["recording"]:
            return
        if not (var_pc.get() or var_mic.get()):
            messagebox.showwarning("Fuente", "Marca 'Audio de la PC', 'Micrófono' o los dos.")
            return
        remember()
        state.update(busy=True, save_path=None, words=0, t0=None)
        if not state.get("keep_banner"):
            banner.pack_forget()
        state["keep_banner"] = False
        set_controls()
        set_pill("Preparando...", "#8a94a6")
        show_hint("Preparando... la primera vez se descarga el modelo y puede tardar un poco.")
        model, lang = MODELS[var_model.get()], LANGS[var_lang.get()]

        def work():
            try:
                engine.start(var_pc.get(), var_mic.get(), model, lang)
                ui_q.put(("started", None))
            except Exception as e:
                ui_q.put(("error", str(e)))

        threading.Thread(target=work, daemon=True).start()

    def stop():
        if not state["recording"] or state["busy"]:
            return
        state["busy"] = True
        set_controls()
        set_pill("Terminando...", "#b7791f")

        def work():
            engine.stop()
            ui_q.put(("stopped", None))

        threading.Thread(target=work, daemon=True).start()

    def clear_session():
        engine.reset()
        state.update(words=0, t0=None, save_path=None)
        timer.config(text="")
        set_pill("Listo", "#e2e4e8", fg=INK)
        show_hint("Nueva transcripción en blanco. Presiona Play (o F5) para empezar.")
        status.set("Listo.")
        set_controls()

    def new_session(_=None):
        """Nuevo: cierra la transcripción actual (guardada) y deja una en blanco."""
        if state["busy"]:
            return
        if state["recording"]:
            if not messagebox.askyesno(
                    "Nuevo", "Se detendrá y guardará la transcripción actual,\n"
                             "y empezará una nueva grabación. ¿Continuar?"):
                return
            state["restart"] = True
            stop()
            return
        if engine.segments and not state.get("saved"):
            if not messagebox.askyesno("Nuevo", "Hay texto sin guardar. ¿Descartarlo y empezar de nuevo?"):
                return
        banner.pack_forget()
        clear_session()

    def toggle(_=None):
        stop() if state["recording"] else play()

    def copy_text():
        if not engine.segments:
            return
        root.clipboard_clear()
        root.clipboard_append("\n".join(s.text for s in engine.segments))
        status.set("Texto copiado al portapapeles.")

    btn_play.config(command=play)
    btn_stop.config(command=stop)
    btn_save.config(command=do_save)
    btn_copy.config(command=copy_text)
    btn_new.config(command=new_session)
    root.bind("<F5>", toggle)
    root.bind("<Control-n>", new_session)
    root.bind("<Control-N>", new_session)
    root.bind("<Control-s>", lambda e: do_save())
    root.bind("<Control-S>", lambda e: do_save())

    def add_segment(seg: Segment):
        if state["placeholder"]:
            text.delete("1.0", "end")
            state["placeholder"] = False
        at_bottom = text.yview()[1] > 0.98
        text.insert("end", f"{seg.when:%H:%M:%S}  ", "time")
        text.insert("end", ("PC" if seg.source == SOURCE_PC else "Mic") + "  ", seg.source)
        text.insert("end", seg.text + "\n")
        if at_bottom:  # no saltar al final si el usuario está leyendo más arriba
            text.see("end")
        state["words"] += len(seg.text.split())
        state["saved"] = False

    def tick():
        # medidores de volumen
        levels = engine.levels() if state["recording"] else {}
        for source, canvas in meters.items():
            lvl = min(1.0, levels.get(source, 0.0) / 0.12)
            canvas.coords("bar", 0, 0, int(90 * lvl), 8)
        # cronómetro y actividad
        if state["recording"] and state["t0"]:
            secs = int(time.monotonic() - state["t0"])
            timer.config(text=f"{secs // 3600:02d}:{secs % 3600 // 60:02d}:{secs % 60:02d}")
        if state["recording"]:
            p = engine.pending()
            activity = f"Transcribiendo {p} fragmento{'s' if p != 1 else ''}..." if p else "Escuchando..."
            status.set(f"{activity}   ·   {state['words']} palabras")
        root.after(150, tick)

    def pump():
        try:
            while True:
                kind, val = ui_q.get_nowait()
                if kind == "seg":
                    add_segment(val)
                    set_controls()
                elif kind == "status":
                    if state["busy"] and not state["recording"]:
                        status.set(val)
                elif kind == "started":
                    state.update(busy=False, recording=True, t0=time.monotonic())
                    set_controls()
                    set_pill("● Grabando", RED)
                    show_hint("Escuchando... el texto aparece aquí unos segundos después de que alguien habla.")
                elif kind == "stopped":
                    state.update(busy=False, recording=False)
                    set_controls()
                    set_pill("Detenido", "#e2e4e8", fg=INK)
                    if engine.segments:
                        do_save(auto=True)  # siempre guarda al finalizar
                    else:
                        show_hint("No se detectó voz. No se guardó archivo.")
                        status.set("Detenido.")
                    if state.pop("restart", False):  # vino del botón Nuevo
                        if engine.segments and not state.get("saved"):
                            continue  # no se pudo guardar: no borrar el texto
                        clear_session()
                        state["keep_banner"] = True
                        play()
                elif kind == "error":
                    state.update(busy=False, recording=False)
                    set_controls()
                    set_pill("Error", RED)
                    status.set("Error: " + val)
                    messagebox.showerror("Error", val)
        except queue.Empty:
            pass
        root.after(100, pump)

    def on_close():
        remember()
        if state["recording"] or state["busy"]:
            if not messagebox.askyesno("Salir", "Está grabando. ¿Detener, guardar y salir?"):
                return
            engine.stop()
            if engine.segments:
                engine.save(state["save_path"])
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    show_hint("Elige la fuente y presiona Play (o F5).\n\n"
              "• Audio de la PC: todo lo que suena en tus parlantes o audífonos "
              "(reuniones, videos, llamadas).\n"
              "• Micrófono: lo que tú dices.\n\n"
              "Al presionar Stop se guarda un .txt en la carpeta 'transcripciones'.")
    set_controls()
    status.set("Listo.")
    pump()
    tick()
    root.mainloop()


if __name__ == "__main__":
    run_gui()
