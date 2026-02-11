"""
tkinter GUI for the therapist session transcriber.
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from pathlib import Path

from transcriber import run_full_pipeline

AUDIO_EXTENSIONS = [
    ("Audio Files", "*.wav *.mp3 *.flac *.ogg *.m4a *.wma *.aac"),
    ("WAV Files", "*.wav"),
    ("All Files", "*.*"),
]

MODEL_OPTIONS = {
    "Tiny  — fastest, least accurate": "tiny",
    "Base  — fast, good accuracy": "base",
    "Small — moderate speed, better": "small",
    "Medium — slow, high accuracy": "medium",
    "Large — slowest, best accuracy": "large-v3",
}


class TranscriberApp:
    """Main application window."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Session Transcriber")
        self.root.geometry("720x520")
        self.root.minsize(600, 400)

        self.selected_file: str | None = None
        self._running = False

        self._build_ui()

    def _build_ui(self):
        # --- File selection ---
        file_frame = ttk.LabelFrame(self.root, text="Audio File", padding=10)
        file_frame.pack(fill=tk.X, padx=10, pady=(10, 5))

        self.file_label = ttk.Label(
            file_frame, text="No file selected", foreground="gray"
        )
        self.file_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.browse_btn = ttk.Button(
            file_frame, text="Browse...", command=self._on_browse
        )
        self.browse_btn.pack(side=tk.RIGHT)

        # --- Model selection ---
        model_frame = ttk.LabelFrame(self.root, text="Model Size", padding=10)
        model_frame.pack(fill=tk.X, padx=10, pady=5)

        self.model_var = tk.StringVar(value="Base  — fast, good accuracy")
        model_combo = ttk.Combobox(
            model_frame,
            textvariable=self.model_var,
            values=list(MODEL_OPTIONS.keys()),
            state="readonly",
            width=42,
        )
        model_combo.pack(side=tk.LEFT)

        ttk.Label(
            model_frame,
            text="Larger = slower but more accurate",
            foreground="gray",
        ).pack(side=tk.LEFT, padx=(15, 0))

        # --- Channel convention note ---
        note = ttk.Label(
            self.root,
            text="Channel convention:  Left = Therapist  |  Right = Patient",
            foreground="gray",
        )
        note.pack(pady=(2, 0))

        # --- Run button ---
        self.run_btn = ttk.Button(
            self.root, text="Run Transcription", command=self._on_run
        )
        self.run_btn.pack(pady=10)

        # --- Progress log ---
        log_frame = ttk.LabelFrame(self.root, text="Progress", padding=10)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(5, 10))

        self.log_text = scrolledtext.ScrolledText(
            log_frame, height=12, state=tk.DISABLED, wrap=tk.WORD, font=("Consolas", 9)
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)

    # ---- callbacks ----

    def _log(self, message: str):
        """Append a message to the log area. Thread-safe via root.after."""
        def _update():
            self.log_text.config(state=tk.NORMAL)
            self.log_text.insert(tk.END, message + "\n")
            self.log_text.see(tk.END)
            self.log_text.config(state=tk.DISABLED)
        self.root.after(0, _update)

    def _on_browse(self):
        path = filedialog.askopenfilename(
            title="Select a stereo audio file",
            filetypes=AUDIO_EXTENSIONS,
        )
        if path:
            self.selected_file = path
            self.file_label.config(text=Path(path).name, foreground="black")

    def _set_running(self, running: bool):
        self._running = running
        state = tk.DISABLED if running else tk.NORMAL
        self.run_btn.config(state=state)
        self.browse_btn.config(state=state)

    def _on_run(self):
        if not self.selected_file:
            messagebox.showwarning(
                "No file selected", "Please select an audio file first."
            )
            return

        model_label = self.model_var.get()
        model_size = MODEL_OPTIONS[model_label]

        # Clear log
        self.log_text.config(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.config(state=tk.DISABLED)

        self._set_running(True)

        thread = threading.Thread(
            target=self._run_transcription,
            args=(self.selected_file, model_size),
            daemon=True,
        )
        thread.start()

    def _run_transcription(self, file_path: str, model_size: str):
        """Runs in a background thread."""
        try:
            output = run_full_pipeline(
                input_path=file_path,
                model_size=model_size,
                on_progress=self._log,
            )
            self.root.after(0, lambda: messagebox.showinfo(
                "Complete", f"Transcript saved to:\n{output}"
            ))
        except FileNotFoundError as e:
            self._log(f"ERROR: {e}")
            self.root.after(0, lambda: messagebox.showerror("File Not Found", str(e)))
        except ValueError as e:
            self._log(f"ERROR: {e}")
            self.root.after(0, lambda: messagebox.showerror("Invalid Audio", str(e)))
        except Exception as e:
            self._log(f"ERROR: {e}")
            self.root.after(0, lambda: messagebox.showerror(
                "Error", f"Unexpected error:\n{e}"
            ))
        finally:
            self.root.after(0, lambda: self._set_running(False))
