"""
Therapist Session Transcriber
Fully offline stereo-to-transcript tool for HIPAA-compliant environments.
"""

import sys
import tkinter as tk


def check_dependencies():
    """Verify critical imports before launching the GUI."""
    errors = []

    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        errors.append(
            "faster-whisper is not installed.\n"
            "  Run: pip install faster-whisper"
        )

    try:
        import av  # noqa: F401
    except ImportError:
        errors.append(
            "PyAV is not installed.\n"
            "  Run: pip install av"
        )

    if errors:
        root = tk.Tk()
        root.withdraw()
        from tkinter import messagebox
        messagebox.showerror(
            "Missing Dependencies",
            "The following dependencies are missing:\n\n"
            + "\n\n".join(errors),
        )
        sys.exit(1)


def main():
    check_dependencies()

    from gui import TranscriberApp

    root = tk.Tk()
    TranscriberApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
