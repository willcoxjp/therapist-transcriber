# Session Transcriber

Fully offline desktop app that transcribes therapy session recordings where the therapist and patient are on separate stereo channels.

## What It Does

1. Takes a **stereo audio file** (left channel = therapist, right channel = patient)
2. Splits the channels into two mono files
3. Transcribes each channel locally using [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (no internet required)
4. Merges both transcripts into one chronological text file with speaker labels and timestamps

## HIPAA Compliance

- All processing happens locally on your machine — **no audio data is ever sent over the network**
- No API keys, no cloud services, no telemetry
- Temporary files are cleaned up automatically after each run
- The only network call is the **first-run model download** (~140 MB for the "base" model). After that, the model is cached locally at `~/.cache/huggingface/hub/`. For strict offline environments, pre-download on a connected machine and copy the cache folder.

## Project Structure

```
therapist-transcriber/
    main.py                  # Entry point — launches GUI
    gui.py                   # tkinter GUI (file browse, model picker, progress log)
    transcriber.py           # Core logic: channel split, transcription, merge
    generate_test_audio.py   # Generates a short stereo test WAV using Windows TTS
    requirements.txt         # Dependencies (just faster-whisper)
    transcripts/             # Output folder (auto-created on first run)
```

## Dependencies

Single dependency — everything else is transitive:

- **faster-whisper** — local Whisper inference via CTranslate2 (4x faster than openai-whisper, int8 CPU support)
  - Pulls in: `ctranslate2`, `av` (PyAV for audio processing), `tokenizers`, `onnxruntime`
- **pyttsx3** — only needed for `generate_test_audio.py` (not required for the main app)

No system ffmpeg installation required — PyAV bundles its own.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

1. Click **Browse** and select a stereo audio file (.wav, .mp3, .flac, etc.)
2. Choose a **model size** (base is recommended for speed/accuracy balance)
3. Click **Run Transcription**
4. Output is saved to `transcripts/<filename>_<date>_<time>.txt`

### Channel Convention

| Channel | Speaker   |
|---------|-----------|
| Left    | Therapist |
| Right   | Patient   |

### Model Sizes

| Model  | Speed    | Accuracy | Download Size |
|--------|----------|----------|---------------|
| Tiny   | Fastest  | Lower    | ~75 MB        |
| Base   | Fast     | Good     | ~140 MB       |
| Small  | Moderate | Better   | ~460 MB       |
| Medium | Slow     | High     | ~1.5 GB       |
| Large  | Slowest  | Best     | ~3 GB         |

## Output Format

```
[00:00:00] Therapist:
Hello, how are you feeling today?

[00:00:03] Patient:
I've been feeling anxious lately.

[00:00:08] Therapist:
Can you tell me more about that?
```

## Generating Test Audio

To create a short stereo test file using Windows TTS:

```bash
pip install pyttsx3
python generate_test_audio.py
```

This creates `test_session.wav` with two TTS voices on separate channels.

## Technical Details

- **Audio splitting**: PyAV (bundled with faster-whisper) splits stereo to two 16 kHz mono WAVs
- **Transcription**: faster-whisper with `beam_size=5`, `vad_filter=True`, `compute_type=int8` (CPU optimized)
- **Merge algorithm**: Two-pointer merge of two time-sorted segment lists — O(n+m), no alignment correction needed since both channels share the same absolute timeline
- **GUI threading**: Transcription runs in a background thread; progress updates via `tkinter.after()` for thread safety

## Packaging (Future)

For distributing as a standalone app:

```bash
pip install pyinstaller
pyinstaller --onefile --windowed --name "SessionTranscriber" main.py
```

Target platforms: Windows and macOS (all dependencies are cross-platform).
