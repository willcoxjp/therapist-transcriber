"""
Generate a stereo WAV test file with TTS dialogue.

Left channel  = Therapist voice
Right channel = Patient voice

Uses pyttsx3 (offline TTS) to render each line to a temporary mono WAV,
then combines them into one stereo file with proper timing.
"""

import os
import shutil
import struct
import tempfile
import wave

import pyttsx3

# --- Dialogue script (timestamp_seconds, speaker, line) ---
SCRIPT = [
    (0.0, "therapist", "Hello, how are you?"),
    (2.5, "patient",   "I'm feeling anxious."),
]


def read_wav_samples(path: str) -> tuple[list[int], int, int]:
    """Read a WAV file and return (samples_list, sample_rate, sample_width)."""
    with wave.open(path, "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        fmt = f"<{len(raw) // 2}h"
        samples = list(struct.unpack(fmt, raw))
    elif sampwidth == 1:
        samples = [b - 128 for b in raw]
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth}")

    # If stereo, mix down to mono
    if n_channels == 2:
        mono = []
        for i in range(0, len(samples), 2):
            mono.append((samples[i] + samples[i + 1]) // 2)
        samples = mono

    return samples, framerate, sampwidth


def write_stereo_wav(
    path: str,
    left_samples: list[int],
    right_samples: list[int],
    sample_rate: int,
    sample_width: int = 2,
):
    """Write a stereo WAV file from two mono sample lists."""
    max_len = max(len(left_samples), len(right_samples))
    left_samples.extend([0] * (max_len - len(left_samples)))
    right_samples.extend([0] * (max_len - len(right_samples)))

    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)

        # Interleave left and right, write in chunks to avoid huge struct.pack
        chunk_size = 8192
        for start in range(0, max_len, chunk_size):
            end = min(start + chunk_size, max_len)
            interleaved = []
            for i in range(start, end):
                interleaved.append(max(-32768, min(32767, left_samples[i])))
                interleaved.append(max(-32768, min(32767, right_samples[i])))
            wf.writeframes(struct.pack(f"<{len(interleaved)}h", *interleaved))


def generate_test_file(output_path: str = "test_session.wav"):
    """Generate the stereo test WAV file from the dialogue script."""
    tmp_dir = tempfile.mkdtemp(prefix="tts_gen_")

    # Use ONE engine instance for all rendering to avoid Windows SAPI hangs
    engine = pyttsx3.init()
    voices = engine.getProperty("voices")

    therapist_voice = 0
    patient_voice = 1 if len(voices) > 1 else 0

    print(f"Available TTS voices: {len(voices)}")
    for i, v in enumerate(voices):
        tag = ""
        if i == therapist_voice:
            tag += " <- Therapist"
        if i == patient_voice:
            tag += " <- Patient"
        print(f"  [{i}] {v.name}{tag}")

    # Queue ALL lines into the single engine, then runAndWait once
    wav_paths: list[tuple[float, str, str]] = []

    print("\nQueuing dialogue lines for TTS...")
    for i, (timestamp, speaker, text) in enumerate(SCRIPT):
        wav_path = os.path.join(tmp_dir, f"line_{i:02d}.wav")
        voice_idx = therapist_voice if speaker == "therapist" else patient_voice
        rate = 140 if speaker == "therapist" else 160

        engine.setProperty("voice", voices[voice_idx].id)
        engine.setProperty("rate", rate)
        engine.save_to_file(text, wav_path)
        wav_paths.append((timestamp, speaker, wav_path))
        print(f"  [{timestamp:5.1f}s] {speaker}: {text[:60]}...")

    print("\nRendering all lines (this may take 30-60 seconds)...")
    engine.runAndWait()
    engine.stop()
    print("TTS rendering complete.")

    # Verify all files were created
    missing = [p for _, _, p in wav_paths if not os.path.exists(p)]
    if missing:
        print(f"WARNING: {len(missing)} files were not created:")
        for m in missing:
            print(f"  {m}")
        # Filter to only existing files
        wav_paths = [(t, s, p) for t, s, p in wav_paths if os.path.exists(p)]

    if not wav_paths:
        print("ERROR: No audio files were rendered. Aborting.")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return

    # Determine actual sample rate from the first rendered file
    _, actual_rate, sampwidth = read_wav_samples(wav_paths[0][2])
    print(f"\nSample rate: {actual_rate} Hz, sample width: {sampwidth} bytes")

    # Calculate total duration
    last_samples, _, _ = read_wav_samples(wav_paths[-1][2])
    total_seconds = wav_paths[-1][0] + len(last_samples) / actual_rate + 2.0
    total_samples = int(total_seconds * actual_rate)

    left_channel = [0] * total_samples   # therapist
    right_channel = [0] * total_samples  # patient

    print(f"Total duration: {total_seconds:.1f}s ({total_samples} samples)")
    print("\nPlacing clips on timeline...")

    for timestamp, speaker, wav_path in wav_paths:
        samples, _, _ = read_wav_samples(wav_path)
        start_idx = int(timestamp * actual_rate)
        channel = left_channel if speaker == "therapist" else right_channel

        end_idx = min(start_idx + len(samples), total_samples)
        for j, s in enumerate(samples[:end_idx - start_idx]):
            channel[start_idx + j] = s

    print(f"\nWriting stereo file: {output_path}")
    write_stereo_wav(output_path, left_channel, right_channel, actual_rate, sampwidth)

    shutil.rmtree(tmp_dir, ignore_errors=True)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Done! File size: {size_mb:.1f} MB")
    print(f"\nYou can now open Session Transcriber and select:\n  {os.path.abspath(output_path)}")


if __name__ == "__main__":
    generate_test_file()
