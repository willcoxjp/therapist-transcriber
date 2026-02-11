"""
Core transcription logic.
Splits stereo audio into separate channels, transcribes each with
faster-whisper, and merges the results into one chronological transcript.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import av
import numpy as np
from faster_whisper import WhisperModel


@dataclass
class Utterance:
    """A single spoken segment with speaker label and timing."""
    speaker: str   # "Therapist" or "Patient"
    start: float   # seconds from beginning of recording
    end: float     # seconds
    text: str


def split_stereo_to_mono(input_path: str | Path) -> tuple[str, str]:
    """
    Split a stereo audio file into two temporary 16 kHz mono WAV files.

    Uses PyAV (bundled with faster-whisper) — no system ffmpeg needed.

    Returns (left_channel_path, right_channel_path).
    """
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Audio file not found: {input_path}")

    container = av.open(str(input_path))
    audio_stream = next(
        (s for s in container.streams if s.type == "audio"), None
    )
    if audio_stream is None:
        container.close()
        raise ValueError(f"No audio stream found in {input_path.name}")

    channels = audio_stream.channels
    if channels != 2:
        container.close()
        raise ValueError(
            f"Expected stereo (2 channels), got {channels} channel(s) "
            f"in {input_path.name}"
        )

    # Resampler to convert each channel to 16 kHz s16 mono (Whisper's format)
    resampler_left = av.AudioResampler(format="s16", layout="mono", rate=16000)
    resampler_right = av.AudioResampler(format="s16", layout="mono", rate=16000)

    tmp_dir = tempfile.mkdtemp(prefix="transcriber_")
    left_path = os.path.join(tmp_dir, "left.wav")
    right_path = os.path.join(tmp_dir, "right.wav")

    out_left = av.open(left_path, "w")
    out_right = av.open(right_path, "w")

    stream_left = out_left.add_stream("pcm_s16le", rate=16000)
    stream_left.layout = "mono"
    stream_right = out_right.add_stream("pcm_s16le", rate=16000)
    stream_right.layout = "mono"

    for frame in container.decode(audio=0):
        nd = frame.to_ndarray()

        # Determine channel layout: planar (2, N) vs interleaved (1, N*2)
        if nd.shape[0] == 2:
            left_samples = np.ascontiguousarray(nd[0:1, :])
            right_samples = np.ascontiguousarray(nd[1:2, :])
        else:
            flat = nd.flatten()
            left_samples = np.ascontiguousarray(flat[0::2].reshape(1, -1))
            right_samples = np.ascontiguousarray(flat[1::2].reshape(1, -1))

        # Build mono AudioFrames preserving the source format and rate
        left_frame = av.AudioFrame.from_ndarray(
            left_samples, format=frame.format.name, layout="mono"
        )
        left_frame.rate = frame.rate
        left_frame.pts = frame.pts

        right_frame = av.AudioFrame.from_ndarray(
            right_samples, format=frame.format.name, layout="mono"
        )
        right_frame.rate = frame.rate
        right_frame.pts = frame.pts

        # Resample to 16 kHz s16 and mux
        for resampled in resampler_left.resample(left_frame):
            for packet in stream_left.encode(resampled):
                out_left.mux(packet)

        for resampled in resampler_right.resample(right_frame):
            for packet in stream_right.encode(resampled):
                out_right.mux(packet)

    # Flush encoders
    for packet in stream_left.encode(None):
        out_left.mux(packet)
    for packet in stream_right.encode(None):
        out_right.mux(packet)

    out_left.close()
    out_right.close()
    container.close()

    return left_path, right_path


def transcribe_channel(
    model: WhisperModel,
    audio_path: str,
    speaker_label: str,
    on_progress: Callable[[str], None] | None = None,
) -> list[Utterance]:
    """Transcribe a mono audio file and return a list of Utterances."""
    if on_progress:
        on_progress(f"  Transcribing {speaker_label} channel...")

    segments, _info = model.transcribe(
        audio_path,
        beam_size=5,
        language="en",
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
    )

    utterances = []
    for i, segment in enumerate(segments):
        utterances.append(Utterance(
            speaker=speaker_label,
            start=segment.start,
            end=segment.end,
            text=segment.text.strip(),
        ))
        if on_progress and (i + 1) % 10 == 0:
            on_progress(
                f"  {speaker_label}: {i + 1} segments "
                f"({segment.end:.0f}s into audio)..."
            )

    if on_progress:
        on_progress(f"  {speaker_label}: done — {len(utterances)} segments.")

    return utterances


def merge_utterances(
    therapist_utts: list[Utterance],
    patient_utts: list[Utterance],
) -> list[Utterance]:
    """
    Merge two sorted-by-start-time utterance lists into one chronological list.
    Classic two-pointer merge; ties go to the therapist.
    """
    merged: list[Utterance] = []
    i, j = 0, 0

    while i < len(therapist_utts) and j < len(patient_utts):
        if therapist_utts[i].start <= patient_utts[j].start:
            merged.append(therapist_utts[i])
            i += 1
        else:
            merged.append(patient_utts[j])
            j += 1

    merged.extend(therapist_utts[i:])
    merged.extend(patient_utts[j:])
    return merged


def format_timestamp(seconds: float) -> str:
    """Convert seconds to HH:MM:SS."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def write_transcript(utterances: list[Utterance], output_path: str | Path) -> Path:
    """Write merged utterances to a formatted text file."""
    output_path = Path(output_path)
    lines: list[str] = []

    for utt in utterances:
        ts = format_timestamp(utt.start)
        lines.append(f"[{ts}] {utt.speaker}:")
        lines.append(utt.text)
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def generate_output_path(input_path: str | Path) -> Path:
    """Generate output path in a 'transcripts' subfolder with a timestamp.

    Example: session.wav -> transcripts/session_2026-02-10_14-30.txt
    """
    from datetime import datetime

    p = Path(input_path)
    transcripts_dir = Path(__file__).resolve().parent / "transcripts"
    transcripts_dir.mkdir(exist_ok=True)

    now = datetime.now().strftime("%Y-%m-%d_%H-%M")
    return transcripts_dir / f"{p.stem}_{now}.txt"


def cleanup_temp_files(*paths: str) -> None:
    """Remove the temporary directory containing channel files."""
    for p in paths:
        try:
            parent = os.path.dirname(p)
            if "transcriber_" in parent:
                shutil.rmtree(parent, ignore_errors=True)
                break
        except Exception:
            pass


def run_full_pipeline(
    input_path: str | Path,
    model_size: str = "base",
    on_progress: Callable[[str], None] | None = None,
) -> Path:
    """
    Full pipeline: split → transcribe both channels → merge → write.

    Returns the Path to the output transcript file.
    """
    if on_progress:
        on_progress("Step 1/4: Splitting stereo channels...")

    left_path, right_path = split_stereo_to_mono(input_path)

    try:
        if on_progress:
            on_progress(
                f"Step 2/4: Loading Whisper model ({model_size})...\n"
                f"  (First run downloads the model — may take a minute)"
            )

        model = WhisperModel(model_size, device="cpu", compute_type="int8")

        if on_progress:
            on_progress("Step 3/4: Transcribing channels...")

        therapist_utts = transcribe_channel(
            model, left_path, "Therapist", on_progress
        )
        patient_utts = transcribe_channel(
            model, right_path, "Patient", on_progress
        )

        if on_progress:
            on_progress("Step 4/4: Merging and writing transcript...")

        merged = merge_utterances(therapist_utts, patient_utts)
        output_path = generate_output_path(input_path)
        write_transcript(merged, output_path)

        if on_progress:
            on_progress(f"\nDone! Transcript saved to:\n{output_path}")

        return output_path

    finally:
        cleanup_temp_files(left_path, right_path)
