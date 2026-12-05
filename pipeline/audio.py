"""Find paddle pops in a match's audio track.

A paddle hit is a short, sharp sound with most of its energy roughly between 1.5 and 6 kHz. We band-pass the
audio, measure energy in short frames, and look for frames that jump well above the local background level.
Every threshold lives in PopParams so it can be tuned against real recordings.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, asdict

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import median_filter
from scipy.signal import butter, find_peaks, sosfiltfilt


@dataclass
class PopParams:
    sample_rate: int = 22050
    band_low_hz: float = 1500.0
    band_high_hz: float = 6000.0
    frame: int = 256            # samples per energy frame (~11.6 ms at 22.05 kHz)
    hop: int = 64               # ~2.9 ms
    background_sec: float = 1.0 # window for the rolling background level
    rise_db: float = 14.0       # how far above background a pop must jump
    floor_db: float = -55.0     # ignore anything quieter than this (dBFS)
    min_gap_sec: float = 0.18   # two pops closer than this are one pop


def extract_audio(video_path: str, wav_path: str, sample_rate: int = 22050) -> str:
    """Pull a mono WAV track out of a video with ffmpeg."""
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-vn", "-ac", "1", "-ar", str(sample_rate),
         "-acodec", "pcm_s16le", wav_path],
        check=True,
    )
    return wav_path


def load_wav(path: str) -> tuple[np.ndarray, int]:
    sr, x = wavfile.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / np.iinfo(x.dtype).max
    return x.astype(np.float32), int(sr)


def detect_pops(x: np.ndarray, sr: int, p: PopParams | None = None) -> list[dict]:
    """Return [{'t': seconds, 'db': loudness, 'rise': dB above background}] sorted by time."""
    p = p or PopParams()
    if len(x) < p.frame * 4:
        return []
    sos = butter(4, [p.band_low_hz, min(p.band_high_hz, sr / 2 * 0.95)], btype="bandpass", fs=sr, output="sos")
    y = sosfiltfilt(sos, x)
    n_frames = 1 + (len(y) - p.frame) // p.hop
    idx = np.arange(p.frame)[None, :] + p.hop * np.arange(n_frames)[:, None]
    energy = np.mean(y[idx] ** 2, axis=1) + 1e-12
    db = 10 * np.log10(energy)
    bg_frames = max(3, int(p.background_sec * sr / p.hop) | 1)
    background = median_filter(db, size=bg_frames, mode="nearest")
    rise = db - background
    min_dist = max(1, int(p.min_gap_sec * sr / p.hop))
    peaks, _ = find_peaks(rise, height=p.rise_db, distance=min_dist)
    peaks = [i for i in peaks if db[i] > p.floor_db]
    return [{"t": round((i * p.hop + p.frame / 2) / sr, 3), "db": round(float(db[i]), 1), "rise": round(float(rise[i]), 1)}
            for i in peaks]


def params_dict(p: PopParams) -> dict:
    return asdict(p)
