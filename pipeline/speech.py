"""Read the score the server calls out loud before each serve ("four two one").

A heard call is strong evidence for the decoder in infer.py: it pins the score, the server number and (said twice
in a row) a do-over. Uses a small Whisper speech model (faster-whisper) on the whole audio track once, then
looks for the last three numbers spoken in the few seconds before each serve. If the model isn't installed or
can't load, calls are simply skipped.
"""
from __future__ import annotations

import re

WORDS = {
    "zero": 0, "oh": 0, "o": 0, "love": 0, "nothing": 0, "none": 0,
    "one": 1, "won": 1, "two": 2, "to": 2, "too": 2, "three": 3, "four": 4, "for": 4, "fore": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "ate": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "start": 2, "starting": 2,
}
# Words that only count as numbers when they sit next to other numbers ("to", "for", "won" are common words).
WEAK = {"to", "too", "for", "fore", "won", "ate", "oh", "o", "nothing", "none", "start", "starting"}


def tokens(text: str) -> list[tuple[int | None, bool]]:
    """Each word as (number or None, weak?). Digits and "4-2-1" style strings count too."""
    out = []
    for w in re.findall(r"[a-z]+|\d+", text.lower().replace("-", " ")):
        if w.isdigit():
            n = int(w)
            if len(w) == 3 and n > 20:  # "421" written as one number
                out += [(int(c), False) for c in w]
            else:
                out.append((n, False))
        elif w in WORDS:
            out.append((WORDS[w], w in WEAK))
        else:
            out.append((None, False))
    return out


def parse_call(text: str, points_to_win: int = 21) -> list[int] | None:
    """The last valid call in the text: [serving team's score, receivers' score, server number 1 or 2]."""
    t = tokens(text)
    best = None
    for i in range(len(t) - 2):
        a, b, c = t[i], t[i + 1], t[i + 2]
        if None in (a[0], b[0], c[0]):
            continue
        if a[1] and b[1] and c[1]:
            continue  # "to for to" is just words
        if a[0] <= points_to_win + 10 and b[0] <= points_to_win + 10 and c[0] in (1, 2):
            best = [a[0], b[0], c[0]]
    return best


REPOS = {"tiny.en": "Systran/faster-whisper-tiny.en", "base.en": "Systran/faster-whisper-base.en",
         "small.en": "Systran/faster-whisper-small.en", "medium.en": "Systran/faster-whisper-medium.en"}


def model_path(model_name: str) -> str:
    """Download the model files ourselves and hand faster-whisper a folder.

    faster-whisper's own downloader passes a custom progress bar to huggingface_hub, and some hub versions
    reject it (the first real Colab run died with a TypeError there). Plain snapshot_download avoids that.
    Falls back to the name, so faster-whisper can still try its own way.
    """
    repo = REPOS.get(model_name, model_name if "/" in model_name else None)
    if repo is None:
        return model_name
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(repo, allow_patterns=["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"])
    except Exception:
        return model_name


def transcribe(wav_path: str, model_name: str = "small.en", device: str | None = None) -> list[dict]:
    """Every spoken word with its time: [{"t", "end", "word", "p"}]. Empty if speech recognition is unavailable."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return []
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    model = WhisperModel(model_path(model_name), device=device, compute_type="float16" if device == "cuda" else "int8")
    # Hand Whisper the samples, not the file: its own decoder (PyAV) broke on Colab's newer PyAV ("metadata_errors").
    from scipy.signal import resample_poly
    from .audio import load_wav
    x, sr = load_wav(wav_path)
    if sr != 16000:
        from math import gcd
        g = gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype("float32")
    segs, _ = model.transcribe(x, language="en", word_timestamps=True, vad_filter=True,
                               initial_prompt="Pickleball. Score calls before each serve, like four two one, zero zero two, ten eight one.")
    words = []
    for s in segs:
        for w in s.words or []:
            words.append({"t": round(w.start, 2), "end": round(w.end, 2), "word": w.word.strip(), "p": round(w.probability, 2)})
    return words


def calls_for_clips(words: list[dict], clips: list[dict], before: float = 7.0, after: float = 0.3, points_to_win: int = 21) -> int:
    """Put a heard call on each clip's obs (obs["call"], obs["callConf"], obs["callText"]). Returns how many were heard.

    Only words between the previous clip's end and just after this clip's serve count, so a call can't be borrowed
    from the rally before.
    """
    heard = 0
    prev_end = -1e9
    for c in sorted(clips, key=lambda c: c["tStart"]):
        lo, hi = max(c["tStart"] - before, prev_end), c["tStart"] + after
        prev_end = c.get("tEnd", c["tStart"])
        ws = [w for w in words if lo <= w["t"] <= hi]
        if not ws:
            continue
        text = " ".join(w["word"] for w in ws)
        call = parse_call(text, points_to_win)
        if not call:
            continue
        conf = min(0.95, 0.6 + 0.35 * sum(w["p"] for w in ws) / len(ws))
        c.setdefault("obs", {})
        if c["obs"] is None:
            c["obs"] = {}
        c["obs"].update({"call": call, "callConf": round(conf, 2), "callText": text})
        heard += 1
    return heard
