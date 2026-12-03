"""Audible feedback cues for the kiosk demo (F5 enhancement).

Sounds are *generated* programmatically with NumPy and written as small
16-bit PCM WAV files with the stdlib :mod:`wave` module — no external sound
files and no new heavy dependencies.  Each cue has a distinct shape so a
user can tell the outcome with their eyes off the screen:

===========  =====================================================
cue          sound
===========  =====================================================
face_detected  single soft, short high "ding"
success      pleasant ascending two-tone (liveness pass + verified)
spoof        low alert / buzzer (presentation attack rejected)
unknown      distinct descending warning (live but not enrolled)
no_face      soft, low prompt tone (no face in frame)
===========  =====================================================

:class:`SoundCooldown` prevents the ``face_detected`` cue from repeating
continuously while a person simply stands in front of the camera: after it
plays once it is suppressed for ``cooldown_seconds``; losing the face
resets it, so the next person (or the same person stepping back in) is
announced again.
"""
from __future__ import annotations

import time
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 22050

# cue name -> list of (frequency Hz, duration s, wave shape) segments.
_CUE_SEGMENTS: dict[str, list[tuple[float, float, str]]] = {
    "face_detected": [(880.0, 0.14, "sine")],
    "success": [(659.25, 0.12, "sine"), (987.77, 0.18, "sine")],
    "spoof": [(160.0, 0.38, "square")],
    "unknown": [(523.25, 0.14, "sine"), (349.23, 0.22, "sine")],
    "no_face": [(440.0, 0.16, "sine")],
}

# Relative loudness per cue (before the configured master volume): alerts a
# little louder, prompts a little softer.
_CUE_GAIN: dict[str, float] = {
    "face_detected": 0.6,
    "success": 0.8,
    "spoof": 0.9,
    "unknown": 0.8,
    "no_face": 0.45,
}

CUES = tuple(_CUE_SEGMENTS)

# Pipeline status -> cue name.
_STATUS_TO_CUE: dict[str, str] = {
    "verified": "success",
    "spoof_rejected": "spoof",
    "spoof": "spoof",
    "unknown_rejected": "unknown",
    "unknown": "unknown",
    "no_face": "no_face",
    "live": "face_detected",
    "detected": "face_detected",
    "scanning": "face_detected",
    "face_detected": "face_detected",
}


def cue_for_status(status: str | None) -> str:
    """Map a pipeline ``status`` string to a cue name (defaults to ``no_face``)."""
    return _STATUS_TO_CUE.get(str(status or "no_face"), "no_face")


def _render_cue(cue: str, volume: float) -> np.ndarray:
    """Render one cue as a float32 mono waveform in [-1, 1]."""
    if cue not in _CUE_SEGMENTS:
        raise ValueError(f"Unknown cue {cue!r}; expected one of {sorted(_CUE_SEGMENTS)}")
    gap = np.zeros(int(0.03 * SAMPLE_RATE), dtype=np.float32)
    parts: list[np.ndarray] = []
    for i, (freq, duration, shape) in enumerate(_CUE_SEGMENTS[cue]):
        n = max(1, int(duration * SAMPLE_RATE))
        t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
        if shape == "square":  # buzzer-like, softened below by the envelope
            wave_data = np.sign(np.sin(2 * np.pi * freq * t))
            wave_data = 0.6 * wave_data + 0.4 * np.sin(2 * np.pi * freq * t)
        else:
            wave_data = np.sin(2 * np.pi * freq * t)
        # Short attack/decay envelope so tones do not click.
        envelope = np.ones(n)
        ramp = max(1, int(0.015 * SAMPLE_RATE))
        envelope[:ramp] = np.linspace(0.0, 1.0, ramp)
        envelope[-ramp:] = np.linspace(1.0, 0.0, ramp)
        parts.append((wave_data * envelope).astype(np.float32))
        if i < len(_CUE_SEGMENTS[cue]) - 1:
            parts.append(gain_gap(gap))
    audio = np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)
    gain = float(np.clip(volume, 0.0, 1.0)) * _CUE_GAIN[cue]
    return np.clip(audio * gain, -1.0, 1.0)


def gain_gap(gap: np.ndarray) -> np.ndarray:
    return gap


def _write_wav(path: Path, audio: np.ndarray) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def get_cue_path(cue: str, cache_dir: str | Path | None = None,
                 volume: float = 0.5) -> Path:
    """Return the WAV file for ``cue``, generating and caching it on first use.

    The file name encodes the (quantised) volume so changing the configured
    volume does not silently reuse a file rendered at another level.
    """
    if cache_dir is None:
        cache_dir = Path("data_private") / "cue_sounds"
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    vol_tag = int(round(float(np.clip(volume, 0.0, 1.0)) * 20))
    path = cache / f"cue_{cue}_v{vol_tag}.wav"
    if not path.exists():
        _write_wav(path, _render_cue(cue, volume))
    return path


def generate_all_cues(cache_dir: str | Path, volume: float = 0.5) -> dict[str, Path]:
    """Generate/cache every cue; returns ``{cue_name: wav_path}``."""
    return {cue: get_cue_path(cue, cache_dir, volume=volume) for cue in CUES}


class SoundCooldown:
    """Last-played tracking so a cue does not repeat back-to-back.

    ``should_play(cue)`` returns ``True`` (and records the play) only if at
    least ``cooldown_seconds`` have passed since that cue last played.
    ``note_face_lost()`` clears the ``face_detected`` timer, so a person
    stepping away and back is announced again immediately.
    """

    def __init__(self, cooldown_seconds: float = 3.0) -> None:
        self.cooldown_seconds = float(cooldown_seconds)
        self._last_played: dict[str, float] = {}

    def should_play(self, cue: str = "face_detected", now: float | None = None) -> bool:
        """True if ``cue`` may play at ``now`` (monotonic seconds); records the play."""
        t = time.monotonic() if now is None else float(now)
        last = self._last_played.get(cue)
        if last is not None and (t - last) < self.cooldown_seconds:
            return False
        self._last_played[cue] = t
        return True

    def last_played(self, cue: str = "face_detected") -> float | None:
        return self._last_played.get(cue)

    def note_face_lost(self) -> None:
        """Reset the face_detected cooldown (the face left the frame)."""
        self._last_played.pop("face_detected", None)

    # Aliases that read naturally at call sites.
    on_face_lost = note_face_lost

    def reset(self) -> None:
        """Clear all last-played records."""
        self._last_played.clear()
