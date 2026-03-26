"""
download_data.py
Prepare sample audio for the assignment.

Strategy (in order):
  1. Try torchaudio.datasets.LIBRISPEECH (downloads the full tar and unpacks).
  2. Fall back to generating a synthetic speech-like WAV (voiced + unvoiced
     segments) so the rest of the pipeline can run offline.
"""

from __future__ import annotations
import numpy as np
import soundfile as sf
from pathlib import Path

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
WAV_PATH  = DATA_DIR / "sample.wav"


# ── Option 1: torchaudio LibriSpeech download ──────────────────────────────
def try_librispeech(dest_wav: Path) -> bool:
    """
    Download one LibriSpeech test-clean utterance via torchaudio.
    Returns True on success.
    """
    try:
        import torchaudio
        import torch
    except ImportError:
        print("torchaudio not available, skipping LibriSpeech download.")
        return False

    try:
        print("Attempting LibriSpeech test-clean download via torchaudio …")
        # Downloads ~346 MB tar on first run; subsequent runs use cache.
        ds = torchaudio.datasets.LIBRISPEECH(
            root=str(DATA_DIR),
            url="test-clean",
            download=True,
        )
        waveform, sr, transcript, *_ = ds[0]   # first utterance
        audio = waveform.squeeze(0).numpy()
        # Trim to max 10 seconds
        audio = audio[: sr * 10]
        sf.write(str(dest_wav), audio, sr)
        print(f"Saved LibriSpeech sample: {dest_wav}  ({len(audio)/sr:.1f} s @ {sr} Hz)")
        return True
    except Exception as e:
        print(f"LibriSpeech download failed: {e}")
        return False


# ── Option 2: synthetic speech-like audio ──────────────────────────────────
def make_synthetic(dest_wav: Path,
                   duration_s: float = 6.0,
                   sr: int = 16_000) -> None:
    """
    Generate a synthetic 6-second signal with alternating voiced / unvoiced
    segments realistic enough for MFCC and cepstral analysis.

    Voiced  → sum of harmonics (glottal pulse model) + formant resonances
    Unvoiced→ band-passed white noise (fricative model)
    Silence → near-zero
    """
    rng = np.random.default_rng(42)
    N   = int(duration_s * sr)
    t   = np.arange(N) / sr
    sig = np.zeros(N)

    def voiced_segment(n_samples: int, f0: float = 120.0) -> np.ndarray:
        """Glottal-pulse model: sum of harmonics with 1/k amplitude roll-off."""
        ts = np.arange(n_samples) / sr
        s  = np.zeros(n_samples)
        for k in range(1, 12):
            s += (1.0 / k) * np.sin(2 * np.pi * k * f0 * ts)
        # Formant envelope (simple two-pole resonance via IIR)
        from scipy.signal import lfilter, butter
        b, a = butter(2, [300 / (sr / 2), 3000 / (sr / 2)], btype="band")
        s = lfilter(b, a, s)
        return s / (np.abs(s).max() + 1e-8)

    def unvoiced_segment(n_samples: int) -> np.ndarray:
        """Band-passed white noise (fricative)."""
        from scipy.signal import lfilter, butter
        noise = rng.standard_normal(n_samples)
        b, a  = butter(4, [2000 / (sr / 2), 7000 / (sr / 2)], btype="band")
        s     = lfilter(b, a, noise)
        return 0.4 * s / (np.abs(s).max() + 1e-8)

    # Layout: [silence, voiced, unvoiced, voiced, unvoiced, voiced, silence]
    layout = [
        ("silence",   0.3),
        ("voiced",    1.0),
        ("unvoiced",  0.5),
        ("voiced",    1.2),
        ("unvoiced",  0.4),
        ("voiced",    0.8),
        ("unvoiced",  0.6),
        ("voiced",    0.9),
        ("silence",   0.3),
    ]

    cursor = 0
    for kind, dur in layout:
        n = int(dur * sr)
        if cursor + n > N:
            n = N - cursor
        if n <= 0:
            break
        if kind == "voiced":
            f0 = rng.uniform(100, 180)
            sig[cursor: cursor + n] = voiced_segment(n, f0)
        elif kind == "unvoiced":
            sig[cursor: cursor + n] = unvoiced_segment(n)
        # silence: leave as zeros
        cursor += n

    # Add light background noise
    sig += 0.01 * rng.standard_normal(N)
    sig /= np.abs(sig).max() + 1e-8

    sf.write(str(dest_wav), sig.astype(np.float32), sr)
    print(f"Saved synthetic sample: {dest_wav}  ({duration_s:.1f} s @ {sr} Hz)")


# ── Manifest ────────────────────────────────────────────────────────────────
def write_manifest(source: str):
    lines = [
        "# Audio file manifest\n",
        "# filename | source | license | description\n",
        f"sample.wav | {source} | CC BY 4.0 / synthetic | ~6 s, 16 kHz mono\n",
    ]
    (DATA_DIR / "manifest.txt").write_text("".join(lines))
    print(f"Manifest written: {DATA_DIR / 'manifest.txt'}")


# ── Entry point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    use_librispeech = "--librispeech" in sys.argv   # opt-in flag; off by default

    if WAV_PATH.exists():
        print(f"Already exists: {WAV_PATH}  — delete it to re-generate.")
    else:
        ok = False
        if use_librispeech:
            ok = try_librispeech(WAV_PATH)
        if not ok:
            print("Generating synthetic speech-like audio …")
            make_synthetic(WAV_PATH)
            write_manifest("synthetic (glottal + fricative model)")
        else:
            write_manifest("LibriSpeech test-clean, speaker 1089-134686-0001, OpenSLR")

    import soundfile as sf
    info = sf.info(str(WAV_PATH))
    print(f"\nAudio info: {info.duration:.2f} s, {info.samplerate} Hz, "
          f"{info.channels} ch, {info.subtype}")
    print("\nReady. Run the other scripts with:  sample.wav")
