"""
mfcc_manual.py
Manual MFCC / Cepstrum extraction engine — no librosa.feature.mfcc.
Pipeline: Pre-emphasis → Windowing → FFT → Mel-Filterbank → Log → DCT
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
from pathlib import Path


# ---------------------------------------------------------------------------
# 1. Pre-emphasis
# ---------------------------------------------------------------------------
def pre_emphasis(signal: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    """Apply first-order high-pass pre-emphasis filter."""
    return np.append(signal[0], signal[1:] - coeff * signal[:-1])


# ---------------------------------------------------------------------------
# 2. Framing
# ---------------------------------------------------------------------------
def frame_signal(signal: np.ndarray, sample_rate: int,
                 frame_length_ms: float = 25.0,
                 frame_step_ms: float = 10.0) -> np.ndarray:
    """Split signal into overlapping frames."""
    frame_length = int(round(frame_length_ms / 1000.0 * sample_rate))
    frame_step   = int(round(frame_step_ms  / 1000.0 * sample_rate))
    signal_length = len(signal)
    num_frames = 1 + (signal_length - frame_length) // frame_step
    # Pad so every frame is full (pad_length can be 0 when perfectly aligned)
    required = (num_frames - 1) * frame_step + frame_length
    pad_length = max(0, required - signal_length)
    signal = np.append(signal, np.zeros(pad_length))
    indices = (np.arange(frame_length)[None, :] +
               np.arange(num_frames)[:, None] * frame_step)
    return signal[indices]  # (num_frames, frame_length)


# ---------------------------------------------------------------------------
# 3. Windowing
# ---------------------------------------------------------------------------
def apply_window(frames: np.ndarray, window_type: str = "hamming") -> np.ndarray:
    N = frames.shape[1]
    if window_type == "hamming":
        window = np.hamming(N)
    elif window_type == "hanning":
        window = np.hanning(N)
    elif window_type == "rectangular":
        window = np.ones(N)
    else:
        raise ValueError(f"Unknown window type: {window_type}")
    return frames * window[None, :]


# ---------------------------------------------------------------------------
# 4. FFT Power Spectrum
# ---------------------------------------------------------------------------
def power_spectrum(frames: np.ndarray, NFFT: int = 512) -> np.ndarray:
    """Return one-sided power spectrum of each frame."""
    mag = np.abs(np.fft.rfft(frames, n=NFFT))  # (num_frames, NFFT//2+1)
    return (1.0 / NFFT) * (mag ** 2)


# ---------------------------------------------------------------------------
# 5. Mel Filterbank
# ---------------------------------------------------------------------------
def hz_to_mel(hz: float) -> float:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(num_filters: int, NFFT: int, sample_rate: int,
                   low_freq_mel: float = 0.0,
                   high_freq_mel: float | None = None) -> np.ndarray:
    """Construct triangular Mel filterbank matrix (num_filters, NFFT//2+1)."""
    if high_freq_mel is None:
        high_freq_mel = hz_to_mel(sample_rate / 2.0)

    mel_points = np.linspace(low_freq_mel, high_freq_mel, num_filters + 2)
    hz_points  = mel_to_hz(mel_points)
    bin_points = np.floor((NFFT + 1) * hz_points / sample_rate).astype(int)

    fbank = np.zeros((num_filters, NFFT // 2 + 1))
    for m in range(1, num_filters + 1):
        left, center, right = bin_points[m - 1], bin_points[m], bin_points[m + 1]
        for k in range(left, center):
            fbank[m - 1, k] = (k - left) / (center - left + 1e-10)
        for k in range(center, right):
            fbank[m - 1, k] = (right - k) / (right - center + 1e-10)
    return fbank


# ---------------------------------------------------------------------------
# 6. Log compression
# ---------------------------------------------------------------------------
def log_compress(filter_energies: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    return np.log(np.maximum(filter_energies, floor))


# ---------------------------------------------------------------------------
# 7. DCT  (type-II, orthonormal)
# ---------------------------------------------------------------------------
def dct_matrix(num_ceps: int, num_filters: int) -> np.ndarray:
    """Build DCT-II matrix manually."""
    n = np.arange(num_filters)[None, :]          # (1, num_filters)
    k = np.arange(num_ceps)[:, None]             # (num_ceps, 1)
    dct = np.cos(np.pi * k * (2 * n + 1) / (2 * num_filters))
    dct[0, :] /= np.sqrt(num_filters)
    dct[1:, :] /= np.sqrt(num_filters / 2)
    return dct  # (num_ceps, num_filters)


def apply_dct(log_energies: np.ndarray, num_ceps: int = 13) -> np.ndarray:
    """Apply DCT to obtain MFCCs. log_energies: (frames, filters)."""
    num_filters = log_energies.shape[1]
    D = dct_matrix(num_ceps, num_filters)
    return log_energies @ D.T  # (frames, num_ceps)


# ---------------------------------------------------------------------------
# 8. Liftering  (optional but standard)
# ---------------------------------------------------------------------------
def lifter(cepstra: np.ndarray, L: int = 22) -> np.ndarray:
    n = np.arange(cepstra.shape[1])
    lift = 1 + (L / 2) * np.sin(np.pi * n / L)
    return cepstra * lift[None, :]


# ---------------------------------------------------------------------------
# Full MFCC pipeline
# ---------------------------------------------------------------------------
def extract_mfcc(signal: np.ndarray, sample_rate: int,
                 num_filters: int = 40,
                 num_ceps: int = 13,
                 frame_length_ms: float = 25.0,
                 frame_step_ms: float = 10.0,
                 NFFT: int = 512,
                 pre_emph_coeff: float = 0.97,
                 window_type: str = "hamming",
                 apply_lifter: bool = True) -> dict:
    """
    Full manual MFCC pipeline.

    Returns dict with intermediate results for analysis.
    """
    # 1. Pre-emphasis
    emphasized = pre_emphasis(signal, pre_emph_coeff)

    # 2. Framing
    frames = frame_signal(emphasized, sample_rate, frame_length_ms, frame_step_ms)

    # 3. Windowing
    windowed = apply_window(frames, window_type)

    # 4. Power spectrum
    pow_spec = power_spectrum(windowed, NFFT)

    # 5. Mel filterbank
    fbank = mel_filterbank(num_filters, NFFT, sample_rate)
    filter_energies = pow_spec @ fbank.T  # (frames, num_filters)

    # 6. Log compression
    log_energies = log_compress(filter_energies)

    # 7. DCT
    mfcc = apply_dct(log_energies, num_ceps)

    # 8. Liftering
    if apply_lifter:
        mfcc = lifter(mfcc)

    # Frame timestamps (centre of each frame, in seconds)
    frame_step_s = frame_step_ms / 1000.0
    frame_length_s = frame_length_ms / 1000.0
    times = np.arange(len(frames)) * frame_step_s + frame_length_s / 2.0

    return {
        "mfcc": mfcc,                   # (T, num_ceps)
        "log_filterbank": log_energies,  # (T, num_filters)
        "power_spectrum": pow_spec,      # (T, NFFT//2+1)
        "filterbank_matrix": fbank,      # (num_filters, NFFT//2+1)
        "frames": frames,                # (T, frame_length)
        "times": times,                  # (T,)
    }


# ---------------------------------------------------------------------------
# Real cepstrum (for boundary detection)
# ---------------------------------------------------------------------------
def real_cepstrum(frame: np.ndarray, NFFT: int = 512) -> np.ndarray:
    """
    Compute real cepstrum of a single frame:
        c[n] = IFFT{ log |FFT{x[n]}| }
    """
    spectrum = np.fft.rfft(frame, n=NFFT)
    log_mag  = np.log(np.abs(spectrum) + 1e-10)
    # Reflect for full-length IFFT
    log_full = np.concatenate([log_mag, log_mag[-2:0:-1]])
    cepstrum = np.real(np.fft.ifft(log_full))
    return cepstrum  # (NFFT,)


def compute_cepstrum_frames(frames: np.ndarray, NFFT: int = 512) -> np.ndarray:
    """Compute real cepstrum for every frame. Returns (T, NFFT)."""
    return np.array([real_cepstrum(f, NFFT) for f in frames])


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_mfcc(mfcc: np.ndarray, times: np.ndarray,
              title: str = "MFCC", save_path: str | None = None):
    plt.figure(figsize=(10, 4))
    plt.imshow(mfcc.T, aspect="auto", origin="lower",
               extent=[times[0], times[-1], 0, mfcc.shape[1]])
    plt.colorbar(label="Coefficient value")
    plt.xlabel("Time (s)")
    plt.ylabel("MFCC index")
    plt.title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_filterbank(fbank: np.ndarray, sample_rate: int, NFFT: int,
                    save_path: str | None = None):
    freqs = np.linspace(0, sample_rate / 2, NFFT // 2 + 1)
    plt.figure(figsize=(10, 4))
    for f in fbank:
        plt.plot(freqs, f)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Amplitude")
    plt.title("Mel Filterbank")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# CLI demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    audio_path = sys.argv[1] if len(sys.argv) > 1 else "sample.wav"
    print(f"Loading: {audio_path}")
    signal, sr = sf.read(audio_path)
    if signal.ndim > 1:           # stereo → mono
        signal = signal.mean(axis=1)
    signal = signal.astype(np.float64)

    result = extract_mfcc(signal, sr)
    mfcc = result["mfcc"]
    print(f"MFCC shape: {mfcc.shape}  (frames × coefficients)")

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_mfcc(mfcc, result["times"],
              title="Manual MFCC",
              save_path=str(out_dir / "mfcc.png"))
    plot_filterbank(result["filterbank_matrix"], sr, 512,
                    save_path=str(out_dir / "filterbank.png"))

    np.save(str(out_dir / "mfcc.npy"), mfcc)
    np.save(str(out_dir / "times.npy"), result["times"])
    print("Done. Outputs written to outputs/")
