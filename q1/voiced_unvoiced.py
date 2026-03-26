"""
voiced_unvoiced.py
Voiced / Unvoiced boundary detection using the Real Cepstrum.

Method:
  - Low-quefrency region (< 2 ms)  → vocal-tract envelope energy  (VTE)
  - High-quefrency region (2–20 ms) → pitch / periodicity energy   (PPE)
  - Decision: voiced if PPE > threshold × VTE  (cepstral harmonicity)
  - Post-process with median smoothing to remove short glitches.

Visualization: waveform + VU labels + optional spectrogram.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import soundfile as sf
from pathlib import Path
from scipy.signal import medfilt
from mfcc_manual import (pre_emphasis, frame_signal, apply_window,
                         compute_cepstrum_frames)


# ---------------------------------------------------------------------------
# Cepstral feature computation
# ---------------------------------------------------------------------------
def cepstral_features(signal: np.ndarray, sample_rate: int,
                      frame_length_ms: float = 25.0,
                      frame_step_ms: float = 10.0,
                      NFFT: int = 512,
                      pre_emph_coeff: float = 0.97) -> dict:
    """
    Extract per-frame voiced/unvoiced features from cepstrum.

    Returns dict with:
        vte   : vocal-tract envelope energy  (low-quefrency sum)
        ppe   : periodicity / pitch energy   (high-quefrency sum)
        times : frame centre times (s)
        frames: raw frames
    """
    emphasized = pre_emphasis(signal, pre_emph_coeff)
    frames     = frame_signal(emphasized, sample_rate, frame_length_ms, frame_step_ms)
    windowed   = apply_window(frames, "hamming")
    cepstra    = compute_cepstrum_frames(windowed, NFFT)  # (T, NFFT)

    frame_step_s   = frame_step_ms / 1000.0
    frame_length_s = frame_length_ms / 1000.0
    times = np.arange(len(frames)) * frame_step_s + frame_length_s / 2.0

    # Quefrency axis (in seconds)
    quef_axis = np.arange(NFFT) / sample_rate  # seconds

    # Low-quefrency: 1 sample – 2 ms (vocal-tract envelope; skip bin 0)
    low_mask  = (quef_axis > 0) & (quef_axis < 0.002)
    # High-quefrency: 2 – 20 ms (pitch period: 50–500 Hz)
    high_mask = (quef_axis >= 0.002) & (quef_axis <= 0.020)

    # VTE: RMS of low-quefrency cepstrum (vocal-tract envelope energy)
    vte = np.sqrt((cepstra[:, low_mask] ** 2).mean(axis=1))

    # PPE: normalised autocorrelation peak in pitch-period range (2–20 ms).
    # The autocorrelation peak is the time-domain dual of the high-quefrency
    # cepstrum: both reveal pitch periodicity.  Voiced frames have a clear
    # peak (PPE → 1); unvoiced / noise frames are near zero.
    f_min, f_max = 50, 500          # Hz — pitch range
    lag_min = int(sample_rate / f_max)
    lag_max = min(int(sample_rate / f_min), NFFT - 1)

    def _acf_peak(frame: np.ndarray) -> float:
        r = np.correlate(frame, frame, mode='full')
        r = r[len(frame) - 1:]           # one-sided
        r0 = r[0] + 1e-10
        return float(r[lag_min: lag_max + 1].max() / r0)

    ppe = np.array([_acf_peak(f) for f in frames])  # in [0, 1]

    # Frame log energy (used for energy gate in classifier)
    frame_energy = np.log(np.mean(frames ** 2, axis=1) + 1e-10)

    return {"vte": vte, "ppe": ppe, "times": times,
            "cepstra": cepstra, "frames": frames,
            "quef_axis": quef_axis,
            "frame_energy": frame_energy}


# ---------------------------------------------------------------------------
# Decision + smoothing
# ---------------------------------------------------------------------------
def classify_frames(vte: np.ndarray, ppe: np.ndarray,
                    frame_energy: np.ndarray | None = None,
                    acf_threshold: float = 0.40,
                    energy_floor_db: float = -7.5,
                    median_kernel: int = 7) -> np.ndarray:
    """
    Return boolean array: True = voiced, False = unvoiced.

    ppe is the normalised ACF peak (0–1) in the pitch lag range (2–20 ms).
    Voiced frames have ACF peak > acf_threshold (~0.4).
    Energy gate removes silence / near-silence frames.
    """
    voiced = ppe > acf_threshold

    # Energy gate: anything below the absolute floor → unvoiced
    if frame_energy is not None:
        voiced = voiced & (frame_energy > energy_floor_db)

    # Median smoothing to remove short isolated labels
    voiced = medfilt(voiced.astype(float), kernel_size=median_kernel) > 0.5
    return voiced


# ---------------------------------------------------------------------------
# Segment extraction
# ---------------------------------------------------------------------------
def get_segments(voiced: np.ndarray, times: np.ndarray) -> list[dict]:
    """
    Convert per-frame labels to a list of segments.
    Each segment: {start, end, label}
    """
    segments  = []
    n         = len(voiced)
    i         = 0
    while i < n:
        label = "voiced" if voiced[i] else "unvoiced"
        j = i
        while j < n and (voiced[j] == voiced[i]):
            j += 1
        segments.append({
            "start": float(times[i] - (times[1] - times[0]) / 2),
            "end":   float(times[j - 1] + (times[1] - times[0]) / 2),
            "label": label,
        })
        i = j
    return segments


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_vu_detection(signal: np.ndarray, sample_rate: int,
                      times: np.ndarray, voiced: np.ndarray,
                      vte: np.ndarray, ppe: np.ndarray,
                      segments: list[dict],
                      save_path: str | None = None):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9),
                             gridspec_kw={"height_ratios": [2, 1, 1]})

    t_audio = np.linspace(0, len(signal) / sample_rate, len(signal))

    # --- (a) Waveform + VU shading ---
    ax = axes[0]
    ax.plot(t_audio, signal, color="steelblue", linewidth=0.5, alpha=0.8)
    for seg in segments:
        color = "lightcoral" if seg["label"] == "voiced" else "lightgreen"
        ax.axvspan(seg["start"], seg["end"], alpha=0.35, color=color)
    voiced_patch   = mpatches.Patch(color="lightcoral", alpha=0.6, label="Voiced")
    unvoiced_patch = mpatches.Patch(color="lightgreen", alpha=0.6, label="Unvoiced")
    ax.legend(handles=[voiced_patch, unvoiced_patch], loc="upper right", fontsize=9)
    ax.set_ylabel("Amplitude")
    ax.set_title("Waveform with Voiced / Unvoiced Segmentation")
    ax.set_xlim(t_audio[0], t_audio[-1])

    # --- (b) VTE & PPE per frame ---
    ax = axes[1]
    norm = lambda x: x / (x.max() + 1e-10)
    ax.plot(times, norm(vte), color="navy",   label="VTE (low-quef)", linewidth=1.2)
    ax.plot(times, norm(ppe), color="crimson",label="PPE (high-quef)",linewidth=1.2)
    ax.set_ylabel("Norm. energy")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xlim(t_audio[0], t_audio[-1])

    # --- (c) Binary voiced label ---
    ax = axes[2]
    ax.fill_between(times, voiced.astype(float), step="mid",
                    color="coral", alpha=0.7, label="Voiced (1)")
    ax.set_ylim(-0.1, 1.3)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Voiced")
    ax.set_xlim(t_audio[0], t_audio[-1])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_cepstrogram(cepstra: np.ndarray, times: np.ndarray, quef_axis: np.ndarray,
                     max_quef_ms: float = 25.0,
                     save_path: str | None = None):
    """Plot cepstrogram (time vs quefrency) up to max_quef_ms milliseconds."""
    mask     = quef_axis <= max_quef_ms / 1000.0
    q_ms     = quef_axis[mask] * 1000.0
    cep_crop = cepstra[:, mask]

    plt.figure(figsize=(12, 4))
    plt.imshow(cep_crop.T, aspect="auto", origin="lower",
               extent=[times[0], times[-1], q_ms[0], q_ms[-1]],
               cmap="RdBu_r", vmin=-1, vmax=1)
    plt.colorbar(label="Cepstral amplitude")
    plt.xlabel("Time (s)")
    plt.ylabel("Quefrency (ms)")
    plt.title("Cepstrogram (0–25 ms)")
    # Mark the boundary between low and high quefrency
    plt.axhline(2.0, color="k", linestyle="--", linewidth=1.0,
                label="Low / High quefrency boundary (2 ms)")
    plt.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# Save segments to JSON
# ---------------------------------------------------------------------------
def save_segments(segments: list[dict], path: str):
    import json
    with open(path, "w") as f:
        json.dump(segments, f, indent=2)
    print(f"Saved segments: {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    audio_path = sys.argv[1] if len(sys.argv) > 1 else "sample.wav"
    threshold  = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading: {audio_path}")
    signal, sr = sf.read(audio_path)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    signal = signal.astype(np.float64)

    feats  = cepstral_features(signal, sr)
    voiced = classify_frames(feats["vte"], feats["ppe"],
                             frame_energy=feats["frame_energy"],
                             acf_threshold=threshold)
    segs   = get_segments(voiced, feats["times"])

    print(f"Detected {sum(1 for s in segs if s['label']=='voiced')} voiced "
          f"and {sum(1 for s in segs if s['label']=='unvoiced')} unvoiced segments.")

    plot_vu_detection(signal, sr,
                      feats["times"], voiced,
                      feats["vte"], feats["ppe"], segs,
                      save_path=str(out_dir / "voiced_unvoiced.png"))

    plot_cepstrogram(feats["cepstra"], feats["times"], feats["quef_axis"],
                     save_path=str(out_dir / "cepstrogram.png"))

    save_segments(segs, str(out_dir / "segments.json"))
    print("Done.")
