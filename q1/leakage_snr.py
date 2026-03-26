"""
leakage_snr.py
Spectral Leakage & SNR analysis for three window functions:
    Rectangular, Hamming, Hanning
Produces comparison table + plots.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
from pathlib import Path
from tabulate import tabulate


# ---------------------------------------------------------------------------
# Window factory
# ---------------------------------------------------------------------------
WINDOWS = {
    "Rectangular": lambda N: np.ones(N),
    "Hamming":     lambda N: np.hamming(N),
    "Hanning":     lambda N: np.hanning(N),
}


# ---------------------------------------------------------------------------
# Spectral Leakage Metric
# ---------------------------------------------------------------------------
def spectral_leakage(window_name: str, N: int = 1024) -> dict:
    """
    Measure spectral leakage of a window function.

    Method:
      1. Synthesise a pure tone at a non-bin frequency f0 (bin + 0.5)
         so that leakage is maximised.
      2. Apply window; compute power spectrum.
      3. Identify the main-lobe bin. Everything outside is side-lobe energy.
      4. Leakage ratio = side-lobe energy / total energy  (dB).
      5. Also report peak side-lobe level (PSLL) in dB.
    """
    win = WINDOWS[window_name](N)
    fs = 1.0  # normalised frequency

    # Non-integer bin frequency → maximum leakage
    f0 = (N // 4) + 0.5   # quarter of Nyquist, shifted by 0.5 bins
    t  = np.arange(N) / N
    tone = np.sin(2 * np.pi * f0 * t)

    windowed = tone * win
    spectrum = np.fft.rfft(windowed, n=N)
    power    = np.abs(spectrum) ** 2

    # Main lobe: ±3 bins around the peak
    peak_bin = int(np.round(f0))
    main_lobe_mask = np.zeros(len(power), dtype=bool)
    hw = 3
    main_lobe_mask[max(0, peak_bin - hw): peak_bin + hw + 1] = True

    main_energy = power[main_lobe_mask].sum()
    side_energy = power[~main_lobe_mask].sum()
    total_energy = power.sum()

    leakage_db = 10 * np.log10(side_energy / (total_energy + 1e-20))

    # Peak side-lobe level (PSLL)
    side_power = power.copy()
    side_power[main_lobe_mask] = 0.0
    peak_side = side_power.max()
    peak_main = power[main_lobe_mask].max()
    psll_db = 10 * np.log10(peak_side / (peak_main + 1e-20))

    # Main-lobe width (3 dB)
    half_power = peak_main / 2.0
    ml_indices = np.where(main_lobe_mask & (power >= half_power))[0]
    ml_width = (ml_indices[-1] - ml_indices[0]) if len(ml_indices) > 1 else 1

    return {
        "window": window_name,
        "leakage_db": round(float(leakage_db), 2),
        "psll_db":    round(float(psll_db), 2),
        "ml_width_bins": int(ml_width),
        "power": power,
    }


# ---------------------------------------------------------------------------
# SNR on a real speech segment
# ---------------------------------------------------------------------------
def estimate_snr_speech(signal: np.ndarray, sample_rate: int,
                        frame_len_ms: float = 25.0) -> dict[str, float]:
    """
    Estimate SNR for each window by comparing voiced vs. silence energy.

    Heuristic: sort frames by energy; bottom 10 % → noise floor,
    top 10 % → signal. SNR = 10 log10(signal_energy / noise_energy).
    """
    frame_len = int(frame_len_ms / 1000 * sample_rate)
    # Ensure signal length is a multiple of frame_len
    n_frames = len(signal) // frame_len
    frames   = signal[:n_frames * frame_len].reshape(n_frames, frame_len)

    snr_results = {}
    for name, win_fn in WINDOWS.items():
        win = win_fn(frame_len)
        windowed = frames * win[None, :]
        energies = (windowed ** 2).mean(axis=1)

        sorted_e = np.sort(energies)
        n10 = max(1, n_frames // 10)
        noise_e  = sorted_e[:n10].mean()
        signal_e = sorted_e[-n10:].mean()
        snr_db   = 10 * np.log10(signal_e / (noise_e + 1e-20))
        snr_results[name] = round(float(snr_db), 2)

    return snr_results


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_window_spectra(results: list[dict], save_path: str | None = None):
    """Plot power spectrum (dB) for each window on the same axes."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    colors = ["steelblue", "darkorange", "forestgreen"]
    for ax, res, col in zip(axes, results, colors):
        power_db = 10 * np.log10(res["power"] + 1e-20)
        freqs    = np.arange(len(res["power"]))
        ax.plot(freqs, power_db, color=col, linewidth=0.8)
        ax.set_title(res["window"])
        ax.set_xlabel("Frequency bin")
        ax.set_ylim(-120, 10)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Power (dB)")
    fig.suptitle("Spectral Leakage Comparison (non-integer bin tone)", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_window_shapes(N: int = 256, save_path: str | None = None):
    """Plot time-domain shape of each window."""
    plt.figure(figsize=(10, 3))
    colors = ["steelblue", "darkorange", "forestgreen"]
    for (name, win_fn), col in zip(WINDOWS.items(), colors):
        plt.plot(win_fn(N), label=name, color=col)
    plt.xlabel("Sample")
    plt.ylabel("Amplitude")
    plt.title("Window Functions (N=256)")
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_snr_bar(snr_dict: dict[str, float], save_path: str | None = None):
    plt.figure(figsize=(6, 4))
    names  = list(snr_dict.keys())
    values = list(snr_dict.values())
    colors = ["steelblue", "darkorange", "forestgreen"]
    bars   = plt.bar(names, values, color=colors, edgecolor="black", width=0.5)
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.3, f"{val:.1f} dB",
                 ha="center", va="bottom", fontsize=10)
    plt.ylabel("SNR (dB)")
    plt.title("Estimated Speech SNR per Window")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    audio_path = sys.argv[1] if len(sys.argv) > 1 else "sample.wav"
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Leakage analysis (synthetic tone, no audio needed) ---
    N = 1024
    results = [spectral_leakage(name, N) for name in WINDOWS]

    headers = ["Window", "Leakage (dB)", "PSLL (dB)", "Main-lobe width (bins)"]
    table   = [[r["window"], r["leakage_db"], r["psll_db"], r["ml_width_bins"]]
               for r in results]
    print("\n=== Spectral Leakage Metrics ===")
    print(tabulate(table, headers=headers, tablefmt="github"))

    plot_window_shapes(N=256, save_path=str(out_dir / "window_shapes.png"))
    plot_window_spectra(results,       save_path=str(out_dir / "leakage_spectra.png"))

    # --- SNR analysis on real audio ---
    print(f"\nLoading audio: {audio_path}")
    signal, sr = sf.read(audio_path)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    signal = signal.astype(np.float64)

    snr_dict = estimate_snr_speech(signal, sr)
    print("\n=== SNR per Window ===")
    snr_table = [[k, v] for k, v in snr_dict.items()]
    print(tabulate(snr_table, headers=["Window", "SNR (dB)"], tablefmt="github"))

    plot_snr_bar(snr_dict, save_path=str(out_dir / "snr_bar.png"))

    # Persist combined table for report
    combined = [[r["window"], r["leakage_db"], r["psll_db"],
                 r["ml_width_bins"], snr_dict[r["window"]]]
                for r in results]
    hdr = ["Window", "Leakage (dB)", "PSLL (dB)", "ML-width (bins)", "Speech SNR (dB)"]
    print("\n=== Combined Table ===")
    print(tabulate(combined, headers=hdr, tablefmt="github"))

    # Save table as numpy for LaTeX report
    np.save(str(out_dir / "leakage_snr_table.npy"),
            np.array([[r["leakage_db"], r["psll_db"],
                       r["ml_width_bins"], snr_dict[r["window"]]]
                      for r in results]))
    print("\nDone. Outputs written to outputs/")
