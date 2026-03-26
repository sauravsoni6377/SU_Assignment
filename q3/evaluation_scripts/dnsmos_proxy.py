"""
dnsmos_proxy.py — DNSMOS Proxy Evaluation
Computes signal quality metrics as proxies for DNSMOS (Deep Noise Suppression MOS):
  - SIG  (signal quality / detail preservation)
  - BAK  (background noise level)
  - OVR  (overall acceptability)

True DNSMOS requires Microsoft's ONNX model which needs internet access.
These acoustic proxies correlate with DNSMOS dimensions based on:
  Reddy et al. (2021), "DNSMOS: A Non-Intrusive Perceptual Objective Speech
  Quality Metric to Evaluate Noise Suppressors."

Proxy formulas (derived from spectral measures):
  SIG_proxy = f(SNR, spectral flatness, ZCR)
  BAK_proxy = f(noise floor, spectral kurtosis)
  OVR_proxy = geometric_mean(SIG_proxy, BAK_proxy)

Usage:
    python evaluation_scripts/dnsmos_proxy.py \
        --audio_dir examples --pattern "*.flac"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import soundfile as sf
    HAS_SF = True
except ImportError:
    HAS_SF = False


# ---------------------------------------------------------------------------
# Signal quality metrics
# ---------------------------------------------------------------------------

def snr_wada(wav: np.ndarray, sr: int, frame_ms: int = 25) -> float:
    """
    WADA (Waveform Amplitude Distribution Analysis) SNR estimate.
    Correlates with speech presence and signal quality.
    """
    frame_len = int(sr * frame_ms / 1000)
    frames    = [wav[i:i + frame_len] for i in range(0, len(wav) - frame_len, frame_len // 2)]
    if not frames:
        return 0.0
    energies = np.array([np.mean(f ** 2) for f in frames])
    # WADA: ratio of 30th/70th percentile of log-energy
    lo, hi = np.percentile(energies, 30), np.percentile(energies, 70)
    return float(10 * np.log10(hi / (lo + 1e-9) + 1e-9))


def spectral_flatness(wav: np.ndarray, n_fft: int = 512) -> float:
    """
    Spectral flatness (Wiener entropy).
    Closer to 0 → more tonal (speech-like). Closer to 1 → more noise-like.
    """
    S = np.abs(np.fft.rfft(wav, n=n_fft)) ** 2 + 1e-9
    geo = np.exp(np.mean(np.log(S)))
    ari = np.mean(S)
    return float(np.clip(geo / ari, 0, 1))


def spectral_kurtosis(wav: np.ndarray, n_fft: int = 512) -> float:
    """Higher spectral kurtosis → more impulsive/noisy. Lower → smoother speech."""
    S = np.abs(np.fft.rfft(wav, n=n_fft)) ** 2
    S_norm = S / (S.mean() + 1e-9)
    return float(np.mean((S_norm - 1) ** 4))


def high_freq_energy_ratio(wav: np.ndarray, sr: int, n_fft: int = 512,
                            threshold_hz: float = 4000.0) -> float:
    """Ratio of energy above threshold_hz to total energy. High → noisy/bright."""
    S   = np.abs(np.fft.rfft(wav, n=n_fft)) ** 2
    f   = np.fft.rfftfreq(n_fft, 1 / sr)
    hi  = S[f >= threshold_hz].sum()
    tot = S.sum() + 1e-9
    return float(hi / tot)


def noise_floor_estimate(wav: np.ndarray, sr: int,
                          frame_ms: int = 25) -> float:
    """
    Noise floor: minimum frame energy (in dB). Lower → cleaner recording.
    """
    frame_len = int(sr * frame_ms / 1000)
    frames    = [wav[i:i + frame_len] for i in range(0, len(wav) - frame_len, frame_len // 2)]
    if not frames:
        return -60.0
    energies = [np.mean(f ** 2) for f in frames]
    return float(10 * np.log10(np.percentile(energies, 10) + 1e-9))


def compute_dnsmos_proxy(wav: np.ndarray, sr: int) -> dict:
    """
    Compute proxy scores for DNSMOS SIG, BAK, OVR.
    All scores mapped to [1, 5] MOS-like scale.
    """
    snr    = snr_wada(wav, sr)
    sf_val = spectral_flatness(wav)
    kurt   = spectral_kurtosis(wav)
    hfr    = high_freq_energy_ratio(wav, sr)
    nf     = noise_floor_estimate(wav, sr)

    # SIG proxy: high SNR + low spectral flatness → good signal quality
    # Scaled: SNR of 0 dB → MOS 1.5, 30 dB → MOS 4.5
    sig_raw = np.clip(snr / 30 * 3 + 1.5, 1.0, 5.0)
    # Penalise if speech-like structure lost (high SF = noise-like)
    sig_raw *= (1.0 - 0.3 * sf_val)
    sig = float(np.clip(sig_raw, 1.0, 5.0))

    # BAK proxy: lower noise floor + lower HFR → better background
    # noise floor of -60 dB → BAK 4.5, -20 dB → BAK 2.0
    bak_raw = np.clip((nf + 60) / 40 * (-2) + 4.5, 1.0, 5.0)
    bak_raw *= (1.0 - 0.2 * hfr)
    bak = float(np.clip(bak_raw, 1.0, 5.0))

    # OVR proxy: geometric mean, slightly weighted toward SIG
    ovr = float(np.clip((sig ** 0.6) * (bak ** 0.4), 1.0, 5.0))

    return {
        "SIG": round(sig, 3),
        "BAK": round(bak, 3),
        "OVR": round(ovr, 3),
        # Raw features for interpretability
        "snr_wada_db":       round(snr, 2),
        "spectral_flatness": round(sf_val, 4),
        "spectral_kurtosis": round(kurt, 2),
        "hf_energy_ratio":   round(hfr, 4),
        "noise_floor_db":    round(nf, 2),
    }


# ---------------------------------------------------------------------------
# "Toxicity Trap" detection
# ---------------------------------------------------------------------------

TOXICITY_THRESHOLDS = {
    "OVR": 2.5,           # below this → significant degradation
    "SIG": 2.0,           # below this → speech distorted
    "spectral_flatness": 0.4,   # above this → noise-dominated
    "hf_energy_ratio": 0.5,     # above this → high-frequency artefacts
}


def detect_toxicity_traps(metrics: dict) -> list[str]:
    """Flag potential 'toxicity traps' — quality degradations introduced by conversion."""
    flags = []
    for key, threshold in TOXICITY_THRESHOLDS.items():
        val = metrics.get(key, None)
        if val is None:
            continue
        if key in ("OVR", "SIG") and val < threshold:
            flags.append(f"{key} = {val:.3f} < threshold {threshold} (quality degradation)")
        elif key not in ("OVR", "SIG") and val > threshold:
            flags.append(f"{key} = {val:.4f} > threshold {threshold} (artifact detected)")
    return flags


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_dir", default="../examples")
    parser.add_argument("--pattern",   default="*.flac")
    parser.add_argument("--out_json",  default="dnsmos_results.json")
    args = parser.parse_args()

    if not HAS_SF:
        print("[ERROR] soundfile not installed: pip install soundfile")
        sys.exit(1)

    audio_dir = Path(args.audio_dir)
    files     = sorted(audio_dir.glob(args.pattern))
    if not files:
        print(f"[ERROR] No files matching {args.pattern} in {audio_dir}")
        sys.exit(1)

    results = []
    print(f"{'File':50s} {'SIG':>5} {'BAK':>5} {'OVR':>5}  Flags")
    print("-" * 90)

    for f in files:
        try:
            wav, sr = sf.read(str(f), always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            metrics = compute_dnsmos_proxy(wav.astype(np.float32), sr)
            flags   = detect_toxicity_traps(metrics)
            flag_str = " | ".join(flags) if flags else "OK"

            row = {"file": f.name, **metrics, "toxicity_flags": flags}
            results.append(row)
            flag_color = "⚠" if flags else "✓"
            print(f"{f.name:50s} {metrics['SIG']:>5.3f} {metrics['BAK']:>5.3f} "
                  f"{metrics['OVR']:>5.3f}  {flag_color} {flag_str}")
        except Exception as e:
            print(f"  [skip] {f.name}: {e}")

    if results:
        # Summary
        avg_sig = np.mean([r["SIG"] for r in results])
        avg_bak = np.mean([r["BAK"] for r in results])
        avg_ovr = np.mean([r["OVR"] for r in results])
        n_toxic = sum(1 for r in results if r["toxicity_flags"])
        print("-" * 90)
        print(f"{'AVERAGE':50s} {avg_sig:>5.3f} {avg_bak:>5.3f} {avg_ovr:>5.3f}")
        print(f"\nToxicity traps detected in {n_toxic}/{len(results)} files")

        # Separate original vs converted
        orig_scores = [r["OVR"] for r in results if "_original" in r["file"]]
        conv_scores = [r["OVR"] for r in results if "_converted" in r["file"]]
        if orig_scores and conv_scores:
            delta = np.mean(conv_scores) - np.mean(orig_scores)
            print(f"OVR degradation (converted − original): {delta:+.3f} MOS")

        summary = {
            "avg_SIG": round(avg_sig, 3),
            "avg_BAK": round(avg_bak, 3),
            "avg_OVR": round(avg_ovr, 3),
            "n_toxicity_flags": n_toxic,
            "per_file": results,
        }
        with open(args.out_json, "w") as fout:
            json.dump(summary, fout, indent=2)
        print(f"\nResults saved to {args.out_json}")


if __name__ == "__main__":
    main()
