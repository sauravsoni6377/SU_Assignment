"""
pp_demo.py — Privacy-Preserving Voice Conversion Demo
Generates synthetic utterances for each demographic, applies conversions,
saves before/after audio pairs to examples/, and measures ASR-proxy quality.

Usage:
    python pp_demo.py [--out_dir examples] [--sr 16000]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

# Local imports
sys.path.insert(0, str(Path(__file__).parent))
from privacymodule import SignalPrivacyConverter, DEMOGRAPHIC_PROFILES, DEMOGRAPHIC_LIST


# ---------------------------------------------------------------------------
# Synthetic speech generation (re-uses Q2 synthesis approach)
# ---------------------------------------------------------------------------

def glottal_pulse(f0: float, sr: int, dur: float) -> np.ndarray:
    t   = np.linspace(0, dur, int(sr * dur), endpoint=False)
    sig = np.zeros_like(t)
    for k in range(1, 12):
        sig += (1.0 / k ** 0.8) * np.sin(2 * np.pi * k * f0 * t)
    return (sig / (np.abs(sig).max() + 1e-8)).astype(np.float32)


def apply_formants(sig: np.ndarray, f1: float, f2: float,
                   bw: float, sr: int) -> np.ndarray:
    from scipy.signal import lfilter
    def resonator(x, fc):
        r     = np.exp(-np.pi * bw / sr)
        theta = 2 * np.pi * fc / sr
        b = [1 - r, 0]
        a = [1, -2 * r * np.cos(theta), r ** 2]
        return lfilter(b, a, x)
    sig = resonator(sig, f1)
    sig = resonator(sig, f2)
    return (sig / (np.abs(sig).max() + 1e-8)).astype(np.float32)


DEMO_SYNTHESIS_PARAMS: dict[str, dict] = {
    "male_old":    {"f0": 95,  "f1": 650, "f2": 1200},
    "male_young":  {"f0": 130, "f1": 700, "f2": 1300},
    "female_old":  {"f0": 180, "f1": 800, "f2": 1600},
    "female_young":{"f0": 230, "f1": 850, "f2": 1800},
}


def synthesise_demo_audio(demo: str, sr: int = 16000,
                          dur: float = 3.0, seed: int = 0) -> np.ndarray:
    """Generate a synthetic voiced utterance representative of demographic."""
    rng  = np.random.default_rng(seed)
    p    = DEMO_SYNTHESIS_PARAMS[demo]
    f0   = p["f0"] * rng.uniform(0.97, 1.03)
    sig  = glottal_pulse(f0, sr, dur)
    sig  = apply_formants(sig, p["f1"], p["f2"], bw=80.0, sr=sr)
    # Light background noise (30 dB SNR)
    noise = rng.standard_normal(len(sig)).astype(np.float32) * 0.03
    sig   = sig + noise
    return (sig / (np.abs(sig).max() + 1e-8)).astype(np.float32)


# ---------------------------------------------------------------------------
# Quality metrics (ASR-proxy and audio quality)
# ---------------------------------------------------------------------------

def spectral_centroid_hz(wav: np.ndarray, sr: int, n_fft: int = 512) -> float:
    """Spectral centroid — proxy for brightness / intelligibility."""
    S  = np.abs(np.fft.rfft(wav, n=n_fft)) ** 2
    f  = np.fft.rfftfreq(n_fft, 1 / sr)
    return float(np.sum(f * S) / (np.sum(S) + 1e-9))


def zero_crossing_rate(wav: np.ndarray) -> float:
    return float(np.mean(np.abs(np.diff(np.sign(wav))) / 2))


def snr_estimate(original: np.ndarray, converted: np.ndarray) -> float:
    """Signal-to-distortion ratio (SDR) proxy."""
    signal_power = np.mean(original ** 2)
    diff_power   = np.mean((original - converted) ** 2)
    return 10 * np.log10(signal_power / (diff_power + 1e-9))


def pitch_estimate_hz(wav: np.ndarray, sr: int) -> float:
    """
    Simple autocorrelation-based F0 estimate.
    Returns dominant pitch in Hz (0 if unvoiced/unreliable).
    """
    frame_len = int(0.04 * sr)  # 40 ms
    centre    = len(wav) // 2
    frame     = wav[centre: centre + frame_len]
    if len(frame) < frame_len:
        return 0.0
    ac   = np.correlate(frame, frame, "full")[frame_len - 1:]
    ac  /= ac[0] + 1e-9
    # Search in 60–500 Hz
    lo, hi = int(sr / 500), int(sr / 60)
    lo, hi = max(lo, 1), min(hi, len(ac) - 1)
    peak   = lo + int(np.argmax(ac[lo:hi]))
    return float(sr / peak)


def content_preservation_score(orig: np.ndarray, conv: np.ndarray,
                                sr: int, n_mfcc: int = 13) -> float:
    """
    Proxy for linguistic content preservation:
    Cosine similarity between MFCC sequences (frame-averaged).
    Higher = more content preserved.
    """
    try:
        import librosa
        mfcc_orig = librosa.feature.mfcc(y=orig, sr=sr, n_mfcc=n_mfcc)
        mfcc_conv = librosa.feature.mfcc(y=conv, sr=sr, n_mfcc=n_mfcc)
        # Mean over time
        m1 = mfcc_orig.mean(axis=1)
        m2 = mfcc_conv.mean(axis=1)
        cos = float(np.dot(m1, m2) / (np.linalg.norm(m1) * np.linalg.norm(m2) + 1e-9))
        return cos
    except Exception:
        # Fallback: correlation of zero-crossing rates
        zcr1 = zero_crossing_rate(orig)
        zcr2 = zero_crossing_rate(conv)
        return 1.0 - abs(zcr1 - zcr2) / (zcr1 + zcr2 + 1e-9)


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

CONVERSION_PAIRS = [
    ("male_old",    "female_young"),
    ("male_young",  "female_old"),
    ("female_young","male_old"),
    ("female_old",  "male_young"),
    ("male_old",    "male_young"),
    ("female_old",  "female_young"),
]


def run_demo(out_dir: str = "examples", sr: int = 16000, dur: float = 3.0):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    converter = SignalPrivacyConverter(sample_rate=sr)

    results = []
    print(f"{'Pair':40s} {'F0_src':>8} {'F0_tgt':>8} {'Content':>9} {'Quality':>9}")
    print("-" * 78)

    for src_demo, tgt_demo in CONVERSION_PAIRS:
        # Generate source audio
        orig = synthesise_demo_audio(src_demo, sr=sr, dur=dur)

        # Apply privacy conversion
        conv = converter.convert(orig, sr, src=src_demo, tgt=tgt_demo)

        # Save files
        pair_tag = f"{src_demo}_to_{tgt_demo}"
        sf.write(str(Path(out_dir) / f"{pair_tag}_original.flac"),
                 orig, sr, subtype="PCM_16")
        sf.write(str(Path(out_dir) / f"{pair_tag}_converted.flac"),
                 conv, sr, subtype="PCM_16")

        # Metrics
        f0_orig = pitch_estimate_hz(orig, sr)
        f0_conv = pitch_estimate_hz(conv, sr)
        content = content_preservation_score(orig, conv, sr)
        quality = snr_estimate(orig, conv)     # SDR proxy

        expected_f0 = DEMOGRAPHIC_PROFILES[tgt_demo]["f0_mean"]
        f0_error    = abs(f0_conv - expected_f0)

        results.append({
            "src": src_demo, "tgt": tgt_demo,
            "f0_orig": float(round(f0_orig, 1)), "f0_conv": float(round(f0_conv, 1)),
            "f0_expected": float(expected_f0), "f0_error": float(round(f0_error, 1)),
            "content_preservation": float(round(content, 4)),
            "sdr_db": float(round(quality, 2)),
        })
        print(f"{pair_tag:40s} {f0_orig:>8.1f} {f0_conv:>8.1f} "
              f"{content:>9.4f} {quality:>9.2f}")

    # Summary
    avg_content = np.mean([r["content_preservation"] for r in results])
    avg_f0_err  = np.mean([r["f0_error"] for r in results])
    print("-" * 78)
    print(f"{'Average':40s} {'':>8} {'':>8} {avg_content:>9.4f} {'':>9}")
    print(f"\n  Mean F0 conversion error: {avg_f0_err:.1f} Hz")
    print(f"  Mean content preservation: {avg_content:.4f} (cosine similarity)")

    # Save JSON
    summary = {"pairs": results,
               "avg_content_preservation": float(round(avg_content, 4)),
               "avg_f0_error_hz": float(round(avg_f0_err, 1))}
    out_json = Path(out_dir) / "demo_results.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {out_json}")
    print(f"Audio pairs saved to {out_dir}/")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="examples")
    parser.add_argument("--sr",      type=int, default=16000)
    parser.add_argument("--dur",     type=float, default=3.0)
    args = parser.parse_args()
    run_demo(args.out_dir, args.sr, args.dur)
