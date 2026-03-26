"""
fad_eval.py — Fréchet Audio Distance (FAD) Evaluation
Computes FAD between original and privacy-converted audio using mel-spectrogram
statistics as a proxy for VGGish embeddings (which require TensorFlow).

FAD = ||μ₁ - μ₂||² + Tr(Σ₁ + Σ₂ - 2 * (Σ₁Σ₂)^½)

Lower FAD = converted audio is closer in distribution to the original.
Values near 0 indicate minimal perceptual degradation.

Usage:
    python evaluation_scripts/fad_eval.py \
        --orig_dir examples --converted_dir examples
    # Automatically pairs *_original.flac with *_converted.flac
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

try:
    import soundfile as sf
    HAS_SF = True
except ImportError:
    HAS_SF = False

try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def mel_spectrogram(wav: np.ndarray, sr: int, n_mels: int = 64,
                    n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    """
    Compute log-mel spectrogram as VGGish proxy features.
    Returns (n_mels, T) array.
    """
    if HAS_LIBROSA:
        S = librosa.feature.melspectrogram(y=wav, sr=sr, n_mels=n_mels,
                                           n_fft=n_fft, hop_length=hop)
        return librosa.power_to_db(S, ref=np.max)

    # Manual fallback
    frame_len = n_fft
    frames    = [wav[i:i + frame_len] * np.hanning(frame_len)
                 for i in range(0, len(wav) - frame_len, hop)]
    if not frames:
        return np.zeros((n_mels, 1))
    specs = np.array([np.abs(np.fft.rfft(f, n=n_fft)) ** 2 for f in frames])

    # Triangular mel filterbank
    f_min, f_max = 0.0, sr / 2
    mel_min  = 2595 * np.log10(1 + f_min / 700)
    mel_max  = 2595 * np.log10(1 + f_max / 700)
    mel_pts  = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts   = 700 * (10 ** (mel_pts / 2595) - 1)
    bin_pts  = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fbank    = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        for k in range(bin_pts[m - 1], min(bin_pts[m], fbank.shape[1])):
            fbank[m - 1, k] = (k - bin_pts[m - 1]) / (bin_pts[m] - bin_pts[m - 1] + 1e-9)
        for k in range(bin_pts[m], min(bin_pts[m + 1], fbank.shape[1])):
            fbank[m - 1, k] = (bin_pts[m + 1] - k) / (bin_pts[m + 1] - bin_pts[m] + 1e-9)

    mel = np.log(specs @ fbank.T + 1e-9)
    return mel.T  # (n_mels, T)


def extract_features(wav_path: str, n_mels: int = 64) -> np.ndarray:
    """Load audio and extract flattened per-frame mel features."""
    if HAS_SF:
        wav, sr = sf.read(wav_path, always_2d=False)
    else:
        raise RuntimeError("soundfile is required")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    mel = mel_spectrogram(wav.astype(np.float32), sr, n_mels=n_mels)
    return mel.T  # (T, n_mels) — each row is one frame


# ---------------------------------------------------------------------------
# FAD computation
# ---------------------------------------------------------------------------

def compute_stats(features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute mean and covariance of feature matrix (N, D)."""
    mu  = features.mean(axis=0)
    cov = np.cov(features, rowvar=False)
    return mu, cov


def matrix_sqrt(A: np.ndarray) -> np.ndarray:
    """Compute matrix square root via eigendecomposition."""
    vals, vecs = np.linalg.eigh(A)
    vals = np.maximum(vals, 0)               # numerical stability
    return vecs @ np.diag(np.sqrt(vals)) @ vecs.T


def frechet_distance(mu1: np.ndarray, sigma1: np.ndarray,
                     mu2: np.ndarray, sigma2: np.ndarray) -> float:
    """
    Fréchet distance between two multivariate Gaussians:
    FD = ||μ₁-μ₂||² + Tr(Σ₁ + Σ₂ - 2*(Σ₁Σ₂)^½)
    """
    diff  = mu1 - mu2
    dot   = diff @ diff

    # Product: (Σ₁Σ₂)^½  via  sqrt(sigma1) · sigma2 · sqrt(sigma1), then sqrt again
    sqrt1    = matrix_sqrt(sigma1)
    mid      = sqrt1 @ sigma2 @ sqrt1
    sqrt_mid = matrix_sqrt(mid)
    trace    = np.trace(sigma1 + sigma2 - 2 * sqrt_mid)

    return float(dot + trace)


def compute_fad(orig_features: np.ndarray,
                conv_features: np.ndarray) -> float:
    """FAD between two sets of frames (N1, D) and (N2, D)."""
    mu1, sigma1 = compute_stats(orig_features)
    mu2, sigma2 = compute_stats(conv_features)
    return frechet_distance(mu1, sigma1, mu2, sigma2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_all_features(directory: str, suffix: str, n_mels: int = 64) -> np.ndarray:
    """Load and concatenate features from all matching files."""
    files = sorted(Path(directory).glob(f"*{suffix}"))
    if not files:
        raise FileNotFoundError(f"No files matching *{suffix} in {directory}")
    all_feats = []
    for f in files:
        try:
            all_feats.append(extract_features(str(f), n_mels=n_mels))
        except Exception as e:
            print(f"  [skip] {f.name}: {e}")
    if not all_feats:
        raise RuntimeError("No features extracted.")
    return np.vstack(all_feats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orig_dir",   default="../examples",
                        help="Directory containing *_original.flac files")
    parser.add_argument("--conv_dir",   default="../examples",
                        help="Directory containing *_converted.flac files")
    parser.add_argument("--n_mels",     type=int, default=64)
    parser.add_argument("--out_json",   default="fad_results.json")
    args = parser.parse_args()

    print("Loading original audio features…")
    orig_feats = load_all_features(args.orig_dir, "_original.flac", args.n_mels)
    print(f"  {orig_feats.shape[0]} frames from original files")

    print("Loading converted audio features…")
    conv_feats = load_all_features(args.conv_dir, "_converted.flac", args.n_mels)
    print(f"  {conv_feats.shape[0]} frames from converted files")

    print("Computing FAD…")
    fad = compute_fad(orig_feats, conv_feats)
    print(f"\n  FAD (mel-proxy) = {fad:.4f}")

    # Interpretation
    if fad < 5:
        interpretation = "Excellent — minimal perceptual distortion"
    elif fad < 20:
        interpretation = "Good — slight spectral shift (expected for voice conversion)"
    elif fad < 50:
        interpretation = "Moderate — audible transformation artefacts present"
    else:
        interpretation = "High — significant audio degradation"
    print(f"  Interpretation: {interpretation}")

    # Per-pair FAD
    orig_files = sorted(Path(args.orig_dir).glob("*_original.flac"))
    conv_files = sorted(Path(args.conv_dir).glob("*_converted.flac"))
    pair_results = []
    print("\nPer-pair FAD:")
    for of, cf in zip(orig_files, conv_files):
        try:
            of_feats = extract_features(str(of), n_mels=args.n_mels)
            cf_feats = extract_features(str(cf), n_mels=args.n_mels)
            # Per-pair: compare single-file statistics
            pair_fad = compute_fad(of_feats, cf_feats)
            tag = of.stem.replace("_original", "")
            print(f"  {tag:40s}: FAD = {pair_fad:.4f}")
            pair_results.append({"pair": tag, "fad": round(pair_fad, 4)})
        except Exception as e:
            print(f"  [skip] {of.name}: {e}")

    result = {
        "overall_fad": round(fad, 4),
        "interpretation": interpretation,
        "n_orig_frames": int(orig_feats.shape[0]),
        "n_conv_frames": int(conv_feats.shape[0]),
        "per_pair": pair_results,
    }
    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nResults saved to {args.out_json}")


if __name__ == "__main__":
    main()
