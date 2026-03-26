"""
generate_synthetic_data.py
Generate a synthetic multi-speaker dataset that mirrors LibriSpeech structure.

Each "speaker" is characterised by:
  - A fundamental frequency f0 (pitch)
  - Two formant frequencies (F1, F2) that shape vocal-tract resonances

Each "session" (chapter) has a different background noise SNR,
simulating the environment-mismatch scenario the paper addresses.

Output: data/librispeech/LibriSpeech/train-clean-100/<spk>/<chapter>/<utt>.flac
        data/librispeech/LibriSpeech/test-clean/<spk>/<chapter>/<utt>.flac

Usage:
  python generate_synthetic_data.py
  python generate_synthetic_data.py --n_speakers 50 --train_utts 30
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import numpy as np
import soundfile as sf


def glottal_pulse(f0: float, sample_rate: int, duration_s: float) -> np.ndarray:
    """Synthesise a glottal-source signal as a sum of harmonics."""
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
    sig = np.zeros_like(t)
    for k in range(1, 12):           # first 11 harmonics
        amp = 1.0 / (k ** 0.8)     # spectral tilt
        sig += amp * np.sin(2 * np.pi * k * f0 * t)
    return sig / (np.abs(sig).max() + 1e-8)


def apply_formants(sig: np.ndarray, f1: float, f2: float,
                   bw: float, sample_rate: int) -> np.ndarray:
    """
    Simple two-resonator filter to shape vocal-tract formants.
    Uses direct-form IIR biquad resonators.
    """
    from scipy.signal import lfilter, butter
    def resonator(x, fc, bw):
        r = np.exp(-np.pi * bw / sample_rate)
        theta = 2 * np.pi * fc / sample_rate
        b = [1 - r, 0]
        a = [1, -2 * r * np.cos(theta), r ** 2]
        return lfilter(b, a, x)

    sig = resonator(sig, f1, bw)
    sig = resonator(sig, f2, bw)
    return sig / (np.abs(sig).max() + 1e-8)


def make_utterance(f0: float, f1: float, f2: float,
                   snr_db: float,
                   sample_rate: int = 16000,
                   duration_s: float = 3.0) -> np.ndarray:
    """Generate a single utterance for a given speaker + environment SNR."""
    sig = glottal_pulse(f0, sample_rate, duration_s)
    sig = apply_formants(sig, f1, f2, bw=80.0, sample_rate=sample_rate)
    # Add white noise at specified SNR
    sig_power = np.mean(sig ** 2) + 1e-9
    noise = np.random.randn(len(sig))
    noise_power = np.mean(noise ** 2) + 1e-9
    scale = np.sqrt(sig_power / (noise_power * 10 ** (snr_db / 10)))
    sig = sig + scale * noise
    # Introduce slight pitch jitter to make utterances distinct
    return sig.astype(np.float32)


def generate_dataset(root: str,
                     split: str,
                     n_speakers: int,
                     n_chapters: int,
                     n_utts_per_chapter: int,
                     f0_range: tuple = (80, 220),
                     snr_range: tuple = (15, 35),
                     sample_rate: int = 16000,
                     duration_s: float = 3.0,
                     seed: int = 42):
    """
    Generate synthetic LibriSpeech-like dataset.
    Speaker identity: different (f0, f1, f2) per speaker
    Session identity: different SNR per chapter (simulates environment)
    """
    rng = np.random.RandomState(seed)
    base = Path(root) / "LibriSpeech" / split
    base.mkdir(parents=True, exist_ok=True)

    # Assign unique speaker parameters
    speakers = []
    for i in range(n_speakers):
        f0 = rng.uniform(*f0_range)
        f1 = rng.uniform(300, 900)    # first formant
        f2 = f1 + rng.uniform(600, 1200)  # second formant
        speakers.append({'id': f"{1000 + i:04d}", 'f0': f0, 'f1': f1, 'f2': f2})

    total = 0
    for spk in speakers:
        # Assign different SNR per chapter (different environment)
        chapter_snrs = rng.uniform(*snr_range, size=n_chapters)
        for ch_idx, snr in enumerate(chapter_snrs):
            chapter_id = f"{100 + ch_idx:04d}"
            utt_dir = base / spk['id'] / chapter_id
            utt_dir.mkdir(parents=True, exist_ok=True)
            for utt_idx in range(n_utts_per_chapter):
                utt_id = f"{spk['id']}-{chapter_id}-{utt_idx:04d}"
                path = utt_dir / f"{utt_id}.flac"
                if not path.exists():
                    # Add slight jitter to pitch per utterance
                    f0_j = spk['f0'] * rng.uniform(0.95, 1.05)
                    dur  = duration_s * rng.uniform(0.8, 1.2)
                    sig  = make_utterance(f0_j, spk['f1'], spk['f2'],
                                         snr, sample_rate, dur)
                    sf.write(str(path), sig, sample_rate, subtype='PCM_16')
                    total += 1

    print(f"Generated {total} utterances for {split} "
          f"({n_speakers} speakers, {n_chapters} chapters, "
          f"{n_utts_per_chapter} utts/chapter)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_train_speakers', type=int, default=60)
    parser.add_argument('--n_test_speakers',  type=int, default=20)
    parser.add_argument('--n_chapters',       type=int, default=3)
    parser.add_argument('--train_utts',       type=int, default=20,
                        help='utterances per chapter (training)')
    parser.add_argument('--test_utts',        type=int, default=10,
                        help='utterances per chapter (testing)')
    parser.add_argument('--data_root',        default='./data/librispeech')
    parser.add_argument('--seed',             type=int, default=42)
    args = parser.parse_args()

    print("Generating synthetic LibriSpeech-like dataset...")
    generate_dataset(
        args.data_root, 'train-clean-100',
        n_speakers=args.n_train_speakers,
        n_chapters=args.n_chapters,
        n_utts_per_chapter=args.train_utts,
        seed=args.seed,
    )
    generate_dataset(
        args.data_root, 'test-clean',
        n_speakers=args.n_test_speakers,
        n_chapters=args.n_chapters,
        n_utts_per_chapter=args.test_utts,
        seed=args.seed + 1,
    )
    print("Done. Data written to", args.data_root)


if __name__ == '__main__':
    main()
