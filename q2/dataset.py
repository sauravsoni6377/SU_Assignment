"""
dataset.py
Dataset and batch sampling for disentangled speaker recognition.

Uses LibriSpeech as training/evaluation corpus.
Session (environment) is proxied by chapter ID (same chapter = same environment).
Triplet batch: (x_i,1, x_i,2) from same speaker+chapter; x_i,3 from same speaker, different chapter.

Also provides:
  - VerificationDataset: for EER evaluation (pairs)
  - augment_waveform: RMS-matched additive noise augmentation
"""

from __future__ import annotations

import os
import random
import collections
import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T
from pathlib import Path
from torch.utils.data import Dataset, DataLoader


# ─────────────────────────────────────────────────────────────────────────────
# Mel spectrogram extractor
# ─────────────────────────────────────────────────────────────────────────────
def make_mel_transform(sample_rate: int = 16000, n_mels: int = 80,
                       n_fft: int = 512, hop: int = 160,
                       win: int = 400) -> T.MelSpectrogram:
    return T.MelSpectrogram(
        sample_rate=sample_rate, n_fft=n_fft, hop_length=hop,
        win_length=win, n_mels=n_mels, window_fn=torch.hamming_window,
        power=2.0,
    )


def waveform_to_logmel(waveform: torch.Tensor,
                       mel_fn: T.MelSpectrogram,
                       floor: float = 1e-5) -> torch.Tensor:
    """waveform (1, T) → log Mel (n_mels, frames)"""
    mel = mel_fn(waveform.squeeze(0))   # (n_mels, frames)
    return torch.log(mel.clamp(min=floor))


# ─────────────────────────────────────────────────────────────────────────────
# Noise augmentation
# ─────────────────────────────────────────────────────────────────────────────
def augment_waveform(waveform: torch.Tensor,
                     noise_dir: str | None = None,
                     snr_range: tuple = (5, 20)) -> torch.Tensor:
    """
    Add additive noise at a random SNR drawn from snr_range.
    If noise_dir is None, uses white Gaussian noise.
    """
    snr_db = random.uniform(*snr_range)
    signal_power = waveform.pow(2).mean() + 1e-9

    if noise_dir is not None:
        noise_files = list(Path(noise_dir).rglob("*.wav"))
        if noise_files:
            nfile = random.choice(noise_files)
            noise, sr_n = torchaudio.load(nfile)
            if noise.shape[0] > 1:
                noise = noise.mean(0, keepdim=True)
            # Match length
            if noise.shape[1] < waveform.shape[1]:
                repeats = (waveform.shape[1] // noise.shape[1]) + 1
                noise = noise.repeat(1, repeats)
            noise = noise[:, :waveform.shape[1]]
        else:
            noise = torch.randn_like(waveform)
    else:
        noise = torch.randn_like(waveform)

    noise_power = noise.pow(2).mean() + 1e-9
    scale = torch.sqrt(signal_power / (noise_power * 10 ** (snr_db / 10)))
    return (waveform + scale * noise).clamp(-1.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Build speaker → {session: [utterance_paths]} index from LibriSpeech
# ─────────────────────────────────────────────────────────────────────────────
def build_librispeech_index(root: str, split: str = "train-clean-100"):
    """
    Returns:
      speaker_to_sessions: dict[spk_id: str, dict[chapter_id: str, list[path]]]
    """
    data_root = Path(root) / "LibriSpeech" / split
    if not data_root.exists():
        raise FileNotFoundError(f"LibriSpeech not found at {data_root}. "
                                "Run train.py with --download first.")

    speaker_to_sessions = collections.defaultdict(
        lambda: collections.defaultdict(list))

    for flac in data_root.rglob("*.flac"):
        # Path: .../speaker_id/chapter_id/filename.flac
        parts = flac.parts
        spk_id  = parts[-3]
        chap_id = parts[-2]
        speaker_to_sessions[spk_id][chap_id].append(str(flac))

    # Filter: keep only speakers with ≥2 sessions
    valid = {s: dict(ch) for s, ch in speaker_to_sessions.items()
             if len(ch) >= 2}
    print(f"[dataset] {split}: {len(valid)} speakers with ≥2 sessions.")
    return valid


# ─────────────────────────────────────────────────────────────────────────────
# Triplet Dataset
# ─────────────────────────────────────────────────────────────────────────────
class TripletSpeakerDataset(Dataset):
    """
    Each item is a triplet (x1, x2, x3, speaker_label) where:
      - x1, x2: from same speaker, same chapter (same environment)
      - x3:     from same speaker, different chapter (different environment)

    Mirrors the batch construction in §3.1 of the paper using
    chapter IDs as session proxies.
    """

    def __init__(self, speaker_index: dict,
                 sample_rate: int = 16000,
                 segment_ms: float = 2000.0,
                 n_mels: int = 80,
                 augment: bool = False,
                 noise_dir: str | None = None):
        self.spk_index   = speaker_index
        self.speakers    = sorted(speaker_index.keys())
        self.spk_to_idx  = {s: i for i, s in enumerate(self.speakers)}
        self.sr          = sample_rate
        self.seg_len     = int(segment_ms / 1000 * sample_rate)
        self.mel_fn      = make_mel_transform(sample_rate, n_mels)
        self.augment     = augment
        self.noise_dir   = noise_dir
        # Pre-build triplet list for deterministic iteration
        self._build_triplets()

    def _build_triplets(self, n_per_speaker: int = 40):
        self.triplets = []
        for spk in self.speakers:
            sessions = list(self.spk_index[spk].keys())
            for _ in range(n_per_speaker):
                # Pick session A (for x1, x2) and session B (for x3)
                if len(sessions) < 2:
                    continue
                s_a, s_b = random.sample(sessions, 2)
                files_a = self.spk_index[spk][s_a]
                files_b = self.spk_index[spk][s_b]
                if len(files_a) < 2:
                    continue
                f1, f2 = random.sample(files_a, 2)
                f3 = random.choice(files_b)
                self.triplets.append((spk, f1, f2, f3))

    def _load_segment(self, path: str) -> torch.Tensor:
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != self.sr:
            wav = torchaudio.functional.resample(wav, sr, self.sr)
        # Random crop / pad to fixed length
        L = wav.shape[1]
        if L >= self.seg_len:
            start = random.randint(0, L - self.seg_len)
            wav = wav[:, start: start + self.seg_len]
        else:
            wav = torch.nn.functional.pad(wav, (0, self.seg_len - L))
        return wav

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        spk, f1, f2, f3 = self.triplets[idx]
        label = self.spk_to_idx[spk]

        w1 = self._load_segment(f1)
        w2 = self._load_segment(f2)
        w3 = self._load_segment(f3)

        if self.augment:
            # Apply same augmentation to w1, w2 (same environment)
            # Apply different augmentation to w3
            snr1 = random.uniform(10, 20)
            snr3 = random.uniform(5,  15)
            w1 = augment_waveform(w1, self.noise_dir, (snr1, snr1))
            w2 = augment_waveform(w2, self.noise_dir, (snr1, snr1))
            w3 = augment_waveform(w3, self.noise_dir, (snr3, snr3))

        x1 = waveform_to_logmel(w1, self.mel_fn)
        x2 = waveform_to_logmel(w2, self.mel_fn)
        x3 = waveform_to_logmel(w3, self.mel_fn)

        return x1, x2, x3, torch.tensor(label, dtype=torch.long)


# ─────────────────────────────────────────────────────────────────────────────
# Verification Dataset (for EER evaluation)
# ─────────────────────────────────────────────────────────────────────────────
class VerificationDataset(Dataset):
    """
    Loads utterances for speaker verification evaluation.
    Returns (log_mel, speaker_label, utterance_id)
    """
    def __init__(self, speaker_index: dict,
                 sample_rate: int = 16000,
                 segment_ms: float = 4000.0,
                 n_mels: int = 80,
                 n_segments: int = 5,
                 noise_level: float = 0.0,
                 noise_dir: str | None = None):
        self.spk_index   = speaker_index
        self.speakers    = sorted(speaker_index.keys())
        self.spk_to_idx  = {s: i for i, s in enumerate(self.speakers)}
        self.sr          = sample_rate
        self.seg_len     = int(segment_ms / 1000 * sample_rate)
        self.n_segments  = n_segments
        self.mel_fn      = make_mel_transform(sample_rate, n_mels)
        self.noise_level = noise_level
        self.noise_dir   = noise_dir
        self._build_utterance_list()

    def _build_utterance_list(self):
        self.items = []   # (path, spk_idx, utt_id)
        for spk in self.speakers:
            idx = self.spk_to_idx[spk]
            for chap, files in self.spk_index[spk].items():
                for path in files:
                    self.items.append((path, idx, f"{spk}_{chap}"))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, spk_idx, utt_id = self.items[i]
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != self.sr:
            wav = torchaudio.functional.resample(wav, sr, self.sr)
        # Pad/trim to seg_len
        L = wav.shape[1]
        if L >= self.seg_len:
            wav = wav[:, :self.seg_len]
        else:
            wav = torch.nn.functional.pad(wav, (0, self.seg_len - L))
        # Optional noise
        if self.noise_level > 0:
            snr = self.noise_level  # treat as fixed SNR dB
            wav = augment_waveform(wav, self.noise_dir, (snr, snr))

        x = waveform_to_logmel(wav, self.mel_fn)
        return x, spk_idx, utt_id


# ─────────────────────────────────────────────────────────────────────────────
# Build verification trial pairs
# ─────────────────────────────────────────────────────────────────────────────
def build_verification_trials(speaker_index: dict,
                               n_positive: int = 500,
                               n_negative: int = 500,
                               seed: int = 42) -> list[tuple]:
    """
    Returns list of (path1, path2, label) where label=1 means same speaker.
    """
    rng = random.Random(seed)
    speakers = sorted(speaker_index.keys())
    trials = []

    # Positive pairs: same speaker, random files
    for _ in range(n_positive):
        spk = rng.choice(speakers)
        all_files = [f for files in speaker_index[spk].values() for f in files]
        if len(all_files) < 2:
            continue
        f1, f2 = rng.sample(all_files, 2)
        trials.append((f1, f2, 1))

    # Negative pairs: different speakers
    for _ in range(n_negative):
        s1, s2 = rng.sample(speakers, 2)
        f1 = rng.choice([f for files in speaker_index[s1].values()
                         for f in files])
        f2 = rng.choice([f for files in speaker_index[s2].values()
                         for f in files])
        trials.append((f1, f2, 0))

    rng.shuffle(trials)
    return trials


# ─────────────────────────────────────────────────────────────────────────────
# Download LibriSpeech if needed
# ─────────────────────────────────────────────────────────────────────────────
def download_librispeech(root: str, splits: list[str]):
    for split in splits:
        path = Path(root) / "LibriSpeech" / split
        if not path.exists():
            print(f"Downloading LibriSpeech {split}...")
            torchaudio.datasets.LIBRISPEECH(root=root, url=split, download=True)
        else:
            print(f"Found: {path}")
