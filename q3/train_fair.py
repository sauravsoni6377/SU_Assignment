"""
train_fair.py — Fairness-Aware Speech Recognition Training
Trains a lightweight ASR (CTC phoneme recogniser) with a custom GroupFairnessLoss
that penalises the performance gap between demographic groups.

Fairness Loss:
    L_total = L_CTC + λ_fair * L_fair
    L_fair  = Var_g(L_CTC_g)     (variance of per-group CTC losses)

This minimises the standard deviation of losses across groups, enforcing
Equalised Loss as a fairness criterion.

Dataset: Synthetic multi-speaker data (same structure as Q2) with demographic
         metadata attached. Each speaker is assigned to one demographic group.

Usage:
    python train_fair.py [--epochs 30] [--batch 32] [--lambda_fair 0.5]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from privacymodule import DEMOGRAPHIC_LIST, DEMOGRAPHIC_PROFILES, DEMO_IDX


# ---------------------------------------------------------------------------
# Synthetic speech + phoneme dataset
# ---------------------------------------------------------------------------

PHONEMES = ["SIL", "AE", "AH", "AY", "B", "CH", "D", "EH", "F", "G",
            "HH", "IH", "IY", "JH", "K", "L", "M", "N", "OW", "P",
            "R", "S", "SH", "T", "TH", "UH", "UW", "V", "W", "Z"]
N_PHONEMES = len(PHONEMES)


def synthesise_mel(demo: str, sr: int = 16000, dur: float = 3.0,
                   n_mels: int = 40, seed: int = 0) -> np.ndarray:
    """Generate a synthetic mel-spectrogram for a given demographic."""
    p = DEMOGRAPHIC_PROFILES[demo]
    rng = np.random.default_rng(seed)
    f0  = p["f0_mean"] * rng.uniform(0.95, 1.05)

    # Simple harmonic signal
    t   = np.linspace(0, dur, int(sr * dur), endpoint=False)
    sig = sum((1.0 / k ** 0.8) * np.sin(2 * np.pi * k * f0 * t)
              for k in range(1, 8))
    sig = (sig / (np.abs(sig).max() + 1e-8)).astype(np.float32)

    # Compute mel-spectrogram (manual to avoid librosa dependency)
    hop   = 160
    frame = 512
    frames = [sig[i:i + frame] for i in range(0, len(sig) - frame, hop)]
    specs  = np.array([np.abs(np.fft.rfft(f * np.hanning(frame), n=frame)) ** 2
                       for f in frames], dtype=np.float32)   # (T, F/2+1)

    # Mel filterbank (triangular)
    f_min, f_max = 80.0, sr / 2
    mel_min  = 2595 * np.log10(1 + f_min / 700)
    mel_max  = 2595 * np.log10(1 + f_max / 700)
    mel_pts  = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts   = 700 * (10 ** (mel_pts / 2595) - 1)
    bin_pts  = np.floor((frame + 1) * hz_pts / sr).astype(int)

    fbank = np.zeros((n_mels, frame // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        for k in range(bin_pts[m - 1], bin_pts[m]):
            fbank[m - 1, k] = (k - bin_pts[m - 1]) / (bin_pts[m] - bin_pts[m - 1] + 1e-9)
        for k in range(bin_pts[m], bin_pts[m + 1]):
            fbank[m - 1, k] = (bin_pts[m + 1] - k) / (bin_pts[m + 1] - bin_pts[m] + 1e-9)

    mel_spec = np.log(specs @ fbank.T + 1e-9)  # (T, n_mels)
    return mel_spec.T  # (n_mels, T)


def make_synthetic_phonemes(length: int, seed: int = 0) -> np.ndarray:
    """Generate a random phoneme sequence as ground truth."""
    rng = np.random.default_rng(seed)
    return rng.integers(1, N_PHONEMES, size=max(1, length // 20)).astype(np.int64)


class FairSpeechDataset(Dataset):
    """
    Synthetic fairness dataset:
      - 4 demographic groups (same as privacymodule)
      - Optionally biased: fewer samples for underrepresented groups
    """
    def __init__(self, n_per_group: int = 100, sr: int = 16000,
                 n_mels: int = 40, dur: float = 2.0,
                 bias: bool = True, seed: int = 42):
        self.items = []
        rng = np.random.default_rng(seed)
        # Bias: male groups get 3× more data than female (documented real-world issue)
        group_counts = {
            "male_old":     n_per_group * 3 if bias else n_per_group,
            "male_young":   n_per_group * 3 if bias else n_per_group,
            "female_old":   n_per_group,
            "female_young": n_per_group,
        }
        for demo, count in group_counts.items():
            for i in range(count):
                s = rng.integers(0, 100000)
                mel  = synthesise_mel(demo, sr=sr, n_mels=n_mels, dur=dur, seed=int(s))
                phon = make_synthetic_phonemes(mel.shape[1], seed=int(s))
                self.items.append({
                    "mel":    torch.from_numpy(mel),        # (n_mels, T)
                    "labels": torch.from_numpy(phon),       # (L,)
                    "demo":   DEMO_IDX[demo],
                    "demo_str": demo,
                })

    def __len__(self):  return len(self.items)
    def __getitem__(self, idx): return self.items[idx]


def collate_fn(batch):
    mels   = [b["mel"] for b in batch]
    labels = [b["labels"] for b in batch]
    demos  = torch.tensor([b["demo"] for b in batch], dtype=torch.long)
    T_max  = max(m.shape[1] for m in mels)
    mels_p = torch.stack([F.pad(m, (0, T_max - m.shape[1])) for m in mels])
    return mels_p, labels, demos


# ---------------------------------------------------------------------------
# Model: lightweight CTC-based phoneme recogniser
# ---------------------------------------------------------------------------

class ConvASR(nn.Module):
    """
    Small 1-D CNN CTC phoneme recogniser.
    Input:  (B, n_mels, T)
    Output: (T, B, N_PHONEMES + 1)   — log-softmax for CTC
    """
    def __init__(self, n_mels: int = 40, n_classes: int = N_PHONEMES + 1,
                 hidden: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_mels, hidden, 5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, 5, padding=2, stride=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden * 2, 5, padding=2),
            nn.BatchNorm1d(hidden * 2),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_mels, T)
        h = self.encoder(x)          # (B, C, T')
        h = h.permute(2, 0, 1)       # (T', B, C)
        return F.log_softmax(self.fc(h), dim=-1)


# ---------------------------------------------------------------------------
# Fairness Loss
# ---------------------------------------------------------------------------

class GroupFairnessLoss(nn.Module):
    """
    Variance-based group fairness regularisation.

    L_fair = Var_g(L_CTC_g) = (1/G) * Σ_g (L_g - L̄)²

    This penalises configurations where some demographic groups have
    significantly higher task loss than others, directly addressing
    the performance gap documented in the bias audit.

    Alternatives (configurable):
      - "max_gap":   max_g(L_g) - min_g(L_g)
      - "variance":  Var_g(L_g)               [default]
      - "threshold": Σ_g max(0, L_g - τ)
    """
    def __init__(self, n_groups: int = 4, criterion: str = "variance",
                 threshold: float = 0.5):
        super().__init__()
        self.n_groups   = n_groups
        self.criterion  = criterion
        self.threshold  = threshold

    def forward(self, per_group_losses: dict) -> torch.Tensor:
        """
        Args:
            per_group_losses: dict {group_idx: loss_tensor or scalar}
        Returns scalar fairness penalty.
        """
        vals = []
        for g in range(self.n_groups):
            if g in per_group_losses:
                v = per_group_losses[g]
                vals.append(v if isinstance(v, torch.Tensor) else torch.tensor(v))
        if len(vals) < 2:
            return torch.tensor(0.0, requires_grad=True)

        losses = torch.stack(vals)

        if self.criterion == "max_gap":
            return losses.max() - losses.min()
        elif self.criterion == "threshold":
            return F.relu(losses - self.threshold).mean()
        else:   # variance
            return losses.var()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def compute_ctc_loss(logits: torch.Tensor, labels: list,
                     input_lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (total_loss, per_sample_loss)."""
    from torch.nn import CTCLoss
    ctc  = CTCLoss(blank=N_PHONEMES, reduction="none", zero_infinity=True)
    tgt  = torch.cat(labels)
    tgt_lens = torch.tensor([len(l) for l in labels], dtype=torch.long)
    loss_per = ctc(logits, tgt, input_lengths, tgt_lens)  # (B,)
    return loss_per.mean(), loss_per


try:
    from typing import Tuple
except ImportError:
    Tuple = tuple


def train_one_epoch(model, loader, optimizer, device,
                    fairness_loss_fn: Optional[GroupFairnessLoss],
                    lambda_fair: float = 0.5):
    model.train()
    total_loss   = 0.0
    fair_penalty = 0.0
    group_losses = {g: [] for g in range(4)}

    for mels, labels, demos in loader:
        mels = mels.to(device)

        optimizer.zero_grad()
        logits = model(mels)                           # (T', B, C)
        T_out  = logits.shape[0]
        input_lengths = torch.full((mels.shape[0],), T_out, dtype=torch.long)

        loss_mean, loss_per = compute_ctc_loss(logits, labels, input_lengths)

        # Accumulate per-group losses
        per_group = {}
        for g in range(4):
            mask = (demos == g)
            if mask.sum() > 0:
                per_group[g] = loss_per[mask].mean()
                group_losses[g].append(per_group[g].item())

        # Fairness penalty
        fp = torch.tensor(0.0, device=device)
        if fairness_loss_fn is not None and len(per_group) >= 2:
            fp = fairness_loss_fn(per_group)

        total = loss_mean + lambda_fair * fp
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        total_loss   += total.item()
        fair_penalty += fp.item()

    n = len(loader)
    avg_group = {g: float(np.mean(v)) if v else float("nan")
                 for g, v in group_losses.items()}
    return {
        "loss":         total_loss / n,
        "fair_penalty": fair_penalty / n,
        "group_losses": avg_group,
        "group_gap":    max(avg_group.values()) - min(v for v in avg_group.values()
                                                       if not np.isnan(v)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",      type=int,   default=20)
    parser.add_argument("--batch",       type=int,   default=32)
    parser.add_argument("--lambda_fair", type=float, default=0.5)
    parser.add_argument("--criterion",   default="variance",
                        choices=["variance", "max_gap", "threshold"])
    parser.add_argument("--no_fair",     action="store_true",
                        help="Baseline: train without fairness loss")
    parser.add_argument("--n_per_group", type=int, default=80)
    parser.add_argument("--out_dir",     default="results")
    parser.add_argument("--seed",        type=int, default=42)
    args = parser.parse_args()

    Path(args.out_dir).mkdir(exist_ok=True)
    device = torch.device("cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"Building synthetic speech dataset (biased, 4 demographic groups)…")
    dataset = FairSpeechDataset(n_per_group=args.n_per_group, bias=True, seed=args.seed)
    loader  = DataLoader(dataset, batch_size=args.batch, shuffle=True,
                         collate_fn=collate_fn)
    print(f"  Total samples: {len(dataset)}")

    model     = ConvASR().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5)

    fairness_loss_fn = None if args.no_fair else \
        GroupFairnessLoss(n_groups=4, criterion=args.criterion)

    mode_tag = "baseline" if args.no_fair else f"fair_{args.criterion}_λ{args.lambda_fair}"
    print(f"\nTraining mode: {mode_tag}")
    print(f"{'Epoch':>6} {'Loss':>8} {'FairPen':>9} {'GrpGap':>8}")
    print("-" * 40)

    history = []
    for epoch in range(1, args.epochs + 1):
        stats = train_one_epoch(model, loader, optimizer, device,
                                fairness_loss_fn, args.lambda_fair)
        scheduler.step()
        history.append({"epoch": epoch, **stats})
        print(f"{epoch:>6} {stats['loss']:>8.4f} {stats['fair_penalty']:>9.4f} "
              f"{stats['group_gap']:>8.4f}")

    # Save checkpoint & history
    ckpt_path = Path(args.out_dir) / f"fair_{mode_tag}.pt"
    torch.save({"model": model.state_dict(), "args": vars(args)}, ckpt_path)
    hist_path = Path(args.out_dir) / f"fair_{mode_tag}_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    # Final group gap
    last = history[-1]
    print(f"\nFinal group gap: {last['group_gap']:.4f}")
    print(f"Group losses: { {DEMOGRAPHIC_LIST[k]: round(v, 4) for k, v in last['group_losses'].items()} }")
    print(f"\nCheckpoint → {ckpt_path}")
    print(f"History    → {hist_path}")


if __name__ == "__main__":
    main()
