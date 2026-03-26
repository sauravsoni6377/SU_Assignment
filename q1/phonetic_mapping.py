"""
phonetic_mapping.py
Phonetic mapping using Wav2Vec2 CTC forced alignment.

Pipeline:
  1. Load pre-trained facebook/wav2vec2-base-960h from Hugging Face.
  2. Run forced alignment via torchaudio's forced_align (or manual CTC-based
     Viterbi alignment if torchaudio version does not support it).
  3. Map phones to voiced/unvoiced categories.
  4. Compare model boundaries against cepstrum-based boundaries (voiced_unvoiced.py).
  5. Compute RMSE between the two boundary sets.
"""

from __future__ import annotations

import numpy as np
import json
import torch
import soundfile as sf
import matplotlib.pyplot as plt
from pathlib import Path
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Voiced phoneme set (IPA-based, mapped to WAV2VEC2 tokens)
# ---------------------------------------------------------------------------
VOICED_PHONES = {
    "AE", "AH", "AO", "AW", "AY",
    "B",  "D",  "DH",
    "EH", "ER", "EY",
    "G",
    "IH", "IY",
    "JH",
    "L",  "M",
    "N",  "NG",
    "OW", "OY",
    "R",
    "UH", "UW",
    "V",
    "W",
    "Y",
    "Z",  "ZH",
}

UNVOICED_PHONES = {
    "CH",
    "F",
    "HH",
    "K",
    "P",
    "S",  "SH",
    "T",  "TH",
}


def phone_is_voiced(phone: str) -> bool:
    """Return True if the ARPAbet phone is voiced (or a vowel)."""
    p = phone.upper().rstrip("0123456789")  # strip stress markers
    if p in VOICED_PHONES:
        return True
    if p in UNVOICED_PHONES:
        return False
    # Default: assume voiced (for unknown tokens / silence)
    return True


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_model(model_id: str = "facebook/wav2vec2-base-960h"):
    print(f"Loading model: {model_id}")
    processor = Wav2Vec2Processor.from_pretrained(model_id)
    model     = Wav2Vec2ForCTC.from_pretrained(model_id)
    model.eval()
    return processor, model


# ---------------------------------------------------------------------------
# CTC forced alignment  (manual Viterbi over emission log-probs)
# ---------------------------------------------------------------------------
@dataclass
class AlignedPhone:
    phone:      str
    start_s:    float   # seconds
    end_s:      float
    is_voiced:  bool


def ctc_forced_align(log_probs: torch.Tensor,
                     labels:    torch.Tensor,
                     vocab:     dict[int, str],
                     blank_id:  int,
                     frame_shift_s: float) -> list[AlignedPhone]:
    """
    Minimal CTC forced alignment via Viterbi.
    log_probs: (T, V) — log-softmax output of the model.
    labels:    (L,)   — token IDs (excluding blank).
    """
    T = log_probs.shape[0]
    L = labels.shape[0]

    # Build CTC label sequence: blank between every pair
    # s = [blank, l0, blank, l1, blank, ..., lL-1, blank]
    S = 2 * L + 1
    seq = [blank_id] * S
    for i, lab in enumerate(labels.tolist()):
        seq[2 * i + 1] = lab

    log_probs_np = log_probs.cpu().numpy()
    seq_np       = np.array(seq, dtype=np.int32)

    # Alpha (forward) DP
    NEG_INF = -1e30
    alpha = np.full((T, S), NEG_INF)
    alpha[0, 0] = log_probs_np[0, seq_np[0]]
    if S > 1:
        alpha[0, 1] = log_probs_np[0, seq_np[1]]

    backtrack = np.zeros((T, S), dtype=np.int32)

    for t in range(1, T):
        for s in range(S):
            candidates = [alpha[t - 1, s]]                          # stay
            if s > 0:
                candidates.append(alpha[t - 1, s - 1])              # one step
            if s > 1 and seq_np[s] != seq_np[s - 2]:
                candidates.append(alpha[t - 1, s - 2])              # skip blank
            best_prev = int(np.argmax(candidates))
            alpha[t, s] = candidates[best_prev] + log_probs_np[t, seq_np[s]]
            backtrack[t, s] = s - best_prev

    # Traceback
    s = S - 1 if alpha[T - 1, S - 1] > alpha[T - 1, S - 2] else S - 2
    path = [s]
    for t in range(T - 1, 0, -1):
        s = backtrack[t, s]
        path.append(s)
    path.reverse()  # length T

    # Convert path → (phone, start_frame, end_frame) segments
    phones = []
    i = 0
    while i < T:
        si = path[i]
        j  = i
        while j < T and path[j] == si:
            j += 1
        token_id = seq_np[si]
        if token_id != blank_id:
            phone_str = vocab.get(token_id, f"<{token_id}>")
            phones.append(AlignedPhone(
                phone     = phone_str,
                start_s   = i * frame_shift_s,
                end_s     = j * frame_shift_s,
                is_voiced = phone_is_voiced(phone_str),
            ))
        i = j

    return phones


# ---------------------------------------------------------------------------
# Main alignment function
# ---------------------------------------------------------------------------
def align_audio(audio_path: str,
                model_id:   str = "facebook/wav2vec2-base-960h",
                target_sr:  int = 16000) -> list[AlignedPhone]:
    processor, model = load_model(model_id)

    signal, sr = sf.read(audio_path)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    signal = signal.astype(np.float32)

    # Resample if necessary
    if sr != target_sr:
        try:
            import torchaudio
            wav_t   = torch.tensor(signal).unsqueeze(0)
            resampl = torchaudio.transforms.Resample(sr, target_sr)
            signal  = resampl(wav_t).squeeze(0).numpy()
            sr      = target_sr
        except ImportError:
            raise RuntimeError(
                "torchaudio not installed and audio sample rate != 16000. "
                "Please install torchaudio or use a 16 kHz audio file.")

    inputs = processor(signal, sampling_rate=sr, return_tensors="pt", padding=True)

    with torch.no_grad():
        logits = model(**inputs).logits  # (1, T, V)

    log_probs = torch.log_softmax(logits[0], dim=-1)  # (T, V)

    # Greedy decode to get transcript tokens
    pred_ids = torch.argmax(logits[0], dim=-1)
    # Collapse blank & duplicates for CTC
    blank_id  = processor.tokenizer.pad_token_id
    vocab     = {v: k for k, v in processor.tokenizer.get_vocab().items()}

    # Filter predictions for alignment labels
    pred_clean = []
    prev       = blank_id
    for pid in pred_ids.tolist():
        if pid != blank_id and pid != prev:
            pred_clean.append(pid)
        prev = pid

    if len(pred_clean) == 0:
        print("Warning: no non-blank tokens predicted.")
        return []

    labels = torch.tensor(pred_clean, dtype=torch.long)

    # Frame shift: wav2vec2-base has a CNN stride of ~20 ms at 16 kHz
    # (320 samples per frame)
    frame_shift_s = 320.0 / sr

    phones = ctc_forced_align(log_probs, labels, vocab, blank_id, frame_shift_s)
    return phones


# ---------------------------------------------------------------------------
# Convert model phones → segments (same format as voiced_unvoiced.py)
# ---------------------------------------------------------------------------
def phones_to_segments(phones: list[AlignedPhone]) -> list[dict]:
    if not phones:
        return []
    segs = []
    i    = 0
    while i < len(phones):
        label = "voiced" if phones[i].is_voiced else "unvoiced"
        j     = i
        while j < len(phones) and phones[j].is_voiced == phones[i].is_voiced:
            j += 1
        segs.append({
            "start": phones[i].start_s,
            "end":   phones[j - 1].end_s,
            "label": label,
        })
        i = j
    return segs


# ---------------------------------------------------------------------------
# RMSE computation
# ---------------------------------------------------------------------------
def segments_to_boundary_times(segments: list[dict]) -> np.ndarray:
    """Extract all interior boundary times from a segment list."""
    boundaries = []
    for i in range(1, len(segments)):
        boundaries.append((segments[i - 1]["end"] + segments[i]["start"]) / 2.0)
    return np.array(boundaries)


def compute_rmse(ref_segs: list[dict], hyp_segs: list[dict]) -> float:
    """
    Compute RMSE between reference (model) and hypothesis (cepstrum) boundaries.
    For each hypothesis boundary, find the nearest reference boundary.
    """
    ref_bounds = segments_to_boundary_times(ref_segs)
    hyp_bounds = segments_to_boundary_times(hyp_segs)

    if len(ref_bounds) == 0 or len(hyp_bounds) == 0:
        print("Warning: empty boundary set — RMSE set to NaN.")
        return float("nan")

    errors = []
    for hb in hyp_bounds:
        nearest_err = np.min(np.abs(ref_bounds - hb))
        errors.append(nearest_err)

    rmse = float(np.sqrt(np.mean(np.array(errors) ** 2)))
    return rmse


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_alignment_comparison(signal: np.ndarray, sr: int,
                               model_segs: list[dict],
                               cep_segs:   list[dict],
                               phones:     list[AlignedPhone],
                               save_path:  str | None = None):
    t_audio = np.linspace(0, len(signal) / sr, len(signal))
    fig, axes = plt.subplots(3, 1, figsize=(14, 9),
                             gridspec_kw={"height_ratios": [2, 1, 1]})

    # --- Waveform ---
    axes[0].plot(t_audio, signal, color="steelblue", linewidth=0.5, alpha=0.8)
    for p in phones:
        color = "lightcoral" if p.is_voiced else "lightgreen"
        axes[0].axvspan(p.start_s, p.end_s, alpha=0.25, color=color)
        axes[0].text((p.start_s + p.end_s) / 2, 0.8 * signal.max(),
                     p.phone, ha="center", va="bottom", fontsize=7, rotation=90)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title("Wav2Vec2 Phone Alignment (voiced=red, unvoiced=green)")
    axes[0].set_xlim(t_audio[0], t_audio[-1])

    # --- Model segments ---
    ax = axes[1]
    for seg in model_segs:
        color = "salmon" if seg["label"] == "voiced" else "lightgreen"
        ax.axvspan(seg["start"], seg["end"], alpha=0.5, color=color)
    ax.set_ylabel("Model")
    ax.set_ylim(0, 1)
    ax.set_xlim(t_audio[0], t_audio[-1])

    # --- Cepstrum segments ---
    ax = axes[2]
    for seg in cep_segs:
        color = "salmon" if seg["label"] == "voiced" else "lightgreen"
        ax.axvspan(seg["start"], seg["end"], alpha=0.5, color=color)
    ax.set_ylabel("Cepstrum")
    ax.set_xlabel("Time (s)")
    ax.set_ylim(0, 1)
    ax.set_xlim(t_audio[0], t_audio[-1])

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
    from voiced_unvoiced import cepstral_features, classify_frames, get_segments

    audio_path = sys.argv[1] if len(sys.argv) > 1 else "sample.wav"
    out_dir    = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Phonetic Mapping: {audio_path} ===")

    # 1. Model forced alignment
    phones     = align_audio(audio_path)
    model_segs = phones_to_segments(phones)

    print(f"Model detected {len(phones)} phones across "
          f"{len(model_segs)} voiced/unvoiced segments.")

    with open(out_dir / "model_segments.json", "w") as f:
        json.dump(model_segs, f, indent=2)

    # 2. Cepstrum-based boundaries (from voiced_unvoiced.py)
    signal, sr = sf.read(audio_path)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    signal = signal.astype(np.float64)

    feats     = cepstral_features(signal, sr)
    voiced    = classify_frames(feats["vte"], feats["ppe"],
                                frame_energy=feats["frame_energy"])
    cep_segs  = get_segments(voiced, feats["times"])

    # 3. RMSE
    rmse = compute_rmse(model_segs, cep_segs)
    print(f"\nRMSE (boundary times): {rmse*1000:.1f} ms")

    # 4. Per-phone report
    print("\n=== Phone Alignment Table (first 20 phones) ===")
    print(f"{'Phone':<8}{'Start':>8}{'End':>8}{'Voiced':>8}")
    print("-" * 35)
    for p in phones[:20]:
        print(f"{p.phone:<8}{p.start_s:>8.3f}{p.end_s:>8.3f}"
              f"{'Y' if p.is_voiced else 'N':>8}")

    # 5. Save RMSE
    np.save(str(out_dir / "rmse.npy"), np.array([rmse]))
    with open(out_dir / "rmse.txt", "w") as f:
        f.write(f"RMSE: {rmse*1000:.2f} ms\n")

    # 6. Plot
    plot_alignment_comparison(
        signal.astype(np.float32), sr,
        model_segs, cep_segs, phones,
        save_path=str(out_dir / "alignment_comparison.png"),
    )

    print("\nDone. Outputs written to outputs/")
