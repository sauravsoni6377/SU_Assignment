"""
eval.py
Evaluation script: EER, minDCF, t-SNE plots, score histograms.

Usage:
  # Evaluate all three models on clean and noisy test sets
  python eval.py --config configs/disentangler.yaml \
                 --baseline_ckpt results/baseline_best.pt \
                 --ae_ckpt        results/ae_disentangler_best.pt \
                 --vae_ckpt       results/vae_disentangler_best.pt \
                 --data_root      /path/to/librispeech \
                 --noise_snr      10
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from torch.utils.data import DataLoader

from dataset import (VerificationDataset, build_librispeech_index,
                     build_verification_trials, make_mel_transform,
                     waveform_to_logmel, augment_waveform)
from model import SimpleTDNN, DisentangledSpeakerModel


# ─────────────────────────────────────────────────────────────────────────────
# EER and minDCF
# ─────────────────────────────────────────────────────────────────────────────
def compute_eer(labels: np.ndarray, scores: np.ndarray) -> float:
    """Equal Error Rate: point where FAR = FRR."""
    fpr, fnr = [], []
    for thr in np.linspace(scores.min(), scores.max(), 1000):
        fp = np.sum((scores >= thr) & (labels == 0))
        fn = np.sum((scores <  thr) & (labels == 1))
        p  = np.sum(labels == 1)
        n  = np.sum(labels == 0)
        fpr.append(fp / (n + 1e-9))
        fnr.append(fn / (p + 1e-9))
    fpr, fnr = np.array(fpr), np.array(fnr)
    # Interpolate EER
    try:
        eer = brentq(lambda x: interp1d(fpr, fnr - fpr)(x), 0, 1)
    except Exception:
        eer = (fpr[np.argmin(np.abs(fpr - fnr))] +
               fnr[np.argmin(np.abs(fpr - fnr))]) / 2
    return float(eer) * 100  # percentage


def compute_min_dcf(labels: np.ndarray, scores: np.ndarray,
                    p_target: float = 0.05,
                    c_miss: float = 1.0,
                    c_fa: float = 1.0) -> float:
    """Minimum Detection Cost Function."""
    thresholds = np.linspace(scores.min(), scores.max(), 2000)
    p  = np.sum(labels == 1)
    n  = np.sum(labels == 0)
    dcf_vals = []
    for thr in thresholds:
        fn = np.sum((scores < thr) & (labels == 1)) / (p + 1e-9)
        fp = np.sum((scores >= thr) & (labels == 0)) / (n + 1e-9)
        dcf = c_miss * p_target * fn + c_fa * (1 - p_target) * fp
        dcf_vals.append(dcf)
    norm = min(c_miss * p_target, c_fa * (1 - p_target))
    return float(min(dcf_vals)) / norm


# ─────────────────────────────────────────────────────────────────────────────
# Embedding extraction
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def extract_embeddings(backbone: SimpleTDNN,
                       disentangler: DisentangledSpeakerModel | None,
                       speaker_index: dict,
                       device: torch.device,
                       sample_rate: int = 16000,
                       n_mels: int = 80,
                       segment_ms: float = 4000.0,
                       noise_snr: float = 0.0,
                       noise_dir: str | None = None,
                       batch_size: int = 16) -> dict:
    """
    Extract speaker embeddings for all utterances in speaker_index.
    Returns: {utt_id: (embedding, speaker_label)}
    """
    dataset = VerificationDataset(
        speaker_index,
        sample_rate=sample_rate,
        segment_ms=segment_ms,
        n_mels=n_mels,
        noise_level=noise_snr,
        noise_dir=noise_dir,
    )
    loader = DataLoader(dataset, batch_size=batch_size,
                        shuffle=False, num_workers=0)

    backbone.eval()
    if disentangler is not None:
        disentangler.eval()

    embeddings = {}
    for batch_x, batch_lbl, batch_ids in loader:
        batch_x = batch_x.to(device)
        emb = backbone.embed(batch_x)
        if disentangler is not None:
            emb = disentangler.get_speaker_embedding(emb)
        emb = F.normalize(emb, p=2, dim=-1)
        for uid, e, l in zip(batch_ids, emb.cpu(), batch_lbl.tolist()):
            embeddings[uid] = (e.numpy(), l)

    return embeddings


# ─────────────────────────────────────────────────────────────────────────────
# Score computation from trials
# ─────────────────────────────────────────────────────────────────────────────
def score_trials(trials: list[tuple],
                 embeddings: dict,
                 speaker_index: dict,
                 mel_fn,
                 backbone: SimpleTDNN,
                 disentangler,
                 device: torch.device,
                 sample_rate: int = 16000,
                 segment_ms: float = 4000.0,
                 noise_snr: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute cosine similarity scores for verification trials.
    Returns (scores, labels) as numpy arrays.
    """
    import torchaudio
    seg_len = int(segment_ms / 1000 * sample_rate)

    def load_embed(path):
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != sample_rate:
            wav = torchaudio.functional.resample(wav, sr, sample_rate)
        L = wav.shape[1]
        if L >= seg_len:
            wav = wav[:, :seg_len]
        else:
            wav = torch.nn.functional.pad(wav, (0, seg_len - L))
        if noise_snr > 0:
            wav = augment_waveform(wav, snr_range=(noise_snr, noise_snr))
        x = waveform_to_logmel(wav, mel_fn).unsqueeze(0).to(device)
        with torch.no_grad():
            e = backbone.embed(x)
            if disentangler is not None:
                e = disentangler.get_speaker_embedding(e)
        return F.normalize(e, p=2, dim=-1).squeeze(0).cpu()

    scores = []
    labels = []
    for f1, f2, label in trials:
        e1 = load_embed(f1)
        e2 = load_embed(f2)
        sim = float(F.cosine_similarity(e1.unsqueeze(0), e2.unsqueeze(0)))
        scores.append(sim)
        labels.append(label)

    return np.array(scores), np.array(labels)


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation helpers
# ─────────────────────────────────────────────────────────────────────────────
def plot_score_distribution(scores_dict: dict, labels_dict: dict,
                            save_path: str):
    """Score histogram for positive/negative pairs per system."""
    fig, axes = plt.subplots(1, len(scores_dict), figsize=(5 * len(scores_dict), 4))
    if len(scores_dict) == 1:
        axes = [axes]
    for ax, (name, scores) in zip(axes, scores_dict.items()):
        labels = labels_dict[name]
        ax.hist(scores[labels == 1], bins=50, alpha=0.6, label='Same spk',
                color='steelblue', density=True)
        ax.hist(scores[labels == 0], bins=50, alpha=0.6, label='Diff spk',
                color='tomato',    density=True)
        ax.set_title(name)
        ax.set_xlabel('Cosine similarity')
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_roc_curves(scores_dict: dict, labels_dict: dict, save_path: str):
    """DET-style ROC curves."""
    plt.figure(figsize=(6, 5))
    for name, scores in scores_dict.items():
        labels = labels_dict[name]
        fpr_pts, fnr_pts = [], []
        for thr in np.linspace(scores.min(), scores.max(), 500):
            fp = np.sum((scores >= thr) & (labels == 0))
            fn = np.sum((scores < thr) & (labels == 1))
            p  = np.sum(labels == 1)
            n  = np.sum(labels == 0)
            fpr_pts.append(fp / (n + 1e-9))
            fnr_pts.append(fn / (p + 1e-9))
        plt.plot(np.array(fpr_pts) * 100,
                 np.array(fnr_pts) * 100,
                 label=name, linewidth=1.5)
    plt.xlabel('FAR (%)')
    plt.ylabel('FRR (%)')
    plt.title('DET Curve')
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_tsne(embeddings_dict: dict, save_path: str, max_spk: int = 15,
              max_per_spk: int = 20):
    """t-SNE of speaker embeddings coloured by speaker identity."""
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        print("sklearn not available — skipping t-SNE")
        return

    n_systems = len(embeddings_dict)
    fig, axes = plt.subplots(1, n_systems,
                             figsize=(6 * n_systems, 5))
    if n_systems == 1:
        axes = [axes]

    colors = plt.cm.tab20.colors

    for ax, (name, emb_dict) in zip(axes, embeddings_dict.items()):
        # Collect embeddings per speaker
        spk_groups = {}
        for uid, (e, lbl) in emb_dict.items():
            spk_groups.setdefault(lbl, []).append(e)

        # Limit to max_spk speakers
        chosen_spks = sorted(spk_groups.keys())[:max_spk]
        all_embs, all_lbls = [], []
        for i, spk in enumerate(chosen_spks):
            embs = spk_groups[spk][:max_per_spk]
            all_embs.extend(embs)
            all_lbls.extend([i] * len(embs))

        X = np.array(all_embs)
        y = np.array(all_lbls)
        # Run t-SNE
        X_2d = TSNE(n_components=2, perplexity=min(30, len(X) - 1),
                    random_state=42).fit_transform(X)

        for i, spk in enumerate(chosen_spks):
            mask = y == i
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                       c=[colors[i % 20]], s=15, alpha=0.7,
                       label=f"spk{spk}")
        ax.set_title(name)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_training_curves(history_files: dict, save_path: str):
    """Plot training loss curves for each system."""
    plt.figure(figsize=(8, 4))
    for name, hfile in history_files.items():
        if not Path(hfile).exists():
            continue
        with open(hfile) as f:
            hist = json.load(f)
        epochs = [h['epoch'] for h in hist]
        losses = [h.get('total', h.get('loss', 0)) for h in hist]
        plt.plot(epochs, losses, label=name, linewidth=1.5)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Results table
# ─────────────────────────────────────────────────────────────────────────────
def print_and_save_table(results: dict, save_path: str):
    """Print results table and save as text and JSON."""
    header = f"{'Model':<28} {'Test Set':<12} {'EER (%)':>9} {'minDCF':>9}"
    sep    = '-' * len(header)
    lines  = [header, sep]
    for (model_name, condition), (eer, dcf) in sorted(results.items()):
        lines.append(f"{model_name:<28} {condition:<12} {eer:>9.2f} {dcf:>9.4f}")
    table_str = '\n'.join(lines)
    print('\n' + table_str + '\n')

    with open(save_path, 'w') as f:
        f.write(table_str + '\n')
    # Also save JSON
    json_path = Path(save_path).with_suffix('.json')
    results_json = {
        f"{m}|{c}": {'eer': e, 'min_dcf': d}
        for (m, c), (e, d) in results.items()
    }
    with open(json_path, 'w') as f:
        json.dump(results_json, f, indent=2)
    print(f"Results saved: {save_path}  and  {json_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Model loader helpers
# ─────────────────────────────────────────────────────────────────────────────
def load_backbone(ckpt_path: str, device: torch.device,
                  n_mels: int, emb_dim: int):
    ckpt = torch.load(ckpt_path, map_location=device)
    num_spk = ckpt['num_speakers']
    model = SimpleTDNN(n_mels=n_mels, emb_dim=emb_dim,
                       num_speakers=num_spk).to(device)
    model.load_state_dict(ckpt['model_state'], strict=False)
    model.eval()
    return model


def load_disentangler(ckpt_path: str, device: torch.device,
                      emb_dim: int, latent_dim: int, use_vae: bool = False,
                      n_mels: int = 80):
    ckpt = torch.load(ckpt_path, map_location=device)
    num_spk = ckpt['num_speakers']
    backbone = SimpleTDNN(n_mels=n_mels, emb_dim=emb_dim,
                          num_speakers=num_spk).to(device)
    backbone.load_state_dict(ckpt['backbone_state'], strict=False)
    backbone.eval()

    dis = DisentangledSpeakerModel(
        emb_dim=emb_dim, latent_dim=latent_dim,
        num_speakers=num_spk, use_vae=use_vae).to(device)
    dis.load_state_dict(ckpt['disentangler_state'], strict=False)
    dis.eval()
    return backbone, dis


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',         required=True)
    parser.add_argument('--baseline_ckpt',  default=None)
    parser.add_argument('--ae_ckpt',        default=None)
    parser.add_argument('--vae_ckpt',       default=None)
    parser.add_argument('--data_root',      default=None)
    parser.add_argument('--noise_snr',      type=float, default=10.0,
                        help='SNR (dB) for environment mismatch test')
    parser.add_argument('--n_trials',       type=int, default=1000)
    parser.add_argument('--seed',           type=int, default=42)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.data_root:
        cfg['data']['root'] = args.data_root

    device = torch.device('mps' if torch.backends.mps.is_available()
                          else ('cuda' if torch.cuda.is_available()
                                else 'cpu'))
    n_mels    = cfg['model']['n_mels']
    emb_dim   = cfg['model']['emb_dim']
    lat_dim   = cfg['model']['latent_dim']
    data_root = cfg['data']['root']
    eval_split = cfg['data'].get('eval_split', 'test-clean')
    out_dir   = Path(cfg['output']['dir'])
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)

    mel_fn = make_mel_transform(cfg['data']['sample_rate'], n_mels)

    # Build speaker index for test set
    print(f"\nLoading eval split: {eval_split}")
    speaker_index = build_librispeech_index(data_root, eval_split)
    trials = build_verification_trials(
        speaker_index, n_positive=args.n_trials // 2,
        n_negative=args.n_trials // 2, seed=args.seed)
    print(f"  Trials: {len(trials)}")

    # ── Load models ──────────────────────────────────────────────────────────
    models = {}
    baseline_bb = None

    out_dir_str = str(out_dir)
    bl_ckpt = args.baseline_ckpt or os.path.join(out_dir_str, 'baseline_best.pt')
    ae_ckpt = args.ae_ckpt       or os.path.join(out_dir_str, 'ae_disentangler_best.pt')
    vae_ckpt= args.vae_ckpt      or os.path.join(out_dir_str, 'vae_disentangler_best.pt')

    if Path(bl_ckpt).exists():
        baseline_bb = load_backbone(bl_ckpt, device, n_mels, emb_dim)
        models['Baseline (TDNN)'] = (baseline_bb, None)
        print(f"Loaded baseline: {bl_ckpt}")

    if Path(ae_ckpt).exists():
        bb, dis = load_disentangler(ae_ckpt, device, emb_dim, lat_dim,
                                    use_vae=False, n_mels=n_mels)
        models['+AE Disentangler'] = (bb, dis)
        print(f"Loaded AE disentangler: {ae_ckpt}")

    if Path(vae_ckpt).exists():
        bb, dis = load_disentangler(vae_ckpt, device, emb_dim, lat_dim,
                                    use_vae=True, n_mels=n_mels)
        models['+VAE Disentangler'] = (bb, dis)
        print(f"Loaded VAE disentangler: {vae_ckpt}")

    if not models:
        print("No checkpoints found. Run train.py first.")
        return

    # ── Score trials on clean and noisy sets ─────────────────────────────────
    all_scores = {}
    all_labels = {}
    results    = {}

    for condition, snr in [('clean', 0.0), (f'noisy@{args.noise_snr:.0f}dB',
                                             args.noise_snr)]:
        print(f"\nCondition: {condition}")
        for model_name, (bb, dis) in models.items():
            print(f"  Scoring: {model_name} ...", end=' ', flush=True)
            scores, labels = score_trials(
                trials, {}, speaker_index, mel_fn, bb, dis, device,
                sample_rate=cfg['data']['sample_rate'],
                segment_ms=cfg['data'].get('segment_ms', 4000.0),
                noise_snr=snr)
            eer = compute_eer(labels, scores)
            dcf = compute_min_dcf(labels, scores)
            print(f"EER={eer:.2f}%  minDCF={dcf:.4f}")
            key = (model_name, condition)
            results[key] = (eer, dcf)
            all_scores[f"{model_name} ({condition})"] = scores
            all_labels[f"{model_name} ({condition})"] = labels

    # ── Save results table ────────────────────────────────────────────────────
    print_and_save_table(results, str(results_dir / 'results_table.txt'))

    # ── Plots ────────────────────────────────────────────────────────────────
    # ROC / DET curves
    clean_scores  = {k: v for k, v in all_scores.items() if 'clean' in k}
    clean_labels  = {k: v for k, v in all_labels.items() if 'clean' in k}
    noisy_scores  = {k: v for k, v in all_scores.items() if 'noisy' in k}
    noisy_labels  = {k: v for k, v in all_labels.items() if 'noisy' in k}

    plot_roc_curves(clean_scores, clean_labels,
                    str(results_dir / 'det_curve_clean.png'))
    plot_roc_curves(noisy_scores, noisy_labels,
                    str(results_dir / 'det_curve_noisy.png'))

    # Score distributions
    plot_score_distribution(all_scores, all_labels,
                            str(results_dir / 'score_distributions.png'))

    # t-SNE (clean condition only, first model per type)
    tsne_embeddings = {}
    for model_name, (bb, dis) in models.items():
        print(f"\nExtracting embeddings for t-SNE: {model_name}")
        emb_dict = extract_embeddings(
            bb, dis, speaker_index, device,
            sample_rate=cfg['data']['sample_rate'],
            n_mels=n_mels,
            segment_ms=cfg['data'].get('segment_ms', 4000.0),
        )
        tsne_embeddings[model_name] = emb_dict
    plot_tsne(tsne_embeddings, str(results_dir / 'tsne.png'))

    # Training curves
    history_files = {
        'Baseline': str(out_dir / 'baseline_history.json'),
        '+AE':      str(out_dir / 'ae_history.json'),
        '+VAE':     str(out_dir / 'vae_history.json'),
    }
    plot_training_curves(history_files,
                         str(results_dir / 'training_curves.png'))

    print("\nEvaluation complete. Results written to results/")


if __name__ == '__main__':
    main()
