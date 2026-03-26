# Q2: Disentangled Representation Learning for Speaker Recognition
**Author:** Saurav Soni (B22AI035)

---

## Overview

Implementation and evaluation of Nam et al. (2024), "Disentangled Representation Learning for Environment-agnostic Speaker Recognition" (arXiv:2406.14559).

## Dataset

- **Training:** LibriSpeech `train-clean-100` — 209 speakers (with ≥2 sessions), 24,174 utterances, ~6.3 GB
- **Evaluation:** LibriSpeech `test-clean` — 29 speakers (with ≥2 sessions), 2,000 verification trials
- **Session proxy:** LibriSpeech chapter IDs ≈ VoxCeleb video session IDs

## Reproduction

### Step 1: Download Data
```bash
cd q2
python train.py --config configs/baseline.yaml --download
```

### Step 2: Train Baseline (SimpleTDNN)
```bash
python train.py --config configs/baseline.yaml
# → results/baseline_best.pt
```

### Step 3: Train AE Disentangler (Proposed Method)
```bash
python train.py --config configs/disentangler.yaml --backbone_ckpt results/baseline_best.pt
# → results/ae_disentangler_best.pt
```

### Step 4: Train VAE Disentangler (Improvement)
```bash
python train.py --config configs/improved.yaml --backbone_ckpt results/baseline_best.pt
# → results/vae_disentangler_best.pt
```

### Step 5: Evaluate All Models
```bash
python eval.py --config configs/disentangler.yaml --n_trials 2000 --noise_snr 10
# → results/results_table.txt, results/*.png
```

## Checkpoint → Result Mapping

| Checkpoint | Model | Config |
|-----------|-------|--------|
| `results/baseline_best.pt` | SimpleTDNN baseline | `configs/baseline.yaml` |
| `results/ae_disentangler_best.pt` | +AE Disentangler (paper method) | `configs/disentangler.yaml` |
| `results/vae_disentangler_best.pt` | +VAE Disentangler (improvement) | `configs/improved.yaml` |

## Results

| Model | Condition | EER (%) | minDCF |
|-------|-----------|---------|--------|
| Baseline (TDNN) | Clean | **9.00** | **0.4590** |
| Baseline (TDNN) | Noisy @10dB | 20.65 | 0.8990 |
| +AE Disentangler | Clean | 14.50 | 0.5020 |
| +AE Disentangler | Noisy @10dB | **15.90** | **0.7380** |
| +VAE Disentangler | Clean | 15.95 | 0.7120 |
| +VAE Disentangler | Noisy @10dB | 21.30 | 0.8280 |

**Key finding:** AE Disentangler achieves **23% relative EER improvement** on noisy conditions (20.65% → 15.90%), consistent with the paper's reported 16% improvement on VoxSRC benchmarks.

## Deviations from Paper

| Aspect | Paper | Ours |
|--------|-------|------|
| Training data | VoxCeleb2 (5994 spk) | LibriSpeech train-clean-100 (209 spk) |
| Backbone | ECAPA-TDNN / ResNet-34 | SimpleTDNN (5 layers, 256-dim) |
| Training epochs | 300 | 15 |
| Session proxy | VoxCeleb video ID | LibriSpeech chapter ID |
| Noise condition | Natural environment | Additive Gaussian noise @10dB |

## Generated Outputs

- `results/results_table.txt` — Full results table
- `results/det_curve_clean.png` — DET curves (clean condition)
- `results/det_curve_noisy.png` — DET curves (noisy condition)
- `results/score_distributions.png` — Score histograms per model
- `results/tsne.png` — t-SNE of speaker embeddings
- `results/training_curves.png` — Training loss curves
- `review.pdf` — Technical critical review (compiled from `review/q2_review.tex`)
