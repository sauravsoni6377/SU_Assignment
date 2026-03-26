# Speech Understanding — Assignment 1

**Author:** Saurav Soni (B22AI035), IIT Jodhpur

---

## Setup

```bash
python3 -m venv su-a1
source su-a1/bin/activate
pip install -r requirements.txt
```

---

## Q1: Multi-Stage Cepstral Feature Extraction & Phoneme Boundary Detection

```bash
cd q1
```

### 1. Download sample audio

```bash
python download_data.py
# → sample.wav
```

### 2. Manual MFCC extraction

```bash
python mfcc_manual.py sample.wav
# → outputs/mfcc.png, outputs/filterbank.png, outputs/mfcc.npy
```

### 3. Spectral leakage & SNR analysis

```bash
python leakage_snr.py sample.wav
# → outputs/window_shapes.png, outputs/leakage_spectra.png, outputs/snr_bar.png
```

### 4. Voiced / Unvoiced detection

```bash
python voiced_unvoiced.py sample.wav
# → outputs/voiced_unvoiced.png, outputs/cepstrogram.png, outputs/segments.json
```

### 5. Phonetic mapping + RMSE comparison

```bash
python phonetic_mapping.py sample.wav
# → outputs/alignment_comparison.png, outputs/model_segments.json, outputs/rmse.txt
```

Downloads `facebook/wav2vec2-base-960h` on first run (requires internet).

### Report

```bash
tectonic q1_report.tex    # or: pdflatex q1_report.tex
# → q1_report.pdf
```

---

## Q2: Paper Implementation — Disentangled Speaker Recognition

Implements Nam et al. (2024), "Disentangled Representation Learning for Environment-agnostic Speaker Recognition" ([arXiv:2406.14559](https://arxiv.org/abs/2406.14559)).

```bash
cd q2
```

### 1. Download LibriSpeech

```bash
python train.py --config configs/baseline.yaml --download
# Downloads train-clean-100 (~6.3 GB) and test-clean (~346 MB)
```

### 2. Train baseline (SimpleTDNN)

```bash
python train.py --config configs/baseline.yaml
# → results/baseline_best.pt
```

### 3. Train AE disentangler (proposed method)

```bash
python train.py --config configs/disentangler.yaml --backbone_ckpt results/baseline_best.pt
# → results/ae_disentangler_best.pt
```

### 4. Train VAE disentangler (proposed improvement)

```bash
python train.py --config configs/improved.yaml --backbone_ckpt results/baseline_best.pt
# → results/vae_disentangler_best.pt
```

### 5. Evaluate all models

```bash
python eval.py --config configs/disentangler.yaml --n_trials 2000 --noise_snr 10
# → results/results_table.txt, results/*.png (DET curves, t-SNE, score distributions)
```

### Results

| Model | Clean EER | Noisy @10dB EER |
|-------|-----------|-----------------|
| Baseline (TDNN) | **9.00%** | 20.65% |
| +AE Disentangler | 14.50% | **15.90%** |
| +VAE Disentangler | 15.95% | 21.30% |

AE disentangler achieves **23% relative improvement** on noisy conditions.

See [`q2/q2_readme.md`](q2/q2_readme.md) for full details and checkpoint mapping.

---

## Q3: Ethical Auditing & Privacy-Preserving Speech

```bash
cd q3
```

### 1. Run dataset bias audit

```bash
python audit.py
# → audit_plots.pdf, audit_results.json
```

### 2. Run privacy-preserving voice conversion demo

```bash
python pp_demo.py
# → examples/*.flac (12 audio pairs), examples/demo_results.json
```

### 3. Train with fairness loss

```bash
# Baseline (no fairness)
python train_fair.py --no_fair --epochs 20

# With variance-based fairness
python train_fair.py --lambda_fair 0.5 --epochs 20
```

### 4. Evaluate conversion quality

```bash
cd evaluation_scripts
python fad_eval.py --orig_dir ../examples --conv_dir ../examples
python dnsmos_proxy.py --audio_dir ../examples
```

### Report

```bash
cd review
tectonic q3_report.tex    # or: pdflatex q3_report.tex
# → q3_report.pdf
```

See [`q3/q3_readme.md`](q3/q3_readme.md) for full details.

---

## Directory Structure

```
SU_A1/
├── q1/                        # Cepstral features & phoneme detection
│   ├── mfcc_manual.py
│   ├── leakage_snr.py
│   ├── voiced_unvoiced.py
│   ├── phonetic_mapping.py
│   ├── download_data.py
│   ├── outputs/               # Generated plots and data
│   └── q1_report.pdf
├── q2/                        # Disentangled speaker recognition
│   ├── train.py, eval.py, model.py, dataset.py, losses.py
│   ├── configs/               # baseline.yaml, disentangler.yaml, improved.yaml
│   ├── results/               # Checkpoints, plots, tables
│   ├── review.pdf
│   └── q2_readme.md
├── q3/                        # Ethical auditing & privacy
│   ├── audit.py, privacymodule.py, pp_demo.py, train_fair.py
│   ├── evaluation_scripts/    # fad_eval.py, dnsmos_proxy.py
│   ├── examples/              # Audio conversion pairs
│   ├── q3_report.pdf
│   └── q3_readme.md
├── requirements.txt
└── README.md
```
