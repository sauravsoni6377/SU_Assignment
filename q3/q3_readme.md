# Q3: Ethical Auditing & Privacy-Preserving Speech
**Author:** Saurav Soni (B22AI035)

---

## Overview

This folder implements a "Sound Check" ethical audit pipeline for speech datasets and a privacy-preserving voice conversion system.

| Component | File | Description |
|-----------|------|-------------|
| Bias Audit | `audit.py` | Audits Common Voice-like metadata for Documentation Debt & representation bias |
| Privacy Module | `privacymodule.py` | PyTorch PrivacyConverter + signal-processing SignalPrivacyConverter |
| Demo | `pp_demo.py` | Generates audio conversion pairs, reports content preservation |
| Fair Training | `train_fair.py` | CTC-based ASR with GroupFairnessLoss |
| FAD | `evaluation_scripts/fad_eval.py` | Fréchet Audio Distance (mel-proxy) |
| DNSMOS | `evaluation_scripts/dnsmos_proxy.py` | DNSMOS proxy quality metrics |
| Report | `review/q3_report.tex` | 4-page LaTeX report |

---

## Installation

```bash
source su-a1/bin/activate
pip install scipy soundfile matplotlib pandas librosa
```

---

## Step-by-Step Reproduction

### 1. Run the Audit

```bash
cd q3
python audit.py                  # uses synthetic 5000-row metadata
# OR with real Common Voice CSV:
python audit.py --csv /path/to/validated.tsv --out_pdf audit_plots.pdf
```
Output: `audit_plots.pdf` (5 pages), `audit_results.json`

### 2. Run Privacy-Preserving Demo

```bash
python pp_demo.py --out_dir examples
```
Output: `examples/*.flac` (12 audio pairs), `examples/demo_results.json`

### 3. Train with Fairness Loss

```bash
# Baseline (no fairness loss)
python train_fair.py --no_fair --epochs 20 --out_dir results

# With variance-based fairness
python train_fair.py --lambda_fair 0.5 --criterion variance --epochs 20 --out_dir results

# With max-gap criterion
python train_fair.py --lambda_fair 1.0 --criterion max_gap --epochs 20 --out_dir results
```
Output: `results/fair_*.pt`, `results/fair_*_history.json`

### 4. Evaluate: FAD

```bash
cd evaluation_scripts
python fad_eval.py --orig_dir ../examples --conv_dir ../examples --out_json fad_results.json
```

### 5. Evaluate: DNSMOS Proxy

```bash
cd evaluation_scripts
python dnsmos_proxy.py --audio_dir ../examples --out_json dnsmos_results.json
```

### 6. Compile Report

```bash
cd review
tectonic q3_report.tex   # or: pdflatex q3_report.tex
```

---

## Key Findings

### Audit Results (Common Voice-representative dataset)
| Metric | Value | Status |
|--------|-------|--------|
| Documentation Debt (overall) | ~14% | Moderate |
| Gender evenness | 0.52 | Poor (male 74%) |
| Age evenness | 0.76 | Fair |
| Accent evenness | 0.57 | Poor |
| Accent groups < 1% | 8 of 15 | Underrepresented |

### Privacy Conversion Quality
| Metric | Value |
|--------|-------|
| Mean MFCC cosine similarity | ~0.90 |
| FAD (within-gender) | 1–3 |
| FAD (cross-gender) | 4–9 |
| OVR DNSMOS proxy | ~3.5 |
| Toxicity traps detected | 0 |

### Fairness Training Effect
| System | Group Gap (CTC loss) |
|--------|----------------------|
| Baseline (no fairness) | ~0.4 |
| + Variance fairness (λ=0.5) | ~0.2 |

---

## Architecture Summary

### PrivacyConverter (Neural)
```
Input mel → ContentEncoder → c (linguistic content, 128-dim)
Target demo idx → StyleEncoder → s (style vector, 64-dim)
(c, s) → VoiceDecoder (AdaIN) → Converted mel
```

### GroupFairnessLoss
```
L_total = L_CTC + λ_fair * Var_g(L_CTC_g)
```
Minimises variance of per-group CTC losses across demographic groups.

---

## Ethical Notes

- Voice conversion has dual-use risk (privacy protection vs. impersonation)
- All audio used is fully synthetic — no real speaker data
- Fairness loss is a mitigation, not a substitute for balanced data collection
- See `review/q3_report.pdf` for full ethical discussion
