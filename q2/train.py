"""
train.py
Training script for:
  1. Baseline SimpleTDNN speaker classifier
  2. + AE Disentangler (proposed method)
  3. + VAE Disentangler (improved method)

Usage:
  # Download data and train baseline
  python train.py --config configs/baseline.yaml --download

  # Train disentangler on top of pretrained baseline
  python train.py --config configs/disentangler.yaml \
                  --backbone_ckpt results/baseline_best.pt

  # Train improved VAE disentangler
  python train.py --config configs/improved.yaml \
                  --backbone_ckpt results/baseline_best.pt
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader

from dataset import (TripletSpeakerDataset, build_librispeech_index,
                     download_librispeech)
from losses import total_loss, es_discriminator_loss
from model import SimpleTDNN, DisentangledSpeakerModel


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(cfg):
    if cfg.get('device') == 'auto':
        if torch.backends.mps.is_available():
            return torch.device('mps')
        if torch.cuda.is_available():
            return torch.device('cuda')
        return torch.device('cpu')
    return torch.device(cfg.get('device', 'cpu'))


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def save_checkpoint(obj, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)
    print(f"Saved checkpoint: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1: Baseline TDNN training (speaker classification only)
# ─────────────────────────────────────────────────────────────────────────────
def train_baseline(cfg: dict, device: torch.device):
    """Train SimpleTDNN as speaker classifier using cross-entropy loss."""
    data_root = cfg['data']['root']
    train_split = cfg['data']['train_split']

    print("\n=== Phase 1: Baseline TDNN Training ===")
    speaker_index = build_librispeech_index(data_root, train_split)
    num_speakers  = len(speaker_index)
    print(f"Speakers: {num_speakers}")

    dataset = TripletSpeakerDataset(
        speaker_index,
        sample_rate=cfg['data']['sample_rate'],
        segment_ms=cfg['data']['segment_ms'],
        n_mels=cfg['model']['n_mels'],
        augment=cfg['data'].get('augment', False),
    )
    loader = DataLoader(dataset, batch_size=cfg['train']['batch_size'],
                        shuffle=True, num_workers=cfg['train']['num_workers'],
                        pin_memory=(device.type == 'cuda'), drop_last=True)

    model = SimpleTDNN(
        n_mels=cfg['model']['n_mels'],
        emb_dim=cfg['model']['emb_dim'],
        num_speakers=num_speakers,
    ).to(device)

    optimizer = optim.Adam(model.parameters(),
                           lr=cfg['train']['lr'],
                           weight_decay=cfg['train']['weight_decay'])
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=cfg['train']['lr_step_epochs'],
        gamma=cfg['train']['lr_gamma'])

    best_loss = float('inf')
    history   = []
    out_dir   = Path(cfg['output']['dir'])

    for epoch in range(1, cfg['train']['epochs'] + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for x1, x2, x3, labels in loader:
            x1, x2, x3 = x1.to(device), x2.to(device), x3.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            _, logits1 = model(x1)
            _, logits2 = model(x2)
            _, logits3 = model(x3)
            loss = (nn.CrossEntropyLoss()(logits1, labels) +
                    nn.CrossEntropyLoss()(logits2, labels) +
                    nn.CrossEntropyLoss()(logits3, labels)) / 3.0
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / len(loader)
        elapsed  = time.time() - t0
        history.append({'epoch': epoch, 'loss': avg_loss})
        print(f"  Epoch {epoch:3d}/{cfg['train']['epochs']}  "
              f"loss={avg_loss:.4f}  time={elapsed:.1f}s  "
              f"lr={scheduler.get_last_lr()[0]:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'num_speakers': num_speakers,
                'cfg': cfg,
            }, str(out_dir / 'baseline_best.pt'))

    # Save training history
    with open(out_dir / 'baseline_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Best baseline loss: {best_loss:.4f}")
    return model, speaker_index


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 & 3: Disentangler training
# ─────────────────────────────────────────────────────────────────────────────
def train_disentangler(cfg: dict, device: torch.device,
                       backbone_ckpt: str | None = None):
    """
    Train the disentanglement framework on top of a (frozen) TDNN backbone.
    If backbone_ckpt is None, trains backbone jointly (slower).
    """
    use_vae   = cfg.get('use_vae', False)
    tag       = "VAE" if use_vae else "AE"
    print(f"\n=== Disentangler Training ({tag}) ===")

    data_root   = cfg['data']['root']
    train_split = cfg['data']['train_split']

    speaker_index = build_librispeech_index(data_root, train_split)
    num_speakers  = len(speaker_index)

    dataset = TripletSpeakerDataset(
        speaker_index,
        sample_rate=cfg['data']['sample_rate'],
        segment_ms=cfg['data']['segment_ms'],
        n_mels=cfg['model']['n_mels'],
        augment=cfg['data'].get('augment', True),
    )
    loader = DataLoader(dataset, batch_size=cfg['train']['batch_size'],
                        shuffle=True, num_workers=cfg['train']['num_workers'],
                        pin_memory=(device.type == 'cuda'), drop_last=True)

    # Build backbone
    backbone = SimpleTDNN(
        n_mels=cfg['model']['n_mels'],
        emb_dim=cfg['model']['emb_dim'],
        num_speakers=num_speakers,
    ).to(device)

    if backbone_ckpt and Path(backbone_ckpt).exists():
        ckpt = torch.load(backbone_ckpt, map_location=device)
        backbone.load_state_dict(ckpt['model_state'], strict=False)
        print(f"Loaded backbone from: {backbone_ckpt}")
        # Freeze backbone for efficient disentangler training
        for p in backbone.parameters():
            p.requires_grad = False
        backbone.eval()
        freeze_backbone = True
    else:
        print("No backbone checkpoint — training jointly (slow).")
        freeze_backbone = False

    # Build disentanglement model
    dis_model = DisentangledSpeakerModel(
        emb_dim=cfg['model']['emb_dim'],
        latent_dim=cfg['model']['latent_dim'],
        num_speakers=num_speakers,
        use_vae=use_vae,
        grl_alpha=cfg['model'].get('grl_alpha', 1.0),
        beta_spk=cfg['model'].get('beta_spk', 0.5),
        beta_env=cfg['model'].get('beta_env', 2.0),
    ).to(device)

    # Separate parameter groups: main framework vs ES discriminator
    es_params   = list(dis_model.ES.parameters())
    main_params = ([p for p in backbone.parameters() if p.requires_grad] +
                   [p for n, p in dis_model.named_parameters()
                    if not n.startswith('ES')])

    optimizer_main = optim.Adam(
        [p for p in main_params if p.requires_grad],
        lr=cfg['train']['lr'],
        weight_decay=cfg['train']['weight_decay'])
    optimizer_es = optim.Adam(
        es_params,
        lr=cfg['train']['lr'],
        weight_decay=cfg['train']['weight_decay'])

    scheduler_main = optim.lr_scheduler.StepLR(
        optimizer_main,
        step_size=cfg['train']['lr_step_epochs'],
        gamma=cfg['train']['lr_gamma'])
    scheduler_es = optim.lr_scheduler.StepLR(
        optimizer_es,
        step_size=cfg['train']['lr_step_epochs'],
        gamma=cfg['train']['lr_gamma'])

    lambdas = cfg['train']['lambdas']
    out_dir = Path(cfg['output']['dir'])
    out_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float('inf')
    history   = []

    for epoch in range(1, cfg['train']['epochs'] + 1):
        if freeze_backbone:
            backbone.eval()
        else:
            backbone.train()
        dis_model.train()

        epoch_metrics = collections.defaultdict(float)
        t0 = time.time()

        for x1, x2, x3, labels in loader:
            x1, x2, x3 = x1.to(device), x2.to(device), x3.to(device)
            labels = labels.to(device)

            # ── Extract backbone embeddings ───────────────────────────────
            if freeze_backbone:
                with torch.no_grad():
                    e1 = backbone.embed(x1)
                    e2 = backbone.embed(x2)
                    e3 = backbone.embed(x3)
            else:
                e1 = backbone.embed(x1)
                e2 = backbone.embed(x2)
                e3 = backbone.embed(x3)

            # ── ES discriminator update (independent) ─────────────────────
            optimizer_es.zero_grad()
            with torch.no_grad():
                spk1, _, _ = (dis_model.disentangler(e1) if not use_vae
                              else dis_model.disentangler(e1)[:3])
                spk2, _, _ = (dis_model.disentangler(e2) if not use_vae
                              else dis_model.disentangler(e2)[:3])
                spk3, _, _ = (dis_model.disentangler(e3) if not use_vae
                              else dis_model.disentangler(e3)[:3])
            # Re-run through ES only (no GRL for ES-only update)
            g1 = dis_model.ES(spk1.detach())
            g2 = dis_model.ES(spk2.detach())
            g3 = dis_model.ES(spk3.detach())
            l_es = es_discriminator_loss(g1, g2, g3)
            l_es.backward()
            optimizer_es.step()

            # ── Main framework update ─────────────────────────────────────
            optimizer_main.zero_grad()
            results = dis_model(e1, e2, e3)

            vae_kl_fn = None
            if use_vae:
                vae_kl_fn = dis_model.disentangler.kl_loss

            l_total, l_dict = total_loss(
                results, e1, e2, e3, labels,
                lambda_s=lambdas['spk'],
                lambda_r=lambdas['recons'],
                lambda_e=lambdas['envenv'],
                lambda_adv=lambdas['envspk'],
                lambda_c=lambdas['corr'],
                use_angular=cfg['train'].get('use_angular', True),
                use_corr=cfg['train'].get('use_corr', True),
                vae_kl_fn=vae_kl_fn,
            )
            l_total.backward()
            nn.utils.clip_grad_norm_(dis_model.parameters(), 1.0)
            if not freeze_backbone:
                nn.utils.clip_grad_norm_(backbone.parameters(), 1.0)
            optimizer_main.step()

            for k, v in l_dict.items():
                epoch_metrics[k] += v

        scheduler_main.step()
        scheduler_es.step()

        n_batches = len(loader)
        avg = {k: v / n_batches for k, v in epoch_metrics.items()}
        elapsed = time.time() - t0
        history.append({'epoch': epoch, **avg})

        print(f"  Epoch {epoch:3d}/{cfg['train']['epochs']}  "
              f"total={avg['total']:.4f}  spk={avg['spk']:.4f}  "
              f"recons={avg['recons']:.4f}  env={avg['envenv']:.4f}  "
              f"adv={avg['envspk']:.4f}  corr={avg['corr']:.4f}  "
              f"time={elapsed:.1f}s")

        if avg['total'] < best_loss:
            best_loss = avg['total']
            ckpt_name = f"{'vae' if use_vae else 'ae'}_disentangler_best.pt"
            save_checkpoint({
                'epoch': epoch,
                'backbone_state': backbone.state_dict(),
                'disentangler_state': dis_model.state_dict(),
                'num_speakers': num_speakers,
                'cfg': cfg,
            }, str(out_dir / ckpt_name))

    with open(out_dir / f"{'vae' if use_vae else 'ae'}_history.json", 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Best disentangler loss: {best_loss:.4f}")
    return backbone, dis_model, speaker_index


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
import collections


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',   required=True)
    parser.add_argument('--download', action='store_true',
                        help='Download LibriSpeech splits')
    parser.add_argument('--backbone_ckpt', default=None,
                        help='Path to pretrained backbone checkpoint')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    cfg    = load_config(args.config)
    device = get_device(cfg)
    set_seed(args.seed)

    print(f"Device: {device}")
    print(f"Config: {args.config}")

    if args.download:
        splits = [cfg['data']['train_split']]
        if 'eval_split' in cfg['data']:
            splits.append(cfg['data']['eval_split'])
        download_librispeech(cfg['data']['root'], splits)

    Path(cfg['output']['dir']).mkdir(parents=True, exist_ok=True)

    mode = cfg.get('mode', 'baseline')
    if mode == 'baseline':
        train_baseline(cfg, device)
    else:
        backbone_ckpt = args.backbone_ckpt or cfg.get('backbone_ckpt')
        train_disentangler(cfg, device, backbone_ckpt=backbone_ckpt)


if __name__ == '__main__':
    main()
