"""
model.py
Neural network components for disentangled speaker representation learning.

Components:
  - SimpleTDNN: lightweight x-vector style speaker embedding extractor
  - GRL: Gradient Reversal Layer for adversarial training
  - AutoEncoder / VAE: Disentanglement bottleneck (AE for proposed, VAE for improved)
  - SpeakerDiscriminator: S in the paper (angular-prototypical + softmax)
  - EnvDiscriminator: EE / ES in the paper (2-layer MLP, triplet loss)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


# ─────────────────────────────────────────────────────────────────────────────
# Gradient Reversal Layer
# ─────────────────────────────────────────────────────────────────────────────
class _GRLFunc(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.save_for_backward(torch.tensor(alpha))
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        alpha = ctx.saved_tensors[0]
        return -alpha * grad_output, None


class GRL(nn.Module):
    """Gradient Reversal Layer. alpha controls gradient flip strength."""
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return _GRLFunc.apply(x, self.alpha)


# ─────────────────────────────────────────────────────────────────────────────
# TDNN (Time-Delay Neural Network) — simplified x-vector style
# ─────────────────────────────────────────────────────────────────────────────
class TDNNLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 context_size: int, dilation: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=context_size,
            dilation=dilation,
            padding=(context_size - 1) * dilation // 2,
        )
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x):  # x: (B, C, T)
        return F.relu(self.bn(self.conv(x)))


class SimpleTDNN(nn.Module):
    """
    Simplified TDNN speaker embedding extractor.
    Input: log-Mel spectrogram (B, n_mels, T)
    Output: L2-normalised speaker embedding (B, emb_dim)
    """
    def __init__(self, n_mels: int = 80, emb_dim: int = 256,
                 num_speakers: int = 251):
        super().__init__()
        self.emb_dim = emb_dim
        # Frame-level feature extraction
        self.tdnn1 = TDNNLayer(n_mels, 512, context_size=5, dilation=1)
        self.tdnn2 = TDNNLayer(512,    512, context_size=3, dilation=2)
        self.tdnn3 = TDNNLayer(512,    512, context_size=3, dilation=3)
        self.tdnn4 = TDNNLayer(512,    512, context_size=1, dilation=1)
        self.tdnn5 = TDNNLayer(512,   1500, context_size=1, dilation=1)
        # Stats pooling: mean + std → 3000-dim
        self.fc1 = nn.Linear(3000, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, emb_dim)
        self.bn2 = nn.BatchNorm1d(emb_dim)
        # Classification head (only used during training)
        self.classifier = nn.Linear(emb_dim, num_speakers)

    def embed(self, x):  # x: (B, n_mels, T)
        x = self.tdnn1(x)
        x = self.tdnn2(x)
        x = self.tdnn3(x)
        x = self.tdnn4(x)
        x = self.tdnn5(x)
        # Stats pooling
        mean = x.mean(dim=-1)
        std  = x.std(dim=-1)
        x = torch.cat([mean, std], dim=-1)   # (B, 3000)
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.bn2(self.fc2(x))
        return F.normalize(x, p=2, dim=-1)   # L2-normalised

    def forward(self, x):
        emb = self.embed(x)
        return emb, self.classifier(emb)


# ─────────────────────────────────────────────────────────────────────────────
# Auto-encoder Disentangler (AE — proposed method)
# ─────────────────────────────────────────────────────────────────────────────
class AEEncoder(nn.Module):
    """
    Encoder: e_i,j ∈ R^D  →  ez_i,j ∈ R^{latent_dim}
    Architecture: BN → FC (as in paper, §4.2)
    """
    def __init__(self, in_dim: int, latent_dim: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(in_dim)
        self.fc = nn.Linear(in_dim, latent_dim)

    def forward(self, x):
        return self.fc(self.bn(x))


class AEDecoder(nn.Module):
    """
    Decoder: ez ∈ R^{latent_dim}  →  ê ∈ R^{in_dim}
    Architecture: BN → FC (symmetric to encoder)
    """
    def __init__(self, latent_dim: int, out_dim: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(latent_dim)
        self.fc = nn.Linear(latent_dim, out_dim)

    def forward(self, x):
        return self.fc(self.bn(x))


class DisentanglerAE(nn.Module):
    """
    Auto-encoder based disentangler (proposed method).

    Splits latent code ez equally into:
      e_spk: first  (latent_dim // 2) dims  — speaker representation
      e_env: second (latent_dim // 2) dims  — environment representation

    L1 normalisation is applied to both halves before decoding (§4.2).
    """
    def __init__(self, emb_dim: int = 256, latent_dim: int = 128):
        super().__init__()
        assert latent_dim % 2 == 0, "latent_dim must be even"
        self.spk_dim = latent_dim // 2
        self.encoder = AEEncoder(emb_dim, latent_dim)
        self.decoder = AEDecoder(latent_dim, emb_dim)

    def encode(self, e):
        ez = self.encoder(e)
        e_spk = F.normalize(ez[:, :self.spk_dim],  p=1, dim=-1)
        e_env = F.normalize(ez[:, self.spk_dim:],  p=1, dim=-1)
        return e_spk, e_env

    def decode(self, e_spk, e_env):
        ez = torch.cat([e_spk, e_env], dim=-1)
        return self.decoder(ez)

    def forward(self, e):
        e_spk, e_env = self.encode(e)
        e_hat = self.decode(e_spk, e_env)
        return e_spk, e_env, e_hat


# ─────────────────────────────────────────────────────────────────────────────
# Variational Auto-encoder Disentangler (VAE — improved method)
# ─────────────────────────────────────────────────────────────────────────────
class VAEEncoder(nn.Module):
    """
    VAE encoder: produces (mu, log_var) for speaker and environment codes.
    Motivation: structured Gaussian priors encourage proper disentanglement
    and prevent the encoder from encoding environment info in z_spk.
    """
    def __init__(self, in_dim: int, spk_dim: int, env_dim: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(in_dim)
        self.fc = nn.Linear(in_dim, in_dim)
        self.mu_spk     = nn.Linear(in_dim, spk_dim)
        self.logvar_spk = nn.Linear(in_dim, spk_dim)
        self.mu_env     = nn.Linear(in_dim, env_dim)
        self.logvar_env = nn.Linear(in_dim, env_dim)

    def forward(self, x):
        h = F.elu(self.fc(self.bn(x)))
        return (self.mu_spk(h), self.logvar_spk(h),
                self.mu_env(h),  self.logvar_env(h))

    @staticmethod
    def reparameterise(mu, log_var):
        if not mu.requires_grad:          # inference → use mean
            return mu
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std


class DisentanglerVAE(nn.Module):
    """
    VAE-based disentangler (proposed improvement).

    Improvement over AE:
      1. Reparameterisation trick adds stochastic regularisation.
      2. Separate KL penalties on z_spk and z_env with different β values
         (β_env > β_spk) force more compression of environment info.
      3. Avoids the need for the MAPC correlation loss — the KL terms
         already discourage correlation between z_spk and z_env by pushing
         both towards N(0, I) while keeping them independent dimensions.
    """
    def __init__(self, emb_dim: int = 256, spk_dim: int = 64,
                 env_dim: int = 64, beta_spk: float = 0.5,
                 beta_env: float = 2.0):
        super().__init__()
        self.spk_dim  = spk_dim
        self.env_dim  = env_dim
        self.beta_spk = beta_spk
        self.beta_env = beta_env
        self.encoder  = VAEEncoder(emb_dim, spk_dim, env_dim)
        self.decoder  = AEDecoder(spk_dim + env_dim, emb_dim)

    def encode(self, e):
        mu_s, lv_s, mu_e, lv_e = self.encoder(e)
        z_spk = VAEEncoder.reparameterise(mu_s, lv_s)
        z_env = VAEEncoder.reparameterise(mu_e, lv_e)
        z_spk = F.normalize(z_spk, p=1, dim=-1)
        z_env = F.normalize(z_env, p=1, dim=-1)
        return z_spk, z_env, (mu_s, lv_s, mu_e, lv_e)

    def decode(self, z_spk, z_env):
        return self.decoder(torch.cat([z_spk, z_env], dim=-1))

    def forward(self, e):
        z_spk, z_env, params = self.encode(e)
        e_hat = self.decode(z_spk, z_env)
        return z_spk, z_env, e_hat, params

    def kl_loss(self, params):
        mu_s, lv_s, mu_e, lv_e = params
        kl_spk = -0.5 * (1 + lv_s - mu_s.pow(2) - lv_s.exp()).sum(dim=-1).mean()
        kl_env = -0.5 * (1 + lv_e - mu_e.pow(2) - lv_e.exp()).sum(dim=-1).mean()
        return self.beta_spk * kl_spk + self.beta_env * kl_env


# ─────────────────────────────────────────────────────────────────────────────
# Discriminators
# ─────────────────────────────────────────────────────────────────────────────
class SpeakerDiscriminator(nn.Module):
    """
    Discriminator S: speaker classification from e_spk.
    Softmax classification loss (simple cross-entropy).
    Angular prototypical loss is handled in losses.py.
    """
    def __init__(self, spk_dim: int, num_speakers: int):
        super().__init__()
        self.fc = nn.Linear(spk_dim, num_speakers)

    def forward(self, e_spk):
        return self.fc(e_spk)


class EnvDiscriminator(nn.Module):
    """
    Environment discriminators EE and ES (identical architecture, separate params).
    2-layer MLP: BN → ELU → FC → BN → ELU → FC
    Outputs embedding for triplet-loss computation.
    Paper: output 512/256 (first) and 512/128 (second) for ResNet/ECAPA.
    We use 256 → 128 → 64 for reduced reproduction.
    """
    def __init__(self, in_dim: int, hidden_dim: int = 128, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(in_dim),
            nn.ELU(),
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# Complete disentanglement framework (wraps backbone + disentangler + discs)
# ─────────────────────────────────────────────────────────────────────────────
class DisentangledSpeakerModel(nn.Module):
    """
    Full disentanglement framework.

    Inputs per forward pass: a batch of triplets (e1, e2, e3) where
      - (e1, e2) are from the same speaker + same session
      - e3 is from the same speaker but a different session

    The model returns all intermediate representations needed to compute
    the five loss terms: L_recons, L_spk, L_envenv, L_envspk, L_corr.
    """
    def __init__(self,
                 emb_dim:      int = 256,
                 latent_dim:   int = 128,
                 num_speakers: int = 251,
                 use_vae:      bool = False,
                 grl_alpha:    float = 1.0,
                 beta_spk:     float = 0.5,
                 beta_env:     float = 2.0):
        super().__init__()
        self.use_vae  = use_vae
        spk_dim       = latent_dim // 2
        env_dim       = latent_dim // 2

        if use_vae:
            self.disentangler = DisentanglerVAE(
                emb_dim, spk_dim, env_dim, beta_spk, beta_env)
        else:
            self.disentangler = DisentanglerAE(emb_dim, latent_dim)

        self.S  = SpeakerDiscriminator(spk_dim, num_speakers)
        self.EE = EnvDiscriminator(env_dim)
        self.ES = EnvDiscriminator(env_dim)         # separate params
        self.grl = GRL(alpha=grl_alpha)

    def forward(self, e1, e2, e3):
        """
        e1, e2, e3: pre-extracted speaker embeddings (B, emb_dim)
        Returns dict of all intermediates for loss computation.
        """
        results = {}

        # ── Disentangle ──────────────────────────────────────────────────────
        if self.use_vae:
            spk1, env1, hat1, params1 = self.disentangler(e1)
            spk2, env2, hat2, params2 = self.disentangler(e2)
            spk3, env3, hat3, params3 = self.disentangler(e3)
            results['vae_params'] = (params1, params2, params3)
        else:
            spk1, env1, hat1 = self.disentangler(e1)
            spk2, env2, hat2 = self.disentangler(e2)
            spk3, env3, hat3 = self.disentangler(e3)

        results.update({
            'spk1': spk1, 'spk2': spk2, 'spk3': spk3,
            'env1': env1, 'env2': env2, 'env3': env3,
            'hat1': hat1, 'hat2': hat2, 'hat3': hat3,
        })

        # ── Embedding swap (§3.3): swap spk2 and spk3 for reconstruction ────
        # Decoder sees swapped speaker codes to force invariance
        if self.use_vae:
            hat2_swap = self.disentangler.decode(spk3, env2)
            hat3_swap = self.disentangler.decode(spk2, env3)
        else:
            hat2_swap = self.disentangler.decode(spk3, env2)
            hat3_swap = self.disentangler.decode(spk2, env3)
        results.update({'hat2_swap': hat2_swap, 'hat3_swap': hat3_swap})

        # ── Speaker discriminator S ──────────────────────────────────────────
        results['spk_logits1'] = self.S(spk1)
        results['spk_logits2'] = self.S(spk2)
        results['spk_logits3'] = self.S(spk3)

        # ── Environment discriminator EE (on e_env) ─────────────────────────
        results['ee1'] = self.EE(env1)
        results['ee2'] = self.EE(env2)
        results['ee3'] = self.EE(env3)

        # ── Environment discriminator ES (on e_spk via GRL) ─────────────────
        results['es1'] = self.ES(self.grl(spk1))
        results['es2'] = self.ES(self.grl(spk2))
        results['es3'] = self.ES(self.grl(spk3))

        return results

    def get_speaker_embedding(self, e):
        """Inference: return the disentangled speaker embedding."""
        with torch.no_grad():
            if self.use_vae:
                spk, _, _, _ = self.disentangler(e)
            else:
                spk, _, _ = self.disentangler(e)
        return spk
