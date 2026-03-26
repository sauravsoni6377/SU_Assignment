"""
losses.py
All objective functions for the disentanglement framework.

Five loss terms (eq. 4 in paper):
  L_total = λ_S * L_spk + λ_R * L_recons + λ_E * L_envenv
            + λ_adv * L_envspk(G) + λ_C * L_corr

Plus VAE KL term for the improved method.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# L_recons: reconstruction loss (Eq. 1)
# ─────────────────────────────────────────────────────────────────────────────
def reconstruction_loss(e_hat1, e1, e_hat2, e2, e_hat3, e3,
                        e_hat2_swap=None, e_hat3_swap=None):
    """
    L1 reconstruction loss between input and reconstructed embeddings.
    Optionally includes swap reconstruction losses.
    """
    l = (F.l1_loss(e_hat1, e1.detach()) +
         F.l1_loss(e_hat2, e2.detach()) +
         F.l1_loss(e_hat3, e3.detach()))
    if e_hat2_swap is not None:
        l += F.l1_loss(e_hat2_swap, e2.detach())
    if e_hat3_swap is not None:
        l += F.l1_loss(e_hat3_swap, e3.detach())
    return l


# ─────────────────────────────────────────────────────────────────────────────
# L_spk: speaker classification loss (combined softmax + angular prototypical)
# ─────────────────────────────────────────────────────────────────────────────
def speaker_loss(logits1, logits2, logits3, labels):
    """
    Cross-entropy speaker classification loss on e_spk.
    labels: (B,) speaker class indices
    """
    ce = (F.cross_entropy(logits1, labels) +
          F.cross_entropy(logits2, labels) +
          F.cross_entropy(logits3, labels)) / 3.0
    return ce


def angular_prototypical_loss(spk1, spk2, spk3):
    """
    Simplified angular prototypical loss (M=3):
    spk1 as query, spk2 and spk3 as support set.
    Maximise cosine similarity within speaker, minimise across.
    """
    # Normalise
    q  = F.normalize(spk1, dim=-1)   # (B, d)
    s2 = F.normalize(spk2, dim=-1)
    s3 = F.normalize(spk3, dim=-1)
    proto = (s2 + s3) / 2.0          # mean of support
    proto = F.normalize(proto, dim=-1)

    # Similarity: q·proto (positive) vs other items in batch (negatives)
    B = q.size(0)
    sim = torch.mm(q, proto.T)         # (B, B); diagonal = positive
    # Temperature-scaled cross-entropy
    sim = sim * 30.0                   # scale (similar to AAM-softmax)
    targets = torch.arange(B, device=q.device)
    return F.cross_entropy(sim, targets)


# ─────────────────────────────────────────────────────────────────────────────
# L_envenv: environment triplet loss (Eq. 2)
# ─────────────────────────────────────────────────────────────────────────────
def environment_triplet_loss(g_env1, g_env2, g_env3, margin: float = 0.3):
    """
    Triplet loss on environment discriminator outputs.
    Anchor=g(e_env1), positive=g(e_env2) [same video], negative=g(e_env3) [diff video]

    This ensures the environment discriminator distinguishes environments.
    """
    pos_dist = F.pairwise_distance(g_env1, g_env2, p=2)
    neg_dist = F.pairwise_distance(g_env1, g_env3, p=2)
    loss = F.relu(margin + pos_dist - neg_dist).mean()
    return loss


# ─────────────────────────────────────────────────────────────────────────────
# L_envspk: adversarial environment loss on speaker embedding (via GRL)
# ─────────────────────────────────────────────────────────────────────────────
def env_spk_adversarial_loss(g_spk1, g_spk2, g_spk3, margin: float = 0.3):
    """
    Same triplet structure as L_envenv, but applied to ES(GRL(e_spk)).
    The GRL inverts the gradient, causing the speaker encoder to REMOVE
    environmental information (maximise this loss through the backbone).
    """
    return environment_triplet_loss(g_spk1, g_spk2, g_spk3, margin)


# ─────────────────────────────────────────────────────────────────────────────
# L_corr: mean absolute Pearson correlation (Eq. 3)
# ─────────────────────────────────────────────────────────────────────────────
def mapc_loss(e_spk, e_env, eps: float = 1e-8):
    """
    Mean Absolute Pearson Correlation loss.
    Minimises correlation between speaker and environment representations.
    Applied per-sample (correlation between spk and env feature vectors).
    """
    # Centre
    s = e_spk - e_spk.mean(dim=-1, keepdim=True)
    v = e_env - e_env.mean(dim=-1, keepdim=True)
    # Pearson r per sample
    cov = (s * v).sum(dim=-1)
    denom = s.norm(dim=-1) * v.norm(dim=-1) + eps
    r = (cov / denom).abs()
    return r.mean()


# ─────────────────────────────────────────────────────────────────────────────
# Combined total loss
# ─────────────────────────────────────────────────────────────────────────────
def total_loss(results, e1, e2, e3, labels,
               lambda_s=1.0, lambda_r=1.0, lambda_e=1.0,
               lambda_adv=0.5, lambda_c=1.0,
               use_angular=True, use_corr=True,
               vae_kl_fn=None):
    """
    Compute combined loss (Eq. 4).
    results: output dict from DisentangledSpeakerModel.forward()
    Returns: (total, loss_dict) for logging.
    """
    # Reconstruction
    l_r = reconstruction_loss(
        results['hat1'], e1, results['hat2'], e2, results['hat3'], e3,
        results.get('hat2_swap'), results.get('hat3_swap'))

    # Speaker (softmax CE)
    l_spk = speaker_loss(
        results['spk_logits1'], results['spk_logits2'], results['spk_logits3'],
        labels)

    # Angular prototypical
    if use_angular:
        l_spk = l_spk + angular_prototypical_loss(
            results['spk1'], results['spk2'], results['spk3'])

    # Environment discriminator EE
    l_env = environment_triplet_loss(
        results['ee1'], results['ee2'], results['ee3'])

    # Adversarial (GRL already applied inside model)
    l_adv = env_spk_adversarial_loss(
        results['es1'], results['es2'], results['es3'])

    # Correlation
    l_c = torch.tensor(0.0)
    if use_corr:
        l_c = (mapc_loss(results['spk1'], results['env1']) +
               mapc_loss(results['spk2'], results['env2']) +
               mapc_loss(results['spk3'], results['env3'])) / 3.0

    # VAE KL (optional)
    l_kl = torch.tensor(0.0)
    if vae_kl_fn is not None:
        for params in results.get('vae_params', []):
            l_kl = l_kl + vae_kl_fn(params)

    total = (lambda_s   * l_spk +
             lambda_r   * l_r   +
             lambda_e   * l_env +
             lambda_adv * l_adv +
             lambda_c   * l_c   +
             l_kl)

    loss_dict = {
        'total':   total.item(),
        'spk':     l_spk.item(),
        'recons':  l_r.item(),
        'envenv':  l_env.item(),
        'envspk':  l_adv.item(),
        'corr':    l_c.item() if isinstance(l_c, torch.Tensor) else l_c,
        'kl':      l_kl.item() if isinstance(l_kl, torch.Tensor) else l_kl,
    }
    return total, loss_dict


# ─────────────────────────────────────────────────────────────────────────────
# ES-only update (discriminator pre-step)
# ─────────────────────────────────────────────────────────────────────────────
def es_discriminator_loss(g_spk1, g_spk2, g_spk3, margin: float = 0.3):
    """
    Standalone ES update (not through GRL — ES updated separately).
    """
    pos_dist = F.pairwise_distance(g_spk1, g_spk2, p=2)
    neg_dist = F.pairwise_distance(g_spk1, g_spk3, p=2)
    return F.relu(margin + pos_dist - neg_dist).mean()
