"""
privacymodule.py — Privacy-Preserving Voice Conversion
Obfuscates biometric traits (gender, age) while preserving linguistic content.

Architecture:
  PrivacyConverter (nn.Module)
    ├── ContentEncoder    – extracts speaker-independent linguistic features
    ├── StyleEncoder      – encodes demographic style as a conditioning vector
    └── VoiceDecoder      – reconstructs mel-spectrogram from content + new style

Signal-processing backend (no training required):
  SignalPrivacyConverter – pitch-shift + formant-shift using scipy/librosa primitives

Usage:
    from privacymodule import SignalPrivacyConverter, DEMOGRAPHIC_PROFILES
    converter = SignalPrivacyConverter()
    out_wav = converter.convert(wav, sr, src="male_old", tgt="female_young")
"""
from __future__ import annotations

import math
from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False

try:
    from scipy.signal import lfilter, levinson_durbin
    from scipy.linalg import solve_toeplitz
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# ---------------------------------------------------------------------------
# Demographic profiles (f0 range Hz, spectral tilt factor)
# ---------------------------------------------------------------------------

DEMOGRAPHIC_PROFILES: dict[str, dict] = {
    "male_old":    {"f0_mean": 95,  "f0_std": 12, "formant_scale": 0.90, "tilt": 1.10},
    "male_young":  {"f0_mean": 130, "f0_std": 15, "formant_scale": 0.95, "tilt": 1.00},
    "female_old":  {"f0_mean": 180, "f0_std": 20, "formant_scale": 1.05, "tilt": 0.95},
    "female_young":{"f0_mean": 230, "f0_std": 25, "formant_scale": 1.10, "tilt": 0.90},
}
DEMOGRAPHIC_LIST = sorted(DEMOGRAPHIC_PROFILES.keys())
DEMO_IDX = {d: i for i, d in enumerate(DEMOGRAPHIC_LIST)}


# ---------------------------------------------------------------------------
# Neural Architecture
# ---------------------------------------------------------------------------

class ResBlock1D(nn.Module):
    def __init__(self, channels: int, kernel: int = 3):
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel, padding=pad),
            nn.InstanceNorm1d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(channels, channels, kernel, padding=pad),
            nn.InstanceNorm1d(channels),
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class ContentEncoder(nn.Module):
    """
    Extracts speaker-independent (linguistic) content from mel-spectrogram.
    Output: (B, C, T) content code
    """
    def __init__(self, n_mels: int = 80, content_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_mels, 256, 3, padding=1),
            nn.InstanceNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True),
            ResBlock1D(256),
            nn.Conv1d(256, content_dim, 1),
            nn.Tanh(),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: (B, n_mels, T)
        return self.net(mel)


class StyleEncoder(nn.Module):
    """
    Encodes target demographic label into a style conditioning vector.
    Output: (B, style_dim)
    """
    def __init__(self, n_demographics: int = 4, style_dim: int = 64):
        super().__init__()
        self.embed = nn.Embedding(n_demographics, style_dim)
        self.proj  = nn.Sequential(
            nn.Linear(style_dim, style_dim),
            nn.ReLU(inplace=True),
            nn.Linear(style_dim, style_dim),
        )

    def forward(self, demo_idx: torch.Tensor) -> torch.Tensor:
        # demo_idx: (B,) int tensor
        return self.proj(self.embed(demo_idx))


class AdaIN(nn.Module):
    """Adaptive Instance Normalization: injects style into content."""
    def __init__(self, content_dim: int, style_dim: int):
        super().__init__()
        self.norm  = nn.InstanceNorm1d(content_dim, affine=False)
        self.gamma = nn.Linear(style_dim, content_dim)
        self.beta  = nn.Linear(style_dim, content_dim)

    def forward(self, content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        # content: (B, C, T), style: (B, style_dim)
        normed = self.norm(content)
        γ = self.gamma(style).unsqueeze(-1)   # (B, C, 1)
        β = self.beta(style).unsqueeze(-1)
        return γ * normed + β


class VoiceDecoder(nn.Module):
    """
    Reconstructs mel-spectrogram from content + style via AdaIN.
    """
    def __init__(self, content_dim: int = 128, style_dim: int = 64,
                 n_mels: int = 80):
        super().__init__()
        self.adain1 = AdaIN(content_dim, style_dim)
        self.res1   = ResBlock1D(content_dim)
        self.adain2 = AdaIN(content_dim, style_dim)
        self.res2   = ResBlock1D(content_dim)
        self.out    = nn.Sequential(
            nn.Conv1d(content_dim, 256, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(256, n_mels, 1),
        )

    def forward(self, content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        x = self.adain1(content, style)
        x = self.res1(x)
        x = self.adain2(x, style)
        x = self.res2(x)
        return self.out(x)


class PrivacyConverter(nn.Module):
    """
    Full neural privacy-preserving voice converter (content–style disentanglement).
    Converts audio to target demographic while preserving linguistic content.

    Training objectives:
      - L_recon:   mel-spectrogram reconstruction (same-style roundtrip)
      - L_cycle:   cycle consistency (src→tgt→src)
      - L_content: cosine similarity between source and converted content codes
      - L_adv:     GAN adversarial (discriminator trained separately)
    """
    def __init__(self, n_mels: int = 80, content_dim: int = 128,
                 style_dim: int = 64, n_demographics: int = 4):
        super().__init__()
        self.content_enc = ContentEncoder(n_mels, content_dim)
        self.style_enc   = StyleEncoder(n_demographics, style_dim)
        self.decoder     = VoiceDecoder(content_dim, style_dim, n_mels)

    def forward(self, mel: torch.Tensor, src_demo: torch.Tensor,
                tgt_demo: torch.Tensor) -> dict:
        """
        Args:
            mel:      (B, n_mels, T) input mel-spectrogram
            src_demo: (B,) source demographic indices
            tgt_demo: (B,) target demographic indices
        Returns dict with:
            converted:      converted mel-spectrogram
            content:        content codes (for content-preservation loss)
            recon:          self-reconstruction (src→src, for sanity)
        """
        content    = self.content_enc(mel)
        src_style  = self.style_enc(src_demo)
        tgt_style  = self.style_enc(tgt_demo)

        converted  = self.decoder(content, tgt_style)
        recon      = self.decoder(content, src_style)   # should ≈ mel

        # Cycle: re-encode converted, decode with src style
        content_c  = self.content_enc(converted)
        cycle      = self.decoder(content_c, src_style)

        return {
            "converted":  converted,
            "recon":      recon,
            "cycle":      cycle,
            "content":    content,
            "content_c":  content_c,
        }

    def convert_mel(self, mel: torch.Tensor, tgt_demo_idx: int) -> torch.Tensor:
        """Inference: convert mel to target demographic."""
        B = mel.shape[0]
        src = torch.zeros(B, dtype=torch.long, device=mel.device)   # placeholder
        tgt = torch.full((B,), tgt_demo_idx, dtype=torch.long, device=mel.device)
        return self.forward(mel, src, tgt)["converted"]

    @staticmethod
    def compute_losses(outputs: dict, mel: torch.Tensor,
                       lambda_recon: float = 1.0,
                       lambda_cycle: float = 2.0,
                       lambda_content: float = 1.0) -> dict:
        """
        Compute all training losses.
        """
        l_recon   = F.l1_loss(outputs["recon"], mel)
        l_cycle   = F.l1_loss(outputs["cycle"], mel)
        # Content preservation: converted content ≈ source content (stop gradient on target)
        c1 = F.normalize(outputs["content"].mean(-1), dim=-1)
        c2 = F.normalize(outputs["content_c"].mean(-1).detach(), dim=-1)
        l_content = (1 - (c1 * c2).sum(-1)).mean()

        total = (lambda_recon * l_recon +
                 lambda_cycle * l_cycle +
                 lambda_content * l_content)
        return {"total": total, "recon": l_recon, "cycle": l_cycle, "content": l_content}


# ---------------------------------------------------------------------------
# Signal-Processing-Based Converter (no training required)
# ---------------------------------------------------------------------------

class SignalPrivacyConverter:
    """
    Signal-processing-based voice demographic conversion.
    Operates on raw waveforms using:
      1. Pitch shifting (librosa PSOLA-inspired via resample)
      2. Formant scaling (LPC envelope modification)
      3. Spectral tilt adjustment (pre-emphasis filter)

    Works out-of-the-box without a trained model.
    """

    def __init__(self, sample_rate: int = 16000, n_fft: int = 512,
                 hop_length: int = 128, lpc_order: int = 16):
        self.sr         = sample_rate
        self.n_fft      = n_fft
        self.hop        = hop_length
        self.lpc_order  = lpc_order

    # ---- LPC helpers ----

    def _lpc_coeffs(self, frame: np.ndarray) -> np.ndarray:
        """Compute LPC coefficients via autocorrelation method."""
        p = self.lpc_order
        r = np.correlate(frame, frame, "full")
        r = r[len(frame) - 1:]   # one-sided
        if not HAS_SCIPY:
            # Simple Levinson via numpy
            R = r[:p + 1]
            toep = np.array([R[abs(i - j)] for i in range(p) for j in range(p)]).reshape(p, p)
            a = np.linalg.solve(toep, -R[1:p + 1])
            return np.concatenate([[1.0], a])
        # Use scipy solve_toeplitz (more stable)
        a = solve_toeplitz((r[:p], r[:p]), -r[1:p + 1])
        return np.concatenate([[1.0], a])

    def _spectral_envelope(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns LPC spectral envelope (magnitude) and coefficients."""
        a = self._lpc_coeffs(frame)
        H = np.fft.rfft(a, n=self.n_fft)
        envelope = 1.0 / (np.abs(H) + 1e-8)
        return envelope, a

    # ---- Core transforms ----

    def pitch_shift(self, wav: np.ndarray, src_f0: float, tgt_f0: float) -> np.ndarray:
        """
        Shift pitch from src_f0 to tgt_f0 via resampling.
        Equivalent to PSOLA pitch scaling for voiced speech.
        """
        ratio = tgt_f0 / (src_f0 + 1e-8)
        if abs(ratio - 1.0) < 0.01:
            return wav
        if HAS_LIBROSA:
            n_steps = 12 * math.log2(ratio)  # semitones
            return librosa.effects.pitch_shift(
                wav.astype(np.float32), sr=self.sr,
                n_steps=n_steps, bins_per_octave=24)
        # Fallback: resample
        from scipy.signal import resample_poly
        up   = int(round(ratio * 1000))
        down = 1000
        shifted = resample_poly(wav, up, down)
        # Trim or pad to original length
        if len(shifted) > len(wav):
            return shifted[:len(wav)]
        return np.pad(shifted, (0, len(wav) - len(shifted)))

    def formant_scale(self, wav: np.ndarray, scale: float) -> np.ndarray:
        """
        Modify formant frequencies by resampling + restoring pitch.
        Scaling > 1 → raised formants (female-like).
        """
        if abs(scale - 1.0) < 0.01:
            return wav
        # Resample to shift formants, then re-resample to original SR
        from scipy.signal import resample_poly
        g = math.gcd(int(scale * 1000), 1000)
        up   = int(scale * 1000) // g
        down = 1000 // g
        # Stretch to raise formants
        stretched = resample_poly(wav, up, down)
        # Resample back to original length (preserves formant shift, restores duration)
        restored  = resample_poly(stretched, len(wav), len(stretched))
        return restored[:len(wav)]

    def spectral_tilt_adjust(self, wav: np.ndarray, tilt: float) -> np.ndarray:
        """
        Apply a first-order spectral tilt filter.
        tilt > 1 → more low-frequency energy (older voice).
        tilt < 1 → more high-frequency energy (younger, brighter voice).
        """
        # Simple 1-tap pre-emphasis / de-emphasis
        alpha = np.clip(1.0 - tilt, -0.97, 0.97)
        if abs(alpha) < 0.01:
            return wav
        if HAS_SCIPY:
            b = [1.0, alpha]
            a = [1.0]
            return lfilter(b, a, wav).astype(wav.dtype)
        # Manual filter
        out = np.zeros_like(wav)
        out[0] = wav[0]
        for i in range(1, len(wav)):
            out[i] = wav[i] + alpha * wav[i - 1]
        return out

    # ---- Main convert ----

    def convert(self, wav: np.ndarray, sr: int,
                src: str = "male_old", tgt: str = "female_young") -> np.ndarray:
        """
        Convert voice from src demographic to tgt demographic.
        Args:
            wav:  raw waveform (float32)
            sr:   sample rate
            src:  source demographic key (see DEMOGRAPHIC_PROFILES)
            tgt:  target demographic key
        Returns:
            Converted waveform (same length, same dtype)
        """
        if sr != self.sr:
            from scipy.signal import resample_poly
            ratio = self.sr / sr
            up, dn = int(ratio * 100), 100
            g = math.gcd(up, dn)
            wav = resample_poly(wav, up // g, dn // g)

        src_p = DEMOGRAPHIC_PROFILES[src]
        tgt_p = DEMOGRAPHIC_PROFILES[tgt]

        # 1. Pitch conversion
        out = self.pitch_shift(wav.astype(np.float32),
                               src_p["f0_mean"], tgt_p["f0_mean"])

        # 2. Formant scaling
        formant_ratio = tgt_p["formant_scale"] / src_p["formant_scale"]
        out = self.formant_scale(out, formant_ratio)

        # 3. Spectral tilt
        tilt_ratio = tgt_p["tilt"] / src_p["tilt"]
        out = self.spectral_tilt_adjust(out, tilt_ratio)

        # Normalise to input RMS
        src_rms = np.sqrt(np.mean(wav ** 2) + 1e-9)
        tgt_rms = np.sqrt(np.mean(out ** 2) + 1e-9)
        out *= src_rms / tgt_rms

        return out.astype(np.float32)

    def batch_convert(self, wavs: list[np.ndarray], sr: int,
                      src: str, tgt: str) -> list[np.ndarray]:
        return [self.convert(w, sr, src, tgt) for w in wavs]


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Neural PrivacyConverter ===")
    model = PrivacyConverter()
    mel   = torch.randn(2, 80, 100)
    src   = torch.tensor([0, 1])
    tgt   = torch.tensor([2, 3])
    out   = model(mel, src, tgt)
    print(f"  converted shape: {out['converted'].shape}")
    losses = PrivacyConverter.compute_losses(out, mel)
    print(f"  losses: {', '.join(f'{k}={v.item():.4f}' for k, v in losses.items())}")

    print("\n=== Signal-Processing Converter ===")
    conv  = SignalPrivacyConverter()
    sr    = 16000
    t     = np.linspace(0, 3.0, 3 * sr)
    wav   = (np.sin(2 * np.pi * 130 * t) * 0.5).astype(np.float32)
    conv_wav = conv.convert(wav, sr, "male_young", "female_young")
    print(f"  Input shape: {wav.shape}, Output shape: {conv_wav.shape}")
    print(f"  Input RMS: {np.sqrt(np.mean(wav**2)):.4f}, "
          f"Output RMS: {np.sqrt(np.mean(conv_wav**2)):.4f}")
    print("privacymodule OK")
