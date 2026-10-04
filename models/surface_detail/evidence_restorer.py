"""Frequency-constrained, input-evidence-modulated surface residuals.

This extends the frozen SurfaceDetailRestorer without changing its parameters or
state keys. ``off`` is the original forward computation. ``fixed`` and
``evidence`` constrain the predicted chart residual; they do not guarantee that
the final fused/clipped atlas has an exactly unchanged low-frequency component.
All evidence uses reference/source inputs, never labels or ground-truth images.
"""

import math
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor
from torch.nn import functional as F

from .restorer import SurfaceDetailRestorer


def masked_gaussian_lowpass(x: Tensor, mask: Tensor, sigma: float = 2.0) -> Tensor:
    """Return an FP32, validity-normalized Gaussian lowpass of a BCHW tensor.

    ``mask`` has shape B,1,H,W and nonnegative support (clamped to [0,1]).
    Invalid values of x are excluded before filtering. The numerator and
    denominator use the same reflected image boundary (replication for tiny
    dimensions). Results outside center-pixel support are zero. In particular,
    a constant valid surface beside a zero background/hole remains constant.
    The radius is ceil(3*sigma); this is a screen/chart-space filter, not a
    geodesic filter and it can mix distinct valid surfaces in its neighborhood.
    """
    if x.ndim != 4 or mask.ndim != 4:
        raise ValueError("x and mask must be BCHW tensors")
    if mask.shape != (x.shape[0], 1, x.shape[2], x.shape[3]):
        raise ValueError("mask must have shape B,1,H,W matching x")
    if x.device != mask.device:
        raise ValueError("x and mask must share a device")
    if not math.isfinite(float(sigma)) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    radius = int(math.ceil(3 * sigma))
    with torch.autocast(device_type=x.device.type, enabled=False):
        m = mask.float().clamp(0, 1)
        values = torch.where(m > 0, x.float(), 0) * m
        coords = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (coords / sigma).square())
        kernel = kernel / kernel.sum()
        # Filter numerator/denominator together so their numerical operations
        # and boundary conventions are identical.
        packed = torch.cat((values, m), dim=1)
        channels = packed.shape[1]
        horizontal = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
        vertical = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
        h_mode = "reflect" if x.shape[-1] > radius else "replicate"
        v_mode = "reflect" if x.shape[-2] > radius else "replicate"
        packed = F.conv2d(F.pad(packed, (radius, radius, 0, 0), mode=h_mode), horizontal, groups=channels)
        packed = F.conv2d(F.pad(packed, (0, 0, radius, radius), mode=v_mode), vertical, groups=channels)
        numerator, denominator = packed[:, :-1], packed[:, -1:]
        return torch.where((m > 0) & (denominator > 1e-8), numerator / denominator.clamp_min(1e-8), 0)


class SurfaceEvidenceRestorer(SurfaceDetailRestorer):
    """The original deep backbone plus a parameter-free residual constraint.

    For bounded raw residual r, L=LP_m(r), H=r-L, and C(H) is the convex
    combination of mean-RGB (achromatic) H and RGB H. The fixed output is
    m*(low_gain*L + high_gain*C(H)); evidence additionally scales C(H) by
    g=evidence_floor+(1-evidence_floor)*confidence.

    Nonnegative gains with low_gain+2*high_gain <= 1 retain the original
    per-channel residual_max bound. They approximately discourage color drift;
    masking, spatial modulation, atlas fusion and image clipping can reintroduce
    low-frequency changes. No learned parameters are added.
    """

    def __init__(
        self,
        reference_channels: int = 16,
        source_channels: int = 8,
        encoder_channels: Sequence[int] = (32, 64, 32),
        decoder_channels: Sequence[int] = (64, 128, 256, 384),
        residual_max: float = 0.25,
        fusion_mode: str = "moments",
        backbone: str = "nafnet",
        naf_width: int = 32,
        naf_encoder_blocks: Sequence[int] = (1, 1, 1),
        naf_middle_blocks: int = 12,
        naf_decoder_blocks: Sequence[int] = (1, 1, 1),
        spectrum_mode: str = "off",
        low_gain: float = 0.1,
        high_gain: float = 0.45,
        chroma_gain: float = 0.25,
        evidence_floor: float = 0.1,
        blur_sigma: float = 2.0,
        evidence_tau: float = 0.02,
    ) -> None:
        if spectrum_mode not in ("off", "fixed", "evidence"):
            raise ValueError("spectrum_mode must be off, fixed, or evidence")
        if reference_channels != 16 or source_channels != 8:
            raise ValueError("SurfaceEvidenceRestorer uses the standard 16/8 input schema")
        values = (low_gain, high_gain, chroma_gain, evidence_floor, blur_sigma, evidence_tau)
        if not all(math.isfinite(float(v)) for v in values):
            raise ValueError("Spectrum/evidence settings must be finite")
        if low_gain < 0 or high_gain < 0 or low_gain + 2 * high_gain > 1 + 1e-12:
            raise ValueError("Require nonnegative gains and low_gain + 2*high_gain <= 1")
        if not 0 <= chroma_gain <= 1 or not 0 <= evidence_floor <= 1:
            raise ValueError("chroma_gain and evidence_floor must lie in [0,1]")
        if blur_sigma <= 0 or evidence_tau <= 0:
            raise ValueError("blur_sigma and evidence_tau must be positive")
        super().__init__(
            reference_channels=reference_channels, source_channels=source_channels,
            encoder_channels=encoder_channels, decoder_channels=decoder_channels,
            residual_max=residual_max, fusion_mode=fusion_mode, backbone=backbone,
            naf_width=naf_width, naf_encoder_blocks=naf_encoder_blocks,
            naf_middle_blocks=naf_middle_blocks, naf_decoder_blocks=naf_decoder_blocks,
        )
        self.spectrum_mode = spectrum_mode
        self.low_gain = float(low_gain)
        self.high_gain = float(high_gain)
        self.chroma_gain = float(chroma_gain)
        self.evidence_floor = float(evidence_floor)
        self.blur_sigma = float(blur_sigma)
        self.evidence_tau = float(evidence_tau)

    def configuration(self) -> Dict:
        config = super().configuration()
        # Save every constructor setting, including inactive backbone settings,
        # so each new-stage checkpoint can independently reconstruct its model.
        config.update({
            "fusion_mode": self.fusion_mode, "backbone": self.backbone,
            "naf_width": self.naf_width,
            "naf_encoder_blocks": list(self.naf_encoder_blocks),
            "naf_middle_blocks": self.naf_middle_blocks,
            "naf_decoder_blocks": list(self.naf_decoder_blocks),
            "spectrum_mode": self.spectrum_mode,
            "low_gain": self.low_gain, "high_gain": self.high_gain,
            "chroma_gain": self.chroma_gain, "evidence_floor": self.evidence_floor,
            "blur_sigma": self.blur_sigma, "evidence_tau": self.evidence_tau,
        })
        return config

    def input_evidence(
        self, reference_cond: Tensor, aligned_sources: Tensor,
        source_mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Return detached input-only confidence and interpretable components.

        Source weights are proportional to validity*(.25+.75*cosine**2).
        Let mu be weighted source highpass, P the local mean RGB power of mu,
        and D the local weighted highpass disagreement. A=P/(P+D+tau**2).
        Let N be the number of available sources and p local projected raw
        support. Confidence is 1[N>0]*(p+(1-p)*max(N-1,0)/max(N,1)*A).
        A single source therefore supplies no multi-source agreement evidence;
        raw support may still permit detail. No sources means confidence zero.
        Correlated inpainted sources can agree incorrectly: this is evidence
        strength, not calibrated certainty that a texture is correct.
        """
        with torch.no_grad(), torch.autocast(device_type=reference_cond.device.type, enabled=False):
            m = reference_cond[:, 14:15].float().clamp(0, 1)
            validity = self._source_validity(aligned_sources, source_mask).float() * m[:, None]
            safe_sources = torch.where(validity > 0, aligned_sources.float(), 0)
            batch, views, _, height, width = safe_sources.shape
            source_rgb = safe_sources[:, :, :3]
            source_low = masked_gaussian_lowpass(
                source_rgb.reshape(batch * views, 3, height, width),
                validity.reshape(batch * views, 1, height, width), self.blur_sigma,
            ).reshape(batch, views, 3, height, width)
            high = torch.where(validity > 0, source_rgb - source_low, 0)
            cosine = safe_sources[:, :, 5:6].clamp(0, 1)
            weights = validity * (0.25 + 0.75 * cosine.square())
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
            mean_high = (weights * high).sum(dim=1)
            power = mean_high.square().mean(dim=1, keepdim=True)
            disagreement = (weights * (high - mean_high[:, None]).square().mean(dim=2, keepdim=True)).sum(dim=1)
            raw_reference = torch.where(m > 0, reference_cond[:, 9:10].float().clamp(0, 1), 0)
            raw_sources = (validity * safe_sources[:, :, 4:5].clamp(0, 1)).amax(dim=1)
            raw = torch.maximum(raw_reference, raw_sources)
            local = masked_gaussian_lowpass(torch.cat((power, disagreement, raw), dim=1), m, self.blur_sigma)
            power, disagreement, raw_support = local.split(1, dim=1)
            agreement = power / (power + disagreement + self.evidence_tau ** 2)
            source_count = (validity > 0).sum(dim=1).float()
            corroboration = (source_count - 1).clamp_min(0) / source_count.clamp_min(1)
            confidence = (source_count > 0) * (raw_support + (1 - raw_support) * corroboration * agreement)
            confidence = confidence.clamp(0, 1) * m
            gate = self.evidence_floor + (1 - self.evidence_floor) * confidence
            return {
                "evidence_confidence": confidence.detach(),
                "evidence_gate": gate.detach(),
                "evidence_agreement": agreement.detach(),
                "evidence_corroboration": corroboration.detach(),
                "evidence_raw_support": raw_support.detach(),
                "evidence_power": power.detach(),
                "evidence_disagreement": disagreement.detach(),
                "evidence_source_count": source_count.detach(),
                "evidence_source_weights": weights.detach(),
                "evidence_source_high_mean": mean_high.detach(),
            }

    def forward(
        self, reference_cond: Tensor, aligned_sources: Tensor,
        source_mask: Optional[Tensor] = None, return_diagnostics: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Dict[str, Tensor]]]:
        # This branch is deliberately an exact parent call, including diagnostics
        # and treatment of out-of-surface reference pixels.
        if self.spectrum_mode == "off":
            return super().forward(reference_cond, aligned_sources, source_mask, return_diagnostics)
        m = reference_cond[:, 14:15].float().clamp(0, 1)
        # Keep the raw learned proposal identical across L/F/E. Invalid-source
        # isolation remains the parent model's responsibility; surface masks
        # apply only to this wrapper's filtering/evidence/output operations.
        parent = super().forward(reference_cond, aligned_sources, source_mask, return_diagnostics)
        raw, diagnostics = parent if return_diagnostics else (parent, {})
        low = masked_gaussian_lowpass(raw, m, self.blur_sigma)
        high = torch.where(m > 0, raw.float() - low, 0)
        mixed_high = (1 - self.chroma_gain) * high.mean(dim=1, keepdim=True) + self.chroma_gain * high
        evidence = self.input_evidence(reference_cond, aligned_sources, source_mask) if self.spectrum_mode == "evidence" else {}
        gate = evidence["evidence_gate"] if evidence else 1.0
        residual = m * (self.low_gain * low + self.high_gain * gate * mixed_high)
        if not return_diagnostics:
            return residual
        diagnostics.update(evidence)
        diagnostics.update({
            "spectrum_raw_residual": raw.detach(),
            "spectrum_low_residual": low.detach(),
            "spectrum_high_residual": mixed_high.detach(),
            "spectrum_surface_mask": m.detach(),
            "residual_abs_mean": residual.detach().abs().mean(),
        })
        return residual, diagnostics
