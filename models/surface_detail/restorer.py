"""A compact shared-encoder, moment-fusion surface-chart restorer.

Inputs are already geometrically aligned to a reference surface chart. This P0
implementation encodes *after* alignment. It does not implement the alternative
of encoding in source cameras followed by projection of feature tensors.

Reference channels (16): base atlas RGB, point-neighborhood RGB prior, raw sparse
RGB, raw support, nearest-point distance, world normal XYZ, surface validity,
local observation density. Source channels (8): RGB, geometric validity, raw
known support, normal-view cosine, log footprint, depth residual. Raw RGB outside
support and all channels outside geometric validity should be zero in the data.
"""

from typing import Dict, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .nafnet import SurfaceNAFNet


REFERENCE_CHANNELS = (
    "base_r", "base_g", "base_b",
    "point_prior_r", "point_prior_g", "point_prior_b",
    "raw_sparse_r", "raw_sparse_g", "raw_sparse_b",
    "raw_support", "nearest_point_distance",
    "normal_x", "normal_y", "normal_z",
    "surface_valid", "observation_density",
)
SOURCE_CHANNELS = (
    "r", "g", "b", "valid", "raw_known", "normal_view_cosine",
    "log_footprint", "depth_residual",
)


def _normalization(channels: int) -> nn.GroupNorm:
    # Retain at least two channels per group, including lightweight pilot widths.
    groups = min(8, max(1, channels // 2))
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            _normalization(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            _normalization(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class SurfaceDetailRestorer(nn.Module):
    """Predict a bounded RGB residual in a geometrically aligned chart.

    Args:
        reference_channels: Number of reference conditions; standard schema 16.
        source_channels: Number of per-view channels; standard schema 8.
        encoder_channels: Shared full-resolution source encoder widths. The
            final width determines the number of channels in each moment.
        decoder_channels: Four U-Net scales, adjustable for P0 throughput.
        residual_max: Maximum magnitude of an output RGB residual.
        fusion_mode: Legacy validity-weighted moments or learned quality moments.
        backbone: Legacy U-Net or a four-scale NAFNet adaptation.
        naf_width: Base NAFNet channel width; unused for U-Net.
        naf_encoder_blocks: Three encoder-stage block counts; unused for U-Net.
        naf_middle_blocks: Bottleneck block count; unused for U-Net.
        naf_decoder_blocks: Three decoder-stage block counts; unused for U-Net.

    The default decoder receives 16 reference + 32 mean + 32 variance channels.
    Defaults preserve the legacy state dictionary and computation. Quality
    scores and the final RGB convolution start at zero. Output is a residual,
    not a clipped RGB image; the caller adds it to the base atlas/chart.
    """

    def __init__(
        self,
        reference_channels: int = 16,
        source_channels: int = 8,
        encoder_channels: Sequence[int] = (32, 64, 32),
        decoder_channels: Sequence[int] = (64, 128, 256, 384),
        residual_max: float = 0.25,
        fusion_mode: str = "moments",
        backbone: str = "unet",
        naf_width: int = 32,
        naf_encoder_blocks: Sequence[int] = (1, 1, 1),
        naf_middle_blocks: int = 12,
        naf_decoder_blocks: Sequence[int] = (1, 1, 1),
    ) -> None:
        super().__init__()
        if reference_channels < 1 or source_channels < 4:
            raise ValueError("reference_channels must be positive and source_channels >= 4")
        if not encoder_channels or any(c < 2 for c in encoder_channels):
            raise ValueError("encoder_channels must contain positive widths >= 2")
        if len(decoder_channels) != 4 or any(c < 2 for c in decoder_channels):
            raise ValueError("decoder_channels must contain four widths >= 2")
        if residual_max <= 0:
            raise ValueError("residual_max must be positive")
        if fusion_mode not in ("moments", "quality"):
            raise ValueError("fusion_mode must be moments or quality")
        if backbone not in ("unet", "nafnet"):
            raise ValueError("backbone must be unet or nafnet")
        self.reference_channels = reference_channels
        self.source_channels = source_channels
        self.encoder_channels = tuple(encoder_channels)
        self.decoder_channels = tuple(decoder_channels)
        self.residual_max = float(residual_max)
        self.feature_channels = encoder_channels[-1]
        self.fusion_mode = fusion_mode
        self.backbone = backbone
        self.naf_width = naf_width
        self.naf_encoder_blocks = tuple(naf_encoder_blocks)
        self.naf_middle_blocks = naf_middle_blocks
        self.naf_decoder_blocks = tuple(naf_decoder_blocks)

        source_layers = []
        channels = source_channels
        for width in encoder_channels:
            source_layers.extend((
                nn.Conv2d(channels, width, 3, padding=1, bias=False),
                _normalization(width),
                nn.SiLU(inplace=True),
            ))
            channels = width
        self.source_encoder = nn.Sequential(*source_layers)

        channels = reference_channels + 2 * self.feature_channels
        if backbone == "unet":
            # Retain module names/order for strict legacy loading and identical
            # initialization given the same RNG state.
            self.down_blocks = nn.ModuleList()
            for width in decoder_channels:
                self.down_blocks.append(_ConvBlock(channels, width))
                channels = width
            self.up_blocks = nn.ModuleList(
                _ConvBlock(decoder_channels[i + 1] + decoder_channels[i], decoder_channels[i])
                for i in range(len(decoder_channels) - 2, -1, -1)
            )
            self.head = nn.Conv2d(decoder_channels[0], 3, 1)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        else:
            self.nafnet = SurfaceNAFNet(
                channels, naf_width, naf_encoder_blocks, naf_middle_blocks, naf_decoder_blocks
            )

        # Adding Q must not shift random initialization of the common backbone.
        # The study runner also copies shared tensors across backbone families.
        if fusion_mode == "quality":
            self.quality_scorer = nn.Sequential(
                nn.Conv2d(self.feature_channels + source_channels + reference_channels, 32, 1),
                nn.SiLU(),
                nn.Conv2d(32, 1, 1),
            )
            nn.init.zeros_(self.quality_scorer[-1].weight)
            nn.init.zeros_(self.quality_scorer[-1].bias)

    def configuration(self) -> Dict:
        """Return JSON-serializable constructor settings for checkpoints."""
        config = {
            "reference_channels": self.reference_channels,
            "source_channels": self.source_channels,
            "encoder_channels": list(self.encoder_channels),
            "decoder_channels": list(self.decoder_channels),
            "residual_max": self.residual_max,
        }
        # Keep the exact five-key legacy format for the unchanged default M0,
        # including runners that compare old checkpoint configs directly.
        if self.fusion_mode != "moments":
            config["fusion_mode"] = self.fusion_mode
        if self.backbone != "unet":
            config.update({
                "backbone": self.backbone,
                "naf_width": self.naf_width,
                "naf_encoder_blocks": list(self.naf_encoder_blocks),
                "naf_middle_blocks": self.naf_middle_blocks,
                "naf_decoder_blocks": list(self.naf_decoder_blocks),
            })
        return config

    def _source_validity(self, sources: Tensor, source_mask: Optional[Tensor]) -> Tensor:
        validity = sources[:, :, 3:4].clamp(0, 1)
        if source_mask is None:
            return validity
        if source_mask.ndim == 2:
            source_mask = source_mask[:, :, None, None, None]
        elif source_mask.ndim == 4:
            source_mask = source_mask[:, :, None]
        if source_mask.ndim != 5 or source_mask.shape[:3] != validity.shape[:3]:
            raise ValueError("source_mask must have shape B,V; B,V,H,W; or B,V,1,H,W")
        if source_mask.shape[-2:] not in ((1, 1), sources.shape[-2:]):
            raise ValueError("source_mask spatial dimensions must be 1,1 or match the chart")
        return validity * source_mask.to(device=sources.device, dtype=sources.dtype).clamp(0, 1)

    def forward(
        self,
        reference_cond: Tensor,
        aligned_sources: Tensor,
        source_mask: Optional[Tensor] = None,
        return_diagnostics: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Dict[str, Tensor]]]:
        """Return ``residual[B,3,H,W]``, optionally with detached diagnostics.

        ``reference_cond`` is B,C_ref,H,W; ``aligned_sources`` is B,V,C_src,H,W.
        Source geometric validity is channel 3. ``source_mask`` optionally drops
        complete views (B,V) or individual aligned pixels (B,V,[1,]H,W). Moments
        use only visible pixels. Zero-view pixels receive zero mean/variance;
        single-view pixels receive zero variance. Inputs must be finite.
        """
        if reference_cond.ndim != 4 or aligned_sources.ndim != 5:
            raise ValueError("reference_cond must be BCHW and aligned_sources must be BVCHW")
        batch, views, channels, height, width = aligned_sources.shape
        if views < 1:
            raise ValueError("At least one source view is required; mask it to represent no support")
        if channels != self.source_channels:
            raise ValueError(f"Expected {self.source_channels} source channels, received {channels}")
        if reference_cond.shape != (batch, self.reference_channels, height, width):
            raise ValueError("Reference batch/channel/spatial dimensions do not match the configured inputs")
        if min(height, width) < 8:
            raise ValueError("Four-scale decoder requires chart height and width >= 8")
        if reference_cond.device != aligned_sources.device:
            raise ValueError("Reference and source inputs must be on the same device")

        validity = self._source_validity(aligned_sources, source_mask)
        # Prevent invisible RGB/metadata from leaking through spatial convolutions.
        masked_sources = torch.where(validity > 0, aligned_sources, 0)
        features = self.source_encoder(masked_sources.reshape(batch * views, channels, height, width))
        features = features.reshape(batch, views, self.feature_channels, height, width)
        # Accumulate moments in fp32 under autocast to avoid negative BF16 variance.
        weights = validity.float()
        logits = None
        if self.fusion_mode == "quality":
            score_input = torch.cat((
                features,
                masked_sources,
                reference_cond[:, None].expand(-1, views, -1, -1, -1),
            ), dim=2)
            logits = self.quality_scorer(score_input.reshape(batch * views, -1, height, width))
            logits = logits.reshape(batch, views, 1, height, width).float()
            # Stable exp times validity, never an all-masked softmax. Zero
            # scores leave unnormalized weights bitwise equal to validity.
            supported = weights > 0
            score_max = logits.masked_fill(~supported, -torch.inf).amax(dim=1, keepdim=True)
            score_max = torch.where(supported.any(dim=1, keepdim=True), score_max, 0)
            shifted = torch.where(supported, logits - score_max, 0)
            weights = weights * torch.exp(shifted)
        count = weights.sum(dim=1)
        denominator = count.clamp_min(1e-6)
        feature_fp32 = features.float()
        mean = (feature_fp32 * weights).sum(dim=1) / denominator
        variance = ((feature_fp32 - mean[:, None]).square() * weights).sum(dim=1) / denominator
        # Exactly zero unsupported moments, including tiny floating-point residue.
        mean = torch.where(count > 0, mean, 0)
        variance = torch.where((weights > 0).sum(dim=1) > 1, variance, 0)
        encoded = torch.cat((reference_cond, mean.to(reference_cond.dtype), variance.to(reference_cond.dtype)), dim=1)

        if self.backbone == "unet":
            skips = []
            for index, block in enumerate(self.down_blocks):
                if index:
                    encoded = F.avg_pool2d(encoded, kernel_size=2)
                encoded = block(encoded)
                skips.append(encoded)
            for block, skip in zip(self.up_blocks, reversed(skips[:-1])):
                encoded = F.interpolate(encoded, size=skip.shape[-2:], mode="bilinear", align_corners=False)
                encoded = block(torch.cat((encoded, skip), dim=1))
            prediction = self.head(encoded)
        else:
            prediction = self.nafnet(encoded)
        residual = self.residual_max * torch.tanh(prediction)
        if not return_diagnostics:
            return residual
        normalized_weights = weights / denominator[:, None]
        diagnostics = {
            "source_weight_sum": count.detach(),
            "source_valid_count": (validity > 0).sum(dim=1).detach(),
            "source_weights": normalized_weights.detach(),
            "source_geometric_weight_sum": validity.float().sum(dim=1).detach(),
            "source_weight_entropy": (-(normalized_weights * normalized_weights.clamp_min(1e-12).log()).sum(dim=1)).detach(),
            "feature_mean": mean.detach(),
            "feature_variance": variance.detach(),
            "feature_variance_mean": variance.mean(dim=1, keepdim=True).detach(),
            "residual_abs_mean": residual.detach().abs().mean(),
        }
        if logits is not None:
            diagnostics["source_quality_logits"] = logits.detach()
        return residual, diagnostics
