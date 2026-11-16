"""Restormer backbone and residual UV texture model."""
from pathlib import Path
import runpy
import torch
from torch import nn

UPSTREAM = Path('/media/data2/liyh/AnchorTex/runtime/upstream/Restormer')


class ObservationRestormer(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        architecture = runpy.run_path(str(UPSTREAM/'restormer_arch.py'))['Restormer']
        # Upstream's no-RGB-skip branch accepts extra channels; restore the RGB skip below.
        self.net = architecture(inp_channels=8, LayerNorm_type='BiasFree', dual_pixel_task=True)
        nn.init.zeros_(self.net.skip_conv.weight)
        self.net.skip_conv.requires_grad_(False)
        if pretrained:
            state = torch.jit.load(str(UPSTREAM/'real_denoising.pt'), map_location='cpu').state_dict()
            weight = state['patch_embed.proj.weight']
            state['patch_embed.proj.weight'] = torch.cat((weight, torch.zeros(weight.shape[0], 5, 3, 3)), 1)
            state['skip_conv.weight'] = self.net.skip_conv.weight.detach().clone()
            self.net.load_state_dict(state, strict=True)

    def forward(self, inputs):
        return self.net(inputs) + inputs[:, :3]


class UVResidualRestormer(ObservationRestormer):
    def __init__(self, pretrained=True):
        super().__init__(pretrained=pretrained)
        torch.nn.init.zeros_(self.net.output.weight)
        if self.net.output.bias is not None: torch.nn.init.zeros_(self.net.output.bias)

    def forward(self, inputs):
        return inputs[:, :3] + self.net(inputs)*inputs[:, 7:8]
