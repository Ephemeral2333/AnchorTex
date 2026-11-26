"""Time-conditioned UV Bridge Rectified Flow (AdaLN-Zero FiLM + ODE Solver)."""
import math
from pathlib import Path
import runpy
import torch
from torch import nn

UPSTREAM = Path('/media/data2/liyh/AnchorTex/runtime/upstream/Restormer')


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 192):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return emb.to(dtype=t.dtype)


class FiLMModulator(nn.Module):
    """AdaLN-Zero style scale-and-shift time modulation for 2D feature maps."""

    def __init__(self, time_dim: int, channels: int):
        super().__init__()
        self.proj = nn.Linear(time_dim, channels * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, feat: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        scale_shift = self.proj(t_emb).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = scale_shift.chunk(2, dim=1)
        return feat * (1.0 + gamma) + beta


class UVBridgeFlow(nn.Module):
    """Bridge Rectified Flow in native 1024x1024 UV space.

    State trajectory:
        X_t = (1 - t) * X_0 + t * X_1 + sigma * sqrt(t * (1 - t)) * eps
    Velocity network v_theta(X_t, t, cond) predicts remaining drift (X_1 - X_t) / (1 - t),
    integrated deterministically from t=0 to t=1 via K-step ODE solver at inference.
    """

    def __init__(self, dim: int = 48, time_dim: int = 192):
        super().__init__()
        arch = runpy.run_path(str(UPSTREAM / 'restormer_arch.py'))['Restormer']
        # 11 channels: [X_0 (3), T_sparse (3), M_obs (1), M_fg (1), X_t - X_0 (3)]
        self.net = arch(inp_channels=11, LayerNorm_type='BiasFree', dual_pixel_task=True)
        nn.init.zeros_(self.net.skip_conv.weight)
        self.net.skip_conv.requires_grad_(False)
        nn.init.zeros_(self.net.output.weight)
        if self.net.output.bias is not None:
            nn.init.zeros_(self.net.output.bias)

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )
        self.film_enc1 = FiLMModulator(time_dim, dim)
        self.film_enc2 = FiLMModulator(time_dim, dim * 2)
        self.film_enc3 = FiLMModulator(time_dim, dim * 4)
        self.film_lat = FiLMModulator(time_dim, dim * 8)
        self.film_dec3 = FiLMModulator(time_dim, dim * 4)
        self.film_dec2 = FiLMModulator(time_dim, dim * 2)
        self.film_dec1 = FiLMModulator(time_dim, dim * 2)

    def load_warmstart_from_restormer(self, ckpt_state_dict: dict):
        """Warm-start shared 8-channel weights from a Restormer checkpoint; zero-init delta-X_t channels."""
        own = self.state_dict()
        for k, v in ckpt_state_dict.items():
            if k == 'net.patch_embed.proj.weight' and v.shape[1] == 8:
                pad = torch.zeros((v.shape[0], 3, v.shape[2], v.shape[3]), dtype=v.dtype)
                own[k].copy_(torch.cat([v, pad], dim=1))
            elif k in own and own[k].shape == v.shape:
                own[k].copy_(v)

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Predict masked UV velocity field v_theta(x_t, t, cond) in R^{B x 3 x H x W}."""
        x_0 = cond[:, :3]
        fg = cond[:, 7:8]
        delta = (x_t - x_0) * fg
        inp = torch.cat([cond, delta], dim=1)
        t_emb = self.time_mlp(t.to(inp.dtype))

        n = self.net
        f_e1 = self.film_enc1(n.encoder_level1(n.patch_embed(inp)), t_emb)
        f_e2 = self.film_enc2(n.encoder_level2(n.down1_2(f_e1)), t_emb)
        f_e3 = self.film_enc3(n.encoder_level3(n.down2_3(f_e2)), t_emb)
        f_lat = self.film_lat(n.latent(n.down3_4(f_e3)), t_emb)

        f_d3 = n.reduce_chan_level3(torch.cat([n.up4_3(f_lat), f_e3], dim=1))
        f_d3 = self.film_dec3(n.decoder_level3(f_d3), t_emb)

        f_d2 = n.reduce_chan_level2(torch.cat([n.up3_2(f_d3), f_e2], dim=1))
        f_d2 = self.film_dec2(n.decoder_level2(f_d2), t_emb)

        f_d1 = torch.cat([n.up2_1(f_d2), f_e1], dim=1)
        f_d1 = self.film_dec1(n.decoder_level1(f_d1), t_emb)
        f_ref = n.refinement(f_d1)

        vel = n.output(f_ref)
        return vel * fg

    @torch.no_grad()
    def sample_ode(self, cond: torch.Tensor, steps: int = 4) -> torch.Tensor:
        """Deterministic Euler ODE integration from X_0 (t=0) to X_1 (t=1)."""
        b = cond.shape[0]
        x = cond[:, :3].clone()
        fg = cond[:, 7:8]
        dt = 1.0 / float(steps)
        for k in range(steps):
            t_val = k * dt
            t = torch.full((b,), t_val, device=cond.device, dtype=cond.dtype)
            v = self.velocity(x, t, cond)
            x = (x + dt * v).clamp(0.0, 1.0)
            x = torch.where(fg > 0.5, x, cond[:, :3])
        return x

