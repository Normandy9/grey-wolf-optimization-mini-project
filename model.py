from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True),
                                    nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + .1 * self.layers(x)


class ResidualSRNet(nn.Module):
    def __init__(self, in_channels: int = 3, base_channels: int = 48, num_blocks: int = 6, scale: int = 2):
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        self.body = nn.Sequential(*(ResBlock(base_channels) for _ in range(num_blocks)),
                                  nn.Conv2d(base_channels, base_channels, 3, padding=1))
        self.upsampler = nn.Sequential(nn.Conv2d(base_channels, base_channels * scale ** 2, 3, padding=1),
                                       nn.PixelShuffle(scale), nn.Conv2d(base_channels, 3, 3, padding=1))

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        feat = self.head(lr)
        residual = self.upsampler(feat + self.body(feat))
        return residual + F.interpolate(lr, scale_factor=self.scale, mode='bicubic', align_corners=False)


def composite_loss(sr: torch.Tensor, hr: torch.Tensor, grad: torch.Tensor, lambda_edge: float,
                   lambda_tv: float, edge_gain: float = 1.) -> torch.Tensor:
    sr, hr = sr.float(), hr.float()
    w = 1 + edge_gain * grad / (grad.mean(dim=(1, 2, 3), keepdim=True) + 1e-6)
    dx, dy = sr[..., :, 1:] - sr[..., :, :-1], sr[..., 1:, :] - sr[..., :-1, :]
    return F.l1_loss(sr, hr) + lambda_edge * (w * (sr - hr).abs()).mean() + lambda_tv * (dx.abs().mean() + dy.abs().mean())


def _y(img: torch.Tensor) -> torch.Tensor:
    return .299 * img[:, :1] + .587 * img[:, 1:2] + .114 * img[:, 2:3]


def psnr(sr: torch.Tensor, hr: torch.Tensor, scale: int) -> torch.Tensor:
    sr, hr = _y(sr.float().clamp(0, 1)), _y(hr.float())
    if scale:
        sr, hr = sr[..., scale:-scale, scale:-scale], hr[..., scale:-scale, scale:-scale]
    mse = (sr - hr).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
    return -10 * torch.log10(mse)


def ssim(sr: torch.Tensor, hr: torch.Tensor, scale: int) -> torch.Tensor:
    sr, hr = _y(sr.float().clamp(0, 1)), _y(hr.float())
    if scale:
        sr, hr = sr[..., scale:-scale, scale:-scale], hr[..., scale:-scale, scale:-scale]
    coords = torch.arange(11, device=sr.device, dtype=torch.float32) - 5
    g = torch.exp(-coords.square() / (2 * 1.5 ** 2)); g /= g.sum()
    win = (g[:, None] * g[None, :]).view(1, 1, 11, 11)
    mu1, mu2 = F.conv2d(sr, win), F.conv2d(hr, win)
    v1 = F.conv2d(sr.square(), win) - mu1.square()
    v2 = F.conv2d(hr.square(), win) - mu2.square()
    cov = F.conv2d(sr * hr, win) - mu1 * mu2
    score = ((2 * mu1 * mu2 + .01 ** 2) * (2 * cov + .03 ** 2)) / ((mu1.square() + mu2.square() + .01 ** 2) * (v1 + v2 + .03 ** 2))
    return score.mean(dim=(1, 2, 3))
