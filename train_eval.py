from __future__ import annotations

import math
import random

import numpy as np
import torch
from torch import nn

from config import Config
from dataset import augment
from model import ResidualSRNet, composite_loss, psnr, ssim


def train_one(cfg: Config, bank: torch.Tensor, split: dict, params: dict[str, float], epochs: int,
              seed: int, degrade, grad, tracker=None, tag: str = 'run'):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = ResidualSRNet(base_channels=cfg.base_channels, num_blocks=cfg.num_blocks, scale=cfg.scale).to('cuda', memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=params['lr'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=.05 * params['lr'])
    scaler = torch.amp.GradScaler('cuda')
    gen = torch.Generator(device='cuda').manual_seed(seed)
    train_ids = split['train']
    val_ids = split['val']
    vhr = bank[val_ids].float().div_(255)
    with torch.no_grad(): vlr = degrade(vhr.contiguous(), cfg.scale, cfg.sigma_weight)
    epoch_stats = []
    epoch_lrs = []
    for epoch in range(epochs):
        model.train()
        order = train_ids[torch.randperm(len(train_ids), device='cuda', generator=gen)]
        losses = []
        for ids in order.split(cfg.batch_size):
            hr = augment(bank[ids].float().div_(255))
            with torch.no_grad():
                lr = degrade(hr.contiguous(), cfg.scale, cfg.sigma_weight)
                edge = grad(hr.contiguous())
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.float16): sr = model(lr.to(memory_format=torch.channels_last))
            loss = composite_loss(sr, hr, edge, params['lambda_edge'], params['lambda_tv'], cfg.edge_gain)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(opt); scaler.update(); losses.append(loss.detach())
        epoch_lrs.append(opt.param_groups[0]['lr'])
        schedule.step()
        model.eval()
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
            predictions = torch.cat([model(x.to(memory_format=torch.channels_last)) for x in vlr.split(cfg.batch_size)])
            val_psnr = psnr(predictions, vhr, cfg.scale).mean()
            val_ssim = ssim(predictions, vhr, cfg.scale).mean()
            mean_loss = torch.stack(losses).mean()
        epoch_stats.append(torch.stack((mean_loss.float(), val_psnr.float(), val_ssim.float())))
    # One final synchronization for the proxy result.
    result = torch.stack(epoch_stats).detach().cpu().tolist()
    if tracker:
        for epoch, ((loss, valp, vals), lr) in enumerate(zip(result, epoch_lrs), 1):
            tracker.log({f'{tag}/epoch': epoch, f'{tag}/loss': loss, f'{tag}/val_psnr': valp,
                         f'{tag}/val_ssim': vals, f'{tag}/lr': lr})
    return model, {'val_psnr': result[-1][1], 'val_ssim': result[-1][2]}


@torch.no_grad()
def evaluate(model, bank: torch.Tensor, indices: torch.Tensor, cfg: Config, degrade):
    hr = bank[indices].float().div_(255)
    lr = degrade(hr.contiguous(), cfg.scale, cfg.sigma_weight)
    bicubic = torch.nn.functional.interpolate(lr, scale_factor=cfg.scale, mode='bicubic', align_corners=False)
    model.eval(); outputs = []
    for batch in lr.split(cfg.batch_size):
        with torch.amp.autocast('cuda', dtype=torch.float16): outputs.append(model(batch.to(memory_format=torch.channels_last)))
    sr = torch.cat(outputs).float()
    def stats(image):
        return {'psnr': psnr(image, hr, cfg.scale).mean().item(), 'ssim': ssim(image, hr, cfg.scale).mean().item()}
    return {'bicubic': stats(bicubic), 'sr': stats(sr), 'images': (lr, bicubic, sr, hr)}
