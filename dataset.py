from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from config import Config


def _synthetic(count: int, size: int, seed: int) -> list[tuple[int, np.ndarray]]:
    rng = np.random.default_rng(seed)
    images = []
    yy, xx = np.mgrid[:size, :size]
    for i in range(count):
        base = np.zeros((size, size, 3), np.float32)
        for _ in range(5):
            fx, fy = rng.uniform(1, 12, 2)
            phase = rng.uniform(0, 2 * math.pi)
            wave = (np.sin(xx * fx / size + yy * fy / size + phase) + 1) / 2
            base += wave[..., None] * rng.uniform(0.03, 0.17, (1, 1, 3))
        tile = max(4, int(rng.integers(6, 20)))
        base += (((xx // tile + yy // tile) % 2)[..., None]) * rng.uniform(0.05, 0.3, (1, 1, 3))
        im = Image.fromarray(np.uint8(np.clip(base * 255, 0, 255)))
        draw = ImageDraw.Draw(im)
        for _ in range(12):
            color = tuple(int(v) for v in rng.integers(30, 240, 3))
            x1, y1 = (int(v) for v in rng.integers(0, size, 2))
            x2, y2 = (int(v) for v in rng.integers(0, size, 2))
            if rng.random() < 0.5:
                draw.line((x1, y1, x2, y2), fill=color, width=int(rng.integers(1, 4)))
            else:
                draw.ellipse((x1, y1, x2, y2), outline=color, width=2)
        arr = np.asarray(im).copy()
        noise = rng.normal(0, 2.0, arr.shape)
        images.append((i, np.uint8(np.clip(arr + noise, 0, 255))))
    return images


def load_patch_bank(cfg: Config, device: torch.device) -> tuple[torch.Tensor, dict[str, object]]:
    rng = random.Random(cfg.seed)
    paths = []
    if cfg.input_dir.exists():
        paths = sorted(p for p in cfg.input_dir.rglob('*') if p.suffix.lower() in {'.png', '.jpg', '.jpeg'})[:cfg.max_images]
    records: list[tuple[int, np.ndarray]] = []
    synthetic = not paths
    if synthetic:
        count = max(10, min(80, cfg.max_patches // 4))
        records = _synthetic(count, max(256, cfg.patch_size), cfg.seed)
    else:
        for idx, path in enumerate(paths):
            try:
                with Image.open(path) as im:
                    rgb = np.asarray(im.convert('RGB')).copy()
                if min(rgb.shape[:2]) >= cfg.patch_size:
                    records.append((idx, rgb))
            except (OSError, ValueError):
                continue
    if not records:
        raise RuntimeError('No readable images large enough for the configured patch size.')

    patches: list[np.ndarray] = []
    source_ids: list[int] = []
    quota = min(cfg.crops_per_image, max(1, math.ceil(cfg.max_patches / len(records))))
    for source, image in records:
        h, w = image.shape[:2]
        for _ in range(quota):
            y = rng.randrange(h - cfg.patch_size + 1)
            x = rng.randrange(w - cfg.patch_size + 1)
            patches.append(np.ascontiguousarray(image[y:y + cfg.patch_size, x:x + cfg.patch_size].transpose(2, 0, 1)))
            source_ids.append(source)
            if len(patches) >= cfg.max_patches:
                break
        if len(patches) >= cfg.max_patches:
            break
    unique = sorted(set(source_ids))
    rng.shuffle(unique)
    n = len(unique)
    ntr = max(1, int(n * .8))
    nv = max(1, int(n * .1)) if n >= 3 else 0
    train_src, val_src, test_src = set(unique[:ntr]), set(unique[ntr:ntr + nv]), set(unique[ntr + nv:])
    if not test_src:
        test_src = set(unique[-1:])
        if test_src <= train_src:
            train_src -= test_src
    bank = torch.from_numpy(np.stack(patches)).to(device=device, dtype=torch.uint8)
    ids = torch.tensor(source_ids, device=device)
    train = torch.where(torch.isin(ids, torch.tensor(list(train_src), device=device)))[0]
    val = torch.where(torch.isin(ids, torch.tensor(list(val_src), device=device)))[0]
    test = torch.where(torch.isin(ids, torch.tensor(list(test_src), device=device)))[0]
    if val.numel() == 0:
        val = train[:max(1, min(len(train), cfg.batch_size))]
    if test.numel() == 0:
        test = val
    info = {'data_source': 'synthetic' if synthetic else 'real', 'warning': 'Synthetic metrics are only a pipeline check.' if synthetic else None,
            'patch_count': len(patches), 'source_count': n, 'train_count': int(train.numel()),
            'val_count': int(val.numel()), 'test_count': int(test.numel()), 'split_by_source': True,
            'h2d_bytes': int(bank.numel())}
    return bank, {'train': train, 'val': val, 'test': test, 'info': info}


def augment(x: torch.Tensor) -> torch.Tensor:
    if torch.rand((), device=x.device) < .5:
        x = x.flip(-1)
    if torch.rand((), device=x.device) < .5:
        x = x.flip(-2)
    k = int(torch.randint(0, 4, (), device=x.device))
    return torch.rot90(x, k, (-2, -1)).contiguous()
