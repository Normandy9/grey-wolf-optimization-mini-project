from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    work_dir: Path = Path('/kaggle/working/gwo_sr')
    input_dir: Path = Path('/kaggle/input')
    output_dir: Path = Path('/kaggle/working/outputs')
    scale: int = 2
    sigma_weight: float = 0.5
    patch_size: int = 128
    max_images: int = 300
    crops_per_image: int = 16
    max_patches: int = 4096
    batch_size: int = 64
    seed: int = 42
    num_wolves: int = 6
    max_iter: int = 6
    proxy_epochs: int = 4
    final_epochs: int = 25
    final_seeds: int = 5
    base_channels: int = 48
    num_blocks: int = 6
    edge_gain: float = 1.0
    quick: bool = False
    skip_cuda: bool = False
    bounds: tuple[tuple[float, float], ...] = ((-4.0, -2.3), (0.0, 0.5), (0.0, 0.01))

    def apply_quick(self) -> None:
        if self.quick:
            self.max_patches = 256
            self.num_wolves = 2
            self.max_iter = 2
            self.proxy_epochs = 1
            self.final_epochs = 3
            self.final_seeds = 1
            self.base_channels = 24
            self.num_blocks = 2

