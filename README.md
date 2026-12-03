# GWO tuned 2x super-resolution

PyTorch single-image super-resolution pipeline for a Kaggle CUDA notebook. It uses a custom forward-only CUDA degradation and gradient kernel, image-level train/validation/test splits, a resumable normalized Grey Wolf Optimizer, and W&B run and artifact tracking.

## Kaggle setup

Enable a GPU accelerator and attach (1) a folder of project files as a Kaggle dataset named `gwo-sr-code`, and (2) an image dataset such as DIV2K. Store `WANDB_API_KEY` in Kaggle Secrets and enable it for the notebook. Then run:

```python
!pip install -q wandb matplotlib pillow
!mkdir -p /kaggle/working/gwo_sr
!cp -r /kaggle/input/gwo-sr-code/. /kaggle/working/gwo_sr/
%cd /kaggle/working/gwo_sr
!python main.py --quick
```

Use `!python main.py` for the full 36-evaluation search and final training. Add `--skip_cuda` to force the PyTorch reference kernels if extension compilation fails. CUDA training still requires a GPU. Outputs go to `/kaggle/working/outputs`; `gwo_state.json` allows the search to resume after an interrupted Kaggle session. W&B uses the `gwo-super-resolution` project by default; set `WANDB_PROJECT` or `WANDB_MODE=offline` to change that.

If no images are attached, the deterministic synthetic set is used and the summary warns that its metrics only check pipeline behavior. For a final report, attach a real image dataset. Train/validation/test assignment is by source image, and test images are reserved for final comparisons.

CUDA benchmark times and speedups are measurements from the active Kaggle GPU; the implementation makes no speedup assumption. Per-batch host-to-device transfer is zero because the patch bank is uploaded once at startup.

## Measured Kaggle run

Full 2x run on a Tesla T4 with DIV2K: 4,096 patches from 293 source images, split by source image. The final comparison used five seeds:

| Test metric | Bicubic | Baseline SR | GWO SR |
|---|---:|---:|---:|
| PSNR (dB) | 34.967 | 37.317 ± 0.044 | 37.782 ± 0.026 |
| SSIM | 0.87892 | 0.92652 ± 0.00039 | 0.93080 ± 0.00026 |

GWO improved test PSNR by 0.465 dB and SSIM by 0.00427 over the baseline in this run. The selected parameters were learning rate 0.00280, `lambda_edge` 0.3497, and `lambda_tv` 0.00292.

The custom CUDA kernels passed the `1e-4` reference checks: max absolute errors were `2.38e-7` for degradation and `5.96e-8` for gradient magnitude. Measured latency was 0.232 ms and 0.184 ms, respectively. Against the equivalent PyTorch references these were 1.73x and 6.39x faster. Simple average pooling took 0.076 ms for degradation, but it is a different, cheaper operation.
