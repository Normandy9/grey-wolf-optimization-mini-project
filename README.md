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
