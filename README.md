# GWO-Tuned 2× Single-Image Super-Resolution

A PyTorch super-resolution mini project for 2× image reconstruction. It combines a residual CNN with a custom forward-only CUDA degradation kernel and Grey Wolf Optimization (GWO) for hyperparameter tuning. The pipeline supports DIV2K, source-image-level data splits, mixed-precision training, resumable search, GPU benchmarks, and Weights & Biases tracking.

[View the W&B project workspace](https://forge.coreweave.com/wandb/dhananjay_formal/gwo-super-resolution/workspace?nw=nwuserdhananjaysharma202006)

## Project story

The idea began with a simple question: could the Grey Wolf Optimizer help tune a super-resolution model? The first design choice was deciding what GWO should optimize. Searching millions of CNN weights directly would make every candidate evaluation too expensive. Instead, GWO became an outer-loop tuner for three training settings—learning rate, edge-loss weight, and total-variation weight—while AdamW learned the network weights in the usual way.

That approach still required many short training runs, so the project focused on keeping image work on the GPU. A patch bank is uploaded once, and custom CUDA kernels handle Gaussian blur/downsampling and gradient magnitude. The kernels are checked against PyTorch references and benchmarked rather than assumed to be faster. A bicubic-residual CNN then learns the difference between the degraded input and its high-resolution target.

The final experiment compares the baseline and GWO-tuned model on the same source-image split and degradation pipeline. The result is a small, measurable gain—not a claim that GWO replaces gradient descent or that the model is state of the art. The project brings together metaheuristic search, super-resolution, CUDA programming, and careful measurement in a Kaggle-sized experiment.

## Results

Full run on a Tesla T4 using DIV2K images: 4,096 patches from 293 source images. The pipeline split patches by source image into 3,270 training, 406 validation, and 420 test patches. Test metrics use the Y channel with a 2-pixel border shave.

| Test metric | Bicubic | Baseline SR | GWO-tuned SR |
|---|---:|---:|---:|
| PSNR (dB) | 34.967 | 37.317 ± 0.044 | **37.782 ± 0.026** |
| SSIM | 0.87892 | 0.92652 ± 0.00039 | **0.93080 ± 0.00026** |

Across five final-training seeds, GWO improved PSNR by **0.465 dB** and SSIM by **0.00427** over the baseline. The same GWO-selected hyperparameters and source-image split were used for those five final seed runs; the 36-evaluation GWO search itself was run once. The selected configuration was learning rate `0.00280`, `lambda_edge=0.3497`, and `lambda_tv=0.00292`.

The five-seed final-comparison rerun took about 21 minutes on the T4 after reusing the completed GWO search checkpoint. These results describe this DIV2K source-image split and runtime; they are not a claim of state-of-the-art performance.

## CUDA kernel validation and timing

Both kernels passed `torch.allclose(atol=1e-4)` against their PyTorch references:

| Kernel | Max absolute error | CUDA time | PyTorch reference | Speedup |
|---|---:|---:|---:|---:|
| Gaussian degradation + downsampling | 2.38 × 10⁻⁷ | 0.232 ms | 0.402 ms | 1.73× |
| Gradient magnitude | 5.96 × 10⁻⁸ | 0.184 ms | 1.177 ms | 6.39× |

The timings are measurements from 100 iterations on a Tesla T4. Simple average pooling took 0.076 ms, but it is a cheaper, different degradation operation and does not replace the Gaussian kernel. Timing results can vary by device and runtime.

## Pipeline

- `ResidualSRNet` predicts an HR residual on top of bicubic upsampling. It uses residual convolution blocks and PixelShuffle.
- The CUDA extension implements Gaussian blur/downsampling and central-difference gradient magnitude. Both have PyTorch reference implementations and a fallback path if extension compilation fails.
- Training uses AdamW, cosine learning-rate decay, FP16 automatic mixed precision, and gradient clipping.
- GWO tunes learning rate, edge-loss weight, and TV-loss weight in normalized parameter space. The full search uses 6 wolves × 6 iterations (36 proxy evaluations), with four proxy-training epochs per evaluation.
- Final baseline and GWO models train for 25 epochs with five seeds by default. Metrics are evaluated on the held-out test split using the same LR degradation.

## Run on Kaggle

1. Create a Kaggle notebook, enable a GPU accelerator, and attach the project files and DIV2K as notebook inputs.
2. Add a Kaggle Secret named `WANDB_API_KEY` and enable it for the notebook.
3. Copy the project files to the working directory. Replace `gwo-project` with the attached code dataset's slug under `/kaggle/input` if it differs.

```python
!pip install -q wandb matplotlib pillow
!mkdir -p /kaggle/working/gwo_sr
!cp -r /kaggle/input/gwo-project/. /kaggle/working/gwo_sr/
%cd /kaggle/working/gwo_sr

from kaggle_secrets import UserSecretsClient
import os
os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
```

Run a smoke check first:

```python
!python main.py --quick
```

Quick mode uses a small patch set, two wolves, two iterations, one proxy epoch, and three final epochs. Its metrics are only a pipeline check. Before a full run, remove the quick-mode checkpoint because it has a smaller GWO pack:

```python
from pathlib import Path
Path("/kaggle/working/outputs/gwo_state.json").unlink(missing_ok=True)
```

Then run the full experiment:

```python
!python main.py
```

The full run scans `/kaggle/input` for PNG/JPG images and falls back to a deterministic synthetic dataset if none are found. Check the console warning and `benchmark_summary.json` to confirm the data source is `real`. Use `--skip_cuda` to force the PyTorch reference kernels if CUDA compilation fails; training still requires a GPU.

The GWO checkpoint is written after each evaluation to `/kaggle/working/outputs/gwo_state.json` so a full search can resume after interruption. Keep it when resuming the same full configuration. Outputs include:

- `benchmark_summary.json` — environment, kernel errors and timings, data split, hyperparameters, test metrics, and stage timings.
- `gwo_convergence.png` and `gwo_history.json` — optimizer trajectory and evaluations.
- `visual_comparison.png` — LR, bicubic, baseline, GWO, and HR examples.
- `best_gwo_sr.pt` — state dictionary for the best GWO seed.

## Configuration

Edit `config.py` to change the patch budget, network size, seed count, or training schedule. The default full configuration uses 4,096 patches, 6 wolves, 6 iterations, four proxy epochs, 25 final epochs, and five final seeds. Set `WANDB_PROJECT` to change the W&B project name or `WANDB_MODE=offline` to save logs locally for later syncing.
