# GWO-Tuned 2× Single-Image Super-Resolution

A PyTorch super-resolution mini project for 2× image reconstruction. It combines a residual CNN with a custom forward-only CUDA degradation kernel and Grey Wolf Optimization (GWO) for hyperparameter tuning. The pipeline supports DIV2K, source-image-level data splits, mixed-precision training, resumable search, GPU benchmarks, and Weights & Biases tracking.

[W&B project workspace](https://forge.coreweave.com/wandb/dhananjay_formal/gwo-super-resolution/workspace?nw=nwuserdhananjaysharma202006)

## Project story

The idea began with a simple question: could the Grey Wolf Optimizer help tune a super-resolution model? The first design choice was deciding what GWO should optimize. Searching millions of CNN weights directly would make every candidate evaluation too expensive. Instead, GWO became an outer-loop tuner for three training settings—learning rate, edge-loss weight, and total-variation weight—while AdamW learned the network weights in the usual way.

That approach still required many short training runs, so the project focused on keeping image work on the GPU. A patch bank is uploaded once, and custom CUDA kernels handle Gaussian blur/downsampling and gradient magnitude. The kernels are checked against PyTorch references and benchmarked rather than assumed to be faster. A bicubic-residual CNN then learns the difference between the degraded input and its high-resolution target.

The final experiment compares baseline training, an LR-only ablation, and both GWO- and random-search-tuned training on the same source-image split and degradation pipeline. The controls show that random search matched or slightly exceeded GWO on the final test set, despite GWO leading on this run’s proxy validation. The project brings together metaheuristic search, super-resolution, CUDA programming, and careful measurement in a Kaggle-sized experiment.

## Results

Full 2× run on a Tesla T4 using DIV2K images: 4,096 patches from 293 source images, split by source image into 3,276 training, 400 validation, and 420 test patches. Test metrics use the Y channel with a 2-pixel border shave. Trained-model metrics are means and sample standard deviations across five final-training seeds, using the same split and training protocol for each model.

| Test metric | Bicubic | Baseline (5 seeds) | LR-only (5 seeds) | Random search (5 seeds) | GWO (5 seeds) |
|---|---:|---:|---:|---:|---:|
| PSNR (dB) | 33.712 | 36.653 ± 0.059 | 36.907 ± 0.101 | **37.125 ± 0.034** | 37.076 ± 0.104 |
| SSIM | 0.89013 | 0.93791 ± 0.00063 | 0.94075 ± 0.00099 | **0.94277 ± 0.00035** | 0.94227 ± 0.00091 |

With equal budgets of 36 four-epoch proxy evaluations (about 700 seconds for the original GWO search), GWO's best validation PSNR was **36.761 dB**, compared with **36.657 dB** for uniform random search, a **0.105 dB** difference in GWO's favor. The GWO and random-search winners had learning rates 0.00313 and 0.00253, respectively. This is one search per method, so it is not evidence that GWO generally outperforms random search. In the five-seed final test comparison, random search was ahead of GWO by 0.050 dB PSNR and 0.00049 SSIM.

On the held-out test split, GWO improved over baseline by **0.423 dB PSNR** and **0.00437 SSIM**. LR-only improved over baseline by 0.254 dB PSNR, while random search improved by 0.472 dB. GWO selected learning rate `0.00313`, `lambda_edge=0.4701`, and `lambda_tv=0.00813`; the LR-only control used the same learning rate with both loss weights set to zero. These results suggest learning rate explains part of the gain, while the final comparison does not establish that GWO is better than random search.

The rerun took about 41.1 minutes on the T4, including data setup, kernel build, and final training. Both searches reused their saved 36-evaluation checkpoints, so this elapsed time excludes the original search work. Results describe this DIV2K split and runtime; they are not a claim of state-of-the-art performance.

## CUDA kernel validation and timing

Both kernels passed `torch.allclose(atol=1e-4)` against the project’s PyTorch reference implementations. The max absolute errors were 2.4 × 10⁻⁷ for degradation and 6.0 × 10⁻⁸ for gradient magnitude.

| Kernel | CUDA time range | PyTorch reference range | Speedup range |
|---|---:|---:|---:|
| Gaussian blur + downsample | 0.22–0.27 ms | 0.38–0.43 ms | 1.4–1.9× |
| Gradient magnitude | 0.19–0.21 ms | 1.14–1.20 ms | 5.7–6.4× |

Ranges summarize four benchmark runs on a Tesla T4, with 100 timed iterations per run and input batches of 64 × 3 × 128 × 128. The PyTorch comparisons use the project’s own compositions (padding plus depthwise convolution for degradation; shifted slices plus square root for gradient magnitude), not a tuned library implementation. The speedups partly reflect kernel fusion, and `torch.compile` was not evaluated. `avg_pool2d` took 0.08–0.11 ms, but it performs a cheaper, different operation. These kernel timings do not measure end-to-end training speed.

## Pipeline

- `ResidualSRNet` predicts an HR residual on top of bicubic upsampling. It uses residual convolution blocks and PixelShuffle.
- The CUDA extension implements Gaussian blur/downsampling and central-difference gradient magnitude. Both have PyTorch reference implementations and a fallback path if extension compilation fails.
- Training uses AdamW, cosine learning-rate decay, FP16 automatic mixed precision, and gradient clipping.
- GWO tunes learning rate, edge-loss weight, and TV-loss weight in normalized parameter space. The full search uses 6 wolves × 6 iterations (36 proxy evaluations), with four proxy-training epochs per evaluation.
- Uniform random search uses the same 36-evaluation budget and proxy fitness; both methods save resumable checkpoints.
- Final baseline, LR-only, random-search, and GWO models train for 25 epochs with five seeds each. Metrics are evaluated on the held-out test split using the same LR degradation.
- The LR-only ablation uses the GWO-selected learning rate with both regularization weights set to zero.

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

Quick mode uses a small patch set, two wolves, two iterations, one proxy epoch, and three final epochs. Its metrics are only a pipeline check. Before a full run, remove both quick-mode checkpoints because they use smaller search budgets:

```python
from pathlib import Path
Path("/kaggle/working/outputs/gwo_state.json").unlink(missing_ok=True)
Path("/kaggle/working/outputs/random_state.json").unlink(missing_ok=True)
```

Then run the full experiment:

```python
!python main.py
```

The full run scans `/kaggle/input` for PNG/JPG images and falls back to a deterministic synthetic dataset if none are found. Check the console warning and `benchmark_summary.json` to confirm the data source is `real`. Use `--skip_cuda` to force the PyTorch reference kernels if CUDA compilation fails; training still requires a GPU.

The GWO and random-search checkpoints are written after each evaluation to `/kaggle/working/outputs/gwo_state.json` and `random_state.json`. Keep both when resuming the same full configuration. Outputs include:

- `benchmark_summary.json` — environment, kernel errors and timings, data split, hyperparameters, test metrics, and stage timings.
- `gwo_convergence.png` and `gwo_history.json` — GWO trajectory and evaluations, plus random-search candidates.
- `visual_comparison.png` — LR, bicubic, baseline, GWO, and HR examples.
- `best_gwo_sr.pt` — state dictionary for the best GWO seed.

## Configuration

Edit `config.py` to change the patch budget, network size, seed count, or training schedule. The default full configuration uses 4,096 patches, 6 wolves, 6 iterations, four proxy epochs, 25 final epochs, and five final seeds. Set `WANDB_PROJECT` to change the W&B project name or `WANDB_MODE=offline` to save logs locally for later syncing.
