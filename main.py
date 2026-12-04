from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from config import Config
from cuda_kernels import benchmark, load_ops
from dataset import load_patch_bank
from gwo import GWO, random_search
from model import psnr
from train_eval import evaluate, train_one


def save_plots(history, evaluations, random_evaluations, models, bank, split, cfg, degrade, out):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    its = [h['iteration'] for h in history]
    for key in ('alpha_psnr', 'beta_psnr', 'delta_psnr', 'pack_mean_psnr'):
        ax[0].plot(its, [h[key] for h in history], marker='o', label=key)
    ax[0].set(xlabel='Iteration', ylabel='Validation PSNR (dB)'); ax[0].legend()
    ax[1].scatter([e['params']['log10_lr'] for e in evaluations], [e['psnr'] for e in evaluations],
                   c=[e['iteration'] for e in evaluations], cmap='viridis', label='GWO')
    ax[1].scatter([e['params']['log10_lr'] for e in random_evaluations],
                   [e['psnr'] for e in random_evaluations], marker='x', color='black', alpha=.65, label='Random search')
    ax[1].set(xlabel='log10 learning rate', ylabel='Validation PSNR (dB)'); ax[1].legend()
    fig.tight_layout(); fig.savefig(out / 'gwo_convergence.png', dpi=150); plt.close(fig)

    ids = split['test']
    hr = bank[ids].float().div_(255)
    # Rank test patches by mean central-difference magnitude.
    from cuda_kernels import grad_reference
    ranking = grad_reference(hr).mean(dim=(1, 2, 3)).topk(min(3, len(ids))).indices
    fig, axes = plt.subplots(len(ranking), 5, figsize=(15, 3.3 * len(ranking)), squeeze=False)
    titles = ['LR Input', 'Bicubic', 'Baseline SR', 'GWO-Tuned SR', 'Ground Truth HR']
    with torch.no_grad():
        lr = degrade(hr, cfg.scale, cfg.sigma_weight)
        bic = torch.nn.functional.interpolate(lr, scale_factor=cfg.scale, mode='bicubic', align_corners=False)
        preds = []
        for model in models:
            model.eval(); preds.append(torch.cat([model(b.to(memory_format=torch.channels_last)) for b in lr.split(cfg.batch_size)]).float())
    choices = [lr.repeat_interleave(cfg.scale, -2).repeat_interleave(cfg.scale, -1), bic, preds[0], preds[1], hr]
    for row, idx in enumerate(ranking.tolist()):
        for col, tensor in enumerate(choices):
            image = tensor[idx].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            axes[row, col].imshow(image, interpolation='nearest'); axes[row, col].axis('off')
            if row == 0:
                title = titles[col]
                if col in (1, 2, 3): title += f"\n{psnr(tensor[idx:idx+1], hr[idx:idx+1], cfg.scale).item():.2f} dB"
                axes[row, col].set_title(title)
    fig.tight_layout(); fig.savefig(out / 'visual_comparison.png', dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--skip_cuda', action='store_true')
    args = parser.parse_args()
    cfg = Config(quick=args.quick, skip_cuda=args.skip_cuda)
    cfg.apply_quick()
    cfg.work_dir.mkdir(parents=True, exist_ok=True); cfg.output_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError('This project requires a CUDA GPU for training. Select a Kaggle GPU accelerator.')
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed); torch.backends.cudnn.benchmark = True
    device = torch.device('cuda')
    tracker = None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError('Install wandb before running: pip install wandb') from exc
    tracker = wandb.init(project=os.getenv('WANDB_PROJECT', 'gwo-super-resolution'),
                         config={k: str(v) if isinstance(v, Path) else v for k, v in vars(cfg).items()},
                         mode=os.getenv('WANDB_MODE', 'online'))

    started = time.time(); timings = {}
    t = time.time(); bank, split = load_patch_bank(cfg, device); timings['data_seconds'] = time.time() - t
    degrade, grad, use_cuda, errors = load_ops(device, cfg.skip_cuda)
    timings['kernel_build_seconds'] = time.time() - t - timings['data_seconds']
    bench = benchmark(degrade, grad, use_cuda, device)
    if split['info']['data_source'] == 'synthetic': print('WARNING: synthetic metrics only validate the pipeline.')

    baseline = {'lr': 1e-3, 'log10_lr': -3., 'lambda_edge': 0., 'lambda_tv': 0.}
    t = time.time()
    def fitness(params, tag):
        _, result = train_one(cfg, bank, split, params, cfg.proxy_epochs, cfg.seed, degrade, grad, tracker, tag)
        return -result['val_psnr'], result['val_psnr']
    tuner = GWO(cfg.bounds, cfg.num_wolves, cfg.max_iter, cfg.seed)
    best, evaluations, history, gwo_checkpoint_reused = tuner.run(
        lambda p: fitness(p, 'proxy/gwo'), cfg.output_dir / 'gwo_state.json', baseline)
    timings['gwo_seconds'] = time.time() - t

    t = time.time()
    search_budget = cfg.num_wolves * cfg.max_iter
    random_best, random_evaluations, random_checkpoint_reused = random_search(
        cfg.bounds, search_budget, cfg.seed + 1, cfg.output_dir / 'random_state.json',
        lambda p: fitness(p, 'proxy/random'), baseline)
    timings['random_search_seconds'] = time.time() - t
    lr_only = {**best, 'lambda_edge': 0., 'lambda_tv': 0.}

    final = {}
    winners = {}
    selected_models = {}
    t = time.time()
    configs = [('baseline', baseline), ('lr_only', lr_only), ('random_search', random_best), ('gwo', best)]
    for name, params in configs:
        scores = []
        for seed_index in range(cfg.final_seeds):
            model, val = train_one(cfg, bank, split, params, cfg.final_epochs, cfg.seed + seed_index,
                                   degrade, grad, tracker, f'final/{name}/{seed_index}')
            result = evaluate(model, bank, split['test'], cfg, degrade)
            scores.append({k: result[k] for k in ('bicubic', 'sr')})
            if name == 'gwo' and (not winners or result['sr']['psnr'] > winners['score']):
                winners = {'score': result['sr']['psnr'], 'model': model}
            if name == 'baseline' and (name not in selected_models or result['sr']['psnr'] > selected_models[name]['score']):
                selected_models[name] = {'score': result['sr']['psnr'], 'model': model}
        final[name] = scores
    timings['final_training_seconds'] = time.time() - t
    torch.save(winners['model'].state_dict(), cfg.output_dir / 'best_gwo_sr.pt')
    selected_models['gwo'] = winners
    save_plots(history, evaluations, random_evaluations,
               [selected_models['baseline']['model'], winners['model']], bank, split, cfg, degrade, cfg.output_dir)
    (cfg.output_dir / 'gwo_history.json').write_text(json.dumps({
        'gwo': {'evaluations': evaluations, 'history': history},
        'random_search': {'evaluations': random_evaluations}}, indent=2))

    def mean_std(rows, group, metric):
        values = np.asarray([r[group][metric] for r in rows], dtype=float)
        return {'mean': float(values.mean()), 'std': float(values.std(ddof=1)) if len(values) > 1 else 0.}
    gwo_proxy_scores = [e['psnr'] for e in evaluations if np.isfinite(e['psnr'])]
    random_proxy_scores = [e['psnr'] for e in random_evaluations if np.isfinite(e['psnr'])]
    if not gwo_proxy_scores or not random_proxy_scores:
        raise RuntimeError('A search produced no finite validation PSNR scores.')
    gwo_proxy_best, random_proxy_best = max(gwo_proxy_scores), max(random_proxy_scores)
    summary = {'gpu': torch.cuda.get_device_name(), 'torch_version': torch.__version__,
               'cuda_version': torch.version.cuda, 'cuda_ops': use_cuda, 'kernel_errors': errors,
               'kernel_benchmark': bench, 'h2d_bytes': split['info']['h2d_bytes'], 'per_batch_h2d_bytes': 0,
               'data': split['info'], 'best_gwo_params': best, 'best_random_params': random_best,
               'lr_only_params': lr_only, 'search_comparison': {
                   'evaluation_budget_each': search_budget,
                   'gwo_evaluations_completed': len(evaluations),
                   'random_evaluations_completed': len(random_evaluations),
                   'gwo_best_val_psnr': gwo_proxy_best,
                   'random_best_val_psnr': random_proxy_best,
                   'gwo_minus_random_val_psnr': gwo_proxy_best - random_proxy_best,
                   'training_seed': cfg.seed, 'gwo_search_seed': cfg.seed, 'random_search_seed': cfg.seed + 1,
                   'baseline_anchor_included': True, 'gwo_checkpoint_reused': gwo_checkpoint_reused,
                   'random_checkpoint_reused': random_checkpoint_reused},
               'final_seed_counts': {'baseline': cfg.final_seeds, 'lr_only': cfg.final_seeds,
                                     'random_search': cfg.final_seeds, 'gwo': cfg.final_seeds},
               'test': {
                   'bicubic_psnr': mean_std(final['gwo'], 'bicubic', 'psnr'),
                   'baseline_psnr': mean_std(final['baseline'], 'sr', 'psnr'),
                   'lr_only_psnr': mean_std(final['lr_only'], 'sr', 'psnr'),
                   'random_search_psnr': mean_std(final['random_search'], 'sr', 'psnr'),
                   'gwo_psnr': mean_std(final['gwo'], 'sr', 'psnr'),
                   'bicubic_ssim': mean_std(final['gwo'], 'bicubic', 'ssim'),
                   'baseline_ssim': mean_std(final['baseline'], 'sr', 'ssim'),
                   'lr_only_ssim': mean_std(final['lr_only'], 'sr', 'ssim'),
                   'random_search_ssim': mean_std(final['random_search'], 'sr', 'ssim'),
                   'gwo_ssim': mean_std(final['gwo'], 'sr', 'ssim')},
               'timings_seconds': {**timings, 'total': time.time() - started},
               'environment': {'python': platform.python_version(), 'scale': cfg.scale}}
    (cfg.output_dir / 'benchmark_summary.json').write_text(json.dumps(summary, indent=2))
    if tracker:
        tracker.log({'test/' + k: v['mean'] for k, v in summary['test'].items()})
        tracker.log({'proxy_search/' + k: v for k, v in summary['search_comparison'].items()})
        artifact = wandb.Artifact('gwo-sr-results', type='results')
        for path in cfg.output_dir.iterdir():
            if path.is_file() and path.suffix != '.json' or path.name in {
                'benchmark_summary.json', 'gwo_history.json', 'gwo_state.json', 'random_state.json'
            }:
                artifact.add_file(str(path))
        tracker.log_artifact(artifact); tracker.finish()
    print(json.dumps(summary, indent=2))


if __name__ == '__main__': main()
