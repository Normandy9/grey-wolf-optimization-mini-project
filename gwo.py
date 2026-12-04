from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class GWO:
    def __init__(self, bounds, wolves: int, iterations: int, seed: int = 42):
        self.bounds, self.wolves, self.iterations = np.asarray(bounds, float), wolves, iterations
        self.rng = np.random.default_rng(seed)

    def real(self, u: np.ndarray) -> dict[str, float]:
        v = self.bounds[:, 0] + u * (self.bounds[:, 1] - self.bounds[:, 0])
        return {'lr': float(10 ** v[0]), 'log10_lr': float(v[0]), 'lambda_edge': float(v[1]), 'lambda_tv': float(v[2])}

    def run(self, fitness, state_path: Path, anchor: dict[str, float]):
        checkpoint_reused = state_path.exists()
        state = json.loads(state_path.read_text()) if checkpoint_reused else {}
        if 'positions' not in state:
            pos = self.rng.random((self.wolves, 3))
            vals = np.array([np.log10(anchor['lr']), anchor['lambda_edge'], anchor['lambda_tv']])
            pos[0] = (vals - self.bounds[:, 0]) / (self.bounds[:, 1] - self.bounds[:, 0])
            state = {'iteration': 0, 'positions': pos.tolist(), 'evaluations': [], 'history': []}
        for it in range(state['iteration'], self.iterations):
            pos = np.asarray(state['positions'], float)
            evaluated = sum(row['iteration'] == it for row in state['evaluations'])
            for j in range(evaluated, self.wolves):
                params = self.real(pos[j])
                try:
                    score, value = fitness(params)
                    if not np.isfinite(score) or not np.isfinite(value): score, value = 100., float('nan')
                except Exception:
                    score, value = 100., float('nan')
                state['evaluations'].append({'iteration': it, 'wolf': j, 'params': params,
                                             'fitness': float(score), 'psnr': float(value), 'position': pos[j].tolist()})
                state_path.write_text(json.dumps(state, indent=2))
            # Use all observations so far; an anchor can never be forgotten.
            leaders = sorted(state['evaluations'], key=lambda r: r['fitness'])[:3]
            current = [r['psnr'] for r in state['evaluations'] if r['iteration'] == it and np.isfinite(r['psnr'])]
            state['history'] = [h for h in state['history'] if h['iteration'] != it]
            state['history'].append({'iteration': it, 'alpha_psnr': leaders[0]['psnr'],
                                     'beta_psnr': leaders[1]['psnr'] if len(leaders)>1 else None,
                                     'delta_psnr': leaders[2]['psnr'] if len(leaders)>2 else None,
                                     'pack_mean_psnr': float(np.mean(current)) if current else None})
            if it + 1 < self.iterations:
                a = 2 - 2 * (it + 1) / (self.iterations - 1) if self.iterations > 1 else 0
                next_pos = np.empty_like(pos)
                for j, x in enumerate(pos):
                    candidates = []
                    for leader in leaders:
                        xl = np.asarray(leader['position'])
                        A, C = 2 * a * self.rng.random(3) - a, 2 * self.rng.random(3)
                        candidates.append(xl - A * np.abs(C * xl - x))
                    next_pos[j] = np.clip(np.mean(candidates, axis=0), 0, 1)
                state['positions'] = next_pos.tolist()
            state['iteration'] = it + 1
            state_path.write_text(json.dumps(state, indent=2))
        best = min(state['evaluations'], key=lambda r: r['fitness'])
        return best['params'], state['evaluations'], state['history'], checkpoint_reused


def random_search(bounds, budget: int, seed: int, state_path: Path, fitness, anchor):
    bounds = np.asarray(bounds, float)
    checkpoint_reused = state_path.exists()
    if checkpoint_reused:
        state = json.loads(state_path.read_text())
        if state['budget'] != budget or state['seed'] != seed:
            raise ValueError('Random-search checkpoint does not match this run configuration.')
    else:
        rng = np.random.default_rng(seed)
        candidates = rng.random((budget, len(bounds)))
        anchor_values = np.array([np.log10(anchor['lr']), anchor['lambda_edge'], anchor['lambda_tv']])
        candidates[0] = (anchor_values - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
        state = {'budget': budget, 'seed': seed, 'candidates': candidates.tolist(), 'evaluations': []}
        state_path.write_text(json.dumps(state, indent=2))
    for i in range(len(state['evaluations']), budget):
        values = bounds[:, 0] + np.asarray(state['candidates'][i]) * (bounds[:, 1] - bounds[:, 0])
        params = {'lr': float(10 ** values[0]), 'log10_lr': float(values[0]),
                  'lambda_edge': float(values[1]), 'lambda_tv': float(values[2])}
        try:
            score, value = fitness(params)
            if not np.isfinite(score) or not np.isfinite(value): score, value = 100., float('nan')
        except Exception:
            score, value = 100., float('nan')
        state['evaluations'].append({'iteration': i // 6, 'wolf': i % 6, 'params': params,
                                     'fitness': float(score), 'psnr': float(value)})
        state_path.write_text(json.dumps(state, indent=2))
    best = min(state['evaluations'], key=lambda r: r['fitness'])
    return best['params'], state['evaluations'], checkpoint_reused
