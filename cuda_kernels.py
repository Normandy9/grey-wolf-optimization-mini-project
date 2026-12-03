from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F


def _gaussian_kernel(scale: int, sigma_weight: float, device: torch.device) -> torch.Tensor:
    size = scale + 2
    sigma = sigma_weight * scale
    coords = torch.arange(size, dtype=torch.float32, device=device) - 1
    center = (scale - 1) / 2
    yy, xx = torch.meshgrid(coords, coords, indexing='ij')
    k = torch.exp(-((yy - center) ** 2 + (xx - center) ** 2) / (2 * sigma * sigma))
    return k / k.sum()


def degrade_reference(hr: torch.Tensor, scale: int, sigma_weight: float = .5) -> torch.Tensor:
    n, c, _, _ = hr.shape
    k = _gaussian_kernel(scale, sigma_weight, hr.device).view(1, 1, scale + 2, scale + 2).expand(c, 1, -1, -1)
    return F.conv2d(F.pad(hr, (1, 1, 1, 1), mode='replicate'), k, stride=scale, groups=c)


def grad_reference(img: torch.Tensor) -> torch.Tensor:
    p = F.pad(img, (1, 1, 1, 1), mode='replicate')
    dx = .5 * (p[..., 1:-1, 2:] - p[..., 1:-1, :-2])
    dy = .5 * (p[..., 2:, 1:-1] - p[..., :-2, 1:-1])
    return torch.sqrt(dx.square() + dy.square() + 1e-12)


def load_ops(device: torch.device, force_fallback: bool = False) -> tuple[Callable, Callable, bool, dict[str, float]]:
    if force_fallback or device.type != 'cuda':
        return degrade_reference, grad_reference, False, {}
    try:
        from torch.utils.cpp_extension import load_inline
        props = torch.cuda.get_device_capability(device)
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', f'{props[0]}.{props[1]}')
        build = Path('/kaggle/working/cuda_build')
        build.mkdir(parents=True, exist_ok=True)
        cpp = r'''
        #include <torch/extension.h>
        torch::Tensor degrade_cuda(torch::Tensor x, int64_t scale, double sigma);
        torch::Tensor grad_cuda(torch::Tensor x);
        PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("degrade", &degrade_cuda); m.def("grad", &grad_cuda); }
        '''
        cu = r'''
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <cuda.h>
        #include <cuda_runtime.h>
        #include <cmath>
        #define CHECK(x) TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type()==at::kFloat, "expected contiguous CUDA float32")
        __global__ void deg(const float* x, float* y, int N, int C, int H, int W, int s, float sig) {
          int oh=H/s, ow=W/s, total=N*C*oh*ow;
          for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<total;i+=blockDim.x*gridDim.x){
            int ox=i%ow, oy=(i/ow)%oh, nc=i/(ow*oh), c=nc%C;
            int cy=oy*s, cx=ox*s; float center=(s-1)*0.5f, sum=0.f, wsum=0.f;
            for(int ky=-1;ky<=s;ky++) for(int kx=-1;kx<=s;kx++){
              int iy=max(0,min(H-1,cy+ky)), ix=max(0,min(W-1,cx+kx));
              float dy=(cy+ky)- (cy+center), dx=(cx+kx)-(cx+center);
              float w=expf(-(dy*dy+dx*dx)/(2.f*sig*sig));
              sum+=w*x[((nc*H+iy)*W)+ix]; wsum+=w;
            } y[i]=sum/wsum;
          }
        }
        __global__ void gradk(const float* x,float* y,int N,int C,int H,int W){
          int total=N*C*H*W;
          for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<total;i+=blockDim.x*gridDim.x){
            int ix=i%W, iy=(i/W)%H, nc=i/(W*H);
            int xl=max(0,ix-1), xr=min(W-1,ix+1), yu=max(0,iy-1), yd=min(H-1,iy+1);
            float dx=.5f*(x[(nc*H+iy)*W+xr]-x[(nc*H+iy)*W+xl]);
            float dy=.5f*(x[(nc*H+yd)*W+ix]-x[(nc*H+yu)*W+ix]);
            y[i]=sqrtf(dx*dx+dy*dy+1e-12f);
          }
        }
        torch::Tensor degrade_cuda(torch::Tensor x,int64_t s,double sw){
          CHECK(x); TORCH_CHECK(x.dim()==4 && x.size(2)%s==0 && x.size(3)%s==0,"invalid shape/scale");
          int N=x.size(0),C=x.size(1),H=x.size(2),W=x.size(3); auto y=torch::empty({N,C,H/s,W/s},x.options());
          int total=N*C*(H/s)*(W/s); deg<<<min((total+255)/256,65535),256,0,at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(),y.data_ptr<float>(),N,C,H,W,s,float(sw*s)); C10_CUDA_KERNEL_LAUNCH_CHECK(); return y;
        }
        torch::Tensor grad_cuda(torch::Tensor x){
          CHECK(x); TORCH_CHECK(x.dim()==4,"expected NCHW"); int N=x.size(0),C=x.size(1),H=x.size(2),W=x.size(3); auto y=torch::empty_like(x);
          int total=N*C*H*W; gradk<<<min((total+255)/256,65535),256,0,at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(),y.data_ptr<float>(),N,C,H,W); C10_CUDA_KERNEL_LAUNCH_CHECK(); return y;
        }
        '''
        ext = load_inline('sr_cuda_ops_ext', cpp, cuda_sources=cu, functions=None, with_cuda=True,
                          build_directory=str(build), extra_cuda_cflags=['-O3'], verbose=False)
        def degrade(x: torch.Tensor, scale: int, sigma: float = .5) -> torch.Tensor:
            return ext.degrade(x.contiguous(), scale, sigma)
        def grad(x: torch.Tensor) -> torch.Tensor:
            return ext.grad(x.contiguous())
        sample = torch.rand(2, 3, 32, 32, device=device)
        de = (degrade(sample, 2) - degrade_reference(sample, 2)).abs().max()
        ge = (grad(sample) - grad_reference(sample)).abs().max()
        errors = {'degrade_max_abs': float(de), 'grad_max_abs': float(ge)}
        if not torch.allclose(degrade(sample, 2), degrade_reference(sample, 2), atol=1e-4) or not torch.allclose(grad(sample), grad_reference(sample), atol=1e-4):
            raise RuntimeError(f'CUDA kernel selftest failed: {errors}')
        return degrade, grad, True, errors
    except Exception as exc:
        print(f'CUDA extension unavailable; using PyTorch references: {exc}')
        return degrade_reference, grad_reference, False, {'compile_error': str(exc)}


def benchmark(degrade: Callable, grad: Callable, use_cuda: bool, device: torch.device) -> dict[str, object]:
    if not use_cuda:
        return {'available': False}
    x = torch.rand(64, 3, 128, 128, device=device, dtype=torch.float32)
    rows = {}
    for name, fn in [('degrade', lambda: degrade(x, 2, .5)), ('grad', lambda: grad(x))]:
        for _ in range(100): fn()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(100): fn()
        end.record(); end.synchronize()
        rows[name] = {'cuda_ms': start.elapsed_time(end) / 100}
    for name, fn in [('degrade', lambda: degrade_reference(x, 2, .5)), ('grad', lambda: grad_reference(x))]:
        for _ in range(10): fn()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(100): fn()
        end.record(); end.synchronize()
        rows[name]['pytorch_ms'] = start.elapsed_time(end) / 100
        rows[name]['speedup'] = rows[name]['pytorch_ms'] / rows[name]['cuda_ms']
    fn = lambda: F.avg_pool2d(x, 2, 2)
    for _ in range(100): fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(100): fn()
    end.record(); end.synchronize()
    rows['cheap_box_ms'] = start.elapsed_time(end) / 100
    return {'available': True, **rows}
