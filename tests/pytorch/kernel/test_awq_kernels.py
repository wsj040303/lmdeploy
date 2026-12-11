# Copyright (c) OpenMMLab. All rights reserved.

import os
import subprocess
import sys

import pytest
import torch

from lmdeploy.pytorch.backends.cuda.awq_modules import AwqLinearW4A16Impl
from lmdeploy.pytorch.backends.default.awq_modules import DefaultLinearW4A16Impl, dequantize_gemm
from lmdeploy.pytorch.kernels.cuda.awq_kernels import awq_linear

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


def _make_awq_inputs(m: int, k: int, n: int, group_size: int, seed: int = 0):
    """Create random AWQ quantized inputs and expected float16 output."""
    assert n % 8 == 0
    assert k % group_size == 0
    gen = torch.Generator(device='cuda')
    gen.manual_seed(seed)
    x = torch.randn((m, k), generator=gen, device='cuda', dtype=torch.float16) * 0.25
    qweight = torch.randint(
        -(1 << 31),
        (1 << 31) - 1,
        (k, n // 8),
        generator=gen,
        device='cuda',
        dtype=torch.int32,
    )
    qzeros = torch.randint(
        -(1 << 31),
        (1 << 31) - 1,
        (k // group_size, n // 8),
        generator=gen,
        device='cuda',
        dtype=torch.int32,
    )
    scales = torch.rand((k // group_size, n), generator=gen, device='cuda', dtype=torch.float16) * 0.05 + 0.01
    ref_weight = dequantize_gemm(qweight, qzeros, scales, bits=4, group_size=group_size)
    ref_out = torch.matmul(x.float(), ref_weight.float()).to(torch.float16)
    return x, qweight, scales, qzeros, ref_out


def _run_uncached_cuda_script(script: str) -> None:
    """Run a CUDA snippet in a subprocess with caching disabled."""
    env = os.environ.copy()
    env['PYTORCH_NO_CUDA_MEMORY_CACHING'] = '1'
    result = subprocess.run(
        [sys.executable, '-c', script],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, (
        f'Subprocess failed with exit code {result.returncode}\n'
        f'stdout:\n{result.stdout}\n'
        f'stderr:\n{result.stderr}'
    )


@pytest.mark.parametrize(
    'm,k,n,group_size',
    [
        (16, 128, 8, 128),
        (16, 128, 24, 128),
        (16, 128, 64, 128),
        (16, 128, 96, 128),
        (16, 128, 128, 128),
        (17, 256, 192, 64),
        (7, 512, 320, 128),
        (16, 8192, 96, 128),
        (16, 8192, 128, 128),
    ],
)
@torch.inference_mode()
def test_awq_linear_matches_reference(m: int, k: int, n: int, group_size: int):
    """awq_linear matches dequantized matmul for aligned and unaligned N."""
    x, qweight, scales, qzeros, ref = _make_awq_inputs(m, k, n, group_size, seed=m + k + n)
    out = awq_linear(x, qweight, scales, qzeros)
    torch.cuda.synchronize()
    assert out.shape == (m, n)
    assert out.dtype == torch.float16
    torch.testing.assert_close(out, ref, atol=1e-1, rtol=2e-2)


@pytest.mark.parametrize('tail_tensor', ['qweight', 'qzeros'])
@pytest.mark.parametrize(
    'k,n,group_size',
    [
        (128, 64, 128),
        (128, 96, 128),
        (256, 192, 128),
        (8192, 96, 128),
    ],
)
def test_awq_linear_page_boundary_no_oob_reads(tail_tensor: str, k: int, n: int, group_size: int):
    """Unaligned N and cold autotune must not read past qweight or qzeros."""
    script = f'''
import torch
from lmdeploy.pytorch.backends.default.awq_modules import dequantize_gemm
from lmdeploy.pytorch.kernels.cuda.awq_kernels import awq_linear

m, k, n, g = 16, {k}, {n}, {group_size}
gen = torch.Generator().manual_seed(7)
x_cpu = torch.randn((m, k), generator=gen, dtype=torch.float16) * 0.25
qw_cpu = torch.randint(-(1 << 31), (1 << 31) - 1, (k, n // 8), generator=gen, dtype=torch.int32)
qz_cpu = torch.randint(-(1 << 31), (1 << 31) - 1, (k // g, n // 8), generator=gen, dtype=torch.int32)
s_cpu = torch.rand((k // g, n), generator=gen, dtype=torch.float16) * 0.05 + 0.01

x = x_cpu.cuda()
scales = s_cpu.cuda()
if {tail_tensor!r} == 'qweight':
    qzeros = qz_cpu.cuda()
    page = torch.zeros(max(524288, qw_cpu.numel()), device='cuda', dtype=torch.int32)
    qweight = page[-qw_cpu.numel():].view_as(qw_cpu)
    qweight.copy_(qw_cpu)
else:
    qweight = qw_cpu.cuda()
    page = torch.zeros(max(524288, qz_cpu.numel()), device='cuda', dtype=torch.int32)
    qzeros = page[-qz_cpu.numel():].view_as(qz_cpu)
    qzeros.copy_(qz_cpu)

out = awq_linear(x, qweight, scales, qzeros)
torch.cuda.synchronize()

ref_w = dequantize_gemm(qweight, qzeros, scales, bits=4, group_size=g)
ref = torch.matmul(x.float(), ref_w.float()).to(torch.float16)
torch.testing.assert_close(out, ref, atol=1e-1, rtol=2e-2)
'''
    _run_uncached_cuda_script(script)


@pytest.mark.parametrize('n', [96, 128])
def test_awq_linear_kernel_split_k_exceeds_k_groups_no_oob(n: int):
    """Direct kernel launch with SPLIT_K > k_last must not prefetch OOB."""
    script = f'''
import torch
import triton
from lmdeploy.pytorch.backends.default.awq_modules import dequantize_gemm
from lmdeploy.pytorch.kernels.cuda.awq_kernels import awq_linear_kernel

m, k, n, g = 16, 128, {n}, 128
gen = torch.Generator().manual_seed(11)
x_cpu = torch.randn((m, k), generator=gen, dtype=torch.float16) * 0.25
qw_cpu = torch.randint(-(1 << 31), (1 << 31) - 1, (k, n // 8), generator=gen, dtype=torch.int32)
qz_cpu = torch.randint(-(1 << 31), (1 << 31) - 1, (k // g, n // 8), generator=gen, dtype=torch.int32)
s_cpu = torch.rand((k // g, n), generator=gen, dtype=torch.float16) * 0.05 + 0.01

x = x_cpu.cuda()
out = torch.zeros((m, n), device='cuda', dtype=torch.float16)
qw_page = torch.zeros(524288, device='cuda', dtype=torch.int32)
qz_page = torch.zeros(524288, device='cuda', dtype=torch.int32)
s_page = torch.zeros(1048576, device='cuda', dtype=torch.float16)
qweight = qw_page[-qw_cpu.numel():].view_as(qw_cpu)
qzeros = qz_page[-qz_cpu.numel():].view_as(qz_cpu)
scales = s_page[-s_cpu.numel():].view_as(s_cpu)
qweight.copy_(qw_cpu)
qzeros.copy_(qz_cpu)
scales.copy_(s_cpu)

split_k = 2
grid = lambda meta: (triton.cdiv(m, meta['BLOCK_SIZE_M']) * triton.cdiv(n, meta['BLOCK_SIZE_N']), split_k)
awq_linear_kernel[grid](
    x, qweight, scales, qzeros, out,
    m, n, k,
    x.stride(0), x.stride(1),
    qweight.stride(0), qweight.stride(1),
    scales.stride(0), scales.stride(1),
    qzeros.stride(0), qzeros.stride(1),
    out.stride(0), out.stride(1),
    BLOCK_SIZE_M=16,
    BLOCK_SIZE_K=g,
    SPLIT_K=split_k,
    NUM_STAGES=3,
)
torch.cuda.synchronize()

ref_w = dequantize_gemm(qweight, qzeros, scales, bits=4, group_size=g)
ref = torch.matmul(x.float(), ref_w.float()).to(torch.float16)
torch.testing.assert_close(out, ref, atol=1e-1, rtol=2e-2)
'''
    _run_uncached_cuda_script(script)


def test_awq_linear_clamps_split_k_to_k_groups(monkeypatch):
    """awq_linear clamps SPLIT_K to scales.size(0) when K // 4096 > k_last."""
    import lmdeploy.pytorch.kernels.cuda.awq_kernels as mod

    captured = {}

    class _FakeKernel:

        def __getitem__(self, grid_fn):
            captured['grid_fn'] = grid_fn
            return self._call

        def _call(self, *args, **kwargs):
            captured['kwargs'] = kwargs

    monkeypatch.setattr(mod, 'awq_linear_kernel', _FakeKernel())

    x = torch.empty((4, 8192), device='cuda', dtype=torch.float16)
    qweight = torch.empty((8192, 16), device='cuda', dtype=torch.int32)
    scales = torch.empty((1, 128), device='cuda', dtype=torch.float16)
    qzeros = torch.empty((1, 16), device='cuda', dtype=torch.int32)

    mod.awq_linear(x, qweight, scales, qzeros)
    assert captured['kwargs']['SPLIT_K'] == 1
    assert captured['grid_fn']({'BLOCK_SIZE_M': 16, 'BLOCK_SIZE_N': 64})[1] == 1

    scales_multi = torch.empty((64, 128), device='cuda', dtype=torch.float16)
    qzeros_multi = torch.empty((64, 16), device='cuda', dtype=torch.int32)
    mod.awq_linear(x, qweight, scales_multi, qzeros_multi)
    assert captured['kwargs']['SPLIT_K'] == 2


@torch.inference_mode()
def test_awq_linear_empty_input():
    """Empty M=0 input returns an empty (0, N) tensor without launching."""
    x = torch.empty((0, 128), device='cuda', dtype=torch.float16)
    qweight = torch.zeros((128, 12), device='cuda', dtype=torch.int32)
    scales = torch.ones((1, 96), device='cuda', dtype=torch.float16)
    qzeros = torch.zeros((1, 12), device='cuda', dtype=torch.int32)

    out = awq_linear(x, qweight, scales, qzeros)
    assert out.shape == (0, 96)
    assert out.dtype == torch.float16
    assert out.device == x.device


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('with_bias', [False, True])
@torch.inference_mode()
def test_awq_linear_module_forward_non_aligned_n(dtype: torch.dtype, with_bias: bool):
    """AwqLinearW4A16Impl matches DefaultLinearW4A16Impl for unaligned N=96."""
    m, k, n, g = 10, 128, 96, 128
    x, qweight, scales, qzeros, _ = _make_awq_inputs(m, k, n, g, seed=23)
    x_in = x.unsqueeze(0).to(dtype)
    bias = (torch.randn(n, device='cuda', dtype=torch.float16) * 0.1) if with_bias else None

    cuda_impl = AwqLinearW4A16Impl(k, n, w_bit=4, group_size=g)
    ref_impl = DefaultLinearW4A16Impl(k, n, w_bit=4, group_size=g)

    out = cuda_impl.forward(x_in, qweight, scales, qzeros, bias=bias)
    ref = ref_impl.forward(x_in, qweight, scales, qzeros, bias=bias)
    torch.cuda.synchronize()
    assert out.shape == ref.shape
    assert out.dtype == dtype
    torch.testing.assert_close(out, ref, atol=1e-1, rtol=2e-2)
