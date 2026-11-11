"""Focused WASP/WDRA regression tests for the HCU Triton 3.9 backend.

The options intentionally match the HCU 3.6 interface:
`wasp_wdra`, `wasp_partition_warps`, and `wasp_partition_regs`.
"""

import argparse
import importlib.util
import math
import os
import re
import sys

import pytest
import torch
import triton
import triton.language as tl

from triton.backends.compiler import GPUTarget
from triton.backends.hcu.compiler import HIPBackend, HIPOptions
from triton.backends.hcu import wasp as wasp_backend
from triton.compiler import ASTSource

TEST_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_sibling(mod_name, filename):
    path = os.path.join(TEST_DIR, filename)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def run_dense_fa(sequence, stages, dim, causal, *, compile_only=False,
                 wdra=True, partition_regs=None):
    """Exercise dense flash attention with the 3.6 WASP/WDRA configuration."""
    kernel = _load_sibling("fa_dense_regression", "fa_dense.py")._flash_attention_fwd_kernel

    if compile_only:
        print("  (dense FA has no compile-only mode; running full accuracy check)")
    generator = torch.Generator().manual_seed(2026)
    q, k, v = [
        torch.randn((1, 1, sequence, dim), dtype=torch.float16,
                    generator=generator)
        for _ in range(3)
    ]
    scores = q.float() @ k.float().transpose(-1, -2) / math.sqrt(dim)
    if causal:
        scores.masked_fill_(
            torch.ones(sequence, sequence, dtype=torch.bool).triu(1),
            float("-inf"),
        )
    ref_out = scores.softmax(-1) @ v.float()
    ref_lse = scores.logsumexp(-1)
    q, k, v = q.cuda(), k.cuda(), v.cuda()
    out = torch.empty_like(q)
    lse = torch.empty((1, 1, sequence), device=q.device, dtype=torch.float32)
    block_m = 32 if dim == 128 else 64
    compiled = kernel[(triton.cdiv(sequence, block_m),)](
        q, k, v, out, lse, dim ** -0.5,
        *q.stride(), *k.stride(), *v.stride(), *out.stride(), *lse.stride(),
        N_CTX=sequence, NUM_HEADS=1, NUM_Q_BLOCKS=triton.cdiv(sequence, block_m),
        HEAD_DIM=dim, BLOCK_M=block_m, BLOCK_N=32, CAUSAL=causal,
        WARP_SPECIALIZE=True, num_stages=stages, num_warps=8,
        waves_per_eu=1, matrix_instr_nonkdim=16, kpack=2,
        wasp_partition_warps=(4, 4, 4), wasp_wdra=wdra,
        wasp_partition_regs=partition_regs if wdra else None,
        optimize_epilogue=True,
    )
    assert "ttng.fence_async_shared" not in compiled.asm["ttgir"]
    assert ("@llvm.hcu.wdra.init(" in compiled.asm["llir"]) == wdra
    torch.testing.assert_close(out.cpu().float(), ref_out, atol=0.005, rtol=0.005)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=0.005, rtol=0.005)


@triton.jit
def _gemm_mls_kernel(
    a_ptr, b_ptr, c_ptr, k: tl.constexpr, tile: tl.constexpr, wasp: tl.constexpr,
):
    rows = tl.arange(0, tile)
    cols = tl.arange(0, tile)
    acc = tl.zeros((tile, tile), dtype=tl.float32)
    for k_start in tl.range(0, k, 32, warp_specialize=wasp):
        a = tl.load(a_ptr + rows[:, None] * k + k_start + tl.arange(0, 32)[None, :])
        b = tl.load(b_ptr + (k_start + tl.arange(0, 32)[:, None]) * tile + cols[None, :])
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + rows[:, None] * tile + cols[None, :], acc)


@triton.jit
def gemm_load_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K), warp_specialize=WARP_SPECIALIZE):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        accumulator = tl.dot(a, b, accumulator)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk
    c = accumulator.to(tl.float16)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


@triton.jit
def gemm_mls_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
):
    tl.assume(M > 0)
    tl.assume(N > 0)
    tl.assume(K > 0)
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_SIZE_M
    offs_n = pid_n * BLOCK_SIZE_N
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K), warp_specialize=WARP_SPECIALIZE):
        offs_k = k * BLOCK_SIZE_K
        a = tl.matrix_load(
            a_ptr,
            shape=[M, K],
            strides=[stride_am, stride_ak],
            block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
            offsets=[offs_m, offs_k],
        )
        b = tl.matrix_load(
            b_ptr,
            shape=[K, N],
            strides=[stride_bk, stride_bn],
            block_shape=[BLOCK_SIZE_K, BLOCK_SIZE_N],
            offsets=[offs_k, offs_n],
        )
        accumulator = tl.dot(a, b, accumulator)
    c = accumulator.to(tl.float16)

    rows = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    cols = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * rows[:, None] + stride_cn * cols[None, :]
    tl.store(c_ptrs, c, mask=(rows[:, None] < M) & (cols[None, :] < N))


def _compile_case(*, wasp, wdra, load_warps, mma_warps, auto_regs=False):
    options = {
        "num_warps": 8,
        "num_stages": 2,
        "wasp_wdra": wdra,
        "wasp_partition_warps": (
            (load_warps or 4, 4) if mma_warps == 4
            else (load_warps or 4, 4, 4)
        ),
        "wasp_partition_regs": (
            ((88, 144) if mma_warps == 4 else (88, 144, 140))
            if wdra and not auto_regs else None
        ),
        "optimize_epilogue": False,
    }
    source = ASTSource(
        _gemm_mls_kernel,
        {
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "c_ptr": "*fp32",
            "k": "constexpr",
            "tile": "constexpr",
            "wasp": "constexpr",
        },
        constexprs={"k": 128, "tile": 64, "wasp": wasp},
        attrs={
            (index,): [["tt.divisibility", 16], ["tt.pointer_range", 32]]
            for index in range(3)
        },
    )
    return triton.compile(
        source,
        target=GPUTarget("hip", "gfx946", 64),
        options=options,
    )


def check_mls_filter_clamps(compiled):
    llir = compiled.asm["llir"]
    for extent in (16, 64):
        assert re.search(rf"@llvm\.smin\.i32\(i32 [^,]+, i32 {extent}\)", llir)


@triton.jit
def _mls_boundary_kernel(a_ptr, b_ptr, c_ptr, M, N, K):
    a = tl.matrix_load(
        a_ptr, shape=[M, K], strides=[K, 1], block_shape=[64, 64],
        offsets=[0, 0], boundary_check=(0, 1),
    )
    b = tl.matrix_load(
        b_ptr, shape=[K, N], strides=[1, N], block_shape=[64, 256],
        offsets=[0, 0], boundary_check=(0, 1),
    )
    acc = tl.dot(a, b)
    rows = tl.arange(0, 64)
    cols = tl.arange(0, 256)
    tl.store(c_ptr + rows[:, None] * N + cols[None, :], acc)


def test_mls_filter_clamps():
    compiled = triton.compile(
        ASTSource(
            _mls_boundary_kernel,
            {
                "a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp32",
                "M": "i32", "N": "i32", "K": "i32",
            },
            attrs={(i,): [["tt.divisibility", 16]] for i in range(6)},
        ),
        target=GPUTarget("hip", "gfx946", 64),
        options={"num_warps": 4, "num_stages": 1},
    )
    check_mls_filter_clamps(compiled)


def _assert_wdra_contract(compiled, expected=None):
    llir = compiled.asm["llir"]
    init = re.findall(r"call void @llvm\.hcu\.wdra\.init\(([^)]*)\)", llir)
    assert len(init) == 1
    padded = tuple(map(int, re.findall(r"i16 (\d+)", init[0])))
    regs = tuple(compiled.metadata.wasp_partition_regs)
    assert padded == regs + (0,) * (4 - len(regs))
    if expected is not None:
        assert regs == expected
    assert wasp_backend.normalize_regs(regs, "gfx946") == regs
    feedback = wasp_backend.read_partition_registers(compiled.asm["amdgcn"])
    assert feedback is not None
    assert tuple(feedback[index]["available_vgprs"] for index in range(len(regs))) == regs
    assert wasp_backend.update_llir_regs(llir, regs, regs) == llir


@pytest.mark.parametrize(
    "wasp,wdra,load_warps,mma_warps",
    [
        (False, False, None, None),
        (True, False, 4, 4),
        (True, True, 4, 4),
        (True, True, 4, 8),
    ],
)
def test_wasp_wdra_mls_compile(wasp, wdra, load_warps, mma_warps):
    compiled = _compile_case(
        wasp=wasp,
        wdra=wdra,
        load_warps=load_warps,
        mma_warps=mma_warps,
    )
    llir = compiled.asm["llir"]
    if wdra:
        assert "@llvm.hcu.wdra.init(" in llir
        assert "@llvm.hcu.s.set.vgpr.size" in llir
        _assert_wdra_contract(
            compiled, (88, 144) if mma_warps == 4 else (88, 144, 140),
        )
    else:
        assert "@llvm.hcu.wdra.init(" not in llir
        assert "@llvm.hcu.s.set.vgpr.size" not in llir

    if wasp:
        assert "llvm.hcu.s.abarrier.init" in llir
        assert re.search(r"llvm\.hcu\.s\.abarrier\.(try\.wait|wait)", llir)
        producer = compiled.asm["ttgir"].split("partition0(", 1)[1].split("partition1(", 1)[0]
        assert "tt.dot " not in producer
        assert "tt.dot " in compiled.asm["ttgir"].split("partition1(", 1)[1]


def test_wdra_register_quota_is_emitted():
    compiled = _compile_case(wasp=True, wdra=True, load_warps=4, mma_warps=8)
    llir = compiled.asm["llir"]
    assert re.search(
        r"@llvm\.hcu\.wdra\.init\([^)]*i16 88[^)]*i16 144[^)]*i16 140",
        llir,
    )


@pytest.mark.parametrize("mma_warps", [4, 8])
def test_wdra_automatic_partition_regs(mma_warps):
    compiled = _compile_case(
        wasp=True, wdra=True, load_warps=4, mma_warps=mma_warps, auto_regs=True,
    )
    _assert_wdra_contract(compiled)


@pytest.mark.parametrize("mma_warps", [4, 8])
def test_wasp_mixed_partition_warps(mma_warps):
    compiled = _compile_case(
        wasp=True, wdra=False, load_warps=2, mma_warps=mma_warps,
    )
    assert compiled.metadata.num_warps == 2 + mma_warps
    assert "llvm.hcu.wdra.init" not in compiled.asm["llir"]


@pytest.mark.parametrize("wdra", [False, True])
@pytest.mark.parametrize("pmd", [False, True])
def test_wdra_model_clang_args(monkeypatch, wdra, pmd):
    if pmd:
        monkeypatch.setenv("PMD_PATH", "/opt/rocm/pmd")
    else:
        monkeypatch.delenv("PMD_PATH", raising=False)
    monkeypatch.setattr(
        "triton.backends.hcu.compiler.subprocess.check_output",
        lambda command: b"clang version 18.0.0",
    )
    args = HIPBackend._get_clang_args(
        {"wasp_wdra": wdra}, HIPOptions(arch="gfx946"),
    )
    assert ("-mllvm=-turn-off-wdra-trap-handler=true" in args) == (wdra and pmd)
    assert "-mllvm=-run-on-model=true" not in args


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    del args
    pytest.main([__file__, "-q", "-o", "addopts="])


if __name__ == "__main__":
    main()
