# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Buffer-to-LDS fill, rotation and drain; no dependency on boltOps or a wheel patch."""
import pytest
import re
import torch
import triton
import triton.language as tl


@pytest.mark.parametrize("async_copy", [False, True])
@pytest.mark.parametrize("pingpong", [False, True])
@pytest.mark.parametrize("matrix_read", [False, True])
def test_async_copy_dispatch(
        monkeypatch, async_copy, pingpong, matrix_read):
    if not torch.cuda.is_available():
        pytest.skip("HCU device required")
    if "gfx936" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("gfx936 validation")
    monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    monkeypatch.setenv("TRITON_HCU_ENABLE_DS_READ_M", str(int(matrix_read)))
    # Explicit False must win even when the environment requests async-copy.
    monkeypatch.setenv("TRITON_HIP_USE_ASYNC_COPY", "1")
    a = torch.randn((64, 128), device="cuda", dtype=torch.float16)
    b = torch.randn((128, 64), device="cuda", dtype=torch.float16)
    c = torch.empty((64, 64), device="cuda", dtype=torch.float16)
    compiled = direct_gemm[(1,)](
        a, b, c, 64, 64, 128, BM=64, BN=64, BK=16, num_warps=4,
        num_stages=2, use_block_pingpong=pingpong, use_async_copy=async_copy,
        matrix_instr_nonkdim=16, optimize_epilogue=False)
    torch.testing.assert_close(c, a @ b, atol=0.02, rtol=0.02)
    assert compiled.metadata.use_async_copy is async_copy
    uses_buffer_lds = async_copy
    assert compiled.metadata.uses_bank_conflict_aware_lds_placement is uses_buffer_lds
    assert ("#ttg.hcu_buffer_lds_shared" in compiled.asm["ttgir"]) is uses_buffer_lds
    if uses_buffer_lds:
        assert "buffer_load_dword" in compiled.asm["amdgcn"]


@triton.jit
def direct_gemm(a, b, c, m, n, k,
                BM: tl.constexpr = 256, BN: tl.constexpr = 256,
                BK: tl.constexpr = 16, REVERSE_A: tl.constexpr = False,
                A_COLUMN_MAJOR: tl.constexpr = False,
                B_COLUMN_MAJOR: tl.constexpr = False,
                BATCHED: tl.constexpr = False,
                AFFINE_COORDS: tl.constexpr = False,
                K_STEP_RANGE: tl.constexpr = False,
                REDUCTION_BOUND: tl.constexpr = 0):
    tl.assume(m > 0)
    tl.assume(n > 0)
    tl.assume(k > 0)
    if BATCHED:
        batch = tl.program_id(1)
        a += batch * m * k
        b += batch * k * n
        c += batch * m * n
    pm = tl.program_id(0) // tl.cdiv(n, BN)
    pn = tl.program_id(0) % tl.cdiv(n, BN)
    rows = pm * BM + tl.arange(0, BM)
    if not AFFINE_COORDS:
        rows %= m
    if REVERSE_A:
        rows = m - 1 - rows
    cols = pn * BN + tl.arange(0, BN)
    if not AFFINE_COORDS:
        cols %= n
    ks = tl.arange(0, BK)
    ap = a + rows[:, None] * (1 if A_COLUMN_MAJOR else k) + ks[None, :] * (m if A_COLUMN_MAJOR else 1)
    bp = b + ks[:, None] * (1 if B_COLUMN_MAJOR else n) + cols[None, :] * (k if B_COLUMN_MAJOR else 1)
    acc = tl.zeros((BM, BN), tl.int32 if a.dtype.element_ty == tl.int8 else tl.float32)
    reduction_bound = REDUCTION_BOUND if REDUCTION_BOUND else k
    if K_STEP_RANGE:
        for _ in range(0, reduction_bound, BK):
            av = tl.load(ap)
            bv = tl.load(bp)
            acc = tl.dot(av, bv, acc, out_dtype=acc.dtype)
            ap += BK * (m if A_COLUMN_MAJOR else 1)
            bp += BK * (1 if B_COLUMN_MAJOR else n)
    else:
        for _ in range(reduction_bound // BK):
            av = tl.load(ap)
            bv = tl.load(bp)
            acc = tl.dot(av, bv, acc, out_dtype=acc.dtype)
            ap += BK * (m if A_COLUMN_MAJOR else 1)
            bp += BK * (1 if B_COLUMN_MAJOR else n)
    out_rows = pm * BM + tl.arange(0, BM)
    out_cols = pn * BN + tl.arange(0, BN)
    tl.store(c + out_rows[:, None] * n + out_cols[None, :], acc,
             (out_rows[:, None] < m) & (out_cols[None, :] < n))


@triton.jit
def wasp_gemm(a, b, c, m: tl.constexpr, n: tl.constexpr, k: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.arange(0, BM)
    cols = tl.arange(0, BN)
    ks = tl.arange(0, BK)
    ap = a + rows[:, None] * k + ks[None, :]
    bp = b + ks[:, None] * n + cols[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in tl.range(0, tl.cdiv(k, BK), warp_specialize=True):
        av = tl.load(ap)
        bv = tl.load(bp)
        acc = tl.dot(av, bv, acc)
        ap += BK
        bp += BK * n
    tl.store(c + rows[:, None] * n + cols[None, :], acc)


def test_shaobo_wasp_async_buffer_lds(monkeypatch):
    """WASP load waves use async BufferLds without a whole-CTA barrier."""
    if not torch.cuda.is_available():
        pytest.skip("HCU device required")
    if "gfx946" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("gfx946 validation")
    monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    m, n, k = 64, 64, 112
    generator = torch.Generator().manual_seed(1946)
    a_host = torch.randn((m, k), generator=generator, dtype=torch.float16)
    b_host = torch.randn((k, n), generator=generator, dtype=torch.float16)
    a, b = a_host.cuda(), b_host.cuda()
    c = torch.empty((m, n), device="cuda", dtype=torch.float16)
    compiled = wasp_gemm[(1,)](
        a, b, c, m, n, k, BM=m, BN=n, BK=16, num_stages=2,
        use_async_copy=True, use_block_pingpong=False,
        wasp_wdra=False, wasp_partition_warps=(4, 4),
        matrix_instr_nonkdim=16, optimize_epilogue=False)
    expected = (a_host.float() @ b_host.float()).half()
    torch.testing.assert_close(c.cpu(), expected, atol=0.02, rtol=0.02)
    assert compiled.metadata.uses_bank_conflict_aware_lds_placement
    assert "#ttg.hcu_buffer_lds_shared" in compiled.asm["ttgir"]
    assert "amdg.buffer_load_to_local" in compiled.asm["ttgir"]
    assert "ttg.barrier local" not in compiled.asm["ttgir"]
    assert "llvm.amdgcn.raw.ptr.buffer.load.async.lds" in compiled.asm["llir"]
    assert re.search(r"buffer_load_\w+.*\blds\b", compiled.asm["amdgcn"])


@pytest.mark.parametrize("wdra,waves", [
    pytest.param(False, (1, 1, 1, 1), id="wasp-1wave"),
    pytest.param(False, (2, 2, 2, 2), id="wasp-2wave"),
    pytest.param(False, (4, 4, 4, 4), id="wasp-4wave"),
    pytest.param(True, (4, 4, 4, 4), id="wdra-4wave"),
])
def test_shaobo_wasp_two_producer_async_buffer_lds(
        monkeypatch, tmp_path, wdra, waves):
    """Two WASP producers issue async BufferLds into pair-private tiles."""
    if not torch.cuda.is_available():
        pytest.skip("HCU device required")
    if "gfx946" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("gfx946 validation")
    monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    m, n, k = 64, 64, 512
    generator = torch.Generator().manual_seed(2946)
    a_host = torch.randn((m, k), generator=generator, dtype=torch.float16)
    b_host = torch.randn((k, n), generator=generator, dtype=torch.float16)
    a, b = a_host.cuda(), b_host.cuda()
    c = torch.empty((m, n), device="cuda", dtype=torch.float16)
    compiled = wasp_gemm[(1,)](
        a, b, c, m, n, k, BM=m, BN=n, BK=16, num_stages=2,
        use_async_copy=True, use_block_pingpong=False,
        wasp_wdra=wdra, wasp_partition_warps=waves,
        matrix_instr_nonkdim=16, optimize_epilogue=False)
    expected = (a_host.float() @ b_host.float()).half()
    torch.testing.assert_close(c.cpu(), expected, atol=0.02, rtol=0.02)
    assert compiled.metadata.uses_bank_conflict_aware_lds_placement
    ttgir = compiled.asm["ttgir"]
    assert "hcu.buffer_lds_producer_config" in ttgir
    assert ttgir.count("ttg.local_alloc") == 4
    assert ttgir.count("amdg.buffer_load_to_local") >= 4
    assert "ttg.barrier local" not in ttgir
    assert "llvm.amdgcn.raw.ptr.buffer.load.async.lds" in compiled.asm["llir"]
    assert re.search(r"buffer_load_\w+.*\blds\b", compiled.asm["amdgcn"])
    for stage in ("ttgir", "llir", "amdgcn"):
        (tmp_path / f"wasp-2p-buffer-lds.{stage}").write_text(
            compiled.asm[stage])


def test_shaobo_wdra_async_buffer_lds(monkeypatch):
    """WDRA 4+8 keeps async BufferLds across consumer tile views."""
    if not torch.cuda.is_available():
        pytest.skip("HCU device required")
    if "gfx946" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("gfx946 validation")
    monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    m, n, k = 64, 64, 112
    generator = torch.Generator().manual_seed(4948)
    a_host = torch.randn((m, k), generator=generator, dtype=torch.float16)
    b_host = torch.randn((k, n), generator=generator, dtype=torch.float16)
    a, b = a_host.cuda(), b_host.cuda()
    c = torch.empty((m, n), device="cuda", dtype=torch.float16)
    compiled = wasp_gemm[(1,)](
        a, b, c, m, n, k, BM=m, BN=n, BK=16, num_stages=2,
        use_async_copy=True, use_block_pingpong=False,
        wasp_wdra=True, wasp_partition_warps=(4, 4, 4),
        wasp_partition_regs=(88, 144, 140),
        matrix_instr_nonkdim=16, optimize_epilogue=False)
    expected = (a_host.float() @ b_host.float()).half()
    torch.testing.assert_close(c.cpu(), expected, atol=0.02, rtol=0.02)
    assert compiled.metadata.uses_bank_conflict_aware_lds_placement
    assert "#ttg.hcu_buffer_lds_shared" in compiled.asm["ttgir"]
    assert "ttg.memdesc_subslice" in compiled.asm["ttgir"]
    assert "amdg.buffer_load_to_local" in compiled.asm["ttgir"]
    assert "ttg.barrier local" not in compiled.asm["ttgir"]
    assert "llvm.amdgcn.raw.ptr.buffer.load.async.lds" in compiled.asm["llir"]
    assert re.search(r"buffer_load_\w+.*\blds\b", compiled.asm["amdgcn"])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("column_b", [False, True])
@pytest.mark.parametrize("bm,bn,bk,waves", [(64, 64, 16, 4),
                                         (128, 64, 32, 4),
                                         (128, 128, 16, 8)])
def test_standalone_buffer_lds_copy(monkeypatch, dtype, column_b, bm, bn, bk, waves):
    if not torch.cuda.is_available():
        pytest.skip("HCU device required")
    if "gfx936" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("gfx936 validation")
    monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    k = bk * 7
    a = torch.randn((bm, k), device="cuda", dtype=dtype)
    b = torch.randn((bn, k) if column_b else (k, bn),
                    device="cuda", dtype=dtype)
    if column_b:
        b = b.T
    c = torch.empty((bm, bn), device="cuda", dtype=dtype)
    compiled = direct_gemm[(1,)](
        a, b, c, bm, bn, k, BM=bm, BN=bn, BK=bk,
        B_COLUMN_MAJOR=column_b, num_warps=waves, num_stages=2,
        use_block_pingpong=False, use_async_copy=True,
        matrix_instr_nonkdim=16, optimize_epilogue=False)
    # Independent reference: the small NMZ FP16 rocBLAS solution can be wrong.
    reference = (a.cpu().float() @ b.cpu().float()).to(c.dtype).to(c.device)
    torch.testing.assert_close(c, reference, atol=0.02, rtol=0.02)
    assert compiled.metadata.uses_bank_conflict_aware_lds_placement
    assert "isTransposed = true" not in compiled.asm["ttgir"]
    assert "hcu.block_pingpong" not in compiled.asm["ttgir"]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("column_b", [False, True])
@pytest.mark.parametrize("bm,bn,bk,waves", [(64, 64, 16, 4),
                                             (128, 128, 32, 8)])
def test_nmz_buffer_lds_copy(monkeypatch, dtype, column_b, bm, bn, bk, waves):
    """MmacLayout changes C, not the BufferLds A/B placement contract."""
    if not torch.cuda.is_available():
        pytest.skip("HCU device required")
    if "gfx938" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("gfx938 validation")
    monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    k = bk * 7
    a = torch.randn((bm, k), device="cuda", dtype=dtype)
    b = torch.randn((bn, k) if column_b else (k, bn),
                    device="cuda", dtype=dtype)
    if column_b:
        b = b.T
    c = torch.empty((bm, bn), device="cuda", dtype=dtype)
    compiled = direct_gemm[(1,)](
        a, b, c, bm, bn, k, BM=bm, BN=bn, BK=bk,
        B_COLUMN_MAJOR=column_b, num_warps=waves, num_stages=2,
        use_block_pingpong=False, use_async_copy=True,
        matrix_instr_nonkdim=16, optimize_epilogue=False)
    # Independent reference: the small NMZ FP16 rocBLAS solution can be wrong.
    reference = (a.cpu().float() @ b.cpu().float()).to(c.dtype).to(c.device)
    torch.testing.assert_close(c, reference, atol=0.02, rtol=0.02)
    assert compiled.metadata.uses_bank_conflict_aware_lds_placement
    assert "#ttg.hcu_buffer_lds_shared" in compiled.asm["ttgir"]
    assert "llvm.amdgcn.raw.ptr.buffer.load.async.lds" in compiled.asm["llir"]
    assert re.search(r"buffer_load_\w+.*\blds\b", compiled.asm["amdgcn"])
    if not column_b:
        assert "ds_read_m32x16_b16" in compiled.asm["amdgcn"]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("column_b", [False, True], ids=["b-nonk-contiguous", "b-k-contiguous"])
def test_shaobo_buffer_lds_copy(monkeypatch, dtype, column_b):
    """Cover gfx946 buffer-to-LDS copies with both weight layouts."""
    if not torch.cuda.is_available():
        pytest.skip("HCU device required")
    if "gfx946" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("gfx946 validation")
    monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    m, n, k = 64, 64, 112
    generator = torch.Generator().manual_seed(946)
    a_host = torch.randn((m, k), generator=generator).to(dtype)
    b_host = torch.randn((n, k) if column_b else (k, n),
                         generator=generator).to(dtype)
    a = a_host.cuda()
    b = b_host.cuda()
    if column_b:
        b_host = b_host.T
        b = b.T
    expected = (a_host.float() @ b_host.float()).to(dtype)
    c = torch.empty((m, n), device="cuda", dtype=dtype)
    compiled = direct_gemm[(1,)](
        a, b, c, m, n, k, BM=m, BN=n, BK=16,
        B_COLUMN_MAJOR=column_b, num_warps=4, num_stages=2,
        use_block_pingpong=False, use_async_copy=True,
        matrix_instr_nonkdim=16, optimize_epilogue=False)
    torch.testing.assert_close(c.cpu(), expected, atol=0.02, rtol=0.02)
    assert compiled.metadata.mmac_layout_force == -1
    assert compiled.metadata.uses_bank_conflict_aware_lds_placement
    assert "mmacLayout = 2" in compiled.asm["ttgir"]
    assert "#ttg.hcu_buffer_lds_shared" in compiled.asm["ttgir"]
    assert "llvm.amdgcn.raw.ptr.buffer.load.async.lds" in compiled.asm["llir"]
    assert re.search(r"buffer_load_\w+.*\blds\b", compiled.asm["amdgcn"])
    if not column_b:
        assert "ds_read_m32x16_b16" in compiled.asm["amdgcn"]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("bm,bn,bk,waves", [
    pytest.param(128, 64, 32, 4, id="128x64x32-w4"),
    pytest.param(128, 128, 32, 8, id="128x128x32-w8"),
])
def test_shaobo_async_copy_matrix_read(monkeypatch, dtype, bm, bn, bk, waves):
    """Exercise gfx946 async BufferLds through its native b16 matrix read."""
    if not torch.cuda.is_available():
        pytest.skip("HCU device required")
    if "gfx946" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("gfx946 validation")
    monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    monkeypatch.setenv("TRITON_HCU_ENABLE_DS_READ_M", "1")
    k = bk * 7
    generator = torch.Generator().manual_seed(946 + bm + bn)
    a_host = torch.randn((bm, k), generator=generator).to(dtype)
    b_host = torch.randn((k, bn), generator=generator).to(dtype)
    expected = (a_host.float() @ b_host.float()).to(dtype)
    a = a_host.cuda()
    b = b_host.cuda()
    c = torch.empty((bm, bn), device="cuda", dtype=dtype)
    compiled = direct_gemm[(1,)](
        a, b, c, bm, bn, k, BM=bm, BN=bn, BK=bk,
        num_warps=waves, num_stages=2, use_block_pingpong=False,
        use_async_copy=True, matrix_instr_nonkdim=16,
        optimize_epilogue=False)
    torch.testing.assert_close(c.cpu(), expected, atol=0.02, rtol=0.02)
    assert compiled.metadata.use_async_copy
    assert compiled.metadata.uses_bank_conflict_aware_lds_placement
    assert "mmacLayout = 2" in compiled.asm["ttgir"]
    assert "#ttg.hcu_buffer_lds_shared" in compiled.asm["ttgir"]
    assert "llvm.amdgcn.raw.ptr.buffer.load.async.lds" in compiled.asm["llir"]
    assert re.search(r"buffer_load_\w+.*\blds\b", compiled.asm["amdgcn"])
    assert "ds_read_m32x16_b16" in compiled.asm["amdgcn"]


@pytest.mark.parametrize("stages,pingpong", [(2, False), (3, False), (4, True)])
def test_64bank_row_bit_swap_pipeline(monkeypatch, stages, pingpong):
    """Nonzero row permutations survive async copies and repeated slot reuse."""
    if not torch.cuda.is_available():
        pytest.skip("requires a 64-bank HCU target")
    target = triton.runtime.driver.active.get_current_target()
    if target.backend != "hip" or target.arch not in ("gfx946", "gfx948"):
        pytest.skip("requires a 64-bank HCU target")
    monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    # Sixteen-byte reads at this geometry select nonzero A/B row swaps.
    m = n = bk = 128
    k = bk * 7
    rng = torch.Generator().manual_seed(946)
    # Small integers are represented exactly by FP8 and their FP32 dot sum.
    a = torch.randint(-2, 3, (m, k), generator=rng).to(torch.float8_e4m3fn)
    b = torch.randint(-2, 3, (n, k), generator=rng).to(torch.float8_e4m3fn)
    expected = a.float() @ b.float().T
    c = torch.full((m, n), float("nan"), device="cuda", dtype=torch.float32)
    compiled = direct_gemm[(1,)](
        a.cuda(), b.cuda().T, c, m, n, k, BM=m, BN=n, BK=bk,
        B_COLUMN_MAJOR=True, AFFINE_COORDS=True,
        num_warps=4, num_stages=stages, kpack=2,
        use_async_copy=True, use_block_pingpong=pingpong,
        matrix_instr_nonkdim=16, optimize_epilogue=False)
    torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=0)
    text = compiled.asm["ttgir"]
    swaps = [int(value) for value in re.findall(r"rowBitSwap = (\d+)", text)]
    assert swaps and any(swaps), "test must select a nonzero rowBitSwap"
    assert compiled.metadata.use_async_copy
    assert "llvm.amdgcn.raw.ptr.buffer.load.async.lds" in compiled.asm["llir"]
    assert ("hcu.block_pingpong.applied" in text) is pingpong
    if not pingpong:
        assert re.search(rf"local_alloc : \(\) -> !ttg.memdesc<{stages - 1}x128x128x", text)


@pytest.mark.parametrize("size,num_warps", [(64, 1), (16, 4)])
@pytest.mark.parametrize("other", [0, 3])
@pytest.mark.parametrize("valid", ["none", "half", "all"])
def test_buffer_lds_masked_other(tmp_path, size, num_warps, other, valid):
    """Explicit other must fill masked lanes without clobbering adjacent LDS."""
    if not torch.cuda.is_available():
        pytest.skip("HCU device required")
    target = triton.runtime.driver.active.get_current_target()
    if target.backend != "hip" or target.arch not in ("gfx936", "gfx938", "gfx946", "gfx948"):
        pytest.skip("HCU BufferLds required")
    cutoff = {"none": 0, "half": size // 2, "all": size}[valid]
    other_literal = "0.000000e+00" if other == 0 else "3.000000e+00"
    # Start at TTGIR: frontend folding of a zero other can bypass this path.
    source = f"""
#blocked = #ttg.blocked<{{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [{num_warps}], order = [0]}}>
#shared = #ttg.swizzled_shared<{{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-warps" = {num_warps} : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:{target.arch}"}} {{
  tt.func public @masked_other(%src: !tt.ptr<f32> {{tt.divisibility = 16 : i32}}, %out: !tt.ptr<f32> {{tt.divisibility = 16 : i32}}) {{
    %i = tt.make_range {{start = 0 : i32, end = {size} : i32}} : tensor<{size}xi32, #blocked>
    %j = tt.make_range {{start = 0 : i32, end = 64 : i32}} : tensor<64xi32, #blocked>
    %limit = arith.constant dense<{cutoff}> : tensor<{size}xi32, #blocked>
    %mask = arith.cmpi slt, %i, %limit : tensor<{size}xi32, #blocked>
    %poison = arith.constant dense<-7.000000e+00> : tensor<64xf32, #blocked>
    %other = arith.constant dense<{other_literal}> : tensor<{size}xf32, #blocked>
    %lds = ttg.local_alloc %poison : (tensor<64xf32, #blocked>) -> !ttg.memdesc<64xf32, #shared, #smem, mutable>
    %view = ttg.memdesc_subslice %lds[0] : !ttg.memdesc<64xf32, #shared, #smem, mutable> -> !ttg.memdesc<{size}xf32, #shared, #smem, mutable, 64>
    ttg.barrier local
    %token = amdg.buffer_load_to_local %src[%i] mask=%mask other=%other into %view : !tt.ptr<f32>[tensor<{size}xi32, #blocked>] tensor<{size}xf32, #blocked> -> <{size}xf32, #shared, #smem, mutable, 64>
    %commit = ttg.async_commit_group tokens %token
    %wait = ttg.async_wait %commit {{num = 0 : i32}}
    ttg.barrier local
    %v = ttg.local_load %lds token %wait : !ttg.memdesc<64xf32, #shared, #smem, mutable> -> tensor<64xf32, #blocked>
    %base = tt.splat %out : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #blocked>
    %ptrs = tt.addptr %base, %j : tensor<64x!tt.ptr<f32>, #blocked>, tensor<64xi32, #blocked>
    tt.store %ptrs, %v : tensor<64x!tt.ptr<f32>, #blocked>
    tt.return
  }}
}}
"""
    path = tmp_path / "masked_other.ttgir"
    path.write_text(source)
    kernel = triton.compile(str(path), options={"num_warps": num_warps, "num_stages": 1})
    if cutoff:
        assert "llvm.amdgcn.raw.ptr.buffer.load.async.lds" in kernel.asm["llir"]
    src = torch.arange(1, 65, dtype=torch.float32, device="cuda")
    out = torch.empty_like(src)
    expected = torch.full((64,), -7.0)
    expected[:cutoff] = torch.arange(1, cutoff + 1, dtype=torch.float32)
    expected[cutoff:size] = other
    for _ in range(3):
        out.fill_(-99)
        kernel[(1, 1, 1)](src, out)
        torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)
