"""CPU references for direct cross-warp reduction; IR contracts live in lit."""
import re

import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def propagate_max(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def reduce_tile(X, Y, M: tl.constexpr, N: tl.constexpr, AXIS: tl.constexpr,
                OP: tl.constexpr):
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    x = tl.load(X + m[:, None] * N + n[None, :])
    if OP == 'sum':
        y = tl.sum(x, AXIS)
    elif OP == 'max':
        y = tl.max(x, AXIS)
    elif OP == 'max_nan':
        y = tl.reduce(x, AXIS, propagate_max)
    else:
        y = tl.argmax(x, AXIS)
    i = tl.arange(0, N if AXIS == 0 else M)
    tl.store(Y + i, y)


@pytest.mark.parametrize('m,n,axis,warps', [
    (1, 2048, 1, 8), (128, 32, 0, 4),
])
@pytest.mark.parametrize('op', ['sum', 'max', 'max_nan', 'argmax'])
def test_reduce_cpu_reference(m, n, axis, warps, op):
    if not torch.cuda.is_available():
        pytest.skip('requires a GPU or PMD')
    torch.manual_seed(946 + m + n)
    x = torch.randn(m, n)
    if op == 'argmax':
        # Two equal maxima: preserve the first-index tie policy.
        if axis == 1:
            x[:, 2] = 100.
            x[:, 5] = 100.
        else:
            x[2, :] = 100.
            x[5, :] = 100.
    elif op in ('max', 'max_nan'):
        x.reshape(-1)[0] = float('nan')
        if axis == 1:
            x[0, :] = float('nan')
        else:
            x[:, 0] = float('nan')
    reference = torch.where(x.isnan(), -float('inf'), x) if op == 'max' else x
    expected = dict(sum=torch.sum, max=torch.amax, max_nan=torch.amax, argmax=torch.argmax)[op](reference, dim=axis)
    if op == 'max':
        expected = torch.where(x.isnan().all(dim=axis), float('nan'), expected)
    output = torch.empty(expected.shape, dtype=torch.int32 if op == 'argmax' else torch.float32, device='cuda')
    reduce_tile[(1,)](x.cuda(), output, m, n, axis, op, num_warps=warps)
    actual = output.cpu()
    if op == 'sum':
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=5e-5)
    else:
        torch.testing.assert_close(actual, expected.to(actual.dtype), rtol=0, atol=0, equal_nan=True)


@triton.jit
def repeated_reduce(X, Y):
    n = tl.arange(0, 1024)
    acc = tl.full((1,), 0., tl.float32)
    for i in range(16):
        x = tl.load(X + i * 1024 + n[None, :])
        acc += tl.sum(x, 1)
    tl.store(Y, tl.sum(acc, 0))


def test_reused_scratch_across_loop_iterations():
    if not torch.cuda.is_available():
        pytest.skip('requires a GPU or PMD')
    torch.manual_seed(946)
    x = torch.randn(16, 1024)
    output = torch.empty((), device='cuda')
    repeated_reduce[(1,)](x.cuda(), output, num_warps=4, num_stages=1)
    torch.testing.assert_close(output.cpu(), x.sum(), rtol=1e-5, atol=1e-4)


def test_boolean_cross_warp_partial_storage():
    if not torch.cuda.is_available():
        pytest.skip('requires a GPU or PMD')
    # One row spans all eight warps. Only a later warp owns the true value;
    # a packed i1 vector load must not confuse byte-spaced scratch partials.
    x = torch.zeros(1, 2048, dtype=torch.bool)
    x[0, 1900] = True
    output = torch.empty((1,), device='cuda', dtype=torch.bool)
    kernel = reduce_tile[(1,)](x.cuda(), output, 1, 2048, 1, 'max', num_warps=8)
    assert output.cpu().item()
    assert not re.search(r'load <(?:2|4|8) x i1>', kernel.asm['llir'])


@triton.jit
def moments_combine(s1, q1, n1, s2, q2, n2):
    return s1 + s2, q1 + q2, n1 + n2


@triton.jit
def tuple_reduce(X, S, Q, C, M: tl.constexpr, N: tl.constexpr,
                 AXIS: tl.constexpr, ITERATIONS: tl.constexpr):
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    out = tl.arange(0, N if AXIS == 0 else M)
    for iteration in range(ITERATIONS):
        x = tl.load(X + iteration * M * N + m[:, None] * N + n[None, :])
        s, q, c = tl.reduce((x.to(tl.float64), x * x,
                             tl.full((M, N), 1, tl.int32)), AXIS, moments_combine)
        offset = iteration * (N if AXIS == 0 else M) + out
        tl.store(S + offset, s)
        tl.store(Q + offset, q)
        tl.store(C + offset, c)


@pytest.mark.parametrize('m,n,axis,warps,iterations', [
    (128, 32, 0, 4, 1), (1, 1024, 1, 4, 2),
])
def test_mixed_width_tuple(m, n, axis, warps, iterations):
    if not torch.cuda.is_available():
        pytest.skip('requires a GPU or PMD')
    torch.manual_seed(946)
    x = torch.randn(iterations, m, n)
    shape = (iterations, n if axis == 0 else m)
    s = torch.empty(shape, dtype=torch.float64, device='cuda')
    q = torch.empty(shape, device='cuda')
    c = torch.empty(shape, dtype=torch.int32, device='cuda')
    tuple_reduce[(1,)](x.cuda(), s, q, c, m, n, axis, iterations, num_warps=warps, num_stages=1)
    torch.testing.assert_close(s.cpu(), x.double().sum(axis + 1), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(q.cpu(), x.square().sum(axis + 1), rtol=1e-5, atol=1e-5)
    assert torch.all(c.cpu() == (m if axis == 0 else n))


@triton.jit
def scalar_extrema(X, V, I, MINIMUM: tl.constexpr):
    x = tl.load(X + tl.arange(0, 2048))
    if MINIMUM:
        v, i = tl.min(x, 0, return_indices=True)
    else:
        v, i = tl.max(x, 0, return_indices=True)
    tl.store(V, v)
    tl.store(I, i)


@pytest.mark.parametrize('minimum', [False, True])
def test_scalar_extrema_tie_break(minimum):
    if not torch.cuda.is_available():
        pytest.skip('requires a GPU or PMD')
    x = torch.zeros(2048)
    x[17] = x[1900] = -100 if minimum else 100
    v = torch.empty((), device='cuda')
    i = torch.empty((), device='cuda', dtype=torch.int32)
    scalar_extrema[(1,)](x.cuda(), v, i, minimum, num_warps=8)
    assert v.item() == (-100 if minimum else 100)
    assert i.item() == 17


@triton.jit
def nanmax_combine(v1, i1, v2, i2):
    # Explicit total ordering: NaNs win, and ties choose the first index.
    nan1 = v1 != v1
    nan2 = v2 != v2
    choose1 = ((nan1 & ~nan2) | (~nan1 & ~nan2 & (v1 > v2)) |
               (((nan1 & nan2) | (v1 == v2)) & (i1 < i2)))
    return tl.where(choose1, v1, v2), tl.where(choose1, i1, i2)


@triton.jit
def scalar_nanmax(X, V, I):
    indices = tl.arange(0, 1024)
    x = tl.load(X + indices)
    v, i = tl.reduce((x, indices), 0, nanmax_combine)
    tl.store(V, v)
    tl.store(I, i)


def test_coupled_nan_and_index():
    if not torch.cuda.is_available():
        pytest.skip('requires a GPU or PMD')
    x = torch.zeros(1024)
    x[70] = x[900] = float('nan')
    v = torch.empty((), device='cuda')
    i = torch.empty((), device='cuda', dtype=torch.int32)
    scalar_nanmax[(1,)](x.cuda(), v, i, num_warps=4)
    assert torch.isnan(v.cpu())
    assert i.item() == 70
