"""CPU references for chained attention; warp/panel IR contracts live in lit."""
import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def decode_attention(Q, K, V, Indices, O, TOKENS, HEADS: tl.constexpr):
    m = tl.arange(0, 16)
    d = tl.arange(0, 256)
    n = tl.arange(0, 64)
    q = tl.load(Q + m[:, None] * 256 + d[None, :],
                mask=m[:, None] < HEADS, other=0)
    q = (q * (256**-.5) * 1.4426950408).to(q.dtype)
    maximum = tl.full((16,), -float('inf'), tl.float32)
    denominator = tl.zeros((16,), tl.float32)
    acc = tl.zeros((16, 256), tl.float32)
    for start in range(0, TOKENS, 64):
        token = tl.load(Indices + start + n, start + n < TOKENS, other=-1)
        k = tl.load(K + token[None, :] * 256 + d[:, None], token[None, :] >= 0, other=0)
        v = tl.load(V + token[:, None] * 256 + d[None, :], token[:, None] >= 0, other=0)
        score = tl.where(token[None, :] >= 0, tl.dot(q, k), -float('inf'))
        new_maximum = tl.maximum(maximum, tl.max(score, 1))
        alpha = tl.exp2(maximum - new_maximum)
        p = tl.exp2(score - new_maximum[:, None])
        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
        denominator = denominator * alpha + tl.sum(p, 1)
        maximum = new_maximum
    tl.store(O + m[:, None] * 256 + d[None, :],
             acc / denominator[:, None], m[:, None] < HEADS)


@pytest.mark.parametrize('heads', [3, 6])
def test_decode_full_lds_cpu_reference(heads):
    if not torch.cuda.is_available():
        pytest.skip('requires an HCU GPU or PMD')
    torch.manual_seed(2031)
    q = torch.randn(heads, 256).bfloat16()
    k = torch.randn(131, 256).bfloat16()
    v = torch.randn(131, 256).bfloat16()
    indices = torch.randperm(131, dtype=torch.int32)
    expected = ((q.float() @ k[indices].float().T) / 16).softmax(-1) @ v[indices].float()
    output = torch.empty_like(q, device='cuda')
    compiled = decode_attention[(1,)](
        q.cuda(), k.cuda(), v.cuda(), indices.cuda(), output, 131, heads,
        num_warps=2, num_stages=2)
    assert compiled.metadata.shared <= triton.runtime.driver.active.utils.get_device_properties(0)['max_shared_mem']
    torch.testing.assert_close(output.cpu().float(), expected, rtol=.01, atol=.004)


@triton.jit
def loop_attention(Q, K, V, O, SPECIALIZE: tl.constexpr):
    m = tl.arange(0, 16)
    k = tl.arange(0, 64)
    n = tl.arange(0, 128)
    out = tl.zeros((16, 128), tl.float32)
    for i in tl.range(0, 2, warp_specialize=SPECIALIZE):
        q = tl.load(Q + i * 1024 + m[:, None] * 64 + k[None, :])
        key = tl.load(K + i * 4096 + k[:, None] * 64 + k[None, :])
        v = tl.load(V + i * 8192 + k[:, None] * 128 + n[None, :])
        score = tl.dot(q, key)
        p = tl.exp(score - tl.max(score, 1)[:, None])
        p = p / tl.sum(p, 1)[:, None]
        out += tl.dot(p.to(q.dtype), v)
    tl.store(O + m[:, None] * 128 + n[None, :], out)


@triton.jit
def prefill_attention(Q, K, V, O, TILES, K_SCALE, V_SCALE):
    m = tl.arange(0, 64)
    d = tl.arange(0, 128)
    n = tl.arange(0, 64)
    q = tl.load(Q + m[:, None] * 128 + d[None, :])
    maximum = tl.full((64,), -float('inf'), tl.float32)
    denominator = tl.zeros((64,), tl.float32)
    acc = tl.zeros((64, 128), tl.float32)
    for tile in range(TILES):
        # FP8 conversion rejects explicit panel-major staging. Pipelining
        # still materializes local_load, whose own legality check permits ds_read_m.
        k = (tl.load(K + (tile * 64 + n[None, :]) * 128 + d[:, None]).to(tl.float32) * K_SCALE).to(q.dtype)
        v = (tl.load(V + (tile * 64 + n[:, None]) * 128 + d[None, :]).to(tl.float32) * V_SCALE).to(q.dtype)
        score = tl.dot(q, k)
        new_maximum = tl.maximum(maximum, tl.max(score, 1))
        p = tl.exp(score - new_maximum[:, None])
        alpha = tl.exp(maximum - new_maximum)
        denominator = denominator * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v)
        maximum = new_maximum
    tl.store(O + m[:, None] * 128 + d[None, :], acc / denominator[:, None])


@pytest.mark.parametrize('specialize', [False, True])
def test_loop_cpu_reference(specialize):
    if not torch.cuda.is_available():
        pytest.skip('requires an HCU GPU or PMD')
    target = triton.runtime.driver.active.get_current_target()
    if specialize and target.arch not in ('gfx946', 'gfx948'):
        pytest.skip('WASP requires gfx946 or gfx948')
    torch.manual_seed(946)
    q = (torch.randn(2, 16, 64) * .1).bfloat16()
    k = (torch.randn(2, 64, 64) * .1).bfloat16()
    v = torch.randn(2, 64, 128).bfloat16()
    expected = torch.zeros(16, 128)
    for i in range(2):
        p = torch.softmax(q[i].float() @ k[i].float(), 1).bfloat16().float()
        expected += p @ v[i].float()
    inputs = [x.cuda() for x in (q, k, v)]
    output = torch.empty((16, 128), device='cuda')
    compiled = loop_attention[(1,)](
        *inputs, output, specialize, num_warps=4, num_stages=2,
        wasp_wdra=False, wasp_partition_warps=(4, 4))
    assert compiled.metadata.wasp_enabled == specialize
    torch.testing.assert_close(output.cpu(), expected, rtol=.02, atol=.003)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_prefill_cpu_reference(dtype):
    if not torch.cuda.is_available():
        pytest.skip('requires a GPU or PMD')
    torch.manual_seed(2030)
    q = (torch.randn(64, 128) * .2).to(dtype)
    k = (torch.randn(128, 128) * .3).to(torch.float8_e4m3fn)
    v = (torch.randn(128, 128) * .3).to(torch.float8_e4m3fn)
    scores = q.float() @ (k.float() * .7).to(dtype).float().T
    expected = scores.softmax(-1).to(dtype).float() @ (v.float() * 1.3).to(dtype).float()
    output = torch.empty((64, 128), device='cuda')
    prefill_attention[(1,)](q.cuda(), k.cuda(), v.cuda(), output, 2, .7, 1.3, num_warps=4, num_stages=2)
    torch.testing.assert_close(output.cpu(), expected, rtol=.02, atol=.003)
