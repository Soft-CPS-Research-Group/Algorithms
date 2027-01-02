"""Optional CUDA evaluation of the fixed MADDPG and MATD3 actor MLPs."""

from subprocess import CalledProcessError

import torch
import triton
import triton.language as tl
from torch import nn
from triton.errors import TritonError


@triton.jit
def _linear(X, Weight, Bias, Out, N: tl.constexpr, M: tl.constexpr, RELU: tl.constexpr):
    # One warp computes four output neurons. Preserve the eight independent
    # FP32 accumulators of the single-threaded AVX2 matrix-vector product.
    site = tl.program_id(0)
    row = tl.program_id(1) * 4 + tl.arange(0, 4)
    lane = tl.arange(0, 8)
    weights = Weight + (site * M + row[:, None]) * N
    inputs = X + site * N
    acc = tl.zeros((4, 8), tl.float32)
    for block in range(0, N // 64):
        for offset in tl.static_range(0, 64, 8):
            col = block * 64 + offset + lane
            x = tl.load(inputs + col)
            w = tl.load(weights + col[None, :], row[:, None] < M, 0.0)
            acc = tl.fma(w, tl.broadcast_to(x[None, :], (4, 8)), acc)
    for offset in tl.static_range((N // 64) * 64, N, 8):
        col = offset + lane
        x = tl.load(inputs + col, col < N, 0.0)
        w = tl.load(weights + col[None, :], (row[:, None] < M) & (col[None, :] < N), 0.0)
        acc = tl.fma(w, tl.broadcast_to(x[None, :], (4, 8)), acc)

    # The reference adds neighbouring lanes, then the two 128-bit halves,
    # then the last two partial sums. A parallel sum can round differently.
    even, odd = tl.split(tl.reshape(acc, (4, 4, 2)))
    lo, hi = tl.split(tl.trans(tl.reshape(even + odd, (4, 2, 2)), 0, 2, 1))
    left, right = tl.split(lo + hi)
    y = (left + right) + tl.load(Bias + site * M + row, row < M, 0.0)
    if RELU:
        y = tl.where(y < 0, 0.0, y)
    tl.store(Out + site * M + row, y, row < M)


def _forward(rows, layers, *, verify=None):
    x = rows.to(layers[0][0].device)
    for i, (weights, bias) in enumerate(layers):
        sites, width, inputs = weights.shape
        if x.shape != (sites, inputs):
            raise RuntimeError("Actor inputs do not match the fixed inventory")
        out = x.new_empty((sites, width))
        relu = i < len(layers) - 1
        try:
            _linear[sites, triton.cdiv(width, 4)](
                x, weights, bias, out, inputs, width, relu, num_warps=1
            )
        except (TritonError, CalledProcessError) as error:
            raise RuntimeError(f"Cannot build the actor kernel: {error}") from error
        if verify is not None:
            rows = torch.stack([actor[2 * i](row) for actor, row in zip(verify, rows, strict=True)])
            if relu:
                rows = rows.relu()
            if not torch.equal(rows.view(torch.int32), out.cpu().view(torch.int32)):
                raise RuntimeError(f"CUDA actor layer {i} differs from CPU")
        x = out
    return x.cpu()


class MatchedActors:
    """Cache only the inference copy. The CPU parameters remain authoritative."""

    def __init__(self):
        if not (
            torch.cuda.is_available()
            and torch.backends.mkl.is_available()
            and torch.backends.cpu.get_cpu_capability() == "AVX2"
        ):
            raise RuntimeError("Actor acceleration requires CUDA and AVX2 with MKL")
        self._sources = ()
        self._layers = ()

    def __call__(self, actors, rows):
        if torch.get_num_threads() != 1 or not rows.is_contiguous():
            raise RuntimeError("Expected one CPU thread and contiguous actor inputs")
        params = tuple(actors.parameters())
        if len(params) != len(self._sources) or any(
            p is not previous or p._version != version
            for p, (previous, version) in zip(params, self._sources, strict=True)
        ):
            self._prepare(actors, rows, params)
        with torch.cuda.device(self._layers[0][0].device):
            return _forward(rows, self._layers)

    def _prepare(self, actors, rows, params):
        expected = (nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear)
        if not all(
            type(actor) is nn.Sequential and tuple(map(type, actor)) == expected for actor in actors
        ) or not all(p.device.type == "cpu" and p.dtype == torch.float32 for p in params):
            raise RuntimeError("Expected the standard FP32 comparator actors")
        layers = []
        for i in (0, 2, 4):
            weights = torch.stack([actor[i].weight for actor in actors])
            bias = torch.stack([actor[i].bias for actor in actors])
            layers.append((weights.cuda(), bias.cuda()))

        # Check the backend's reduction order on nontrivial inputs even when
        # the episode starts with zero readings. Keep the policy RNG untouched.
        probe = torch.randn(
            rows.shape,
            dtype=rows.dtype,
            device=rows.device,
            generator=torch.Generator().manual_seed(22),
        )
        _forward(probe, layers, verify=actors)
        _forward(rows, layers, verify=actors)
        self._layers = layers
        self._sources = tuple((p, p._version) for p in params)
