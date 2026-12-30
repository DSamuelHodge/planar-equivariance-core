# planar-equivariance-core

Matrix-free equivariant tensor engine for `O(n)`, `SO(n)`, `Sp(n)`, and `S_n` in PyTorch, powered by Pearce–Crump diagrammatic factorization and fused Triton GPU kernels.

## Highlights

- **Zero domain bloat:** Pure equivariant tensor algebra (`diagrams`, `ops`, `layers`, `geometry`, `export`) with only `torch` and `numpy` as required dependencies.
- **Fused Triton GPU engine (`triton_kernels.py`):**
  - Zero-intermediate `full_perm_gather` (`O(3) 4→4`: **3.5× faster, 21× less VRAM** on Tesla T4; split-B parallel backward).
  - Direct-launch coalesced `Trace_4` / `Cup_4` exact adjoints (**21×** / **86×** vs. serial-`n⁴` at `n=8`).
  - Fused `SO(3) 2→1` (`cross_2_1`) and general-`n` `O(n) 2→2` (`brauer_2_2`) with exact autograd.
  - `torch.compile(fullgraph=True)`-safe via `torch.library.custom_op` + `.register_fake` + `.register_autograd`.
  - Mixed-precision support (`float32`, `float16`, `bfloat16`) with `fp32` accumulation and opt-in `allow_tf32`.
- **Optional legacy `nvcc` backend (`cuda_kernels.py`):** Retained as a `[LEGACY / OPTIONAL]` `no_grad` fast path for hardcoded `n=3` `float32` inference.

## Scaling Note

- Rank-2 (`2→2`) Brauer layers scale to arbitrary `n`.
- Rank-4 (`4→4`) fused fast paths (`full_perm_gather` and `trace4`/`cup4`) cover `n⁴ ≤ 4096` (`n = 3..8`) and fall back cleanly above `n = 8`.

## Quickstart

```bash
pip install -e ".[dev]"
pytest
```

```python
import torch
from planar_eq import MatrixFreePlanarLinear

layer = MatrixFreePlanarLinear(
    group="O(n)",
    dim_n=3,
    rank_in=2,
    rank_out=2,
    in_channels=16,
    out_channels=16,
)
x = torch.randn(8, 16, 3, 3)
y = layer(x)  # (8, 16, 3, 3), strictly O(3)-equivariant
```

## Licensing (Open Community Edition & Commercial License)

`planar-equivariance-core` is **dual-licensed** (`AGPL-3.0-only OR Commercial`):

- **Community Edition (`AGPL-3.0-only`):** Free and open source for academic research, personal projects, and AGPL-compatible open-source software. See [`LICENSE`](LICENSE).
- **Commercial Edition:** Required for closed-source, proprietary, or commercial products and network services that cannot comply with AGPL-3.0 copyleft obligations. See [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md).
