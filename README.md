<p align="center">
  <img src="https://iili.io/pxpM4AK7.jpg" alt="planar-equivariance-core banner" width="100%" border="0" />
</p>

# planar-equivariance-core

A matrix-free equivariant tensor engine based on Pearce-Crump's diagrammatic factorization (sigma_in -> planar_mult -> sigma_out).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DSamuelHodge/planar-equivariance-core/blob/main/notebooks/demo_planarmult.ipynb)

## Abstract

Group-equivariant neural networks face two structural bottlenecks. General-group constraint solvers (e.g., `EMLP`) materialize dense weight-space intertwiner projectors of size $n^{k+l} \times n^{k+l}$, hitting an $O(n^{2(k+l)})$ memory wall (in `float32`, rank $4 \to 4$ requires $16.0\,\text{GB}$ at $n=4$, $10.5\,\text{TB}$ at $n=6$, and $1.05\,\text{PB}$ at $n=8$). Conversely, spherical-harmonic pipelines (e.g., `e3nn`) avoid dense projectors via Clebsch–Gordan products, but remain specialized to $O(3)/SE(3)$, incur heavy transform overhead on high-order Cartesian tensors, and do not extend naturally to symplectic $Sp(n)$ or permutation ($S_n$) symmetries.

`planar-equivariance-core` resolves both bottlenecks with a single abstraction: *planar category morphisms executed matrix-free*. Every intertwiner basis diagram mapping $(\mathbb{R}^n)^{\otimes k} \to (\mathbb{R}^n)^{\otimes l}$ is factorized as $\pi = \sigma_{\mathrm{out}} \circ \mathrm{planar\_core} \circ \sigma_{\mathrm{in}}$ and evaluated directly on $(B, C, n, \dots, n)$ tensors without ever materializing dense matrices. Finite- $n$ syzygy pruning, Brauer-quotient conditioning, rank-batched Double-CSE, and pool-before-planar readouts eliminate redundant work, while fused Triton kernels (`torch.compile`-safe via `torch.library.custom_op`) accelerate GPU execution across `float32`, `float16`, and `bfloat16`. 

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
    in_order=2,
    out_order=2,
    in_channels=16,
    out_channels=16,
)
x = torch.randn(8, 16, 3, 3)
y = layer(x)  # (8, 16, 3, 3), strictly O(3)-equivariant
```

## Scaling Note

- Rank-2 (`2→2`) Brauer layers scale to arbitrary `n`.
- Rank-4 (`4→4`) fused fast paths (`full_perm_gather` and `trace4`/`cup4`) cover `n⁴ ≤ 4096` (`n = 3..8`) and fall back cleanly above `n = 8`.

## Licensing (Open Community Edition & Commercial License)

`planar-equivariance-core` is **dual-licensed** (`AGPL-3.0-only OR Commercial`):

- **Community Edition (`AGPL-3.0-only`):** Free and open source for academic research, personal projects, and AGPL-compatible open-source software. See [`LICENSE`](LICENSE).
- **Commercial Edition:** Required for closed-source, proprietary, or commercial products and network services that cannot comply with AGPL-3.0 copyleft obligations. See [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md).
