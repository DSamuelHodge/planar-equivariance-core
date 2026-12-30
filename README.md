<p align="center">
  <img src="https://iili.io/pxpM4AK7.jpg" alt="planar-equivariance-core banner" width="100%" border="0" />
</p>

# planar-equivariance-core

A matrix-free equivariant tensor engine based on Pearce-Crump's diagrammatic factorization (sigma_in -> planar_mult -> sigma_out).

[![Open In Colab — Core Engine](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DSamuelHodge/planar-equivariance-core/blob/main/notebooks/demo_planarmult.ipynb) **Core Engine Demo** &nbsp;|&nbsp; [![Open In Colab — Higher-Order Learning](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DSamuelHodge/planar-equivariance-core/blob/main/notebooks/demo_higher_order_learning.ipynb) **Higher-Order Learning Demo ($S_n$ + $O(3)/SO(3)$)**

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

- **Arbitrary-`n` Rank-2 & Rank-4 Triton fast paths:** `2→2`, `4→2`, `2→4`, and `4→4` fused Triton kernels scale to arbitrary `n` (`n = 3..12+`, using zero-table `(G, 4)` stride indexing above `n = 8` and arithmetic `trace4`/`cup4` adjoints).
- **Arbitrary-`n` `SO(n)` Levi-Civita:** Factorized Hodge Star (`Alt_{f_t} ∘ Scatter_{C(n,f_t)} ∘ Sign ∘ Gather_{C(n,f_b)} ∘ Alt_{f_b}`) removes the `n ≤ 7` factorial ceiling (e.g., `SO(8) 4→4`, `SO(9) 5→4`, `SO(10) 5→5`).
- **Compact symmetric activations:** `PackedSymmetricPlanarLinear`, `pack_symmetric`/`unpack_symmetric`, and `packed_voigt_psd_square` operate directly in orthonormal packed coordinates (`21` floats vs. `81` for 3D Voigt; `9` vs. `81` for 3D `STF_4`; `294` vs. `4096` for 8D `STF_4`) with zero ambient `n^k` runtime allocations.

## Licensing (Open Community Edition & Commercial License)

`planar-equivariance-core` is **dual-licensed** (`AGPL-3.0-only OR Commercial`):

- **Community Edition (`AGPL-3.0-only`):** Free and open source for academic research, personal projects, and AGPL-compatible open-source software. See [`LICENSE`](LICENSE).
- **Commercial Edition:** Required for closed-source, proprietary, or commercial products and network services that cannot comply with AGPL-3.0 copyleft obligations. See [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md).
