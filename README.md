# planar-equivariance-core

A matrix-free equivariant tensor engine based on Pearce-Crump's diagrammatic factorization (sigma_in -> planar_mult -> sigma_out).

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

## Scaling Note

- Rank-2 (`2→2`) Brauer layers scale to arbitrary `n`.
- Rank-4 (`4→4`) fused fast paths (`full_perm_gather` and `trace4`/`cup4`) cover `n⁴ ≤ 4096` (`n = 3..8`) and fall back cleanly above `n = 8`.

## Licensing (Open Community Edition & Commercial License)

`planar-equivariance-core` is **dual-licensed** (`AGPL-3.0-only OR Commercial`):

- **Community Edition (`AGPL-3.0-only`):** Free and open source for academic research, personal projects, and AGPL-compatible open-source software. See [`LICENSE`](LICENSE).
- **Commercial Edition:** Required for closed-source, proprietary, or commercial products and network services that cannot comply with AGPL-3.0 copyleft obligations. See [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md).
