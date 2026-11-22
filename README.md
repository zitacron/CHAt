# CHAt v0.1.0

CHAt-MaxBnd is a research implementation of block-routed attention for
single-token language-model decode. It ranks visible 16-token blocks by
comparing the query against each block's key minima and maxima, then sums the
scores across query heads. Every head attends to the same selected blocks.
The first block and two latest blocks count toward the budget.

This release includes a PyTorch reference, a Triton kernel that reads selected
key/value blocks directly from the cache, and reproducible synthetic decode
experiments. It stores the full KV cache. Routing still scores the visible
blocks, so this release does not claim constant-time decode, lower cache
capacity, or faster end-to-end inference. It does not implement sparse prefill
or a model integration.

## Install and test

Python 3.10+ and PyTorch 2.5+ are required. Install a PyTorch build suited to
your hardware. The optional CUDA path was tested on an RTX 5070 Ti with
PyTorch 2.9.1+cu128 and Triton 3.5.1.

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python -m experiments.decode --length 1024 --budget 16
python -m experiments.decode --length 1024 --budget 64
```

For the CUDA path:

```sh
python -m pip install -e '.[cuda]'
python -m unittest discover -s tests -v
python -m experiments.decode --backend triton --length 1024 --budget 16
```

## API

```python
import torch
from chat_attention import block_extrema, decode

q = torch.randn(1, 8, 64)         # batch, query heads, width
k = torch.randn(1, 2, 1024, 64)   # batch, KV heads, cache slots, width
v = torch.randn_like(k)
length = 1000                     # includes the current token
extrema = block_extrema(k, length)
output, blocks = decode(q, k, v, length=length, budget=16, extrema=extrema)
```

When supplying cached extrema, update them to include the current token.
Batches use the same visible length and block budget. CUDA accepts matching
FP16/BF16 tensors and head widths of 16, 32, 64, 128 or 256. The PyTorch
reference is also available on CPU.

## Interpreting the experiment

Same-route error checks the kernel against the PyTorch result on identical
blocks. Dense cosine measures the approximation from dropping blocks and
has no language-model quality interpretation. The full-budget test compares
against causal grouped-query SDPA with the same visible cache. The synthetic
timing includes the routing and attention calls and excludes extrema
construction. It uses host timing and synchronization, so it is not a
serving benchmark.

At 16 of 64 blocks on the RTX 5070 Ti, the release smoke test gave a
same-route maximum absolute error of 0.0001221 and cosine 0.486 against
dense SDPA on seeded random inputs. Routed latency did not beat dense SDPA
in that run. All three unit tests passed, including the CUDA parity check.
