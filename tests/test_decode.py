import unittest

import torch
import torch.nn.functional as F

from chat_attention import block_extrema, decode


class DecodeTests(unittest.TestCase):
    def tensors(self, device, dtype):
        rng = torch.Generator(device=device).manual_seed(17)
        q = torch.randn(2, 4, 64, generator=rng, device=device, dtype=dtype)
        k = torch.randn(2, 2, 271, 64, generator=rng, device=device, dtype=dtype)
        v = torch.randn(k.shape, generator=rng, device=device, dtype=dtype)
        return q, k, v

    def test_dense_budget_matches_causal_grouped_attention(self):
        q, k, v = self.tensors("cpu", torch.float32)
        length = 233
        actual, routes = decode(q, k, v, length=length, budget=32)
        expected = F.scaled_dot_product_attention(
            q[:, :, None], k[:, :, :length], v[:, :, :length], enable_gqa=True
        ).squeeze(2)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        self.assertEqual(routes.shape, (2, 15))

    def test_fixed_budget_forced_blocks_and_padding(self):
        q, k, v = self.tensors("cpu", torch.float32)
        length = 233
        extrema = block_extrema(k, length)
        output, routes = decode(q, k, v, length=length, budget=5, extrema=extrema)
        self.assertEqual(routes[:, :3].tolist(), [[0, 14, 13], [0, 14, 13]])
        self.assertTrue(all(len(set(row)) == 5 and max(row) < 15 for row in routes.tolist()))
        k[:, :, length:] = 1e6
        v[:, :, length:] = 1e6
        torch.testing.assert_close(decode(q, k, v, length=length, budget=5)[0], output)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_matches_selected_route_reference(self):
        q, k, v = self.tensors("cuda", torch.float16)
        extrema = block_extrema(k, 233)
        for budget in (3, 5, 8, 13, 15):
            with self.subTest(budget=budget):
                reference, routes = decode(q, k, v, length=233, budget=budget, extrema=extrema)
                actual, cuda_routes = decode(q, k, v, length=233, budget=budget,
                                             extrema=extrema, backend="triton")
                torch.testing.assert_close(cuda_routes, routes)
                torch.testing.assert_close(actual, reference, atol=2e-3, rtol=2e-3)
