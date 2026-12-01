"""Check the M1 kernel against stock MLX with both installed Inkling checkpoints.

Run with INKLING_MODEL_DIR pointing at the release and PYTHONPATH at the repository root.
"""

import os
import unittest
from pathlib import Path


@unittest.skipUnless(os.getenv("INKLING_MODEL_DIR"), "requires the M1 Inkling install")
class MetalProjectionTests(unittest.TestCase):
    def test_routed_projections_match_bf16_gather_mm(self):
        import mlx.core as mx
        import numpy as np

        from inkling_bf16 import BF16_FILE, RELEASE_FILE
        from inkling_metal import ExpertProjection
        from inkling_mlx_offload import InferenceCheckpoint

        directory = Path(os.environ["INKLING_MODEL_DIR"])
        rng = np.random.default_rng(219)
        with (
            InferenceCheckpoint(directory / BF16_FILE) as full,
            InferenceCheckpoint(directory / RELEASE_FILE) as packed,
        ):
            # Layers 0 and 23 use different packed weight formats.
            for checkpoint, layer in [(full, 0), (packed, 0), (packed, 23)]:
                for per_route, name in [(False, "w13_weight"), (True, "w2_weight")]:
                    key = f"model.llm.layers.{layer}.mlp.experts.{name}"
                    projection = ExpertProjection(checkpoint, key, layer)
                    # Two decode selections with overlapping rows test reuse and
                    # eviction. The last case exercises a contiguous prompt batch.
                    for start, tokens in [(7, 1), (11, 1), (23, 2)]:
                        with self.subTest(
                            key=key, format=projection.format_name, tokens=tokens
                        ):
                            # Reverse the routes to catch accidental use of slot order.
                            route = np.arange(start, start + tokens * 8)[::-1].copy()
                            selected, local = np.unique(route, return_inverse=True)
                            indices = mx.array(
                                local.reshape(1, tokens, 8), dtype=mx.uint32
                            )
                            shape = (
                                (1, tokens, 8, 1, projection.width)
                                if per_route
                                else (1, tokens, projection.width)
                            )
                            x = mx.array(
                                rng.standard_normal(shape, dtype=np.float32)
                            ).astype(mx.bfloat16)
                            weights = mx.array(full.selected_rows(key, selected)).view(
                                mx.bfloat16
                            )
                            lhs = x if per_route else mx.expand_dims(x, (-2, -3))
                            stock = mx.gather_mm(
                                lhs, weights.swapaxes(-1, -2), rhs_indices=indices
                            )
                            got = projection.dot(
                                x, selected, indices, per_route=per_route
                            )
                            np.testing.assert_array_equal(
                                np.asarray(got.view(mx.uint16)),
                                np.asarray(stock.view(mx.uint16)),
                            )


if __name__ == "__main__":
    unittest.main()
