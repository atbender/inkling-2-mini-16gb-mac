"""Metal matrix-vector products for Inkling's SSD-backed routed experts on M1."""

from collections import OrderedDict
from functools import lru_cache

import mlx.core as mx
import numpy as np

from inkling_bf16 import FP4, FP8, MX_TABLE, bf16_bits


@lru_cache
def projection_kernel(format_name, cached):
    # One SIMD group computes one output row. Match the four consecutive
    # columns per lane and the reduction order of MLX 0.32.4's BF16 GEMV.
    if cached:
        weight_inputs = [f"w{i}" for i in range(8)]
        cases = "\n".join(f"case {i}: weights = w{i}; break;" for i in range(1, 8))
        select_weights = (
            f"device const uint* weights = w0; switch (local) {{ {cases} }}"
        )
        weight_row = "row"
    else:
        weight_inputs = ["weights"]
        select_weights = ""
        weight_row = "local * ROWS + row"

    scale_inputs = []
    scale_row = read_scale = ""
    if format_name == "BF16":
        read_word = "(bits >> ((k % 2) * 16)) & 65535"
    else:
        scale_inputs = ["scales", "experts", "table"]
        scale_row = "uint expert = experts[local]; uint scale_base = (expert * ROWS + row) * (WIDTH / GROUP);"
        read_scale = "uint scale = scales[scale_base + pos / GROUP];"
        if format_name == "NVFP4":
            read_word = (
                "table[(expert * 256 + scale) * 16 + ((bits >> ((k % 8) * 4)) & 15)]"
            )
        else:
            read_word = "table[scale * 256 + ((bits >> ((k % 4) * 8)) & 255)]"

    source = f"""
        uint row = thread_position_in_grid.x / 32;
        uint lane = thread_index_in_simdgroup;
        uint route = thread_position_in_grid.y;
        uint local = routes[route];
        uint xbase = (PER_ROUTE ? route : route / ROUTES) * WIDTH;
        {select_weights}
        uint base = ({weight_row}) * (WIDTH / VALUES);
        {scale_row}
        float total = 0.0f;
        for (uint pos = 4 * lane; pos < WIDTH; pos += 128) {{
            {read_scale}
            for (uint j = 0; j < 4; j++) {{
                uint k = pos + j;
                uint bits = weights[base + k / VALUES];
                uint word = {read_word};
                total += as_type<float>(word << 16) * float(x[xbase + k]);
            }}
        }}
        for (ushort n = 16; n >= 1; n >>= 1)
            total += simd_shuffle_down(total, n);
        if (lane == 0) out[route * ROWS + row] = T(total);
    """
    return mx.fast.metal_kernel(
        name=f"inkling_gemv_{format_name}_{int(cached)}",
        input_names=weight_inputs + scale_inputs + ["x", "routes"],
        output_names=["out"],
        source=source,
    )


class ExpertProjection:
    def __init__(self, checkpoint, key, layer_id):
        self.checkpoint = checkpoint
        self.key = key
        self.resident = OrderedDict()
        _, self.rows, self.width = checkpoint.array(key).shape
        self.format_name = "BF16"
        if checkpoint.header[key]["dtype"] != "BF16":
            self.scales = mx.array(checkpoint.array(key + "_scale"))
            if key + "_amax" in checkpoint.header:
                self.format_name = "NVFP4"
                self.width *= 2
                maxima = checkpoint.array(key + "_amax").astype(np.float64)
                factors = (
                    maxima / checkpoint.array(key + "_outer_scale_denominator").item()
                )
                values = FP8[:, None] * FP4[None, :]
                self.table = mx.array(bf16_bits(values * factors[:, None, None]))
            else:
                self.format_name = "MXFP8"
                self.table = mx.array(MX_TABLE)
            mx.eval(self.scales, self.table)

        # On this 16 GiB machine the middle layers benefit most from reuse.
        # Packed experts occupy less space so more can stay resident.
        middle = 6 <= layer_id < 18
        if self.format_name == "BF16":
            self.capacity = 12 if middle else 8
        else:
            self.capacity = 24 if middle else 12

    def weight_buffers(self, selected, cached):
        if not cached:
            rows = self.checkpoint.selected_rows(self.key, selected)
            return [mx.array(rows.view("<u4"))]

        missing = []
        for expert in selected:
            if expert in self.resident:
                self.resident.move_to_end(expert)
            else:
                missing.append(expert)
        while len(self.resident) + len(missing) > self.capacity:
            self.resident.popitem(last=False)
        if missing:
            rows = self.checkpoint.selected_rows(self.key, missing).view("<u4")
            for expert, row in zip(missing, rows):
                self.resident[expert] = mx.array(row)
        return [self.resident[expert] for expert in selected]

    def dot(self, x, selected, routes, *, per_route):
        # Decoding one token uses eight distinct experts. Pass their buffers
        # directly to Metal. A prompt batch can use a much larger expert union.
        cached = len(selected) == 8
        inputs = self.weight_buffers(selected, cached)
        if self.format_name != "BF16":
            inputs.extend(
                [self.scales, mx.array(selected, dtype=mx.uint32), self.table]
            )
        return projection_kernel(self.format_name, cached)(
            inputs=inputs + [x, routes],
            template=[
                ("WIDTH", self.width),
                ("ROWS", self.rows),
                ("T", x.dtype),
                ("PER_ROUTE", per_route),
                ("ROUTES", routes.shape[-1]),
                ("VALUES", {"BF16": 2, "NVFP4": 8, "MXFP8": 4}[self.format_name]),
                ("GROUP", 16 if self.format_name == "NVFP4" else 32),
            ],
            grid=(self.rows * 32, routes.size, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(*routes.shape, 1, self.rows)],
            output_dtypes=[x.dtype],
        )[0]
