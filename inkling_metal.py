"""Metal matrix-vector products for Inkling's SSD-backed routed experts on M1."""

from collections import OrderedDict
from functools import lru_cache

import mlx.core as mx
import numpy as np

from inkling_bf16 import FP4, FP8, MX_TABLE, bf16_bits


@lru_cache
def projection_kernel(format_name, mode):
    # mode:
    #   "resident"   : all 128 experts + scales contiguous in GPU RAM (zero CPU sync)
    #   "cached"     : 8 cached expert buffers w0..w7 + 8 cached scale buffers s0..s7
    #   "contiguous" : gathered weights + gathered scales for `selected` (prefill batches)
    if mode == "cached":
        weight_inputs = [f"w{i}" for i in range(8)]
        w_cases = "\n".join(f"case {i}: weights = w{i}; break;" for i in range(1, 8))
        select_weights = (
            f"device const uint* weights = w0; switch (local) {{ {w_cases} }}"
        )
        weight_row = "row"
    else:
        weight_inputs = ["weights"]
        select_weights = ""
        weight_row = ("expert" if mode == "resident" else "local") + " * ROWS + row"

    route_decl = (
        "uint expert = routes[route];"
        if mode == "resident"
        else "uint local = routes[route];"
    )

    if format_name == "BF16":
        scale_inputs = []
        scale_row = ""
        loop_body = """
            uint b0 = weights[base + (pos >> 1)];
            uint b1 = weights[base + (pos >> 1) + 1];
            total += as_type<float>((b0 & 0xFFFFu) << 16) * float(x[xbase + pos]);
            total += as_type<float>(b0 & 0xFFFF0000u) * float(x[xbase + pos + 1]);
            total += as_type<float>((b1 & 0xFFFFu) << 16) * float(x[xbase + pos + 2]);
            total += as_type<float>(b1 & 0xFFFF0000u) * float(x[xbase + pos + 3]);
        """
    else:
        if mode == "resident":
            scale_inputs = ["scales", "table"]
            scale_row = "uint scale_base = (expert * ROWS + row) * (WIDTH / GROUP);"
        elif mode == "cached":
            scale_inputs = [f"s{i}" for i in range(8)] + ["experts", "table"]
            s_cases = "\n".join(f"case {i}: scales = s{i}; break;" for i in range(1, 8))
            scale_row = (
                f"uint expert = experts[local]; "
                f"device const uchar* scales = s0; switch (local) {{ {s_cases} }} "
                f"uint scale_base = row * (WIDTH / GROUP);"
            )
        else:
            # contiguous: scales is gathered for `selected`, so indexed by `local`!
            scale_inputs = ["scales", "experts", "table"]
            scale_row = "uint expert = experts[local]; uint scale_base = (local * ROWS + row) * (WIDTH / GROUP);"

        if format_name == "NVFP4":
            scale_row += " uint expert_tbl = expert * 4096u;"
            loop_body = """
                uint scale = scales[scale_base + (pos >> 4)];
                uint tbase = expert_tbl + (scale << 4);
                uint bits = weights[base + (pos >> 3)];
                uint nibs = (pos & 4u) ? (bits >> 16) : bits;
                uint u0 = table[tbase + (nibs & 15u)];
                uint u1 = table[tbase + ((nibs >> 4) & 15u)];
                uint u2 = table[tbase + ((nibs >> 8) & 15u)];
                uint u3 = table[tbase + ((nibs >> 12) & 15u)];
                total += as_type<float>(u0 << 16) * float(x[xbase + pos]);
                total += as_type<float>(u1 << 16) * float(x[xbase + pos + 1]);
                total += as_type<float>(u2 << 16) * float(x[xbase + pos + 2]);
                total += as_type<float>(u3 << 16) * float(x[xbase + pos + 3]);
            """
        else:
            loop_body = """
                uint scale = scales[scale_base + (pos >> 5)];
                uint tbase = scale << 8;
                uint bits = weights[base + (pos >> 2)];
                uint u0 = table[tbase + (bits & 255u)];
                uint u1 = table[tbase + ((bits >> 8) & 255u)];
                uint u2 = table[tbase + ((bits >> 16) & 255u)];
                uint u3 = table[tbase + (bits >> 24)];
                total += as_type<float>(u0 << 16) * float(x[xbase + pos]);
                total += as_type<float>(u1 << 16) * float(x[xbase + pos + 1]);
                total += as_type<float>(u2 << 16) * float(x[xbase + pos + 2]);
                total += as_type<float>(u3 << 16) * float(x[xbase + pos + 3]);
            """

    source = f"""
        uint row = thread_position_in_grid.x / 32;
        uint lane = thread_index_in_simdgroup;
        uint route = thread_position_in_grid.y;
        {route_decl}
        uint xbase = (PER_ROUTE ? route : route / ROUTES) * WIDTH;
        {select_weights}
        uint base = ({weight_row}) * (WIDTH / VALUES);
        {scale_row}
        float total = 0.0f;
        for (uint pos = 4 * lane; pos < WIDTH; pos += 128) {{
            {loop_body}
        }}
        for (ushort n = 16; n >= 1; n >>= 1)
            total += simd_shuffle_down(total, n);
        if (lane == 0) out[route * ROWS + row] = T(total);
    """
    return mx.fast.metal_kernel(
        name=f"inkling_gemv_{format_name}_{mode}_ps",
        input_names=weight_inputs + scale_inputs + ["x", "routes"],
        output_names=["out"],
        source=source,
    )


class ExpertProjection:
    def __init__(self, checkpoint, key, layer_id, pin_all=False):
        self.checkpoint = checkpoint
        self.key = key
        self.scale_key = key + "_scale"
        self.resident = OrderedDict()
        self.resident_scales = OrderedDict()
        self.all_weights = None
        self.scales = None
        _, self.rows, self.width = checkpoint.array(key).shape
        self.format_name = "BF16"
        if checkpoint.header[key]["dtype"] != "BF16":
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
            mx.eval(self.table)

        middle = 6 <= layer_id < 18
        if pin_all and self.format_name != "BF16":
            self.all_weights = mx.array(checkpoint.read_tensor_nocache(key).view("<u4"))
            self.scales = mx.array(checkpoint.read_tensor_nocache(self.scale_key))
            mx.eval(self.all_weights, self.scales)
            self.capacity = 0
        elif self.format_name == "BF16":
            self.capacity = 12 if middle else 8
        else:
            self.capacity = 12

    def prepare_missing(self, selected):
        missing = []
        for expert in selected:
            if expert in self.resident:
                self.resident.move_to_end(expert)
                if self.format_name != "BF16":
                    self.resident_scales.move_to_end(expert)
            else:
                missing.append(expert)
        while len(self.resident) + len(missing) > self.capacity:
            old_ex, _ = self.resident.popitem(last=False)
            if self.format_name != "BF16":
                self.resident_scales.pop(old_ex, None)
        return missing

    def populate(self, missing, rows, scale_rows=None):
        u4 = rows.view("<u4")
        for idx, (expert, row) in enumerate(zip(missing, u4)):
            self.resident[expert] = mx.array(row)
            if scale_rows is not None:
                self.resident_scales[expert] = mx.array(scale_rows[idx])

    def dot_resident(self, x, routes, *, per_route):
        inputs = [self.all_weights]
        if self.format_name != "BF16":
            inputs.extend([self.scales, self.table])
        return projection_kernel(self.format_name, "resident")(
            inputs=inputs + [x, routes.astype(mx.uint32)],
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

    def dot(self, x, selected, routes, *, per_route):
        cached = len(selected) == 8
        mode = "cached" if cached else "contiguous"
        if not cached:
            rows = self.checkpoint.selected_rows(self.key, selected)
            inputs = [mx.array(rows.view("<u4"))]
            if self.format_name != "BF16":
                srows = self.checkpoint.selected_rows(self.scale_key, selected)
                inputs.extend(
                    [mx.array(srows), mx.array(selected, dtype=mx.uint32), self.table]
                )
        else:
            missing = self.prepare_missing(selected)
            if missing:
                if self.format_name != "BF16":
                    rows, srows = self.checkpoint.selected_rows_pair(
                        self.key, missing, self.scale_key, missing
                    )
                    self.populate(missing, rows, srows)
                else:
                    rows = self.checkpoint.selected_rows(self.key, missing)
                    self.populate(missing, rows)
            inputs = [self.resident[expert] for expert in selected]
            if self.format_name != "BF16":
                inputs.extend([self.resident_scales[expert] for expert in selected])
                inputs.extend([mx.array(selected, dtype=mx.uint32), self.table])

        return projection_kernel(self.format_name, mode)(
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


@lru_cache
def lm_head_screen_kernel():
    # Each threadgroup has 256 threads (8 SIMD groups = 8 output rows).
    # Collaboratively load x (WIDTH=2304 floats = 9.2 KB) once into threadgroup memory!
    source = """
        threadgroup float sx[WIDTH];
        uint tid = thread_position_in_threadgroup.x;
        for (uint k = tid; k < WIDTH; k += 256) {
            sx[k] = x[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint row = thread_position_in_grid.x / 32;
        uint lane = thread_index_in_simdgroup;
        uint wbase = row * (WIDTH / 32);
        float total = 0.0f;
        for (uint word_i = lane; word_i < (WIDTH / 32); word_i += 32) {
            uint bits = w_sign[wbase + word_i];
            uint base_k = word_i * 32;
            float acc = 0.0f;
            for (uint b = 0; b < 32; b++) {
                float xv = sx[base_k + b];
                acc += (bits & (1u << b)) ? -xv : xv;
            }
            total += acc;
        }
        for (ushort n = 16; n >= 1; n >>= 1)
            total += simd_shuffle_down(total, n);
        if (lane == 0) out[row] = total * row_scale[row];
    """
    return mx.fast.metal_kernel(
        name="lm_head_screen_1bit_tg",
        input_names=["w_sign", "row_scale", "x"],
        output_names=["out"],
        source=source,
    )


class ScreenedLMHead:
    """1-bit Metal vocabulary screen (58 MB) + exact FP32 top-128 rescore with tiny 19 MB row cache."""

    weight_key = "model.llm.unembed.weight"
    top_k = 128
    row_cache_cap = 4096

    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        raw = checkpoint.read_tensor_nocache(self.weight_key)
        self.rows, self.width = raw.shape
        signs = (raw >> 15).astype(np.uint8)
        packed = np.packbits(signs, axis=1, bitorder="little").view("<u4")
        row_scale = np.empty(self.rows, dtype=np.float32)
        step = 16384
        for start in range(0, self.rows, step):
            chunk = raw[start : start + step]
            wf = (chunk.astype(np.uint32) << 16).view(np.float32)
            row_scale[start : start + step] = np.mean(np.abs(wf), axis=1)
        self.w_sign = mx.array(packed)
        self.row_scale = mx.array(row_scale)
        mx.eval(self.w_sign, self.row_scale)
        self.row_cache = OrderedDict()
        self.base = (
            checkpoint.start + checkpoint.header[self.weight_key]["data_offsets"][0]
        )
        self.row_bytes = self.width * 2

    def _get_rows(self, indices):
        missing = []
        for idx in indices:
            i = int(idx)
            if i in self.row_cache:
                self.row_cache.move_to_end(i)
            else:
                missing.append(i)
        if missing:
            while len(self.row_cache) + len(missing) > self.row_cache_cap:
                self.row_cache.popitem(last=False)
            buf = np.empty((len(missing), self.width), dtype="<u2")
            jobs = []
            for slot, i in enumerate(missing):
                view = memoryview(buf[slot]).cast("B")
                jobs.append((view, self.base + i * self.row_bytes, self.weight_key))
            self.checkpoint._preadv_jobs(jobs)
            for slot, i in enumerate(missing):
                self.row_cache[i] = (buf[slot].astype(np.uint32) << 16).view(np.float32)
        return np.stack([self.row_cache[int(i)] for i in indices], axis=0)

    def __call__(self, x):
        lead = x.shape[:-1]
        ntok = 1
        for d in lead:
            ntok *= d
        x_f32 = x.astype(mx.float32).reshape(ntok, self.width)
        out = np.full((ntok, self.rows), -1e9, dtype=np.float32)
        for t in range(ntok):
            xt = x_f32[t]
            scores = lm_head_screen_kernel()(
                inputs=[self.w_sign, self.row_scale, xt],
                template=[("WIDTH", self.width)],
                grid=(self.rows * 32, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(self.rows,)],
                output_dtypes=[mx.float32],
            )[0]
            top_idx = np.asarray(mx.argpartition(-scores, self.top_k)[: self.top_k])
            cand_f32 = self._get_rows(top_idx)
            exact = cand_f32 @ np.asarray(xt)
            out[t, top_idx] = exact
        return mx.array(out.reshape(*lead, self.rows))
