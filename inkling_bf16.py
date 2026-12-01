"""Expand the official Inkling 2 Mini text weights to BF16 in bounded memory.

Keep BF16 and FP32 dense tensors byte-for-byte. Reconstruct each routed expert
from the published values and scales, with one round to nearest-even at BF16.
"""

import argparse
import json
import math
import mmap
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

RELEASE_FILE = "model-00001-of-00001.safetensors"
BF16_FILE = "Inkling-2-Mini-text-BF16.safetensors"


class Checkpoint:
    def __init__(self, path):
        with path.open("rb") as handle:
            (size,) = struct.unpack("<Q", handle.read(8))
            self.header = json.loads(handle.read(size))
            self.data = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        self.start = 8 + size

    def array(self, name):
        info = self.header[name]
        dtype = {"BF16": "<u2", "F32": "<f4", "F8_E4M3": "u1", "U8": "u1"}[
            info["dtype"]
        ]
        start, end = info["data_offsets"]
        view = np.ndarray(
            info["shape"], dtype, buffer=self.data, offset=self.start + start
        )
        if view.nbytes != end - start:
            raise ValueError(f"Unexpected tensor length for {name}")
        return view


def bf16_bits(values):
    """Round FP64 directly to BF16, including signed zero and subnormals."""
    finite = np.where(np.isfinite(values), np.abs(values), 0.0)
    fraction, exponent = np.frexp(finite)
    normal = (exponent + 125) * 128 + np.rint(fraction * 256)
    subnormal = np.rint(np.ldexp(finite, 133))
    magnitude = np.where(finite < 2.0**-126, subnormal, normal)
    magnitude = np.minimum(magnitude, 0x7F80).astype(np.uint16)
    magnitude = np.where(np.isinf(values), 0x7F80, magnitude)
    magnitude = np.where(np.isnan(values), 0x7FC0, magnitude)
    return (magnitude | (np.signbit(values).astype(np.uint16) << 15)).astype("<u2")


def e4m3_values():
    code = np.arange(256)
    exponent = (code >> 3) & 15
    mantissa = code & 7
    magnitude = np.where(
        exponent,
        np.ldexp(8.0 + mantissa, exponent - 10),
        np.ldexp(mantissa.astype(float), -9),
    )
    magnitude[(code & 127) == 127] = np.nan
    return np.copysign(magnitude, np.where(code & 128, -1.0, 1.0))


FP8 = e4m3_values()
FP4_POSITIVE = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
FP4 = np.concatenate((FP4_POSITIVE, -FP4_POSITIVE))
MX_SCALES = np.ldexp(np.ones(256), np.arange(256) - 127)
MX_SCALES[-1] = np.nan
MX_TABLE = bf16_bits(MX_SCALES[:, None] * FP8[None, :])


def expert_rows(checkpoint, name):
    packed = checkpoint.array(name)
    scales = checkpoint.array(name + "_scale")
    is_nvfp4 = name + "_amax" in checkpoint.header
    if is_nvfp4:
        amax = checkpoint.array(name + "_amax").astype(np.float64)
        denominator = checkpoint.array(name + "_outer_scale_denominator").item()
    for expert in range(len(packed)):
        rows = packed[expert]
        if is_nvfp4:
            table = bf16_bits(
                (FP8[:, None] * FP4[None, :]) * (amax[expert] / denominator)
            )
            codes = rows.reshape(-1, 8)
            groups = scales[expert].reshape(-1, 1)
            result = np.empty((len(codes), 16), dtype="<u2")
            result[:, ::2] = table[groups, codes & 15]
            result[:, 1::2] = table[groups, codes >> 4]
        else:
            result = MX_TABLE[scales[expert].reshape(-1, 1), rows.reshape(-1, 32)]
        yield result


def export(directory):
    target = directory / BF16_FILE
    if target.exists():
        raise FileExistsError(target)
    checkpoint = Checkpoint(directory / RELEASE_FILE)
    header = {
        "__metadata__": {"format": "pt", "source": "thinkingmachines/Inkling-2-Mini"}
    }
    offset = 0
    for name, info in checkpoint.header.items():
        if not name.startswith("model.llm."):
            continue
        shape = list(info["shape"])
        dtype = info["dtype"]
        if ".mlp.experts." in name:
            if not name.endswith(("w13_weight", "w2_weight")):
                continue
            if dtype == "U8":
                shape[-1] *= 2
            elif dtype != "F8_E4M3":
                raise ValueError(f"Unknown expert format {dtype} for {name}")
            dtype = "BF16"
        size = math.prod(shape) * {"BF16": 2, "F32": 4}[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + size],
        }
        offset += size

    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with tempfile.TemporaryDirectory(dir=directory, prefix=".inkling-bf16-") as staging:
        temp = Path(staging) / target.name
        with temp.open("wb") as out:
            out.write(struct.pack("<Q", len(encoded)))
            out.write(encoded)
            data_start = out.tell()
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                if ".mlp.experts." in name:
                    for rows in expert_rows(checkpoint, name):
                        out.write(memoryview(rows).cast("B"))
                else:
                    out.write(memoryview(checkpoint.array(name)).cast("B"))
                if out.tell() != data_start + meta["data_offsets"][1]:
                    raise ValueError(f"Wrong payload length for {name}")
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, target)
    print(f"Wrote {target} ({target.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    export(parser.parse_args().model_dir)
