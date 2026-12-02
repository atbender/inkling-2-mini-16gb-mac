"""Text inference on a 16 GiB Mac from the official Inkling 2 Mini checkpoint.

Uses mlx==0.32.4 and Neywa-Labs/mlx-vlm at 91b37cd5c5d02282d1101e6d1fcfd199636a912c.
The checkpoint remains file-backed. Only routed expert rows enter the BF16 matmuls.
Use a quoted prompt or pipe one on stdin. The default model directory is ./release
next to this script.
"""

import argparse
import fcntl
import json
import mmap
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_vlm.models.inkling2.config import ModelConfig
from mlx_vlm.models.inkling2.inkling2 import Model
from mlx_vlm.models.inkling2.language import LanguageModel, _combine_routes, _route
from transformers import PreTrainedTokenizerFast

from inkling_bf16 import BF16_FILE, RELEASE_FILE, Checkpoint
from inkling_metal import ExpertProjection, ScreenedLMHead

F_NOCACHE = 48


class InferenceCheckpoint(Checkpoint):
    def __init__(self, path):
        super().__init__(path)
        self.decode_buffers = {}
        self.file = path.open("rb")
        self.nocache_file = path.open("rb")
        fcntl.fcntl(self.nocache_file.fileno(), F_NOCACHE, 1)
        self.readers = ThreadPoolExecutor(max_workers=8)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.readers.shutdown()
        self.file.close()
        self.nocache_file.close()
        self.data.close()

    def read_tensor_nocache(self, name):
        info = self.header[name]
        dtype = {"BF16": "<u2", "F32": "<f4", "F8_E4M3": "u1", "U8": "u1"}[
            info["dtype"]
        ]
        start, end = info["data_offsets"]
        arr = np.empty(info["shape"], dtype=dtype)
        if arr.nbytes != end - start:
            raise ValueError(f"Unexpected tensor length for {name}")
        base = self.start + start
        n = arr.shape[0]
        row_bytes = arr.nbytes // n

        def read_chunk(i):
            view = memoryview(arr[i]).cast("B")
            offset = base + i * row_bytes
            while view:
                count = os.preadv(self.nocache_file.fileno(), [view], offset)
                if not count:
                    raise EOFError(name)
                offset += count
                view = view[count:]

        for _ in self.readers.map(read_chunk, range(n)):
            pass
        return arr

    def drop_mmap_cache(self):
        if hasattr(mmap, "MADV_DONTNEED"):
            self.data.madvise(mmap.MADV_DONTNEED)

    def _scratch(self, source, count):
        if count <= 8:
            key = (source.shape[1:], source.dtype)
            buf = self.decode_buffers.get(key)
            if buf is None:
                buf = np.empty((8, *source.shape[1:]), dtype=source.dtype)
                self.decode_buffers[key] = buf
            return buf[:count]
        return np.empty((count, *source.shape[1:]), dtype=source.dtype)

    def _preadv_jobs(self, jobs):
        fd = self.file.fileno()

        def read_one(job):
            view, offset, name = job
            while view:
                count = os.preadv(fd, [view], offset)
                if not count:
                    raise EOFError(name)
                offset += count
                view = view[count:]

        if len(jobs) == 1:
            read_one(jobs[0])
        else:
            for _ in self.readers.map(read_one, jobs):
                pass

    def selected_rows(self, name, selected):
        source = self.array(name)
        rows = self._scratch(source, len(selected))
        base = self.start + self.header[name]["data_offsets"][0]
        jobs = []
        for slot, expert in enumerate(selected):
            view = memoryview(rows[slot]).cast("B")
            jobs.append((view, base + int(expert) * len(view), name))
        self._preadv_jobs(jobs)
        return rows

    def selected_rows_multi(self, specs):
        results = []
        jobs = []
        for name, sel in specs:
            if not sel:
                results.append(None)
                continue
            src = self.array(name)
            rows = self._scratch(src, len(sel))
            base = self.start + self.header[name]["data_offsets"][0]
            for slot, expert in enumerate(sel):
                view = memoryview(rows[slot]).cast("B")
                jobs.append((view, base + int(expert) * len(view), name))
            results.append(rows)
        if jobs:
            self._preadv_jobs(jobs)
        return results

    def selected_rows_pair(self, name1, sel1, name2, sel2):
        return tuple(self.selected_rows_multi([(name1, sel1), (name2, sel2)]))


class PagedExperts(nn.Module):
    def __init__(self, checkpoint, layer_id, original):
        super().__init__()
        prefix = f"model.llm.layers.{layer_id}.mlp.experts."
        pin_all = (6 <= layer_id < 18) or layer_id in (3, 5)
        self.gate_up = ExpertProjection(
            checkpoint, prefix + "w13_weight", layer_id, pin_all=pin_all
        )
        self.down = ExpertProjection(
            checkpoint, prefix + "w2_weight", layer_id, pin_all=pin_all
        )
        self.pinned = self.gate_up.all_weights is not None
        self.gate_weight = original.gate_weight
        self.e_score_correction_bias = original.e_score_correction_bias
        self.top_k = original.top_k
        self.route_scale = original.route_scale
        self.activation = original.switch_mlp.activation

    def __call__(self, x, speculative_verify=False):
        routes, scores = _route(
            x,
            self.gate_weight,
            self.e_score_correction_bias,
            self.top_k,
            self.route_scale,
        )
        if self.pinned:
            projected = self.gate_up.dot_resident(x, routes, per_route=False)
            activated = self.activation(projected[..., 1::2], projected[..., ::2])
            out = self.down.dot_resident(activated, routes, per_route=True)
            combined = _combine_routes(out.squeeze(-2), scores)
            if x.shape[1] > 1:
                mx.async_eval(combined)
            return combined
        selected, local = np.unique(np.asarray(routes), return_inverse=True)
        indices = mx.array(local.reshape(routes.shape), dtype=mx.uint32)
        if len(selected) == 8:
            m1 = self.gate_up.prepare_missing(selected)
            m2 = self.down.prepare_missing(selected)
            if m1 or m2:
                has_sc1 = self.gate_up.format_name != "BF16"
                has_sc2 = self.down.format_name != "BF16"
                r1, s1, r2, s2 = self.gate_up.checkpoint.selected_rows_multi(
                    [
                        (self.gate_up.key, m1),
                        (self.gate_up.scale_key, m1 if has_sc1 else []),
                        (self.down.key, m2),
                        (self.down.scale_key, m2 if has_sc2 else []),
                    ]
                )
                if m1:
                    self.gate_up.populate(m1, r1, s1)
                if m2:
                    self.down.populate(m2, r2, s2)
        projected = self.gate_up.dot(x, selected, indices, per_route=False)
        # The release interleaves gate and up rows within each expert.
        activated = self.activation(projected[..., 1::2], projected[..., ::2])
        out = self.down.dot(activated, selected, indices, per_route=True)
        combined = _combine_routes(out.squeeze(-2), scores)
        mx.async_eval(combined)
        return combined


class DiskEmbedding(nn.Module):
    weight_key = "model.llm.embed.weight"

    def __init__(self, checkpoint):
        super().__init__()
        self.checkpoint = checkpoint

    def __call__(self, tokens):
        rows = self.checkpoint.array(self.weight_key)[np.asarray(tokens)]
        return mx.array(rows).view(mx.bfloat16)


def load_text_model(directory, checkpoint):
    config = ModelConfig.from_dict(json.loads((directory / "config.json").read_text()))
    language = LanguageModel(config.text_config)
    for index, layer in enumerate(language.layers):
        layer.mlp = PagedExperts(checkpoint, index, layer.mlp)
    language.model.embed_tokens = DiskEmbedding(checkpoint)
    language.lm_head = ScreenedLMHead(checkpoint)
    source = {}
    for name, info in checkpoint.header.items():
        if (
            name.startswith("model.llm.")
            and ".mlp.experts." not in name
            and name not in (DiskEmbedding.weight_key, ScreenedLMHead.weight_key)
        ):
            raw = mx.array(checkpoint.array(name))
            source[name] = raw.view(mx.bfloat16) if info["dtype"] == "BF16" else raw
    dense = Model.sanitize(SimpleNamespace(config=config), source)
    language.load_weights(
        [(k.removeprefix("language_model."), v) for k, v in dense.items()], strict=True
    )
    language.eval()
    mx.eval(language.parameters())
    checkpoint.drop_mmap_cache()
    return language


def run(directory, checkpoint, prompt, limit, chunk_size=32):
    mx.set_cache_limit(128 * 1024**2)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(
        directory, local_files_only=True
    )
    template = (directory / "chat_template.jinja").read_text()
    tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        chat_template=template,
        reasoning_effort="none",
        tokenize=True,
        return_dict=False,
    )
    language = load_text_model(directory, checkpoint)
    cache = language.make_cache()
    print(
        f"Processing {len(tokens)} prompt tokens on {mx.device_info()['device_name']}.",
        file=sys.stderr,
        flush=True,
    )
    start = time.monotonic()
    # Small prefill chunks bound the union of selected experts on the 16 GiB host.
    for i in range(0, len(tokens), chunk_size):
        chunk = mx.array(tokens[i : i + chunk_size])[None, :]
        last_chunk = i + chunk_size >= len(tokens)
        result = language(
            chunk, cache=cache, skip_logits=True, return_hidden=last_chunk
        )
        if not last_chunk:
            mx.eval([entry.state for entry in cache])
    logits = language._logits_from_norm(
        language.model.norm(result.hidden_states[0][:, -1:, :])
    )
    generated = []
    printed = ""
    marker = "<|message_model|><|content_text|>"
    for _ in range(limit):
        token = int(mx.argmax(logits[0, -1]).item())
        if not generated:
            first = time.monotonic()
            print(
                f"First token after {first - start:.1f}s. Generating…",
                file=sys.stderr,
                flush=True,
            )
        generated.append(token)
        raw = tokenizer.decode(
            generated, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if marker in raw:
            answer = raw.rsplit(marker, 1)[1].split("<|end_message|>", 1)[0]
            # Byte-level tokens can end halfway through a UTF-8 character.
            answer = answer.rstrip("\ufffd")
            if answer.startswith(printed):
                print(answer[len(printed) :], end="", flush=True)
                printed = answer
        if token == tokenizer.eos_token_id or len(generated) == limit:
            break
        logits = language(mx.array([[token]]), cache=cache).logits
    end = time.monotonic()
    print()
    if generated[-1] != tokenizer.eos_token_id:
        print("Output token limit reached.", file=sys.stderr)
    if not printed:
        print("No final text was generated.", file=sys.stderr)
    print(
        f"{len(tokens)} prompt, {len(generated)} generated, first token {first - start:.1f}s, "
        f"decode {(len(generated) - 1) / max(end - first, 1e-9):.2f} tok/s, "
        f"peak MLX {mx.get_peak_memory() / 1024**3:.2f} GiB",
        file=sys.stderr,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?")
    parser.add_argument(
        "--model-dir", type=Path, default=Path(__file__).resolve().parent / "release"
    )
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument(
        "--packed",
        action="store_true",
        help="read the smaller publisher checkpoint and reconstruct BF16 weights in Metal",
    )
    weights.add_argument(
        "--weights", type=Path, help="override the default BF16 text checkpoint"
    )
    parser.add_argument(
        "--prefill-chunk",
        type=int,
        default=32,
        metavar="1..32",
        help="prompt tokens per batch (default 32, original runner used 4)",
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    if not 1 <= args.prefill_chunk <= 32:
        parser.error("--prefill-chunk must be between 1 and 32")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.prompt is None and sys.stdin.isatty():
        parser.error("pass a prompt or pipe one on stdin")
    prompt = args.prompt if args.prompt is not None else sys.stdin.read()
    if not prompt.strip():
        parser.error("the prompt is empty")
    filename = RELEASE_FILE if args.packed else BF16_FILE
    with InferenceCheckpoint(args.weights or args.model_dir / filename) as checkpoint:
        run(args.model_dir, checkpoint, prompt, args.max_tokens, args.prefill_chunk)
