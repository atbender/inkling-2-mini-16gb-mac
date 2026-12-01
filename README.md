# Inkling 2 Mini on a 16 GB M1 Mac

**2.58 tokens/s after a 5.6-second first token** on a 2020 M1 Mac mini. The original 19.53 GB checkpoint stays on SSD. A custom MLX runner caches recently used experts in unified memory and streams the missing weights into a Metal kernel. The fast path uses the publisher’s original packed weights with no additional weight quantization.

[![Measured replay of the Moon prompt, from prefill through reasoning and the final answer](assets/replay.gif)](https://raw.githubusercontent.com/atbender/inkling-2-mini-16gb-mac/main/assets/inkling-m1-replay.mp4)

[Download the MP4](https://raw.githubusercontent.com/atbender/inkling-2-mini-16gb-mac/main/assets/inkling-m1-replay.mp4) · [Cover image](assets/inkling-m1-cover.png) · [Recorded timings and token counts](benchmarks/moon.json)

The replay runs at 2× speed. It shows 48 expert-layer visits during prefill, followed by 58 reasoning tokens, 31 answer tokens and seven message-format tokens. The CLI prints the final answer to stdout and timing to stderr. This recipe runs one local text prompt per process.

## Run the demo

Tested on macOS 26.5.2 with an 8-core M1 CPU, 8-core GPU, 16 GB unified memory and a 1 TB internal SSD. Use an Apple Silicon Mac with Metal, Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). Allow approximately 25 GB free for the packed checkpoint and environment, plus working space for macOS.

```sh
git clone https://github.com/atbender/inkling-2-mini-16gb-mac.git
cd inkling-2-mini-16gb-mac
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/download_weights.py
./ask --packed 'Why does the Moon have phases? Answer in one short sentence.'
```

The downloader fetches the text configuration, tokenizer and single official shard at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. It verifies the 19,526,019,168-byte shard against SHA-256 `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`. If you already have the official shard, put it at `release/model-00001-of-00001.safetensors` before running the downloader. [Pinned publisher release](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)

For a prompt on stdin, use `./ask --packed --max-tokens 256 < prompt.txt`. The output budget includes reasoning and formatting tokens, so a very small budget can expire before the answer. Once the files are present, generation runs locally.

## What makes it fit

Inkling selects eight experts per token at each expert-layer visit. We keep the weights file-backed, gather the selected expert rows with a four-thread reader, and cache recently used experts separately for each layer. The GPU can process the first expert projection while the CPU fetches missing weights for the next. We also load only the input embedding rows the prompt needs. [SSD runner](inkling_mlx_offload.py)

The custom Metal matrix-vector kernel accepts separate resident expert buffers during decode. For the packed file, it reconstructs BF16 weight values from the original NVFP4 or MXFP8 codes and their scales inside the dot product. It accumulates in FP32 using the reduction order of the pinned MLX reference. Larger prompt batches use contiguous expert buffers. [Metal kernel](inkling_metal.py) · [MLX reference kernel](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/kernels/gemv.h)

## Measured on the same mini

One fresh process per mode, using the Moon prompt above. First-token timing starts after model initialization. Mean decode counts generated tokens after the first. End-to-end time includes process startup.

| Runner and weights | First token | Mean decode | Generated tokens | End to end |
|---|---:|---:|---:|---:|
| Earlier streaming runner, expanded BF16 | 38.3 s | 0.39 tok/s | 87 | 263.7 s |
| Optimized runner, expanded BF16 | 20.3 s | 0.56 tok/s | 96 | 196.6 s |
| Optimized runner, original packed shard | 5.6 s | **2.58 tok/s** | 96 | **50.7 s** |

The earlier runner used four-token prompt batches. The optimized runs used 32 and generated identical token IDs to each other. The throughput change across the first and last row combines storage format, caching, kernel and batching changes. Prompt, cache state and other workloads on the Mac affect timings. [Raw run data](benchmarks/moon.json)

On a separate 27-input-token arithmetic prompt, instrumented runs requested 366 GB of expert rows in the earlier BF16 runner, 148 GB in the optimized BF16 runner and 32 GB with the original packed shard. These totals include repeated reads served by the macOS file cache.

## Expanded BF16 and correctness checks

To store every text matrix in expanded form, allow another **52.14 GB** alongside the packed shard. Run the conversion once, then omit `--packed` to select the expanded file.

```sh
.venv/bin/python inkling_bf16.py release
./ask 'Why does the Moon have phases? Answer in one short sentence.'
INKLING_MODEL_DIR="$PWD/release" PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v
```

The converter preserves dense BF16 and FP32 tensors and expands the published expert weights with a single BF16 rounding step. During development, the expanded text tensors and original vision payloads reproduced all 13 shard hashes of agentmessier’s independent BF16 conversion. The included test compares Metal against stock MLX on 18 projection cases covering the three storage formats, gate/up and down projections, and both cached and contiguous buffers. [Converter](inkling_bf16.py) · [Projection tests](tests/test_inkling_metal.py) · [BF16 reference](https://huggingface.co/agentmessier/Inkling-2-Mini-bf16/tree/f526362264cf29f36cc5e9bb5f13fcf0f2bc697e)

The comparisons cover weight reconstruction, projection outputs and selected prompts. We have not run a broad quality evaluation. The runner uses floating-point activations, while the publisher specifies activation quantization. Changing prompt batching can also change greedy output tokens. Use `--prefill-chunk 4` to reproduce the earlier batching. [Publisher’s precision specification](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/hf_quant_config.json)

## Credits

- The Inkling team trained and released the model. Apple and the MLX contributors provide the array framework and Metal backend. Hugging Face Transformers provides the tokenizer. [Model release](https://thinkingmachines.ai/news/inkling-2-mini/) · [MLX](https://github.com/ml-explore/mlx) · [Transformers](https://github.com/huggingface/transformers)
- Prince Canuma added Inkling support to MLX-VLM. Lucas Newman contributed the Mini port and an upstream grouped-expert Metal kernel. This runner uses their pinned model implementation. [Canuma’s Inkling support](https://github.com/Neywa-Labs/mlx-vlm/pull/2738) · [Newman’s Mini port](https://github.com/Neywa-Labs/mlx-vlm/pull/2778) · [Upstream grouped-expert kernel](https://github.com/Neywa-Labs/mlx-vlm/commit/8e80d434fe59f4d4e00bc91a418e0a16ad951326)
- Keivan Alizadeh and coauthors’ work on flash reads and recent-weight reuse informed the SSD experiments. [LLM in a Flash](https://machinelearning.apple.com/research/efficient-large-language)
- We built the SSD-backed runner, per-layer expert caches, packed-to-BF16 Metal projection and validation here. The measured replay follows our earlier DeepSeek experiment on the same class of Mac. [Our DeepSeek recipe](https://github.com/atbender/deepseek-v41-flash-mac-mini)

The project code is distributed under [Apache-2.0](LICENSE). Model weights and third-party packages are obtained from their respective upstream projects.
