# Inkling 2 Mini on a 16 GB M1 Mac

**4.43–5.03 tokens/s (`4.60 tok/s` measured replay, `5.42 s` first token)** on a 2020 M1 Mac mini — up from `2.58 tok/s` in v1 (**+72–78% faster**). The original 19.53 GB NVFP4/MXFP8 checkpoint stays untouched with **no additional weight quantization**. A custom MLX runner pins the 12 looped middle layers plus the two worst-hit outer layers (`L03`, `L05`) in GPU memory, streams the remaining 10 outer layers over an 8-thread `preadv` reader into a hoisted Metal kernel, and uses a 58 MB 1-bit Metal vocabulary screen with exact FP32 candidate rescoring.

[![Measured v2 replay of the paging prompt, from prefill through reasoning and the final answer](assets/replay.gif)](https://raw.githubusercontent.com/atbender/inkling-2-mini-16gb-mac/main/assets/inkling-m1-replay.mp4)

[Download the MP4](https://raw.githubusercontent.com/atbender/inkling-2-mini-16gb-mac/main/assets/inkling-m1-replay.mp4) · [Cover image](assets/inkling-m1-cover.png) · [v2 paging replay data](benchmarks/paging.json) · [v1 Moon baseline data](benchmarks/moon.json)

The replay runs at 1.5× speed. It shows 48 expert-layer visits during prefill (**38 pinned GPU-RAM visits** in mint, **10 SSD-paged visits** in amber), followed by 112 reasoning tokens, 33 answer tokens and 7 message-format tokens. The CLI prints the final answer to stdout and timing to stderr. This recipe runs one local text prompt per process.

## Run the demo

Tested on macOS 26.5.2 with an 8-core M1 CPU, 8-core GPU, 16 GB unified memory and a 1 TB internal SSD (zero `sudo` or `sysctl` changes required). Use an Apple Silicon Mac with Metal, Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). Allow approximately 25 GB free for the packed checkpoint and environment, plus working space for macOS.

```sh
git clone https://github.com/atbender/inkling-2-mini-16gb-mac.git
cd inkling-2-mini-16gb-mac
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/download_weights.py
./ask --packed 'Why does a 16 GB computer need paging to run a 20 GB program? Answer in one short sentence.'
```

The downloader fetches the text configuration, tokenizer and single official shard at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. It verifies the 19,526,019,168-byte shard against SHA-256 `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`. If you already have the official shard, put it at `release/model-00001-of-00001.safetensors` before running the downloader. [Pinned publisher release](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)

For a prompt on stdin, use `./ask --packed --max-tokens 256 < prompt.txt`. The output budget includes reasoning and formatting tokens, so a very small budget can expire before the answer. Once the files are present, generation runs locally.

## What makes it fit (and run at ~4.5–5.0 tok/s)

Inkling 2 Mini is a 24-layer looped MoE: layers `6..17` loop 3× per token (**36 of the 48 expert-layer visits**), selecting 8 of 128 experts at each visit.

- **Pin 14 of 24 layers in GPU RAM (`38 / 48` visits with zero SSD reads and zero CPU↔GPU sync):** All 128 experts of the 12 looped middle layers (`L06..L17`, `5.70 GiB`) plus the two worst-hit outer layers (`L03`, `L05`) load via `F_NOCACHE` `preadv` (avoiding OS page-cache double-buffering) into contiguous Metal buffers and execute with zero `np.asarray(routes)` pipeline stalls.
- **1-bit Metal vocabulary screen (`ScreenedLMHead`):** Replaces the `1.73 GiB` FP32 `lm_head` (`33.1 ms/tok`) with a `58 MB` threadgroup-cached 1-bit sign screen that rescores the top 128 exact BF16 rows in FP32 via a `19 MB` row LRU cache, freeing ~1.67 GiB vs FP32 (~0.81 GiB vs BF16) and speeding up `lm_head` ~5× while preserving exact greedy argmax.
- **Paged outer-layer weights & scales + joint 8-thread `preadv`:** The remaining 10 outer layers (`L00..L02`, `L04`, `L18..L23`) page both their expert weights and scale slices together (`-0.53 GiB` wired RAM vs pinning all outer scales), fetched in one parallel 8-thread `os.preadv` batch into pre-allocated scratch buffers. We also load only the input embedding rows the prompt needs. [SSD runner](inkling_mlx_offload.py)
- **Hoisted Metal GEMV kernel:** Reconstructs BF16 weights from the original NVFP4 or MXFP8 codes and scales inside the dot product with hoisted word/table indexing (`0.00e+00` diff vs the v1 kernel and stock MLX BF16 GEMV reduction order). [Metal kernel](inkling_metal.py) · [MLX reference kernel](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/kernels/gemv.h)

## Measured on the same mini

Measured hardware bounds on this 2020 M1 Mac mini (`16 GiB` unified memory, `11.84 GiB` default Metal working set): `53.8 GB/s` copy bandwidth, `2.33 TFLOPS` FP16 GEMM, `6.34 GB/s` cold / `12.9 GB/s` cached 8-thread `preadv`.

| Runner and weights | Prompt | First token | Mean decode | Generated tokens | Peak MLX |
|---|---|---:|---:|---:|---:|
| Earlier streaming runner, expanded BF16 | Moon (cold) | 38.3 s | 0.39 tok/s | 87 | 4.86 GiB |
| v1 runner, expanded BF16 | Moon (cold) | 20.3 s | 0.56 tok/s | 96 | 6.64 GiB |
| v1 runner, original packed shard | Moon (cold) | 5.6 s | 2.58 tok/s | 96 | 6.20 GiB |
| **v2 runner, original packed shard (3-run median)** | **Moon (cold)** | **6.5 s** *(5.5–6.9 s)* | **4.43 tok/s** *(4.29–4.48)* | **96** | **10.20 GiB** |
| **v2 runner, original packed shard (3-run median)** | **LRU essay (warm)** | **9.1 s** *(8.7–9.2 s)* | **5.03 tok/s** *(4.99–5.11)* | **96** | **10.20 GiB** |
| **v2 runner, original packed shard (replay)** | **Paging (warm)** | **5.4 s** | **4.60 tok/s** | **152** | **10.32 GiB** |

All three v2 Moon runs and all three v2 warm runs reproduced **100% identical greedy token IDs** (576/576 tokens, exact SHA-256 match) against the v1 runner. Prompt, cache state and other workloads on the Mac affect timings. [v2 paging replay data](benchmarks/paging.json) · [v1 Moon raw data](benchmarks/moon.json)

## Expanded BF16 and correctness checks

To store every text matrix in expanded form, allow another **52.14 GB** alongside the packed shard. Run the conversion once, then omit `--packed` to select the expanded file.

```sh
.venv/bin/python inkling_bf16.py release
./ask 'Why does the Moon have phases? Answer in one short sentence.'
INKLING_MODEL_DIR="$PWD/release" PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v
```

The converter preserves dense BF16 and FP32 tensors and expands the published expert weights with a single BF16 rounding step. During development, the expanded text tensors and original vision payloads reproduced all 13 shard hashes of agentmessier’s independent BF16 conversion. The included test compares Metal against stock MLX on 18 projection cases covering the three storage formats, gate/up and down projections, and both cached and contiguous buffers. [Converter](inkling_bf16.py) · [Projection tests](tests/test_inkling_metal.py) · [BF16 reference](https://huggingface.co/agentmessier/Inkling-2-Mini-bf16/tree/f526362264cf29f36cc5e9bb5f13fcf0f2bc697e)

The comparisons cover weight reconstruction, projection outputs and selected greedy prompts. We have not run a broad quality evaluation. Note that `ScreenedLMHead` computes exact FP32 logits for the top 128 screened vocabulary candidates (targeting greedy `argmax`, where it matched 576/576 tokens exactly); full-vocabulary sampling would require a full unembedding pass. The runner uses floating-point activations, while the publisher specifies activation quantization. Changing prompt batching can also change greedy output tokens. Use `--prefill-chunk 4` to reproduce the earlier batching. [Publisher’s precision specification](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/hf_quant_config.json)

## Credits

- The Inkling team trained and released the model. Apple and the MLX contributors provide the array framework and Metal backend. Hugging Face Transformers provides the tokenizer. [Model release](https://thinkingmachines.ai/news/inkling-2-mini/) · [MLX](https://github.com/ml-explore/mlx) · [Transformers](https://github.com/huggingface/transformers)
- Prince Canuma added Inkling support to MLX-VLM. Lucas Newman contributed the Mini port and an upstream grouped-expert Metal kernel. This runner uses their pinned model implementation. [Canuma’s Inkling support](https://github.com/Neywa-Labs/mlx-vlm/pull/2738) · [Newman’s Mini port](https://github.com/Neywa-Labs/mlx-vlm/pull/2778) · [Upstream grouped-expert kernel](https://github.com/Neywa-Labs/mlx-vlm/commit/8e80d434fe59f4d4e00bc91a418e0a16ad951326)
- Keivan Alizadeh and coauthors’ work on flash reads and recent-weight reuse informed the SSD experiments. [LLM in a Flash](https://machinelearning.apple.com/research/efficient-large-language)
- v2 speedups enabled by [0xSero](https://github.com/0xSero)’s [inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill) (ceilings-first hill-climbing loop and memory watchdog) and [Ignas (`ignoxx`)](https://github.com/ignoxx)’s `LM_HEAD_SCREEN` idea in [llama.cpp-m1-max](https://github.com/ignoxx/llama.cpp-m1-max).
- We built the SSD-backed runner, pinned/paged expert caches, packed-to-BF16 Metal projection, 1-bit `ScreenedLMHead` and validation here. The measured replay follows our earlier DeepSeek experiment on the same class of Mac. [Our DeepSeek recipe](https://github.com/atbender/deepseek-v41-flash-mac-mini)

The project code is distributed under [Apache-2.0](LICENSE). Model weights and third-party packages are obtained from their respective upstream projects.
