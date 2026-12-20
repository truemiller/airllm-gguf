<sub>This repository was vibe coded using OpenAI Codex.</sub>

# AirLLM GGUF

Code adapted from: https://github.com/lyogavin/airllm

**Run larger GGUF models on GPUs with limited VRAM.** AirLLM GGUF streams weights into GPU memory as they are needed and releases them after use. That lets you try a larger checkpoint or keep the quantisation you want when the full set of weights will not fit on your card.

**The trade-off is speed.** On an RTX 4080, AirLLM ran Qwen3-VL 30B with **1.70 GiB** of added GPU memory versus **9.85 GiB** with llama.cpp. Generating the same 16-token budget took **237.1 seconds** with AirLLM and **1.83 seconds** with llama.cpp.

![Grouped bars for peak added GPU memory and time to generate 16 tokens. Qwen3 0.6B measured 0.95 GiB and 75.5 s with AirLLM without cache, 0.86 GiB and 11.0 s with the CPU cache, and 1.05 GiB and 0.39 s with llama.cpp. Qwen3-VL 30B measured 1.70 GiB and 237.1 s with AirLLM, and 9.85 GiB and 1.83 s with llama.cpp.](docs/rtx-4080-benchmark.png)

All runs for a model use the same checkpoint, 25 input tokens and 16 output tokens. Memory is the peak increase across the GPU. Time includes prompt processing and starts after the model loads. [Full measurements and test setup](BENCHMARK.md#matched-text-generation)

The 0.6B cache run uses a 1,536 MiB budget in system RAM to avoid decoding the same weights for every token. The 30B model uses its usual layer and expert streaming. [Cache measurements](BENCHMARK.md#dense-weight-cache)

## Why GGUF matters here

GGUF packages model weights and metadata for inference. Hugging Face often has several GGUF builds of the same checkpoint at different quantisation levels. A smaller file can still exceed your VRAM budget once the runner accounts for weights, the attention cache and temporary buffers. [Hugging Face guide to GGUF](https://huggingface.co/docs/hub/gguf)

With AirLLM GGUF, you can use a compatible download directly in PyTorch without converting it first. The loader adapts AirLLM's layer-by-layer approach and, for supported mixture-of-experts models, reads only the expert weights selected for the current tokens. This gives developers a way to compare model sizes and quantisations on the same GPU and inspect what the runtime keeps in memory. [Original AirLLM project](https://github.com/lyogavin/airllm)

## When to use it

- **Model fit is the priority.** Try a larger compatible checkpoint on hardware you already own, or study how much GPU memory different loading strategies need.
- **Speed is the trade-off.** Moving and unpacking weights repeatedly adds latency. In our tests, llama.cpp was much faster for interactive use, including in its CPU-only configuration. See the [benchmark comparison](BENCHMARK.md) for the different workloads and memory measurements.
- **Leave room for the workload.** Longer contexts, more images and larger batches can raise memory use even when model weights are streamed.

## Supported models

Start with one of these small models for text. Download a compatible file separately and pass its local path to `AutoModel.from_pretrained`.

| Tested checkpoint | GGUF architecture | Tested use |
| --- | --- | --- |
| [Qwen3 0.6B](https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF), Q4_0 | `qwen3` | Text |
| [Qwen3.5 0.8B](https://huggingface.co/axteam/Qwen3.5-0.8B-GGUF), Q4_K_M | `qwen35` | Text |
| [Gemma 3 1B IT](https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF), Q4_K_M | `gemma3` | Text |
| [Llama 3.2 1B Instruct](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF), Q4_K_M | `llama` (Llama 3 BPE) | Text |
| [Qwen3.8 community 9B distillation](https://huggingface.co/mradermacher/Qwen3.8-9B-Distill-uncensored-heretic-GGUF), Q8_0 | `qwen35` | Text |
| [Qwen3-VL 30B-A3B](https://huggingface.co/mradermacher/Huihui-Qwen3-VL-30B-A3B-Instruct-abliterated-GGUF), Q4_K_M | `qwen3vlmoe` | Text and images with the matching F16 projector |

The loader accepts single-file, little-endian GGUF v3 files with supported tensor layouts. How well a file works depends on its architecture, tokenizer and actual tensor types. See [compatibility details](COMPATIBILITY.md).

By default the loader rejects supported-architecture files with 40 billion or more stored tensor elements. Pass `allow_large_models=True` to lift that check when experimenting on your own. The option does not add support for other architectures.

## Quick start

Use Python 3.11 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/). The commands below install the versions and wheel hashes recorded in the repository, then build the local package offline.

```sh
uv sync --project environments/cpu --locked --no-build --no-install-package airllm-gguf --group build
uv sync --project environments/cpu --locked --offline --no-build-isolation --group build
```

For CPU vision support, add `--extra vision` to **both** commands. On Windows or Linux with a compatible NVIDIA driver, use `environments/cuda` in both commands for the CUDA 13.0 build, which includes vision support. Use `uv run --project environments/cpu --no-sync python` or the equivalent CUDA command to start Python in the selected environment. See [dependency audit and update instructions](DEPENDENCY-AUDIT.md).

```python
from airllm_gguf import AutoModel

model = AutoModel.from_pretrained(
    "model.Q4_K_M.gguf", device="cpu", max_seq_len=4096,
)
try:
    messages = [{"role": "user", "content": "What is the capital of France?"}]
    prompt = model.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = model.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=8, do_sample=False)
    print(model.tokenizer.decode(output[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True))
finally:
    model.close()
```

For CUDA, set `device="cuda:0"`. For images, use an environment with vision support, pass `mmproj="model.mmproj-f16.gguf"` when opening the model, and use `model.processor` to render the chat prompt and prepare the image input. The benchmark includes a complete image example.

On a dense text model such as Qwen3 0.6B, pass `cpu_cache_mib=1536` to `AutoModel.from_pretrained` to keep up to 1,536 MiB of decoded weights in system RAM. The cache fills as the model runs and releases its weights when you close the model. GPU weights are still streamed per layer. Leave the option off for the default low-RAM mode or when using the 30B mixture-of-experts loader.

## Benchmark

The commands below reproduce the earlier short AirLLM tests. The chart uses the separate [matched text generation runs](BENCHMARK.md#matched-text-generation).

```sh
uv run --project environments/cuda --no-sync python examples/benchmark_gguf.py model.Q4_K_M.gguf --context 4096 --max-vram-gib 1 --tokens 2 --repeat 1
uv run --project environments/cuda --no-sync python examples/benchmark_gguf.py model.Q4_K_M.gguf --mmproj model.mmproj-f16.gguf --context 4096 --max-vram-gib 4 --tokens 2 --repeat 1
```

The memory cap applies to the PyTorch allocator in the benchmark process. The reserved memory metric excludes driver allocations and other processes. See [measurements and comparison](BENCHMARK.md) for the tested workloads.

## Local file handling

Use checkpoints and projectors from sources you trust and keep the files unchanged while they are mapped. This loader uses built-in model classes, accepts local files, and uses a built-in chat template for text and images. It does not download checkpoints, import code from a checkpoint, or use a checkpoint's embedded chat template. It validates tensor layout and bounds metadata reads. It does not isolate inference in a sandbox or guarantee that a model will fit in available RAM or VRAM. See [security scope](SECURITY.md).

## Attribution

The layer scheduler is adapted from [AirLLM](https://github.com/lyogavin/airllm/tree/da92d6e2bbb5ed05c63bb829ebc34685eea102ed). The GGUF-only distribution and changes are described in [NOTICE](NOTICE). Licensed under [Apache 2.0](LICENSE).
