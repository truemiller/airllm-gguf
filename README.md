# AirLLM GGUF

AirLLM GGUF is an unofficial, experimental adaptation of [AirLLM](https://github.com/lyogavin/airllm) for local Qwen3-VL MoE GGUF inference in PyTorch. It is useful for studying model execution and weight placement on GPUs that cannot hold the whole checkpoint. It prioritises low GPU weight residency. Use a production GGUF runtime if your priority is interactive generation speed.

## How it works

1. The reader memory-maps the original GGUF file read-only and indexes its tensors. GGUF stores quantised weights along with model and tokenizer metadata. [GGUF format](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
2. The adapter creates a native Transformers model with empty parameters. AirLLM-style hooks load each decoder layer before its forward pass, can prefetch the next layer on the host, and evict weights after use.
3. Qwen's router selects the experts for each token. The adapter reads only the selected expert slices and dequantises them in bounded groups. It reads token embedding rows on demand. For image requests, it loads the matching vision encoder and projector and evicts their weights once image features have been computed.

This avoids a fully dequantised checkpoint and makes the streaming policy accessible to Python experiments. The attention cache and intermediate tensors still consume memory. Longer contexts, batches and image inputs change the peak. Repeated weight transfers and dequantisation dominate latency in the measured configuration.

## Supported models

The initial release supports local, single-file little-endian GGUF v3 checkpoints with architecture `qwen3vlmoe`, the Qwen2-family tokenizer metadata and F32, F16, Q4_K or Q6_K tensors. The tested model is a 17.28 GiB Qwen3-VL-30B-A3B Q4_K_M checkpoint, with its matching F16 vision projector for images. Model files are separate from this repository. Verify compatibility before assuming that another model or quantisation will work.

## Quick start

Use Python 3.11 or newer. For CUDA, install the PyTorch build for your system first. [PyTorch installation](https://pytorch.org/get-started/locally/)

```sh
python -m pip install .
```

```python
from airllm_gguf import AutoModel

model = AutoModel.from_pretrained(
    "model.Q4_K_M.gguf", device="cuda:0", max_seq_len=4096,
)
try:
    messages = [{"role": "user", "content": "What is the capital of France?"}]
    prompt = model.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = model.tokenizer(prompt, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=8, do_sample=False)
    print(model.tokenizer.decode(output[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True))
finally:
    model.close()
```

For images, install with `python -m pip install ".[vision]"`, pass `mmproj="model.mmproj-f16.gguf"` when opening the model, and use `model.processor` to render the chat prompt and prepare the image input. The benchmark includes a complete image example.

## Benchmark

```sh
python examples/benchmark_gguf.py model.Q4_K_M.gguf --context 4096 --max-vram-gib 1 --tokens 2 --repeat 1
python examples/benchmark_gguf.py model.Q4_K_M.gguf --mmproj model.mmproj-f16.gguf --context 4096 --max-vram-gib 4 --tokens 2 --repeat 1
```

The memory cap applies to the PyTorch allocator in the benchmark process. The reserved memory metric excludes driver allocations and other processes. See [measurements and comparison](BENCHMARK.md) for the tested workloads.

## Local file handling

Use checkpoints and projectors from sources you trust and keep the files unchanged while they are mapped. This loader uses built-in model classes, accepts local files, and uses a built-in chat template for text and images. It does not download checkpoints, import code from a checkpoint, or use a checkpoint's embedded chat template. It validates tensor layout and bounds metadata reads. It does not isolate inference in a sandbox or guarantee that a model will fit in available RAM or VRAM. See [security scope](SECURITY.md).

## Attribution

The layer scheduler is adapted from [AirLLM](https://github.com/lyogavin/airllm/tree/da92d6e2bbb5ed05c63bb829ebc34685eea102ed). The GGUF-only distribution and changes are described in [NOTICE](NOTICE). Licensed under [Apache 2.0](LICENSE).
