<sub>This repository was vibe coded using OpenAI Codex.</sub>

# AirLLM GGUF

**Run a large AI model on your own computer when the whole model is too big to fit in your graphics card's memory.** AirLLM GGUF loads one part of the model at a time, uses it, then frees that space for the next part. It reads the existing GGUF model file directly. The extra loading makes replies slower.

This is an experimental tool for people who want to study how large models run with limited graphics memory. If you want a chat app that replies quickly, the same model ran much faster in our llama.cpp comparison. [Benchmark results](BENCHMARK.md)

## What do LLM, GGUF and AirLLM mean?

- **LLM** stands for **large language model**. It learns patterns from large amounts of data and generates text by predicting the next small piece, such as a word or part of a word. It can answer questions, summarise text or write code. Many research teams developed this class of model. A team at Google introduced the Transformer architecture in 2017, and Alibaba's Qwen team made the Qwen3-VL model tested here. [Transformer paper](https://research.google/pubs/attention-is-all-you-need/) | [Qwen3-VL project](https://github.com/QwenLM/Qwen3-VL)
- **GGUF** is a model file format from the GGML project. A GGUF file stores the numbers a trained model uses, along with information a program needs to read them. Those numbers can be stored at lower precision to make the file smaller. [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
- **AirLLM** is an open-source project started by GitHub user `lyogavin` to run large models by loading their layers as needed. **AirLLM GGUF** is this repository's unofficial adaptation. It was made so researchers and developers could try that same approach on an existing GGUF file using Python and PyTorch, without converting the file first. [Original AirLLM project](https://github.com/lyogavin/airllm)

## How it works

Think of your graphics card's memory as a small workbench. The model file stays on your computer. AirLLM GGUF brings over the part it needs, does the calculation, and clears the workbench for the next part. When Qwen has several alternative parts for a calculation, it loads only the ones Qwen selects. This cycle repeats as the model writes its response.

## Benefits and trade-offs

| Benefits | Trade-offs |
| --- | --- |
| **Use less graphics memory.** A short text test with a 17.28 GiB model file peaked at 622 MiB reserved by PyTorch on an RTX 4080. | **Wait longer for replies.** The first piece of text took about 33 seconds on that test. The next took about 12 seconds. |
| **Use the GGUF file you already have**, provided it is compatible. The tool can run locally and offline. | **Compatibility is narrow.** The current version supports compatible Qwen3-VL MoE files. Images need a matching companion file. |
| **Inspect and experiment with the loading process in Python.** The loader makes it possible to see which weights are needed and when they can be released. | **Other memory costs still matter.** Longer conversations, more images and multiple prompts can increase memory use. The benchmark is for a short test on one machine. |

[Measurements, hardware and comparison](BENCHMARK.md)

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
