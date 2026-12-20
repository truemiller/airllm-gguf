# RTX 4080 measurements

## Matched text generation

All runs for a model used the same checkpoint, prompt token IDs, 4,096-token context and 16 generated tokens. The prompt was "List the integers from 1 to 50 in order, separated by spaces." It was formatted and tokenised once per model with AirLLM's chat template, then passed as token IDs to both loaders. Both loaders used greedy decoding and four CPU threads. Neither used a vision projector.

| Checkpoint | Loader | Prompt tokens | Output tokens | Peak added GPU memory | Generation time |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B Q4_0 | AirLLM without cache | 25 | 16 | 0.95 GiB | 75.5 s |
| Qwen3 0.6B Q4_0 | AirLLM with CPU cache | 25 | 16 | 0.86 GiB | 11.0 s |
| Qwen3 0.6B Q4_0 | llama.cpp | 25 | 16 | 1.05 GiB | 0.39 s |
| Qwen3-VL 30B-A3B Q4_K_M | AirLLM GGUF | 25 | 16 | 1.70 GiB | 237.1 s |
| Qwen3-VL 30B-A3B Q4_K_M | llama.cpp | 25 | 16 | 9.85 GiB | 1.83 s |

Time covers a single generation request per configuration, including prompt processing and excluding model startup. Peak added GPU memory is the highest whole-device reading during model startup and generation minus the median idle reading immediately before startup. The sampler ran about every 50 ms. Desktop GPU activity can affect both readings.

The 0.6B AirLLM timings are from a fresh pair of runs, with each process starting with an empty cache. The cached run used `cpu_cache_mib=1536`. Both runs produced the same 16 token IDs. The llama.cpp and 30B measurements are from the original matched comparison.

AirLLM used PyTorch 2.11.0 with CUDA 12.8 and Transformers 5.27.1, with a 1 GiB PyTorch allocator cap on the 30B run. llama.cpp used the LM Studio CUDA backend 2.87.0 (commit `0980447`), with all layers on the GPU for Qwen3 0.6B. For Qwen3-VL 30B it kept the expert weights for the first 24 layers in system RAM and offloaded the remaining model weights to the GPU.

## Dense weight cache

In a separate four-output-token profile of Qwen3 0.6B, the uncached run took 17.0 seconds. CPU dequantisation accounted for 13.2 seconds of cumulative time across 3,324 calls. Tensor placement and eviction accounted for 1.4 seconds. These timings can overlap because the loader prefetches on a background thread. The loader unpacked the same GGUF weights for each token.

We repeated the 25-input-token, 16-output-token request on the RTX 4080 with and without `cpu_cache_mib=1536`. Both runs started with an empty cache and generated the same 16 token IDs.

| Qwen3 0.6B Q4_0 | Time to first token | Time for 16 tokens | Peak PyTorch-reserved GPU memory | Retained decoded weights in system RAM |
| --- | ---: | ---: | ---: | ---: |
| Default streaming | 4.52 s | 67.6 s | 606 MiB | 0 MiB |
| Streaming with CPU cache | 4.75 s | 10.4 s | 606 MiB | 1,434 MiB |

The cache avoids repeated CPU decoding after the first token. It retains decoded CPU tensors and still transfers and evicts one layer at a time on the GPU. The 606 MiB figures use PyTorch's allocator metric. The README chart uses the separate GPU-wide measurements above.

The Qwen3-VL 30B mixture-of-experts loader still streams its selected expert weights. We repeated the earlier two-token text test under a 1 GiB allocator cap. It generated "Paris.", peaked at the same 622 MiB of PyTorch-reserved memory and had zero materialised model parameters after generation.

## Earlier short tests

The test host used Windows, a Ryzen 9 5950X, 64 GiB of system RAM and a 16 GiB RTX 4080. The Qwen3-VL-30B-A3B Q4_K_M checkpoint was 17.28 GiB on disk. The tests used short prompts with a 4,096-token context configured. These measurements are for the stated workloads and software, and do not establish a minimum physical GPU size.

### AirLLM GGUF release candidate

| Workload | PyTorch allocator cap | Peak PyTorch reserved | First token | Next token |
| --- | ---: | ---: | ---: | ---: |
| Text | 1 GiB | 622 MiB | 33.1 s | 12.0 s |
| Image + text | 4 GiB | 2,802 MiB | 27.9 s | 11.5 s |

The release candidate generated "Paris" and identified a blue synthetic image. Both runs used PyTorch 2.11.0 + CUDA 12.8 and Transformers 5.27.1, with four host threads, and left zero model parameters materialised after generation.

### llama.cpp comparison

| Setting | Additional whole-device VRAM | Text decode |
| --- | ---: | ---: |
| Text with experts for 24 layers in system RAM | 9.8 GiB | 19.9-20.3 tokens/s |
| Vision with the experts and projector on CPU | 1.6 GiB | 11.6-12.3 tokens/s |
| CPU-only vision-capable configuration | No GPU offload | 7.4-8.0 tokens/s |

The llama.cpp results used 64 generated text tokens in the LM Studio CUDA backend and measured device-wide memory. The AirLLM results used two output tokens and measured PyTorch allocator memory. The speed gap is large, but these are separate workloads and memory metrics. They do not establish an exact memory saving or speed ratio.

## Where this is useful

The benefit is an inspectable PyTorch path for studying how a checkpoint larger than available VRAM can execute. It provides weight eviction, direct access to routed expert slices and an experiment with bounded GPU residency. The CPU-only comparison already offers much faster ordinary inference with no GPU offload. The current evidence supports publishing this as a research prototype.
