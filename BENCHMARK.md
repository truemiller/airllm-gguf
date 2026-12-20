# RTX 4080 measurements

The test host used Windows, a Ryzen 9 5950X, 64 GiB of system RAM and a 16 GiB RTX 4080. The Qwen3-VL-30B-A3B Q4_K_M checkpoint was 17.28 GiB on disk. The tests used short prompts with a 4,096-token context configured. These measurements are for the stated workloads and software, and do not establish a minimum physical GPU size.

## AirLLM GGUF release candidate

| Workload | PyTorch allocator cap | Peak PyTorch reserved | First token | Next token |
| --- | ---: | ---: | ---: | ---: |
| Text | 1 GiB | 622 MiB | 33.1 s | 12.0 s |
| Image + text | 4 GiB | 2,802 MiB | 27.9 s | 11.5 s |

The release candidate generated "Paris" and identified a blue synthetic image. Both runs used PyTorch 2.11.0 + CUDA 12.8 and Transformers 5.27.1, with four host threads, and left zero model parameters materialised after generation.

## Earlier llama.cpp comparison

| Setting | Additional whole-device VRAM | Text decode |
| --- | ---: | ---: |
| Text with experts for 24 layers in system RAM | 9.8 GiB | 19.9-20.3 tokens/s |
| Vision with the experts and projector on CPU | 1.6 GiB | 11.6-12.3 tokens/s |
| CPU-only vision-capable configuration | No GPU offload | 7.4-8.0 tokens/s |

The llama.cpp results used 64 generated text tokens in the LM Studio CUDA backend and measured device-wide memory. The AirLLM results used two output tokens and measured PyTorch allocator memory. The speed gap is large, but these are separate workloads and memory metrics. They do not establish an exact memory saving or speed ratio.

## Where this is useful

The benefit is an inspectable PyTorch path for studying how a checkpoint larger than available VRAM can execute. It provides weight eviction, direct access to routed expert slices and an experiment with bounded GPU residency. The CPU-only comparison already offers much faster ordinary inference with no GPU offload. The current evidence supports publishing this as a research prototype.
