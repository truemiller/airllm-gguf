# GGUF compatibility

This is a local PyTorch loader. Each supported decoder uses the same layer streaming schedule. The `qwen35` path handles both full and linear attention blocks. Qwen3-VL MoE additionally streams the routed expert weights and can load a matching vision projector. The text adapters use built-in chat templates and ignore templates embedded in the checkpoint.

The reader supports F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K and Q6_K tensor types. A file's overall quantisation label, such as Q4_K_M, can include several tensor types. A known quantisation label alone does not establish support.

## Scope of validation

- See the [README model table](README.md#supported-models) for the specific files tested. For each new text checkpoint, the loader and llama.cpp produced the same token IDs for the prompt and chose the same first output token for one short completion. This checks basic decoding. It does not measure model quality, long-context performance, image capabilities or tool calling.
- The loader handles the standard split-tensor `qwen35` export. Some conversions fuse additional projections or use alternate weight layouts. Those variants need separate mappings and checks. The optional next-token prediction block used for speculative decoding is excluded from the streamed decoder.
- The Qwen3.8 result is for the listed community 9B distillation. The official Qwen3.8-27B export has the same `qwen35` identifier. It was inspected at the header level only and was not run.
- Qwen4-35B-A3B is outside the under-40B scope. The published model reports 35B parameters plus a 20B n-gram embedding and a 2B prediction module. Its `qwen4exp` architecture differs from `qwen35`. [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- Muse-Glimmer is a separate architecture and is not supported. Qwen3.7 is not an advertised target without a specific compatible downloadable checkpoint. [Muse-Glimmer model card](https://huggingface.co/meta-models/Muse-Glimmer-30B)

The 40B guard counts elements in the stored language-model tensors. This count can differ from a model card, for example when a GGUF stores a second copy of tied weights or includes an auxiliary prediction block. No checkpoint at or above this limit was used for inference testing.
