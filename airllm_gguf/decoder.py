"""Stream text-decoder GGUF layers through built-in Transformers architectures."""

import re

import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device

from .airllm_gguf_qwen import _CHAT_TEMPLATE, _check_integer_ranges
from .streaming import LayerStreaming


TEXT_ARCHITECTURES = frozenset({"qwen3", "qwen35", "llama", "gemma3"})
_COMMON_NAMES = {
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
    "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
    "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
}
_GEMMA_NORMS = {
    "ffn_norm": "pre_feedforward_layernorm",
    "post_attention_norm": "post_attention_layernorm",
    "post_ffw_norm": "post_feedforward_layernorm",
}
_LLAMA_CHAT = r"""{%- for message in messages -%}
{%- if loop.first %}{{- '<|begin_of_text|>' -}}{% endif -%}
{{- '<|start_header_id|>' + message.role + '<|end_header_id|>\n\n' + message.content + '<|eot_id|>' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|start_header_id|>assistant<|end_header_id|>\n\n' -}}{%- endif -%}"""
_GEMMA_CHAT = r"""{{- '<bos>' -}}
{%- for message in messages -%}
{%- if message.role not in ['user', 'assistant'] -%}{{- raise_exception('Use user and assistant turns') -}}{%- endif -%}
{{- '<start_of_turn>' + ('model' if message.role == 'assistant' else 'user') + '\n' +
    message.content + '<end_of_turn>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<start_of_turn>model\n' -}}{%- endif -%}"""


def _tokenizer_and_ids(metadata, arch, max_seq_len, vocab_size):
    from transformers import PreTrainedTokenizerFast
    from transformers.integrations.gguf import GGUF_TOKENIZER_MAPPING, convert_gguf_tokenizer

    ggml = {name: metadata["tokenizer." + key]
            for key, name in GGUF_TOKENIZER_MAPPING["tokenizer"].items()
            if "tokenizer." + key in metadata}
    tokens = ggml["tokens"]
    if len(tokens) != vocab_size:
        raise ValueError("The GGUF vocabulary does not match the token embeddings")
    if arch == "llama" and ggml.get("pre_tokenizer_type") != "llama-bpe":
        raise ValueError("This Llama adapter requires the Llama 3 BPE tokenizer")
    special = {}
    for name, key in {"bos": "bos", "eos": "eos", "unk": "unknown", "pad": "padding"}.items():
        index = metadata.get(f"tokenizer.ggml.{key}_token_id")
        if index is None:
            continue
        if type(index) is not int or not 0 <= index < len(tokens):
            raise ValueError(f"Invalid GGUF {name} token ID")
        special[name + "_token"] = tokens[index]
    if "eos_token" not in special:
        raise ValueError("GGUF decoder requires an end-of-sequence token")
    special.setdefault("pad_token", special["eos_token"])
    backend, _ = convert_gguf_tokenizer(arch, ggml)
    template = {"llama": _LLAMA_CHAT, "gemma3": _GEMMA_CHAT}.get(arch, _CHAT_TEMPLATE)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, chat_template=template, model_max_length=max_seq_len,
        clean_up_tokenization_spaces=False, **special,
    )
    for role, token in special.items():
        if tokenizer.convert_tokens_to_ids(token) != tokens.index(token):
            raise ValueError(f"Reconstructed {role} does not match the GGUF vocabulary")
    eos = tokenizer.eos_token_id
    stop_tokens = {
        "llama": ("<|end_of_text|>", "<|eot_id|>"), "gemma3": ("<eos>", "<end_of_turn>"),
        "qwen3": ("<|endoftext|>", "<|im_end|>"), "qwen35": ("<|endoftext|>", "<|im_end|>"),
    }[arch]
    stops = list(dict.fromkeys([eos] + [i for token in stop_tokens if (i := backend.token_to_id(token)) is not None]))
    return tokenizer, {"bos_token_id": tokenizer.bos_token_id, "pad_token_id": tokenizer.pad_token_id,
                       "eos_token_id": stops}


def _config_values(reader, arch):
    meta = reader.metadata
    fields = {
        "hidden_size": "embedding_length", "intermediate_size": "feed_forward_length",
        "num_hidden_layers": "block_count", "num_attention_heads": "attention.head_count",
        "num_key_value_heads": "attention.head_count_kv", "head_dim": "attention.key_length",
        "rms_norm_eps": "attention.layer_norm_rms_epsilon", "max_position_embeddings": "context_length",
    }
    if arch == "qwen35":
        from transformers.integrations.gguf import get_gguf_config

        summary = {**meta, "tokenizer.ggml.tokens": len(meta["tokenizer.ggml.tokens"])}
        config = get_gguf_config(summary, tuple(reader.tensors))
        for key in ("model_type", "architectures"):
            config.pop(key)
        _check_integer_ranges(config, {"linear_num_key_heads": 128, "linear_num_value_heads": 128,
                                      "linear_key_head_dim": 512, "linear_value_head_dim": 512,
                                      "linear_conv_kernel_dim": 64, "full_attention_interval": 128})
    else:
        scaling = meta.get(f"{arch}.rope.scaling.type", "none")
        if scaling not in {"none", "linear"} or (
            scaling == "linear" and float(meta.get(f"{arch}.rope.scaling.factor", 1.0)) != 1.0
        ):
            raise ValueError(f"Unsupported {arch} GGUF rotary scaling: {scaling!r}")
        config = {key: meta[f"{arch}.{name}"] for key, name in fields.items()}
        theta = meta.get(f"{arch}.rope.freq_base", 10000.0)
        config["rope_parameters"] = {"rope_type": "default", "rope_theta": theta}
        if arch == "gemma3":
            config.update(
                sliding_window=meta["gemma3.attention.sliding_window"],
                query_pre_attn_scalar=config["head_dim"],
                rope_parameters={
                    "full_attention": {"rope_type": "default", "rope_theta": theta},
                    "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                },
            )
    config.update(vocab_size=reader.tensors["token_embd.weight"].shape[0], tie_word_embeddings=False,
                  attention_bias="blk.0.attn_q.bias" in reader.tensors)
    _check_integer_ranges(config, {"hidden_size": 8192, "intermediate_size": 32768,
                                   "num_hidden_layers": 128, "num_attention_heads": 128,
                                   "num_key_value_heads": 128, "head_dim": 512,
                                   "max_position_embeddings": 262144, "vocab_size": 262144})
    return config


def _mapping(reader, arch, config):
    mapped = {}
    if arch == "qwen35":
        from transformers.core_model_loading import WeightConverter, WeightRenaming
        from transformers.integrations.gguf.gguf_conversion_mapping import GGUF_ARCHS

        transforms = GGUF_ARCHS[arch](config)
        rename = [item for item in transforms if isinstance(item, WeightRenaming)]
        convert = [item for item in transforms if isinstance(item, WeightConverter)]
        for source in reader.tensors:
            name = source
            for step in rename:
                name, _ = step.rename_source_key(name)
            if name.startswith("mtp."):
                continue
            ops = ()
            for step in convert:
                result, match = step.rename_source_key(name)
                if match is not None:
                    name, ops = result, tuple(step.operations)
                    break
            if name in mapped:
                raise ValueError(f"Duplicate GGUF mapping for {name}")
            mapped[name] = (source, ops)
    else:
        names = _COMMON_NAMES | (_GEMMA_NORMS if arch == "gemma3" else {})
        for source in reader.tensors:
            match = re.fullmatch(r"blk\.(\d+)\.([^.]+)\.(weight|bias)", source)
            if match and match[2] in names:
                mapped[f"model.layers.{match[1]}.{names[match[2]]}.{match[3]}"] = (source, ())
        for name, source in {"model.embed_tokens.weight": "token_embd.weight",
                             "model.norm.weight": "output_norm.weight", "lm_head.weight": "output.weight"}.items():
            if source in reader.tensors:
                mapped[name] = (source, ())
    mapped.setdefault("lm_head.weight", ("token_embd.weight", ()))
    return mapped


class DenseGGUFDecoder(LayerStreaming):
    def __init__(self, reader, *, device=None, dtype=None, max_seq_len=512, prefetching=True,
                 mmproj=None, clean_memory_per_layer=False, allow_large_models=False,
                 cpu_cache_mib=0):
        from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

        if mmproj is not None:
            raise ValueError("This GGUF architecture currently supports text only")
        if type(cpu_cache_mib) is not int or cpu_cache_mib < 0:
            raise ValueError("cpu_cache_mib must be a non-negative integer")
        self._cpu_cache = {}
        self._cpu_cache_remaining = cpu_cache_mib * 2**20
        self.reader = reader
        self.arch = reader.metadata["general.architecture"]
        reader.check_parameter_limit(allow_large_models)
        self._configure_runtime(device, dtype, prefetching, clean_memory_per_layer)
        settings = _config_values(reader, self.arch)
        if type(max_seq_len) is not int or not 0 < max_seq_len <= settings["max_position_embeddings"]:
            raise ValueError("max_seq_len is outside the checkpoint context range")
        self.max_seq_len = max_seq_len
        self.tokenizer, special_ids = _tokenizer_and_ids(reader.metadata, self.arch, max_seq_len, settings["vocab_size"])
        model_type = {"qwen35": "qwen3_5_text", "gemma3": "gemma3_text"}.get(self.arch, self.arch)
        self.config = AutoConfig.for_model(model_type, **(settings | special_ids))
        with init_empty_weights():
            self.model = AutoModelForCausalLM.from_config(self.config, trust_remote_code=False)
        self.model.eval()
        self.generation_config = GenerationConfig.from_model_config(self.config)
        self.model.generation_config = self.generation_config
        if self.arch == "llama" and "rope_freqs.weight" in reader.tensors:
            rotary = self.model.model.rotary_emb
            factors = reader.tensor("rope_freqs.weight", torch.float32)
            if factors.shape != rotary.inv_freq.shape or not torch.all(torch.isfinite(factors) & (factors > 0)):
                raise ValueError("Invalid Llama GGUF rotary factors")
            rotary.inv_freq = rotary.inv_freq / factors
            rotary.original_inv_freq = rotary.inv_freq.clone()
        for name, buffer in self.model.named_buffers():
            if not buffer.is_meta:
                set_module_tensor_to_device(self.model, name, self.device, value=buffer)
        self._patch_device_property()
        self._weights = _mapping(reader, self.arch, self.config)
        language = self.model.model
        self.layer_names = ["model.embed_tokens", *(f"model.layers.{i}" for i in range(len(language.layers))),
                            "model.norm", "lm_head"]
        layers = [language.embed_tokens, *language.layers, language.norm, self.model.lm_head]
        self._chunks = {}
        for prefix, layer in zip(self.layer_names, layers, strict=True):
            chunk = {}
            for parameter, weight in layer.named_parameters():
                name = f"{prefix}.{parameter}"
                if name not in self._weights:
                    raise ValueError(f"No GGUF source tensor for {name}")
                source, ops = self._weights[name]
                expected = tuple(weight.shape)
                if not ops and self.reader.tensors[source].shape != expected:
                    raise ValueError(f"GGUF shape mismatch for {source}: expected {expected}")
                chunk[name] = (source, ops, expected)
            self._chunks[prefix] = chunk
        self._streamed_set = set(range(len(layers)))
        for i, layer in enumerate(layers):
            layer._airllm_idx = i
            layer.register_forward_pre_hook(self._pre_hook)
            layer.register_forward_hook(self._post_hook, always_call=True)

    def load_layer_to_cpu(self, layer_name):
        cached = self._cpu_cache.get(layer_name)
        if cached is not None:
            return cached
        result = {}
        for name, (source, ops, expected) in self._chunks[layer_name].items():
            offset = self.arch == "gemma3" and source.endswith("norm.weight")
            dtype = torch.float32 if offset or ops else self.running_dtype
            weight = self.reader.tensor(source, dtype)
            if offset:
                weight = weight - 1
            if self.arch == "llama" and (".attn_q." in source or ".attn_k." in source):
                heads = self.config.num_attention_heads if ".attn_q." in source else self.config.num_key_value_heads
                weight = weight.reshape(heads, -1, 2, *weight.shape[1:]).transpose(1, 2).reshape(expected)
            for op in ops:
                weight = op.convert({name: weight}, [name], [name])[name]
            if tuple(weight.shape) != expected:
                raise ValueError(f"GGUF shape mismatch after conversion for {source}")
            result[name] = weight.to(self.running_dtype)
        if self._cpu_cache_remaining:
            # Count backing storage so a converted tensor view cannot exceed the budget.
            layer_bytes = sum(weight.untyped_storage().nbytes() for weight in result.values())
            if layer_bytes <= self._cpu_cache_remaining:
                self._cpu_cache[layer_name] = result
                self._cpu_cache_remaining -= layer_bytes
        return result

    def close(self):
        super().close()
        self._cpu_cache.clear()
