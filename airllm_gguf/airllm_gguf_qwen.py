"""Stream local Qwen3-VL MoE GGUF checkpoints through the AirLLM hooks."""

from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from threading import Lock

from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
import torch
from torch import nn
from torch.nn import functional as F

from .gguf_reader import GGUFReader
from .streaming import LayerStreaming


_TEXT = "model.language_model"
_LAYER_WEIGHTS = {
    "attn_norm": "input_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "ffn_norm": "post_attention_layernorm",
    "ffn_gate_inp": "mlp.gate",
}

# The checkpoint supplies vocabulary data. It cannot supply template code.
_CHAT_TEMPLATE = r"""
{%- for message in messages -%}
{%- if message.role not in ['system', 'user', 'assistant'] -%}
{{- raise_exception('Supported roles: system, user and assistant') -}}
{%- endif -%}
{{- '<|im_start|>' + message.role + '\n' -}}
{%- if message.content is string -%}
{{- message.content -}}
{%- else -%}
{%- for item in message.content -%}
{%- if item.type == 'text' -%}
{{- item.text -}}
{%- elif item.type == 'image' -%}
{{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
{%- else -%}
{{- raise_exception('Supported content: text and image') -}}
{%- endif -%}
{%- endfor -%}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' -}}
{%- endif -%}
"""


def _tokenizer(metadata, limit):
    from tokenizers import AddedToken
    from transformers import Qwen2Tokenizer

    if metadata.get("tokenizer.ggml.pre") != "qwen2":
        raise ValueError("Expected the Qwen2 GGUF tokenizer")
    tokens = metadata["tokenizer.ggml.tokens"]
    id_keys = ("eos_token_id", "padding_token_id", "bos_token_id")
    for key in id_keys:
        index = metadata["tokenizer.ggml." + key]
        if type(index) is not int or not 0 <= index < len(tokens):
            raise ValueError(f"Invalid tokenizer {key}")
    eos = tokens[metadata["tokenizer.ggml.eos_token_id"]]
    pad = tokens[metadata["tokenizer.ggml.padding_token_id"]]
    bos = tokens[metadata["tokenizer.ggml.bos_token_id"]]
    tokenizer = Qwen2Tokenizer(
        vocab={token: i for i, token in enumerate(tokens)},
        merges=[tuple(pair.split(" ", 1)) for pair in metadata["tokenizer.ggml.merges"]],
        eos_token=eos, pad_token=pad,
        bos_token=bos if metadata.get("tokenizer.ggml.add_bos_token") else None,
        chat_template=_CHAT_TEMPLATE,
        model_max_length=limit,
    )
    tokenizer.add_tokens([
        AddedToken(token, special=True, normalized=False)
        for token, kind in zip(tokens, metadata["tokenizer.ggml.token_type"], strict=True)
        if kind in (3, 4)
    ], special_tokens=True)
    return tokenizer


def _text_config(reader):
    metadata = reader.metadata
    keys = {
        "hidden_size": "embedding_length",
        "intermediate_size": "feed_forward_length",
        "num_hidden_layers": "block_count",
        "num_attention_heads": "attention.head_count",
        "num_key_value_heads": "attention.head_count_kv",
        "head_dim": "attention.key_length",
        "rms_norm_eps": "attention.layer_norm_rms_epsilon",
        "max_position_embeddings": "context_length",
        "num_experts": "expert_count",
        "num_experts_per_tok": "expert_used_count",
        "moe_intermediate_size": "expert_feed_forward_length",
    }
    config = {key: metadata["qwen3vlmoe." + field] for key, field in keys.items()}
    limits = {
        "hidden_size": 8192, "intermediate_size": 32768, "num_hidden_layers": 128,
        "num_attention_heads": 128, "num_key_value_heads": 128, "head_dim": 512,
        "num_experts": 512, "num_experts_per_tok": 32, "moe_intermediate_size": 8192,
        "max_position_embeddings": 262144,
    }
    _check_integer_ranges(config, limits)
    if config["head_dim"] != metadata["qwen3vlmoe.attention.value_length"]:
        raise ValueError("Qwen GGUF requires equal attention key and value dimensions")
    rope = metadata["qwen3vlmoe.rope.dimension_sections"]
    if len(rope) not in (3, 4) or any(rope[3:]) or sum(rope) != config["head_dim"] // 2:
        raise ValueError(f"Unsupported Qwen GGUF rotary sections: {rope}")
    config.update(
        vocab_size=reader.tensors["token_embd.weight"].shape[0],
        tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "mrope_section": rope[:3],
                         "mrope_interleaved": True,
                         "rope_theta": metadata["qwen3vlmoe.rope.freq_base"]},
        eos_token_id=metadata["tokenizer.ggml.eos_token_id"],
        pad_token_id=metadata["tokenizer.ggml.padding_token_id"],
    )
    return config


class _RoutedExperts(nn.Module):
    def __init__(self, reader, layer, original, config):
        super().__init__()
        self.reader = reader
        self.names = tuple(f"blk.{layer}.ffn_{part}_exps.weight" for part in ("gate", "up", "down"))
        self.act_fn = original.act_fn
        expected = [(config.num_experts, config.moe_intermediate_size, config.hidden_size)] * 2
        expected += [(config.num_experts, config.hidden_size, config.moe_intermediate_size)]
        for name, shape in zip(self.names, expected):
            _check_shape(reader, name, shape)

    def forward(self, states, indices, weights):
        if states.shape[0] == 1 and indices.shape[-1] <= 8:
            group = indices[0].tolist()
            gate, up, down = (self.reader.slices(name, states.dtype, group, states.device)
                              for name in self.names)
            column = states.unsqueeze(-1).expand(len(group), -1, -1)
            activations = self.act_fn(gate.bmm(column)) * up.bmm(column)
            return (down.bmm(activations).squeeze(-1) * weights[0, :, None]).sum(dim=0, keepdim=True)

        output = torch.zeros_like(states)
        selected_experts = indices.unique().tolist()
        # Even if a long prompt hits every expert, only one group of weights stays live.
        for start in range(0, len(selected_experts), 8):
            group = selected_experts[start:start + 8]
            gate, up, down = (self.reader.slices(name, states.dtype, group, states.device)
                              for name in self.names)
            for i, expert in enumerate(group):
                token, slot = torch.where(indices == expert)
                selected = states[token]
                activations = self.act_fn(F.linear(selected, gate[i])) * F.linear(selected, up[i])
                output.index_add_(0, token, F.linear(activations, down[i]) * weights[token, slot, None])
            del gate, up, down
        return output


class _TokenEmbedding(nn.Embedding):
    def __init__(self, embedding, reader, dtype):
        super().__init__(embedding.num_embeddings, embedding.embedding_dim,
                         padding_idx=embedding.padding_idx, device="meta", dtype=dtype)
        self.reader = reader

    def forward(self, input_ids):
        tokens, inverse = input_ids.unique(return_inverse=True)
        rows = self.reader.slices("token_embd.weight", self.weight.dtype, tokens.tolist(), input_ids.device)
        return rows[inverse]


def _check_integer_ranges(config, limits):
    for key, maximum in limits.items():
        if type(config[key]) is not int or not 0 < config[key] <= maximum:
            raise ValueError(f"Unsupported size for {key}")


def _check_shape(reader, name, expected):
    actual = reader.tensors[name].shape
    if actual != tuple(expected):
        raise ValueError(f"Shape mismatch for {name}: expected {tuple(expected)}, got {actual}")


class AirLLMGGUFQwen(LayerStreaming):
    def __init__(self, path, *, device=None, dtype=None, max_seq_len=512, prefetching=True,
                 mmproj=None, clean_memory_per_layer=False):
        try:
            from transformers import GenerationConfig, Qwen3VLMoeConfig
        except ImportError as error:
            raise ImportError("Install the Transformers version specified by AirLLM GGUF") from error

        self.reader = GGUFReader(path)
        architecture = self.reader.metadata.get("general.architecture")
        if architecture != "qwen3vlmoe":
            raise ValueError(f"Unsupported AirLLM GGUF architecture: {architecture!r}")
        text = _text_config(self.reader)
        if type(max_seq_len) is not int or not 0 < max_seq_len <= text["max_position_embeddings"]:
            raise ValueError("max_seq_len is outside the checkpoint context range")
        self.max_seq_len = max_seq_len
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("AirLLM GGUF supports CPU and CUDA devices")
        self.running_dtype = dtype or (torch.float32 if self.device.type == "cpu" else torch.bfloat16)
        self.dtype = self.running_dtype
        self.clean_memory_per_layer = clean_memory_per_layer
        self.prefetching = prefetching
        self._prefetch_future = None
        self._prefetched_idx = None
        self._executor = None
        self._request_lock = Lock()
        self._closed = False
        self.tokenizer = _tokenizer(self.reader.metadata, max_seq_len)
        self.projector = GGUFReader(mmproj) if mmproj is not None else None
        vision = (self._vision_config(text["hidden_size"]) if self.projector is not None
                  else {"out_hidden_size": text["hidden_size"]})
        self.config = Qwen3VLMoeConfig(
            text_config=text, vision_config=vision,
            **{f"{name}_token_id": self.tokenizer.convert_tokens_to_ids(f"<|{token}|>")
               for name, token in {"image": "image_pad", "video": "video_pad",
                                   "vision_start": "vision_start", "vision_end": "vision_end"}.items()},
        )
        self.generation_config = GenerationConfig.from_model_config(self.config)
        # The Qwen chat template can finish with either end-of-turn or end-of-text.
        self.generation_config.eos_token_id = list(dict.fromkeys(
            [text["eos_token_id"], self.tokenizer.convert_tokens_to_ids("<|endoftext|>")]
        ))
        self.layer_names = [f"{_TEXT}.embed_tokens"] + [
            f"{_TEXT}.layers.{i}" for i in range(text["num_hidden_layers"])
        ] + [f"{_TEXT}.norm", "lm_head"]
        self.model = self._instantiate_on_meta("sdpa")
        self.model.eval()
        self.model.generation_config = self.generation_config
        for name, buffer in self.model.named_buffers():
            if not buffer.is_meta:
                set_module_tensor_to_device(self.model, name, self.device, value=buffer)
        self._patch_device_property()
        language = self.model.model.language_model
        self.layers = [language.embed_tokens, *language.layers, language.norm, self.model.lm_head]
        self._mapping = {
            self.layer_names[0]: {"weight": "token_embd.weight"},
            self.layer_names[-2]: {"weight": "output_norm.weight"},
            "lm_head": {"weight": "output.weight" if "output.weight" in self.reader.tensors else "token_embd.weight"},
        }
        for i, (name, layer) in enumerate(zip(self.layer_names[1:-2], self.layers[1:-2])):
            layer.mlp.experts = _RoutedExperts(self.reader, i, layer.mlp.experts, self.config.text_config)
            self._mapping[name] = {target + ".weight": f"blk.{i}.{source}.weight"
                                   for source, target in _LAYER_WEIGHTS.items()}
        for name, layer in zip(self.layer_names, self.layers):
            params = dict(layer.named_parameters())
            mapping = self._mapping[name]
            if params.keys() != mapping.keys():
                raise ValueError(f"Qwen GGUF parameter mismatch for {name}: {params.keys() ^ mapping.keys()}")
            for parameter, source in mapping.items():
                _check_shape(self.reader, source, params[parameter].shape)
        self.model.model.language_model.embed_tokens = _TokenEmbedding(
            self.layers[0], self.reader, self.running_dtype)
        self.layers[0] = self.model.model.language_model.embed_tokens
        self._install_streaming_hooks()
        self._vision_weights = self._map_vision() if self.projector is not None else {}
        self.model.model.visual.register_forward_pre_hook(self._load_vision)
        self.model.model.visual.register_forward_hook(self._evict_vision, always_call=True)

    def _vision_config(self, text_width):
        meta = self.projector.metadata
        if meta.get("general.architecture") != "clip" or meta.get("clip.projector_type") != "qwen3vl_merger":
            raise ValueError("Expected a Qwen3-VL vision projector GGUF")
        flags = meta["clip.vision.is_deepstack_layers"]
        indexes = [i for i, is_deepstack in enumerate(flags) if is_deepstack]
        if len(indexes) != self.reader.metadata["qwen3vlmoe.n_deepstack_layers"]:
            raise ValueError("Vision projector does not match the Qwen GGUF DeepStack configuration")
        config = {
            "depth": meta["clip.vision.block_count"],
            "hidden_size": meta["clip.vision.embedding_length"],
            "intermediate_size": meta["clip.vision.feed_forward_length"],
            "num_heads": meta["clip.vision.attention.head_count"],
            "patch_size": meta["clip.vision.patch_size"],
            "spatial_merge_size": meta["clip.vision.spatial_merge_size"],
            "out_hidden_size": meta["clip.vision.projection_dim"],
            "num_position_embeddings": self.projector.tensors["v.position_embd.weight"].shape[0],
            "deepstack_visual_indexes": indexes,
        }
        _check_integer_ranges(config, {
            "depth": 64, "hidden_size": 4096, "intermediate_size": 16384, "num_heads": 64,
            "patch_size": 64, "spatial_merge_size": 4, "out_hidden_size": 8192,
            "num_position_embeddings": 16384,
        })
        if len(flags) != config["depth"] or config["out_hidden_size"] != text_width:
            raise ValueError("Unsupported GGUF vision dimensions")
        return config

    @cached_property
    def processor(self):
        if self.projector is None:
            raise ValueError("Pass mmproj= to use the Qwen3-VL processor")
        from transformers import Qwen2VLImageProcessor, Qwen3VLProcessor, Qwen3VLVideoProcessor

        meta = self.projector.metadata
        vision = self.config.vision_config
        settings = {
            "patch_size": vision.patch_size, "temporal_patch_size": vision.temporal_patch_size,
            "merge_size": vision.spatial_merge_size,
            "image_mean": meta["clip.vision.image_mean"], "image_std": meta["clip.vision.image_std"],
        }
        return Qwen3VLProcessor(
            image_processor=Qwen2VLImageProcessor(**settings),
            video_processor=Qwen3VLVideoProcessor(**settings),
            tokenizer=self.tokenizer,
            chat_template=self.tokenizer.chat_template,
        )

    def _map_vision(self):
        config = self.config.vision_config
        if config.out_hidden_size != self.config.text_config.hidden_size:
            raise ValueError("Vision projector output width does not match the language model")
        mapping = {
            "patch_embed.proj.bias": "v.patch_embd.bias",
            "patch_embed.proj.weight": ("v.patch_embd.weight", "v.patch_embd.weight.1"),
            "pos_embed.weight": "v.position_embd.weight",
        }

        def add(target_prefix, source_prefix, pairs):
            for target, source in pairs.items():
                for suffix in (".bias", ".weight"):
                    mapping[target_prefix + target + suffix] = source_prefix + source + suffix

        for i in range(config.depth):
            add(f"blocks.{i}.", f"v.blk.{i}.", {
                "norm1": "ln1", "norm2": "ln2", "attn.qkv": "attn_qkv",
                "attn.proj": "attn_out", "mlp.linear_fc1": "ffn_up", "mlp.linear_fc2": "ffn_down",
            })
        add("merger.", "", {"norm": "v.post_ln", "linear_fc1": "mm.0", "linear_fc2": "mm.2"})
        for i, block in enumerate(config.deepstack_visual_indexes):
            add(f"deepstack_merger_list.{i}.", f"v.deepstack.{block}.",
                {"norm": "norm", "linear_fc1": "fc1", "linear_fc2": "fc2"})
        parameters = dict(self.model.model.visual.named_parameters())
        if parameters.keys() != mapping.keys():
            raise ValueError(f"Qwen projector parameter mismatch: {parameters.keys() ^ mapping.keys()}")
        for target, source in mapping.items():
            shape = tuple(parameters[target].shape)
            if isinstance(source, tuple):
                for part in source:
                    _check_shape(self.projector, part, shape[:2] + shape[3:])
            else:
                _check_shape(self.projector, source, shape)
        return mapping

    def _load_vision(self, module, args):
        if self.projector is None:
            raise ValueError("Pass mmproj= to load the matching Qwen3-VL vision projector")
        for target, source in self._vision_weights.items():
            if isinstance(source, tuple):
                parts = [self.projector.tensor(part, self.running_dtype) for part in source]
                weight = torch.stack(parts, dim=2)
            else:
                weight = self.projector.tensor(source, self.running_dtype)
            set_module_tensor_to_device(module, target, self.device, value=weight)

    def _evict_vision(self, module, args, output):
        for name in self._vision_weights:
            set_module_tensor_to_device(module, name, "meta")

    def _instantiate_on_meta(self, attn_implementation):
        from transformers import Qwen3VLMoeForConditionalGeneration

        self.config._attn_implementation = attn_implementation
        with init_empty_weights():
            return Qwen3VLMoeForConditionalGeneration(self.config)

    def _install_streaming_hooks(self):
        self._streamed_indices = range(1, len(self.layers))
        self._streamed_set = set(self._streamed_indices)
        for idx, layer in enumerate(self.layers):
            layer._airllm_idx = idx
            layer.register_forward_pre_hook(self._pre_hook)
            layer.register_forward_hook(self._post_hook, always_call=True)

    def load_layer_to_cpu(self, layer_name):
        return {f"{layer_name}.{parameter}": self.reader.tensor(source, self.running_dtype)
                for parameter, source in self._mapping[layer_name].items()}

    def _run(self, function, *args, **kwargs):
        # The executor and prefetch state belong to a single forward or generation request.
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("This AirLLM GGUF model already has an active request")
        try:
            if self._closed:
                raise RuntimeError("This AirLLM GGUF model is closed")
            if self.prefetching:
                self._executor = ThreadPoolExecutor(max_workers=1)
            with torch.inference_mode():
                return function(*args, **kwargs)
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)
                self._executor = None
            self._prefetch_future = None
            self._prefetched_idx = None
            self._request_lock.release()

    def close(self):
        """Release the local file mappings once the current request is finished."""
        with self._request_lock:
            if self._closed:
                return
            self.reader.close()
            if self.projector is not None:
                self.projector.close()
            self._closed = True

    def generate(self, *args, **kwargs):
        inputs = kwargs.get("input_ids", kwargs.get("inputs", args[0] if args else None))
        embeds = kwargs.get("inputs_embeds")
        prompt = inputs.shape[-1] if isinstance(inputs, torch.Tensor) else (
            embeds.shape[-2] if isinstance(embeds, torch.Tensor) else 1)
        config = kwargs.get("generation_config") or self.generation_config
        budget = kwargs.get("max_new_tokens", config.max_new_tokens)
        length = kwargs.get("max_length")
        if (prompt >= self.max_seq_len or budget is not None and prompt + budget > self.max_seq_len
                or budget is None and length is not None and length > self.max_seq_len):
            raise ValueError("Requested generation exceeds max_seq_len")
        if budget is None and length is None:
            kwargs["max_new_tokens"] = min(config.max_length or 20, self.max_seq_len - prompt)
        return self._run(self.model.generate, *args, **kwargs)

    def forward(self, *args, **kwargs):
        return self._run(self.model, *args, **kwargs)

    __call__ = forward
