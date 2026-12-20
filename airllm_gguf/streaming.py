"""GGUF-only adaptation of AirLLM's Apache-2.0 layer hooks."""

from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import torch
from accelerate.utils import set_module_tensor_to_device


class LayerStreaming:
    def _patch_device_property(self):
        running_device = self.device
        running_dtype = self.running_dtype
        base = type(self.model)

        class RuntimeModel(base):
            @property
            def device(self):
                return running_device

            @property
            def dtype(self):
                return running_dtype

        self.model.__class__ = RuntimeModel

    def _pre_hook(self, module, _args):
        idx = module._airllm_idx
        if self._prefetch_future is not None and self._prefetched_idx == idx:
            state = self._prefetch_future.result()
            self._prefetch_future = None
        else:
            state = self.load_layer_to_cpu(self.layer_names[idx])

        for name, value in state.items():
            set_module_tensor_to_device(self.model, name, self.device, value=value, dtype=self.running_dtype)

        if self._executor is not None and idx + 1 in self._streamed_set:
            self._prefetched_idx = idx + 1
            self._prefetch_future = self._executor.submit(self.load_layer_to_cpu, self.layer_names[idx + 1])

    def _post_hook(self, module, _args, output):
        for name, parameter in module.named_parameters():
            if not parameter.is_meta:
                set_module_tensor_to_device(module, name, "meta")
        if self.clean_memory_per_layer and self.device.type == "cuda":
            torch.cuda.empty_cache()
        return output

    def _configure_runtime(self, device, dtype, prefetching, clean_memory_per_layer):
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
            if getattr(self, "projector", None) is not None:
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
