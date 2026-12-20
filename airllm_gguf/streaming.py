"""GGUF-only adaptation of AirLLM's Apache-2.0 layer hooks."""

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
        module.to("meta")
        if self.clean_memory_per_layer and self.device.type == "cuda":
            torch.cuda.empty_cache()
        return output
