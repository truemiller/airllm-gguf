"""Run supported local GGUF checkpoints with the AirLLM streaming schedule."""

from pathlib import Path

from .airllm_gguf_qwen import AirLLMGGUFQwen

__all__ = ["AutoModel"]


class AutoModel:
    @staticmethod
    def from_pretrained(path, **options):
        path = Path(path)
        if path.is_dir():
            models = [item for item in path.iterdir() if item.is_file()
                      and item.suffix.lower() == ".gguf" and "mmproj" not in item.stem.lower()]
            if len(models) != 1:
                raise ValueError("Pass the GGUF model file directly when its directory has no unique model")
            path = models[0]
        if path.suffix.lower() != ".gguf" or not path.is_file():
            raise ValueError("Pass an existing local .gguf model file")
        return AirLLMGGUFQwen(path, **options)
