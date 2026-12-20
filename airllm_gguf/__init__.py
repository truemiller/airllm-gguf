"""Run supported local GGUF checkpoints with the AirLLM streaming schedule."""

from pathlib import Path

from .airllm_gguf_qwen import AirLLMGGUFQwen
from .decoder import TEXT_ARCHITECTURES, DenseGGUFDecoder
from .gguf_reader import GGUFReader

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
        reader = GGUFReader(path)
        try:
            architecture = reader.metadata.get("general.architecture")
            if architecture == "qwen3vlmoe":
                return AirLLMGGUFQwen(path, _reader=reader, **options)
            if architecture in TEXT_ARCHITECTURES:
                return DenseGGUFDecoder(reader, **options)
            supported = ", ".join(sorted(TEXT_ARCHITECTURES | {"qwen3vlmoe"}))
            raise ValueError(f"Unsupported GGUF architecture {architecture!r}. Supported: {supported}")
        except BaseException:
            reader.close()
            raise
