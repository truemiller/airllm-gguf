"""Read the GGUF v3 tensor types needed by the Qwen streaming loader."""

from math import prod
import mmap
import os
from pathlib import Path
import stat
import struct
from typing import NamedTuple

import numpy as np
import torch


_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
            6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_LAYOUTS = {0: (1, 4), 1: (1, 2), 2: (32, 18), 6: (32, 22), 8: (32, 34),
            12: (256, 144), 13: (256, 176), 14: (256, 210), 30: (1, 2)}
_HEADER_LIMIT = 128 * 2**20
_ARRAY_LIMIT = 524_288
_HEADER_ARRAY_VALUES_LIMIT = 2_000_000
_STRING_LIMIT = 2**20
_ENTRY_LIMIT = 4096


class TensorInfo(NamedTuple):
    shape: tuple
    kind: int
    offset: int


class GGUFReader:
    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise ValueError("Expected a regular local GGUF file")
        self.tensors = {}
        self.metadata = {}
        with self.path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Expected a regular local GGUF file")
            size = info.st_size
            array_values = 0

            def read(count):
                position = stream.tell()
                if count > size - position:
                    raise ValueError(f"Truncated GGUF: {self.path}")
                if position + count > _HEADER_LIMIT:
                    raise ValueError("GGUF header exceeds the supported size")
                data = stream.read(count)
                if len(data) != count:
                    raise ValueError(f"Truncated GGUF: {self.path}")
                return data

            def scalar(fmt):
                return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))[0]

            def value(kind):
                nonlocal array_values
                if kind == 8:
                    length = scalar("Q")
                    if length > _STRING_LIMIT:
                        raise ValueError("GGUF metadata string exceeds the supported size")
                    return read(length).decode("utf-8")
                if kind == 9:
                    element, count = scalar("I"), scalar("Q")
                    array_values += count
                    if (element not in _SCALARS and element != 8
                            or count > min(_ARRAY_LIMIT, size - stream.tell())
                            or array_values > _HEADER_ARRAY_VALUES_LIMIT):
                        raise ValueError("Invalid GGUF metadata array")
                    return [value(element) for _ in range(count)]
                if kind not in _SCALARS:
                    raise ValueError(f"Unsupported GGUF metadata type {kind}")
                return scalar(_SCALARS[kind])

            if read(4) != b"GGUF" or scalar("I") != 3:
                raise ValueError(f"Expected a little-endian GGUF v3 file: {self.path}")
            count, metadata_count = scalar("Q"), scalar("Q")
            if not 0 < count <= _ENTRY_LIMIT or metadata_count > _ENTRY_LIMIT:
                raise ValueError("GGUF directory exceeds the supported entry counts")
            seen = set()
            for _ in range(metadata_count):
                name = value(8)
                if name in seen:
                    raise ValueError("Duplicate GGUF metadata key")
                seen.add(name)
                value_type = scalar("I")
                if name == "tokenizer.chat_template":
                    if value_type != 8:
                        raise ValueError("Expected a string chat template")
                    value(value_type)
                    continue
                self.metadata[name] = value(value_type)
            if self.metadata.get("split.count", 1) != 1:
                raise ValueError("Split GGUF checkpoints are not supported")
            alignment = self.metadata.get("general.alignment", 32)
            if type(alignment) is not int or not 0 < alignment <= 4096 or alignment & (alignment - 1):
                raise ValueError("Invalid GGUF tensor alignment")
            for _ in range(count):
                name, rank = value(8), scalar("I")
                if name in self.tensors or not 1 <= rank <= 4:
                    raise ValueError(f"Invalid GGUF tensor entry: {name}")
                shape = tuple(scalar("Q") for _ in range(rank))[::-1]
                kind, offset = scalar("I"), scalar("Q")
                if kind not in _LAYOUTS:
                    raise ValueError(f"Unsupported GGUF tensor type {kind}: {name}")
                block, width = _LAYOUTS[kind]
                if not all(shape) or shape[-1] % block or offset % alignment:
                    raise ValueError(f"Invalid GGUF shape or offset: {name}")
                self.tensors[name] = TensorInfo(shape, kind, offset)
            self._start = (stream.tell() + alignment - 1) // alignment * alignment
            end = self._start
            for name, entry in sorted(self.tensors.items(), key=lambda item: item[1].offset):
                block, width = _LAYOUTS[entry.kind]
                start = self._start + entry.offset
                if start < end:
                    raise ValueError(f"Overlapping GGUF tensor: {name}")
                end = start + prod(entry.shape) // block * width
                if end > size:
                    raise ValueError(f"Truncated GGUF tensor: {name}")
            self._mapped = mmap.mmap(stream.fileno(), length=0, access=mmap.ACCESS_READ)

    def close(self):
        self._mapped.close()

    def check_parameter_limit(self, allow_large_models=False):
        count = sum(prod(tensor.shape) for tensor in self.tensors.values())
        if count >= 40_000_000_000 and not allow_large_models:
            raise ValueError(
                "GGUF contains 40 billion or more stored tensor elements. "
                "Set allow_large_models=True to try an otherwise compatible file at your own risk."
            )

    def tensor(self, name, dtype, *, index=None):
        shape, kind, offset = self.tensors[name]
        if index is not None:
            if len(shape) < 2 or not 0 <= index < shape[0]:
                raise ValueError(f"Invalid leading dimension index for {name}: {index}")
            shape = shape[1:]
        block, width = _LAYOUTS[kind]
        count = prod(shape) // block
        start = self._start + offset + (index or 0) * count * width
        raw = np.frombuffer(self._mapped, dtype=np.uint8, count=count * width, offset=start)
        result = torch.empty(prod(shape), dtype=dtype)
        # Bound temporary float32 and unpacked arrays, including for the output head.
        for first in range(0, count, 4096 * (256 // block)):
            last = min(count, first + 4096 * (256 // block))
            chunk = raw[first * width:last * width]
            values = _decode_cpu(chunk.reshape(-1, width), kind)
            result[first * block:last * block].copy_(torch.from_numpy(values.reshape(-1)))
        return result.reshape(shape)

    def slices(self, name, dtype, indices, device):
        entry = self.tensors[name]
        if len(entry.shape) < 2 or any(not 0 <= i < entry.shape[0] for i in indices):
            raise ValueError(f"Invalid leading dimension indices for {name}")
        block, width = _LAYOUTS[entry.kind]
        size = prod(entry.shape[1:]) // block * width
        start = self._start + entry.offset
        packed = np.stack([np.frombuffer(self._mapped, dtype=np.uint8, count=size,
                                         offset=start + i * size) for i in indices])
        shape = (len(indices), *entry.shape[1:])
        if device.type != "cuda" or entry.kind not in (12, 14):
            data = _decode_cpu(packed.reshape(-1, width), entry.kind)
            return torch.from_numpy(data.reshape(shape)).to(device=device, dtype=dtype)
        raw = torch.from_numpy(packed).to(device).reshape(-1, width)
        return _decode_cuda(raw, entry.kind).reshape(shape).to(dtype)


def _decode_cpu(raw, kind):
    if kind in (0, 1):
        return raw.view("<f4" if kind == 0 else "<f2").copy()
    if kind == 30:
        return (raw.view("<u2").astype("<u4") << 16).view("<f4")
    if kind in (2, 6, 8):
        delta = raw[:, :2].view("<f2").astype(np.float32)
        payload = raw[:, 2:]
        if kind == 8:
            return delta * payload.view(np.int8)
        low = payload[:, 4:] if kind == 6 else payload
        codes = np.concatenate((low & 15, low >> 4), axis=1).astype(np.int8)
        if kind == 6:
            high = np.unpackbits(payload[:, :4], axis=1, bitorder="little")
            codes += (high << 4).astype(np.int8)
        codes -= 16 if kind == 6 else 8
        return delta * codes
    return _decode_k(raw, kind)

def _decode_k(raw, kind):
    """Unpack GGML superblocks into float32 before converting to the model dtype."""
    if kind in (12, 13):
        scale = raw[:, :2].view("<f2").astype(np.float32)
        offset = raw[:, 2:4].view("<f2").astype(np.float32)
        a, b, packed = np.split(raw[:, 4:16], 3, axis=1)
        multipliers = np.concatenate((a & 63, (packed & 15) + ((a >> 6) * 16)), axis=1)
        minima = np.concatenate((b & 63, (packed >> 4) + ((b >> 6) * 16)), axis=1)
        qs = raw[:, 48 if kind == 13 else 16:].reshape(-1, 4, 32)
        qs = np.stack((qs & 15, qs >> 4), axis=2).reshape(-1, 8, 32)
        if kind == 13:
            high = raw[:, None, 16:48] >> np.arange(8, dtype=np.uint8)[None, :, None]
            qs |= (high & 1) << 4
        return (scale * multipliers)[:, :, None] * qs - (offset * minima)[:, :, None]
    low = raw[:, :128].reshape(-1, 2, 64)
    low = np.stack((low & 15, low >> 4), axis=2).reshape(-1, 2, 4, 32)
    high = raw[:, 128:192].reshape(-1, 2, 32)
    high = np.stack(tuple((high >> shift) & 3 for shift in (0, 2, 4, 6)), axis=2)
    qs = (low + 16 * high).reshape(-1, 16, 16).astype(np.int8) - 32
    scales = raw[:, 192:208].view(np.int8)
    delta = raw[:, 208:210].view("<f2").astype(np.float32)
    return (delta * scales)[:, :, None] * qs


def _decode_cuda(raw, kind):
    # Input is one packed expert matrix. Larger layer weights are unpacked in CPU chunks.
    if kind == 12:
        scale = raw[:, :2].view(torch.float16).float()
        offset = raw[:, 2:4].view(torch.float16).float()
        a, b, packed = raw[:, 4:16].split(4, dim=1)
        multipliers = torch.cat((a & 63, (packed & 15) + ((a >> 6) * 16)), dim=1)
        minima = torch.cat((b & 63, (packed >> 4) + ((b >> 6) * 16)), dim=1)
        qs = raw[:, 16:].reshape(-1, 4, 32)
        qs = torch.stack((qs & 15, qs >> 4), dim=2).reshape(-1, 8, 32)
        return (scale * multipliers).unsqueeze(-1) * qs - (offset * minima).unsqueeze(-1)
    low = raw[:, :128].reshape(-1, 2, 64)
    low = torch.stack((low & 15, low >> 4), dim=2).reshape(-1, 2, 4, 32)
    high = raw[:, 128:192].reshape(-1, 2, 32)
    high = torch.stack(tuple((high >> shift) & 3 for shift in (0, 2, 4, 6)), dim=2)
    qs = (low + 16 * high).reshape(-1, 16, 16).to(torch.int8) - 32
    scales = raw[:, 192:208].view(torch.int8)
    delta = raw[:, 208:210].view(torch.float16).float()
    return (delta * scales).unsqueeze(-1) * qs
