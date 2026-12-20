import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from airllm_gguf import AutoModel
from airllm_gguf.airllm_gguf_qwen import _RoutedExperts
from airllm_gguf.decoder import DenseGGUFDecoder
from airllm_gguf.gguf_reader import GGUFReader, TensorInfo, _decode_cpu, _decode_cuda, _decode_k


def _string(text):
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


class TestGGUFStreaming(unittest.TestCase):
    def test_dense_cache_reuses_only_layers_that_fit_and_releases_them(self):
        model = DenseGGUFDecoder.__new__(DenseGGUFDecoder)
        model.arch = "qwen3"
        model.running_dtype = torch.float32
        model._cpu_cache = {}
        model._cpu_cache_remaining = 16
        model._chunks = {
            layer: {f"{layer}.weight": (layer, (), (4,))}
            for layer in ("first", "second")
        }
        model.reader = SimpleNamespace(tensor=Mock(side_effect=lambda *args: torch.zeros(4)))
        first = model.load_layer_to_cpu("first")
        self.assertIs(model.load_layer_to_cpu("first"), first)
        self.assertEqual(model._cpu_cache_remaining, 0)
        second = model.load_layer_to_cpu("second")
        self.assertIsNot(model.load_layer_to_cpu("second"), second)
        self.assertEqual(model.reader.tensor.call_count, 3)
        with patch("airllm_gguf.streaming.LayerStreaming.close") as close:
            model.close()
            close.assert_called_once()
        self.assertEqual(model._cpu_cache, {})

    def test_local_path_dispatches_before_hub_lookup(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.gguf"
            path.touch()
            with patch("airllm_gguf.GGUFReader") as read, patch("airllm_gguf.AirLLMGGUFQwen") as loader:
                read.return_value.metadata = {"general.architecture": "qwen3vlmoe"}
                AutoModel.from_pretrained(path, device="cpu")
                loader.assert_called_once_with(path, _reader=read.return_value, device="cpu")
            with self.assertRaisesRegex(ValueError, "existing local"):
                AutoModel.from_pretrained("org/remote-model")

    def test_directory_requires_an_unambiguous_main_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "model.gguf"
            path.touch()
            (root / "model.mmproj-f16.gguf").touch()
            with patch("airllm_gguf.GGUFReader") as read, patch("airllm_gguf.DenseGGUFDecoder") as loader:
                read.return_value.metadata = {"general.architecture": "qwen3"}
                AutoModel.from_pretrained(root)
                read.assert_called_once_with(path)
                loader.assert_called_once_with(read.return_value)
            (root / "model-f16.gguf").touch()
            with self.assertRaisesRegex(ValueError, "no unique model"):
                AutoModel.from_pretrained(root)

    def test_unknown_architecture_closes_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.gguf"
            path.touch()
            with patch("airllm_gguf.GGUFReader") as read:
                read.return_value.metadata = {"general.architecture": "unsupported"}
                with self.assertRaisesRegex(ValueError, "Unsupported GGUF architecture"):
                    AutoModel.from_pretrained(path)
                read.return_value.close.assert_called_once()

    def test_40b_limit_is_checked_without_reading_weights(self):
        reader = GGUFReader.__new__(GGUFReader)
        reader.tensors = {"weight": TensorInfo((200_000, 200_000), 12, 0)}
        with self.assertRaisesRegex(ValueError, "40 billion"):
            reader.check_parameter_limit()
        reader.check_parameter_limit(allow_large_models=True)

    def test_small_block_quants_decode_order_and_signed_values(self):
        delta = np.array([0.5], dtype="<f2").view(np.uint8)
        q4 = np.concatenate([delta, np.full(16, 0xC2, dtype=np.uint8)])
        np.testing.assert_array_equal(_decode_cpu(q4[None, :], 2)[0], [-3] * 16 + [2] * 16)
        q5 = np.concatenate([delta, [255, 255, 0, 0], np.full(16, 0xC2, dtype=np.uint8)]).astype(np.uint8)
        np.testing.assert_array_equal(_decode_cpu(q5[None, :], 6)[0], [1] * 16 + [-2] * 16)
        q8 = np.concatenate([delta, np.arange(-16, 16, dtype=np.int8).view(np.uint8)])
        np.testing.assert_array_equal(_decode_cpu(q8[None, :], 8)[0], np.arange(-16, 16) * 0.5)

    def test_reader_discards_checkpoint_chat_template(self):
        header = b"GGUF" + struct.pack("<IQQ", 3, 1, 1)
        header += _string("tokenizer.chat_template") + struct.pack("<I", 8) + _string("ignored")
        header += _string("weight") + struct.pack("<IQIQ", 1, 1, 0, 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.gguf"
            path.write_bytes(header + bytes(-len(header) % 32) + struct.pack("<f", 1))
            reader = GGUFReader(path)
            self.assertNotIn("tokenizer.chat_template", reader.metadata)
            reader.close()

    def test_reader_indexes_and_slices_experts(self):
        header = b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
        header += _string("packed") + struct.pack("<IQQQIQ", 3, 3, 2, 4, 0, 0)
        data = np.arange(24, dtype="<f4").reshape(4, 2, 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.gguf"
            encoded = header + bytes(-len(header) % 32) + data.tobytes()
            path.write_bytes(encoded)
            reader = GGUFReader(path)
            torch.testing.assert_close(reader.tensor("packed", torch.float32, index=2),
                                       torch.from_numpy(data[2]))
            reader.close()
            path.write_bytes(encoded[:-1])
            with self.assertRaisesRegex(ValueError, "Truncated"):
                GGUFReader(path)

    def test_q4k_decodes_scale_min_and_nibble_order(self):
        raw = np.zeros((1, 144), dtype=np.uint8)
        raw[:, :4] = np.array([0.5, 0.25], dtype="<f2").view(np.uint8)
        raw[:, 4:8] = [65, 66, 67, 68]
        raw[:, 8:12] = [129, 130, 131, 132]
        raw[:, 12:16] = 0x23
        raw[:, 16:] = 0x53
        quant = np.array([3, 5] * 4)
        scales = np.array([1, 2, 3, 4] + [19] * 4)
        minima = np.array([1, 2, 3, 4] + [34] * 4)
        expected = 0.5 * quant * scales - 0.25 * minima
        np.testing.assert_array_equal(_decode_k(raw, 12).reshape(8, 32),
                                      np.repeat(expected[:, None], 32, axis=1))

    def test_q5k_adds_the_high_bit_to_the_right_subblocks(self):
        raw = np.zeros((1, 176), dtype=np.uint8)
        raw[:, :2] = np.array([1], dtype="<f2").view(np.uint8)
        raw[:, 4:8] = 1
        raw[:, 12:16] = 1
        raw[:, 16:48] = 0b10100101
        raw[:, 48:] = 0x53
        expected = np.array([19, 5, 19, 5, 3, 21, 3, 21])
        np.testing.assert_array_equal(_decode_cpu(raw, 13).reshape(8, 32),
                                      np.repeat(expected[:, None], 32, axis=1))

    def test_q6k_decodes_signed_scales_and_bit_planes(self):
        raw = np.zeros((1, 210), dtype=np.uint8)
        raw[:, :128] = 0x21
        raw[:, 128:192] = 0xE4
        raw[:, 192:208] = np.arange(-8, 8, dtype=np.int8).view(np.uint8)
        raw[:, 208:] = np.array([0.5], dtype="<f2").view(np.uint8)
        expected = np.tile(np.repeat([-31, -15, 2, 18], 2), 2) * np.arange(-8, 8) * 0.5
        np.testing.assert_array_equal(_decode_k(raw, 14).reshape(16, 16),
                                      np.repeat(expected[:, None], 16, axis=1))

    def test_torch_dequantisation_matches_cpu_reader(self):
        random = np.random.default_rng(42)
        for kind, width, delta_offset in [(12, 144, 0), (14, 210, 208)]:
            with self.subTest(kind=kind):
                raw = random.integers(0, 256, (23, width), dtype=np.uint8)
                raw[:, delta_offset:delta_offset + 2] = np.array([0.125], dtype="<f2").view(np.uint8)
                if kind == 12:
                    raw[:, 2:4] = np.array([0.25], dtype="<f2").view(np.uint8)
                torch.testing.assert_close(_decode_cuda(torch.from_numpy(raw), kind),
                                           torch.from_numpy(_decode_k(raw, kind)))

    def test_only_selected_experts_are_read_and_outputs_match(self):
        names = [f"blk.0.ffn_{kind}_exps.weight" for kind in ("gate", "up", "down")]
        random = torch.Generator().manual_seed(42)
        matrices = {name: torch.randn(4, 3 if i < 2 else 2, 2 if i < 2 else 3, generator=random)
                    for i, name in enumerate(names)}
        reader = SimpleNamespace(tensors={name: SimpleNamespace(shape=tensor.shape)
                                          for name, tensor in matrices.items()})
        reads = []

        def read(name, dtype, group, device):
            reads.extend((name, expert) for expert in group)
            return matrices[name][group].to(device=device, dtype=dtype)

        config = SimpleNamespace(num_experts=4, moe_intermediate_size=3, hidden_size=2)
        reader.slices = read
        experts = _RoutedExperts(reader, 0, SimpleNamespace(act_fn=nn.SiLU()), config)
        states = torch.randn(3, 2, generator=random)
        indices = torch.tensor([[0, 2], [2, 0], [2, 0]])
        weights = torch.tensor([[0.75, 0.25], [0.6, 0.4], [0.9, 0.1]])
        expected = torch.zeros_like(states)
        for row, slots in enumerate(indices.tolist()):
            for slot, expert in enumerate(slots):
                gate, up, down = (matrices[name][expert] for name in names)
                hidden = F.silu(F.linear(states[row], gate)) * F.linear(states[row], up)
                expected[row] += weights[row, slot] * F.linear(hidden, down)
        torch.testing.assert_close(experts(states, indices, weights), expected)
        self.assertCountEqual(reads, [(name, expert) for expert in (0, 2) for name in names])
        torch.testing.assert_close(experts(states[:1], indices[:1], weights[:1]), expected[:1])
