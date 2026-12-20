"""Measure streamed Qwen GGUF generation in a dedicated process."""

import argparse
import json
from time import perf_counter

import torch

from airllm_gguf import AutoModel


class TokenTimes:
    def __init__(self):
        self.times = []
        self.tokens = 0
        self._prompt = True

    def put(self, token_ids):
        if self._prompt:
            self._prompt = False
            return
        self.tokens += token_ids.numel()
        self.times.append(perf_counter())

    def end(self):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--mmproj")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cpu-cache-mib", type=int, default=0,
                        help="Decoded weight cache in system RAM for dense models")
    parser.add_argument("--max-vram-gib", type=float, help="PyTorch allocator cap for this process")
    args = parser.parse_args()
    if args.cpu_cache_mib < 0:
        parser.error("--cpu-cache-mib must be non-negative")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if args.max_vram_gib is not None:
        if not cuda or args.max_vram_gib <= 0:
            parser.error("--max-vram-gib requires CUDA and a positive number")
        capacity = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(args.max_vram_gib * 2**30 / capacity, 1), device)

    start = perf_counter()
    cache_options = {"cpu_cache_mib": args.cpu_cache_mib} if args.cpu_cache_mib else {}
    model = AutoModel.from_pretrained(args.model, device=device, mmproj=args.mmproj,
                                      max_seq_len=args.context, **cache_options)
    try:
        print(json.dumps({"open_seconds": round(perf_counter() - start, 3)}), flush=True)
        question = "What is the capital of France? Give only the city name."
        if args.mmproj:
            from PIL import Image

            messages = [{"role": "user", "content": [{"type": "image"}, {
                "type": "text", "text": "What colour is the image? One word.",
            }]}]
            prompt = model.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image = Image.new("RGB", (64, 64), "blue")
            inputs = model.processor(text=[prompt], images=[image], return_tensors="pt")
        else:
            prompt = model.tokenizer.apply_chat_template(
                [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
            inputs = model.tokenizer(prompt, return_tensors="pt")
        inputs = inputs.to(device)
        prompt_tokens = inputs.input_ids.shape[-1]
        for trial in range(1, args.repeat + 1):
            stream = TokenTimes()
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            result = model.generate(**inputs, max_new_tokens=args.tokens, min_new_tokens=args.tokens,
                                    do_sample=False, streamer=stream)
            elapsed = perf_counter() - start
            decode = stream.times[-1] - stream.times[0]
            stats = {
                "trial": trial,
                "prompt_tokens": prompt_tokens,
                "output_tokens": stream.tokens,
                "first_token_seconds": round(stream.times[0] - start, 3),
                "total_seconds": round(elapsed, 3),
                "decode_tokens_per_second": round((stream.tokens - 1) / decode, 3) if decode else None,
                "text": model.tokenizer.decode(result[0, prompt_tokens:], skip_special_tokens=True),
                "resident_parameter_count_after": sum(not p.is_meta for p in model.model.parameters()),
            }
            if cuda:
                stats.update(
                    peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / 2**20),
                    peak_reserved_mib=round(torch.cuda.max_memory_reserved(device) / 2**20),
                )
            print(json.dumps(stats), flush=True)
    finally:
        model.close()


if __name__ == "__main__":
    main()
