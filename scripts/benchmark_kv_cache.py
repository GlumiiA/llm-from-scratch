"""Measure prompt latency and greedy decode throughput with and without a KV-cache."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from mini_llm.pretraining import restore_model


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def measure(model, prompt, steps, cached, device):
    synchronize(device)
    start = perf_counter()
    if cached:
        logits, cache = model(prompt, use_cache=True)
    else:
        logits = model(prompt)
    synchronize(device)
    prefill = perf_counter() - start

    # Feed the prediction from prefill into the first decode step.
    prefix = prompt
    start = perf_counter()
    for _ in range(steps):
        token = logits[:, -1].argmax(dim=-1, keepdim=True)
        if cached:
            logits, cache = model(token, past_key_values=cache, use_cache=True)
        else:
            prefix = torch.cat((prefix, token), dim=1)
            logits = model(prefix)
    synchronize(device)
    decode = perf_counter() - start
    size = sum(t.nbytes for pair in cache for t in pair) if cached else 0
    return prefill, decode, size


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/tinystories/english-step4096.pt"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--lengths", nargs="+", type=int, default=[16, 96, 240])
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(args.steps, args.warmup, args.repeats, *args.lengths) < 1:
        parser.error("lengths, steps, warmup and repeats must be positive")
    if args.device == "cpu":
        torch.set_num_threads(4)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model, tokenizer = restore_model(state, args.device)
    model.eval()
    if max(args.lengths) + args.steps > model.context_length:
        parser.error("prompt and decode steps must fit in the context")
    base = tokenizer.encode("Once upon a time there was a little girl named Lily. ")
    print(f"device={args.device} checkpoint_step={state['step']} dtype={model.embedding.weight.dtype}")
    print("prompt mode prefill_ms decode_tokens/s final_cache_KiB")
    for length in args.lengths:
        ids = (base * ((length + len(base) - 1) // len(base)))[:length]
        prompt = torch.tensor([ids], device=args.device)
        samples = {False: [], True: []}
        for repeat in range(args.warmup + args.repeats):
            for cached in (bool(repeat % 2), not bool(repeat % 2)):
                result = measure(model, prompt, args.steps, cached, args.device)
                if repeat >= args.warmup:
                    samples[cached].append(result)
        for cached, runs in samples.items():
            prefill, decode, size = zip(*runs)
            mode = "cache" if cached else "full"
            print(f"{length} {mode} {1000 * median(prefill):.2f} {args.steps / median(decode):.1f} {size[0] / 1024:.0f}",
                  flush=True)


if __name__ == "__main__":
    main()
