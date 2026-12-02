"""Prepare, debug, benchmark, train and sample the TinyStories decoder."""
import argparse
import hashlib
import time
from dataclasses import asdict
from pathlib import Path

import torch

from mini_llm.model import DecoderOnlyLM, QUICK_CONFIG, TRAIN_CONFIG
from mini_llm.pretraining import (
    batch, encode_complete_stories, evaluate, generate, loss_on, restore_model,
    save_atomic, update, verify_extension,
)
from mini_llm.tokenizer import BPETokenizer


ROOT = Path("runs/tinystories")
PROMPTS = ("Once upon a time", "One day, Lily", "The little dog")


def prepare(args):
    raw = args.tokenizer.read_bytes()
    tokenizer = BPETokenizer.from_json(raw)
    data = {"tokenizer_json": raw, "tokenizer_sha256": hashlib.sha256(raw).hexdigest()}
    for split, path in (("train", args.train), ("valid", args.valid)):
        data[split], count = encode_complete_stories(path, tokenizer)
        with path.open("rb") as stream:
            data[split + "_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        print(f"{split}: {count} stories, {len(data[split])} tokens, sha256={data[split + '_sha256']}")
    save_atomic(data, args.data)


def fresh_model(config, tokenizer, device):
    model = DecoderOnlyLM(tokenizer.vocab_size, config)
    # The tied embedding also supplies output logits. Keep their initial scale small.
    torch.nn.init.normal_(model.embedding.weight, std=0.02)
    return model.to(device)


def debug(data, device):
    tokenizer = BPETokenizer.from_json(data["tokenizer_json"])
    x, y = batch(data["train"], 0, 1, 16, device)
    assert torch.equal(x[:, 1:], y[:, :-1])
    for name, row in (("x", x), ("y", y)):
        ids = row[0].tolist()
        print(f"{name}: {ids}  {tokenizer.decode(ids)!r}")
    model = fresh_model(QUICK_CONFIG, tokenizer, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.015)
    initial = loss_on(model, x, y).item()
    for _ in range(300):
        update(model, optimizer, x, y)
    print(f"one batch, 300 steps: {initial:.5f} -> {loss_on(model, x, y).item():.5f}")


@torch.inference_mode()
def validate(state, data, device):
    if any(state["data"][key] != data[key] for key in ("valid_sha256", "tokenizer_sha256")):
        raise ValueError("Validation split or tokenizer differs from checkpoint")
    model, _ = restore_model(state, device)
    model.eval()
    tokens = data["valid"]
    total_loss = 0.0
    for start in range(0, len(tokens) - 1, model.context_length):
        window = tokens[start:start + model.context_length + 1].to(device=device, dtype=torch.long)
        loss = loss_on(model, window[:-1].unsqueeze(0), window[1:].unsqueeze(0))
        total_loss += loss.item() * (len(window) - 1)
    print(f"step={state['step']} validation_tokens={len(tokens)-1} validation_loss={total_loss/(len(tokens)-1):.5f}")


def train(args, data, device):
    tokenizer = BPETokenizer.from_json(data["tokenizer_json"])
    fingerprints = {key: data[key] for key in ("train_sha256", "valid_sha256", "tokenizer_sha256")}
    bench = args.command == "benchmark"
    width = args.batch_size * TRAIN_CONFIG.context_length
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    if not bench and (args.tokens <= 0 or args.tokens % width or args.save_every < 1):
        raise ValueError(f"Budget must be a positive multiple of {width} and save interval positive")
    step = 0
    if not bench and args.checkpoint.exists() and not args.resume:
        raise ValueError("Checkpoint exists. Use --resume or choose another output path.")
    if not bench and args.resume:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if state["batch_size"] != args.batch_size or state["config"] != asdict(TRAIN_CONFIG):
            raise ValueError("Batch size or model configuration differs from checkpoint")
        if state["data"] != fingerprints:
            if args.previous_data is None:
                raise ValueError("Data differs from checkpoint. Provide --previous-data to verify an extension.")
            previous = torch.load(args.previous_data, map_location="cpu", weights_only=True)
            verify_extension(previous, data, state, width)
            print(f"verified {len(previous['train'])} train prefix IDs")
        model, tokenizer = restore_model(state, device)
        optimizer = torch.optim.AdamW(model.parameters())
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        if args.tokens <= step * width:
            raise ValueError("Resume budget must exceed tokens already processed")
        print(f"resumed step={step} tokens={step * width}")
        del state
    else:
        model = fresh_model(TRAIN_CONFIG, tokenizer, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0007, weight_decay=0.01)
    length = TRAIN_CONFIG.context_length
    if bench:
        for i in range(6):
            if i == 2:
                start = time.perf_counter()
            loss = update(model, optimizer, *batch(data["train"], i, args.batch_size, length, device))
            loss.item()  # synchronize before timing the next step
        print(f"device={device} batch={args.batch_size} length={length} measured_tokens/s={4 * width / (time.perf_counter() - start):.0f}")
        return
    target = args.tokens // width
    print(f"device={device} target_tokens={args.tokens} tokens_per_step={width}", flush=True)
    while step < target:
        x, y = batch(data["train"], step, args.batch_size, length, device)
        update(model, optimizer, x, y)
        step += 1
        if step % args.save_every == 0 or step == target:
            metrics = {split: evaluate(model, data[split], args.batch_size, length, device)
                       for split in ("train", "valid")}
            save_atomic({
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step, "tokens": step * width, "budget": args.tokens,
                "config": asdict(TRAIN_CONFIG), "batch_size": args.batch_size,
                "data": fingerprints, "tokenizer_json": data["tokenizer_json"],
                "tokenizer_sha256": data["tokenizer_sha256"], "metrics": metrics,
            }, args.checkpoint)
            print(f"step={step} tokens={step * width} train={metrics['train']:.5f} valid={metrics['valid']:.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path, default=ROOT / "packed.pt")
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--train", type=Path, default=Path("data/raw/train.prefix"))
    prep.add_argument("--valid", type=Path, default=Path("data/raw/valid.prefix"))
    prep.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer.json")
    sub.add_parser("debug")
    bench = sub.add_parser("benchmark")
    training = sub.add_parser("train")
    for mode in (bench, training):
        mode.add_argument("--batch-size", type=int, default=4)
    training.add_argument("--tokens", type=int, required=True, help="total budget including resumed steps")
    training.add_argument("--resume", action="store_true")
    training.add_argument("--previous-data", type=Path, help="original packed data when extending the train stream")
    training.add_argument("--save-every", type=int, default=64)
    sampling = sub.add_parser("generate")
    validation = sub.add_parser("validate")
    for mode in (training, sampling, validation):
        mode.add_argument("--checkpoint", type=Path, default=ROOT / "english.pt")
    sampling.add_argument("--prompt", action="append")
    sampling.add_argument("--max-new-tokens", type=int, default=48)
    sampling.add_argument("--temperature", type=float, default=0.7)
    sampling.add_argument("--kv-cache", action="store_true", help="reuse rotated keys and values from the prefix")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(4)
    if args.command == "prepare":
        prepare(args)
    elif args.command == "generate":
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model, tokenizer = restore_model(state, args.device)
        for prompt in args.prompt or PROMPTS:
            suffix = generate(model, tokenizer, prompt, args.max_new_tokens, args.temperature, args.device,
                              use_cache=args.kv_cache)
            print(f"{prompt!r} -> {suffix!r}")
    else:
        data = torch.load(args.data, map_location="cpu", weights_only=True)
        if args.command == "debug":
            debug(data, args.device)
        elif args.command == "validate":
            state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            validate(state, data, args.device)
        else:
            train(args, data, args.device)


if __name__ == "__main__":
    main()
