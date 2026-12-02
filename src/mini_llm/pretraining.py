import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.nn import functional as F

from mini_llm.model import DecoderOnlyLM, ModelConfig
from mini_llm.tokenizer import BPETokenizer


def encode_complete_stories(path, tokenizer):
    """Keep only delimiter-terminated stories, including in byte-range downloads."""
    ids = []
    lines = []
    count = 0
    with path.open("rb") as source:
        for line in source:
            if line.strip() == b"<|endoftext|>":
                if lines:
                    story = b"".join(lines).decode("utf-8").rstrip("\r\n")
                    ids.extend(tokenizer.encode(story, add_eos=True))
                    count += 1
                    lines.clear()
            else:
                lines.append(line)
    if not count:
        raise ValueError(f"No complete stories in {path}")
    return torch.tensor(ids, dtype=torch.int32), count


def verify_extension(previous, data, state, width):
    if any(previous[key] != value for key, value in state["data"].items()):
        raise ValueError("Previous data does not match checkpoint")
    if (data["tokenizer_json"] != state["tokenizer_json"]
            or data["valid_sha256"] != previous["valid_sha256"]
            or not torch.equal(data["valid"], previous["valid"])):
        raise ValueError("Corpus extension requires the same tokenizer and validation split")
    old_length = len(previous["train"])
    if len(data["train"]) <= old_length or not torch.equal(data["train"][:old_length], previous["train"]):
        raise ValueError("New train stream must extend the previous token stream")
    if state["step"] > (old_length - 1) // width:
        raise ValueError("Cannot extend by absolute step after the train cursor has wrapped")


def batch(tokens, step, batch_size, length, device):
    width = batch_size * length
    batches = (tokens.numel() - 1) // width
    if batches < 1:
        raise ValueError(f"Need at least {width + 1} tokens for a batch")
    offset = (step % batches) * width
    window = tokens[offset:offset + width + 1].to(device=device, dtype=torch.long)
    return window[:-1].reshape(batch_size, length), window[1:].reshape(batch_size, length)


def loss_on(model, x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())


def update(model, optimizer, x, y):
    optimizer.zero_grad(set_to_none=True)
    loss = loss_on(model, x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.detach()


@torch.no_grad()
def evaluate(model, tokens, batch_size, length, device):
    model.eval()
    count = min(8, (len(tokens) - 1) // (batch_size * length))
    if count < 1:
        raise ValueError("Evaluation split is shorter than one batch")
    losses = [loss_on(model, *batch(tokens, i, batch_size, length, device)) for i in range(count)]
    model.train()
    return torch.stack(losses).mean().item()


def save_atomic(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def restore_model(state, device):
    raw = state["tokenizer_json"]
    if hashlib.sha256(raw).hexdigest() != state["tokenizer_sha256"]:
        raise ValueError("Tokenizer fingerprint mismatch")
    tokenizer = BPETokenizer.from_json(raw)
    model = DecoderOnlyLM(tokenizer.vocab_size, ModelConfig(**state["config"])).to(device)
    model.load_state_dict(state["model"])
    return model, tokenizer


@torch.inference_mode()
def generate(model, tokenizer, prompt, limit, temperature, device, *, use_cache=False):
    model.eval()
    ids = tokenizer.encode(prompt)
    if not ids or limit < 0 or temperature < 0:
        raise ValueError("Provide a nonempty prompt, nonnegative limit and temperature")
    if len(ids) + max(limit - 1, 0) > model.context_length:
        raise ValueError("The requested full prefix would exceed the model context")
    continuation = []
    cache = None
    for _ in range(limit):
        x = torch.tensor([ids if cache is None else ids[-1:]], device=device)
        if use_cache:
            logits, cache = model(x, past_key_values=cache, use_cache=True)
        else:
            logits = model(x)
        logits = logits[0, -1]
        if temperature == 0:
            token = logits.argmax().item()
        else:
            token = torch.multinomial((logits / temperature).softmax(-1), 1).item()
        if token == tokenizer.eos_id:
            break
        ids.append(token)
        continuation.append(token)
    return tokenizer.decode(continuation)
