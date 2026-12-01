import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import torch

from mini_llm.pretraining import batch, encode_complete_stories, generate, verify_extension
from mini_llm.tokenizer import BPETokenizer


class PretrainingTests(unittest.TestCase):
    def test_resume_on_extended_train_starts_at_next_target(self):
        previous = {"train": torch.arange(8), "train_sha256": "old",
                    "valid": torch.tensor([1, 2]), "valid_sha256": "valid"}
        state = {"data": {"train_sha256": "old", "valid_sha256": "valid"},
                 "tokenizer_json": b"v1", "step": 2}
        data = {**previous, "train": torch.arange(12), "train_sha256": "new", "tokenizer_json": b"v1"}
        verify_extension(previous, data, state, width=3)
        x, y = batch(data["train"], state["step"], 1, 3, "cpu")
        self.assertEqual(x.tolist(), [[6, 7, 8]])
        self.assertEqual(y.tolist(), [[7, 8, 9]])
        for change in ({"train": data["train"].flip(0)}, {"valid": torch.tensor([2, 1])},
                       {"tokenizer_json": b"v2"}):
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                verify_extension(previous, {**data, **change}, state, width=3)
        with self.assertRaises(ValueError):
            verify_extension(previous, data, {**state, "step": 3}, width=3)

    def test_story_boundaries_and_next_token_across_batches(self):
        tokenizer = BPETokenizer()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prefix"
            path.write_bytes(b"abc\n<|endoftext|>\ndef\n<|endoftext|>\npartial\xc3")
            tokens, count = encode_complete_stories(path, tokenizer)
        eos = tokenizer.eos_id
        self.assertEqual(count, 2)
        self.assertEqual(tokens.tolist(), [97, 98, 99, eos, 100, 101, 102, eos])
        x, y = batch(tokens, 1, 1, 3, "cpu")
        self.assertEqual(x.tolist(), [[eos, 100, 101]])
        self.assertEqual(y.tolist(), [[100, 101, 102]])

    def test_generation_reuses_full_prefix_and_stops(self):
        tokenizer = BPETokenizer()
        for limit, calls in ((4, 2), (1, 1)):
            with self.subTest(limit=limit):
                model = Mock(context_length=16)
                outputs = torch.zeros(2, 1, 1, tokenizer.vocab_size)
                outputs[0, 0, 0, ord("b")] = 1
                outputs[1, 0, 0, tokenizer.eos_id] = 1
                model.side_effect = outputs.unbind()
                self.assertEqual(generate(model, tokenizer, "a", limit, 0, "cpu"), "b")
                inputs = [call.args[0].tolist() for call in model.call_args_list]
                self.assertEqual(inputs, [[[97]], [[97, 98]]][:calls])
