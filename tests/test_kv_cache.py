import unittest
from dataclasses import replace

import torch

from mini_llm.model import DecoderOnlyLM, QUICK_CONFIG
from mini_llm.pretraining import generate
from mini_llm.tokenizer import BPETokenizer


class KVCacheTests(unittest.TestCase):
    @torch.inference_mode()
    def test_prefill_chunk_and_token_steps_through_context_limit(self):
        torch.manual_seed(42)
        config = replace(QUICK_CONFIG, num_blocks=2)
        model = DecoderOnlyLM(257, config).eval()
        ids = torch.arange(2 * 257).reshape(2, 257) % 257
        start = 249
        logits, cache = model(ids[:, :start], use_cache=True)
        torch.testing.assert_close(logits, model(ids[:, :start]))
        for width in (3, 1, 1, 1, 1):
            end = start + width
            logits, cache = model(ids[:, start:end], past_key_values=cache, use_cache=True)
            for i in range(width):
                reference = model(ids[:, :start + i + 1])[:, -1]
                torch.testing.assert_close(logits[:, i], reference)
            self.assertEqual(len(cache), config.num_blocks)
            for k, v in cache:
                self.assertEqual(k.shape, (2, 2, end, 4))
                self.assertEqual(v.shape, k.shape)
            start = end
        self.assertEqual(start, config.context_length)
        with self.assertRaises(ValueError):
            model(ids[:, start:], past_key_values=cache, use_cache=True)
        with self.assertRaises(ValueError):
            model(ids)

    def test_greedy_generation_matches_reference(self):
        torch.manual_seed(42)
        tokenizer = BPETokenizer()
        model = DecoderOnlyLM(tokenizer.vocab_size, QUICK_CONFIG).eval()
        args = (model, tokenizer, "Once upon a time", 8, 0, "cpu")
        self.assertEqual(generate(*args, use_cache=True), generate(*args))
