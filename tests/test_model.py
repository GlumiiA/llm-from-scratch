import unittest

import torch

from mini_llm.model import DecoderOnlyLM, QUICK_CONFIG
from mini_llm.tokenizer import BPETokenizer


class DecoderOnlyLMTests(unittest.TestCase):
    def test_text_to_logits_is_causal(self):
        tokenizer = BPETokenizer.train(["ab ab"], vocab_size=258)
        ids = torch.tensor([tokenizer.encode(text) for text in ("ab!", "ab?")])
        model = DecoderOnlyLM(tokenizer.vocab_size, QUICK_CONFIG).eval()
        with torch.no_grad():
            logits = model(ids)
            changed = ids.clone()
            changed[:, -1] = tokenizer.eos_id
            changed_logits = model(changed)
        self.assertEqual(logits.shape, (*ids.shape, tokenizer.vocab_size))
        torch.testing.assert_close(changed_logits[:, :-1], logits[:, :-1])

    def test_embedding_and_output_share_one_parameter(self):
        model = DecoderOnlyLM(BPETokenizer().vocab_size, QUICK_CONFIG)
        self.assertIs(model.lm_head.weight, model.embedding.weight)
