import tempfile
import unittest
from pathlib import Path

from mini_llm.tokenizer import BPETokenizer


class TokenizerTests(unittest.TestCase):
    def test_two_merges_by_hand(self):
        tokenizer = BPETokenizer.train(["abab", "ab"], vocab_size=259)
        self.assertEqual(tokenizer.encode("ab"), [257])
        self.assertEqual(tokenizer.encode("abab"), [258])
        self.assertEqual(tokenizer.encode("ababa"), [258, 97])

    def test_overlap_and_document_boundaries(self):
        tokenizer = BPETokenizer.train(["aaa", "b"], vocab_size=258)
        self.assertEqual(tokenizer.encode("aaa"), [257, 97])
        self.assertEqual(BPETokenizer.train(["a", "b"], 300).vocab_size, 257)

    def test_roundtrip_and_eos(self):
        tokenizer = BPETokenizer.train(["one little cat"], 270)
        for text in ("", "Hello", "Привет, ёж!", "🦔🌲", "a\r\n  b\t", "<|endoftext|>"):
            with self.subTest(text=text):
                ids = tokenizer.encode(text)
                self.assertNotIn(tokenizer.eos_id, ids)
                self.assertEqual(tokenizer.encode(text, add_eos=True), ids + [256])
                self.assertEqual(tokenizer.decode(ids + [256]), text)

    def test_save_load_and_ties(self):
        docs = ["aa", "bb"]
        tokenizer = BPETokenizer.train(docs, 259)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bpe.json"
            tokenizer.save(path)
            restored = BPETokenizer.load(path)
        reversed_corpus = BPETokenizer.train(reversed(docs), 259)
        for model in (tokenizer, restored, reversed_corpus):
            self.assertEqual(model.encode("aa"), [257])
            self.assertEqual(model.encode("bb"), [258])
