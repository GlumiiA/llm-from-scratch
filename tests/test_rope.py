import unittest

import torch

from mini_llm.attention import CausalSelfAttention, apply_rope


class RoPETests(unittest.TestCase):
    def test_rotation_preserves_position_zero_and_vector_norms(self):
        x = torch.linspace(-2, 2, steps=40).reshape(1, 2, 5, 4)
        rotated = apply_rope(x)

        self.assertTrue(torch.equal(rotated[:, :, 0, :], x[:, :, 0, :]))
        torch.testing.assert_close(rotated.norm(dim=-1), x.norm(dim=-1))

    def test_fourth_token_cannot_affect_first_three_outputs(self):
        attention = CausalSelfAttention(8, 2)
        x = torch.linspace(-1, 1, steps=32).reshape(1, 4, 8)
        changed = x.clone()
        changed[:, 3, :] *= -1

        original_output = attention(x)
        changed_output = attention(changed)
        torch.testing.assert_close(changed_output[:, :3, :], original_output[:, :3, :])
