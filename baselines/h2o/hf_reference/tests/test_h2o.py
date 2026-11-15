import unittest
from contextlib import contextmanager
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from h2o_cache import H2OState, generate_greedy


class H2OTests(unittest.TestCase):
    @staticmethod
    def tiny_model():
        config = Qwen3Config(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=128,
            sliding_window=None,
        )
        config._attn_implementation = "eager"
        return Qwen3ForCausalLM(config).eval()

    def test_full_mode_matches_transformers_generate_across_prefill_chunks(self):
        torch.manual_seed(7)
        model = self.tiny_model()
        prompt = torch.randint(0, model.config.vocab_size, (1, 12))
        phases = []

        @contextmanager
        def record_phase(name):
            phases.append(name)
            yield

        with torch.inference_mode():
            expected = model.generate(
                prompt,
                max_new_tokens=5,
                do_sample=False,
                use_cache=True,
                pad_token_id=0,
                eos_token_id=None,
            )[:, prompt.shape[1]:]
            result = generate_greedy(
                model,
                prompt,
                mode="full",
                max_new_tokens=5,
                heavy_hitter_size=3,
                recent_size=3,
                prefill_chunk_size=3,
                phase_context=record_phase,
            )
        self.assertTrue(torch.equal(expected, result.token_ids))
        self.assertEqual(result.cache.layers[0].keys.shape[2], prompt.shape[1] + 4)
        self.assertEqual(phases, ["prefill", "decode"])

    def test_h2o_keeps_budget_and_recent_positions_across_decode_steps(self):
        torch.manual_seed(11)
        model = self.tiny_model()
        prompt = torch.randint(0, model.config.vocab_size, (1, 24))
        budget = 7
        recent_size = 3
        observed_lengths = {layer_idx: [] for layer_idx in range(model.config.num_hidden_layers)}
        original_update = H2OState.update_layer

        def check_each_update(state, cache, layer_idx, attention, new_positions):
            original_update(state, cache, layer_idx, attention, new_positions)
            layer = cache.layers[layer_idx]
            cache_length = layer.keys.shape[2]
            observed_lengths[layer_idx].append(cache_length)
            self.assertLessEqual(cache_length, budget)
            if cache_length == budget:
                current_position = int(new_positions[0, -1])
                expected_recent = torch.arange(
                    current_position - recent_size + 1,
                    current_position + 1,
                    device=layer.keys.device,
                )
                expected_recent = expected_recent.view(1, 1, recent_size).expand(
                    1, layer.keys.shape[1], -1
                )
                self.assertTrue(
                    torch.equal(state.positions[layer_idx][:, :, -recent_size:], expected_recent)
                )

        with torch.inference_mode():
            with patch.object(H2OState, "update_layer", check_each_update):
                result = generate_greedy(
                    model,
                    prompt,
                    mode="h2o",
                    max_new_tokens=4,
                    heavy_hitter_size=4,
                    recent_size=recent_size,
                    prefill_chunk_size=5,
                )

        self.assertEqual(result.token_ids.shape, (1, 4))
        self.assertGreater(result.state.evicted_kv_entries, 0)
        for lengths in observed_lengths.values():
            self.assertEqual(len(lengths), 8)
            self.assertEqual(lengths[0], 5)
            self.assertEqual(lengths[1:], [budget] * 7)
        for layer_idx, layer in enumerate(result.cache.layers):
            self.assertEqual(layer.keys.shape, (1, 2, 7, 16))
            self.assertEqual(layer.values.shape, layer.keys.shape)
            positions = result.state.positions[layer_idx]
            self.assertEqual(positions.shape, (1, 2, 7))
            self.assertTrue(torch.all(positions[:, :, 1:] > positions[:, :, :-1]))
            self.assertEqual(positions[:, :, -3:].tolist(), [[[24, 25, 26], [24, 25, 26]]])


if __name__ == "__main__":
    unittest.main()