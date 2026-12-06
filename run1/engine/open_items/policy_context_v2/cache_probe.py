"""Tiny random Qwen3.5 architecture/cache ABI probe; not pretrained inference.

Two language layers, 64 vocabulary entries, CPU only. No optimizer, downloaded
weights, real photograph, adapter qualification or 4B throughput claim.
"""
import hashlib
import inspect
from pathlib import Path

import torch
from transformers import Qwen3_5TextConfig, Qwen3_5TextModel, Qwen3_5ForCausalLM
from transformers.cache_utils import DynamicCache
from .context import _call_controls


def tiny_config():
    return Qwen3_5TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
        layer_types=['linear_attention', 'full_attention'], max_position_embeddings=128,
        eos_token_id=63, pad_token_id=0, bos_token_id=1,
        rope_parameters={'rope_type': 'default', 'rope_theta': 10000.,
            'partial_rotary_factor': 1., 'mrope_section': [2, 3, 3]})


def run_probe():
    torch.set_num_threads(1)
    with torch.random.fork_rng():
        torch.manual_seed(7)
        model = Qwen3_5TextModel(tiny_config()).eval()
        original = torch.tensor([[1, 2, 3, 4]])
        current = torch.tensor([[5, 6, 7]])
        with torch.no_grad():
            prefix = model(input_ids=original, use_cache=True, past_key_values=None)
            fresh = model(input_ids=current, use_cache=True, past_key_values=None)
            repeated = model(input_ids=current, use_cache=True, past_key_values=None)
            stale = model(input_ids=current, use_cache=True, past_key_values=prefix.past_key_values)
            another_prefix = model(input_ids=original, use_cache=True, past_key_values=None)
            # Simulate clearing attention KV while accidentally retaining the
            # linear-attention convolution/recurrent state from the last call.
            partial = another_prefix.past_key_values
            partial.layers[1] = DynamicCache(config=model.config).layers[1]
            partial_length_before = partial.get_seq_length()
            partial_result = model(input_ids=current, use_cache=True, past_key_values=partial)
            backbone = model(input_ids=current, **_call_controls(4)['editor'])
        torch.manual_seed(11)
        generator = Qwen3_5ForCausalLM(tiny_config()).eval()
        # Per-call dynamic controls must override a backend's stale static default.
        generator.generation_config.cache_implementation = 'static'
        with torch.no_grad():
            first = generator.generate(input_ids=current, **_call_controls(4)['assessor'])
            second = generator.generate(input_ids=current, **_call_controls(4)['assessor'])
        cache = fresh.past_key_values
        source = Path(inspect.getfile(Qwen3_5TextModel))
        return {'schema': 'tiny-qwen35-hybrid-cache-probe/1',
            'scope': 'random tiny CPU architecture only; no pretrained weights/LoRA/vision/4B-memory or throughput qualification',
            'text_parameters': sum(p.numel() for p in model.parameters()),
            'language_generation_parameters': sum(p.numel() for p in generator.parameters()),
            'cache_classes': [type(layer).__name__ for layer in cache.layers],
            'cache_fields': [list(vars(layer)) for layer in cache.layers],
            'fresh_length': fresh.past_key_values.get_seq_length(), 'stale_length': stale.past_key_values.get_seq_length(),
            'partial_attention_only_reset_length_before': partial_length_before,
            'fresh_repeat_max_error': float((fresh.last_hidden_state-repeated.last_hidden_state).abs().max()),
            'stale_max_difference': float((fresh.last_hidden_state-stale.last_hidden_state).abs().max()),
            'partial_reset_max_difference': float((fresh.last_hidden_state-partial_result.last_hidden_state).abs().max()),
            'backbone_no_cache_returned': backbone.past_key_values is None,
            'backbone_hidden_state_count': len(backbone.hidden_states),
            'backbone_fresh_max_error': float((backbone.last_hidden_state-fresh.last_hidden_state).abs().max()),
            'greedy_repeated_tokens_equal': torch.equal(first.sequences, second.sequences),
            'generation_cache_objects_distinct': first.past_key_values is not second.past_key_values,
            'generation_cache_classes': [type(layer).__name__ for layer in first.past_key_values.layers],
            'actual_model_code_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'torch_version': torch.__version__}
