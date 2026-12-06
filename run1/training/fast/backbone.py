"""Batched Qwen3.5 backbone forward for the fast trainer.

Right padding keeps every real token exact: full-attention layers mask padded
keys, and the causal convolution / gated-delta recurrence only flows forward,
so padded positions after the last real token cannot reach real outputs.
Multimodal positions are computed per row from the attention mask.

``bind_fla`` replaces each gated-delta layer's per-module kernel binding
(Transformers 5.13 sets ``self.chunk_gated_delta_rule`` in __init__) with
flash-linear-attention's chunked Triton kernel. Nothing global is patched.
"""
from __future__ import annotations

import contextlib

import torch

FLA_VERSION = '0.6.0'


def _fp32_inputs(kernel):
    """Run the kernel on fp32 operands (as the torch fallback does), return in q's dtype."""
    def call(query, key, value, g=None, beta=None, **options):
        out, state = kernel(query.float(), key.float(), value.float(), g=g.float(), beta=beta.float(), **options)
        return out.to(query.dtype), state
    return call


def bind_fla(model, *, fp32=False):
    """Point every Qwen3.5 gated-delta layer at FLA's chunk kernel.

    fp32=True feeds the kernel fp32 operands, matching the precision the
    Transformers torch fallback uses internally for the delta rule.
    """
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    if fp32:
        chunk_gated_delta_rule = _fp32_inputs(chunk_gated_delta_rule)
    bound = 0
    for module in model.modules():
        if hasattr(module, 'chunk_gated_delta_rule') and hasattr(module, 'A_log'):
            module.chunk_gated_delta_rule = chunk_gated_delta_rule
            bound += 1
    if not bound:
        raise RuntimeError('no gated-delta layers found to bind')
    return bound


# False restores the boolean-mask gathers (one device sync per tap).
SYNC_FREE = True
# True: use host-precomputed M-RoPE ids and vision index tables when the batch
# carries them (``pad_inputs(..., vision=...)``). Without them Transformers
# builds these per record on the device with .tolist()/.item() round trips.
HOST_POSITIONS = True
PRECOMPUTED = ('image_cu_seqlens', 'image_position_ids', 'image_bilinear_indices', 'image_bilinear_weights')


def host_positions(batch, *, spatial_merge_size, num_grid_per_side):
    """M-RoPE position ids and the vision tower's index tables, on the host.

    Calls Transformers' own Qwen3_5Model.get_rope_index and vision_utils
    helpers on CPU tensors, so the values are those the model would compute
    (bilinear weights come from a CPU linspace; on CUDA they may differ in the
    last float32 bit).
    """
    from functools import partial
    from types import SimpleNamespace
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
    from transformers.vision_utils import (get_vision_bilinear_indices_and_weights, get_vision_cu_seqlens,
                                           get_vision_position_ids)
    stub = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=spatial_merge_size)))
    stub.get_vision_position_ids = partial(Qwen3_5Model.get_vision_position_ids, stub)
    grid = batch['image_grid_thw']
    position_ids, _ = Qwen3_5Model.get_rope_index(stub, batch['input_ids'], batch['mm_token_type_ids'],
                                                  image_grid_thw=grid, attention_mask=batch['attention_mask'])
    indices, weights = get_vision_bilinear_indices_and_weights(grid, num_grid_per_side=num_grid_per_side,
                                                               spatial_merge_size=spatial_merge_size)
    return {'position_ids': position_ids, 'image_cu_seqlens': get_vision_cu_seqlens(grid),
            # Host copy: the SDPA vision attention reads its lengths with .tolist() in every block.
            'image_cu_seqlens_host': get_vision_cu_seqlens(grid),
            'image_position_ids': get_vision_position_ids(grid, spatial_merge_size),
            'image_bilinear_indices': indices, 'image_bilinear_weights': weights,
            'image_grid_thw_host': grid.clone()}


def pad_inputs(items, *, pad_token_id=0, image_token_id=None, vision=None):
    """Right-pad per-original processor outputs into one batch.

    items: dicts with input_ids [T], pixel_values [P, C], image_grid_thw [n, 3]
    and optional mm_token_type_ids [T].
    """
    lengths = [int(item['input_ids'].shape[-1]) for item in items]
    T = max(lengths)
    B = len(items)
    input_ids = torch.full((B, T), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((B, T), dtype=torch.long)
    mm = torch.zeros((B, T), dtype=torch.int32)
    for b, (item, n) in enumerate(zip(items, lengths)):
        ids = item['input_ids'].reshape(-1).long()
        input_ids[b, :n] = ids
        attention_mask[b, :n] = 1
        if 'mm_token_type_ids' in item:
            mm[b, :n] = item['mm_token_type_ids'].reshape(-1).int()
        elif image_token_id is not None:
            mm[b, :n] = (ids == image_token_id).int()
    batch = {'input_ids': input_ids, 'attention_mask': attention_mask, 'mm_token_type_ids': mm,
             'pixel_values': torch.cat([item['pixel_values'] for item in items]),
             'image_grid_thw': torch.cat([item['image_grid_thw'].reshape(-1, 3) for item in items]).long(),
             # Flat [B*T] positions of the valid tokens, record-major. Gathering
             # with this index needs no device round trip; a boolean mask does.
             'valid_index': torch.cat([b * T + torch.arange(n) for b, n in enumerate(lengths)])}
    if vision is not None:
        batch.update(host_positions(batch, **vision))
        if image_token_id is not None:
            # Flat [B*T] positions of image placeholders, in masked_scatter order.
            batch['image_index'] = torch.nonzero(input_ids.reshape(-1) == image_token_id).reshape(-1)
    return batch, torch.tensor(lengths)


def _vision_flash(model):
    return 'flash' in str(getattr(model.visual.config, '_attn_implementation', '') or '')


def backbone_taps(model, batch, taps, span=None):
    """Run the multimodal backbone once; return valid-token hidden states.

    model: Qwen3_5Model (``actor.get_base_model().model``). Returns one
    [sum T, hidden] tensor per requested hidden-state index, record-major.
    With host positions the vision tower and the language model run as two
    calls (``ph_vision`` / ``ph_language`` spans): image features are placed
    with a host-computed index instead of a mask, so neither the placeholder
    check nor the split sizes read the device.
    """
    span = span or (lambda name: contextlib.nullcontext())
    if HOST_POSITIONS and 'position_ids' in batch and 'image_index' in batch:
        with span('ph_vision'):
            kwargs = {key: batch[key] for key in PRECOMPUTED}
            if not _vision_flash(model):
                kwargs['image_cu_seqlens'] = batch['image_cu_seqlens_host']
            features = model.get_image_features(batch['pixel_values'], batch['image_grid_thw_host'],
                                                return_dict=True, **kwargs).pooler_output
            embeds = model.get_input_embeddings()(batch['input_ids'])
            image = torch.cat(features).to(embeds.device, embeds.dtype)
            embeds = embeds.flatten(0, 1).index_copy(0, batch['image_index'], image).view_as(embeds)
        with span('ph_language'):
            out = model.language_model(inputs_embeds=embeds, attention_mask=batch['attention_mask'],
                                       position_ids=batch['position_ids'], past_key_values=None,
                                       use_cache=False, output_hidden_states=True, return_dict=True)
            return _gather(out, batch, taps)
    extra, grid = {}, batch['image_grid_thw']
    if HOST_POSITIONS and 'position_ids' in batch:
        # The host grid is only read for split sizes once every table is given.
        extra = {key: batch[key] for key in PRECOMPUTED}
        extra['position_ids'] = batch['position_ids']
        grid = batch['image_grid_thw_host']
    with span('ph_backbone_forward'):
        out = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'],
                    pixel_values=batch['pixel_values'], image_grid_thw=grid,
                    mm_token_type_ids=batch['mm_token_type_ids'], past_key_values=None,
                    use_cache=False, output_hidden_states=True, return_dict=True, **extra)
        return _gather(out, batch, taps)


def _gather(out, batch, taps):
    index = batch.get('valid_index') if SYNC_FREE else None
    if index is None:
        valid = batch['attention_mask'].bool()
        return [out.hidden_states[i][valid] for i in taps]
    return [out.hidden_states[i].flatten(0, 1).index_select(0, index) for i in taps]
