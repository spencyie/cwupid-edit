"""Held-out and retention evaluation shared by the trainer and the comparison driver.

heldout     per-original stage-averaged event NLL (the SFT objective) and its
            S/T/G/V parts over a loader of compiled originals
retention   next-token NLL of captions the untouched base model wrote for
            held-out photos: drift from pretrained Qwen
"""
from __future__ import annotations

import pickle

RETENTION_PROMPT = 'Describe this photograph in detail: subject, lighting, colour and composition.'


def _view_image(record):
    import cv2
    import numpy as np
    from PIL import Image
    bgr = cv2.imdecode(np.frombuffer(record['view_png'], np.uint8), cv2.IMREAD_COLOR)
    return Image.fromarray(np.ascontiguousarray(bgr[:, :, ::-1]))


def retention_set(model, processor, files, meta, device, count, max_new_tokens=48):
    """Greedy captions from the current (untrained) model for held-out photos."""
    import torch
    out = []
    for path in files[:count]:
        record = pickle.loads(path.read_bytes())
        messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': RETENTION_PROMPT}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        inputs = processor(text=[text], images=[_view_image(record)], return_tensors='pt',
                           min_pixels=meta['min_pixels'], max_pixels=meta['max_pixels']).to(device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        prompt_length = inputs['input_ids'].shape[1]
        out.append({k: v.cpu() for k, v in inputs.items()} | {'generated': generated[0, prompt_length:].cpu()})
    return out


def retention_nll(model, items, device):
    """Mean next-token NLL of the stored captions under the current model."""
    import torch
    total, tokens = 0., 0
    with torch.no_grad():
        for item in items:
            prompt = item['input_ids']
            ids = torch.cat((prompt, item['generated'][None]), dim=1).to(device)
            labels = ids.clone()
            labels[:, :prompt.shape[1]] = -100
            extra = {k: v.to(device) for k, v in item.items()
                     if k not in ('input_ids', 'attention_mask', 'generated', 'mm_token_type_ids')}
            if 'mm_token_type_ids' in item:
                mm = item['mm_token_type_ids']
                extra['mm_token_type_ids'] = torch.cat((mm, mm.new_zeros((1, ids.shape[1] - mm.shape[1]))), 1).to(device)
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels, **extra)
            n = int((labels[:, 1:] != -100).sum())
            total += float(out.loss) * n
            tokens += n
    return total / max(tokens, 1)


def heldout(qwen, decoder, loader, taps, device):
    """Per-original held-out stage NLL over the whole eval loader."""
    import torch
    from .backbone import backbone_taps
    from .decoder import decoder_outputs, stage_nll, to_device
    sft, groups, counts = [], [], []
    with torch.no_grad():
        for item in loader:
            batch = to_device(item['decoder'], device)
            hidden = backbone_taps(qwen, to_device(item['backbone'], device), taps)
            _, s, _, g, c = stage_nll(decoder_outputs(decoder, batch, hidden), batch, details=True)
            sft.append(s.cpu()); groups.append(g.cpu()); counts.append(c.cpu())
    sft, groups, counts = torch.cat(sft), torch.cat(groups), torch.cat(counts)
    present = counts > 0
    group_means = [(float(groups[present[:, i], i].mean()) if bool(present[:, i].any()) else None) for i in range(4)]
    return {'records': len(sft), 'sft_mean': float(sft.mean()), 'sft_median': float(sft.median()),
            'stage_nll_S_T_G_V': group_means, 'per_record_sft': [round(float(v), 6) for v in sft]}
