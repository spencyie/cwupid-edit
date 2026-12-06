"""Actual PEFT injection on the pinned 4B architecture's meta-only shell.

Adopted design Architecture/runtime: language attention/MLP LoRA only. This
checks structure without allocating pretrained/model tensor storage or forwards.
"""
import hashlib
import json
from pathlib import Path

import torch
from peft import get_peft_model, LoraConfig, TaskType
from peft.tuners.lora import LoraLayer
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from policy_context_v2.pin import MODEL, REVISION
from .router import _LANGUAGE


def audit_meta_topology(pin_directory, expected_pin_sha256):
    root = Path(pin_directory)
    raw = (root/'pin_receipt.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_pin_sha256:
        raise ValueError('metadata pin receipt changed')
    receipt = json.loads(raw)
    config = (root/'config.json').read_bytes()
    if (receipt['model'] != MODEL or receipt['revision'] != REVISION
            or hashlib.sha256(config).hexdigest() != receipt['files']['config.json']['sha256']):
        raise ValueError('pinned adopted-model configuration required')
    with torch.device('meta'):
        shell = Qwen3_5ForConditionalGeneration(Qwen3_5Config.from_dict(json.loads(config)))
        targets = sorted(n for n, m in shell.named_modules()
            if isinstance(m, torch.nn.Linear) and _LANGUAGE.fullmatch(n))
        # Adopted post-merge RL/assessment rank intervals. These rank choices
        # are diagnostic representatives, not a selected launch configuration.
        actor = get_peft_model(shell, LoraConfig(r=8, lora_alpha=8, target_modules=targets,
            task_type=TaskType.CAUSAL_LM), adapter_name='editor')
        actor.add_adapter('assessor', LoraConfig(r=16, lora_alpha=16, target_modules=targets,
            task_type=TaskType.CAUSAL_LM))
    injected = sorted(n.removeprefix('base_model.model.') for n, m in actor.named_modules() if isinstance(m, LoraLayer))
    tensors = list(actor.parameters()) + list(actor.buffers())
    if any(t.device.type != 'meta' for t in tensors) or injected != targets:
        raise RuntimeError('meta-only storage or complete language-only injection violated')
    return {'schema': 'qwen35-actual-peft-meta-topology/1', 'model': MODEL, 'revision': REVISION,
        'config_sha256': hashlib.sha256(config).hexdigest(), 'target_count': len(targets),
        'targets': targets, 'injected_targets': injected, 'all_parameter_and_buffer_devices_meta': True,
        'non_meta_tensors': 0,
        'adapter_ranks': {'editor': 8, 'assessor': 16},
        'logical_adapter_parameters': {role: sum(p.numel() for n, p in actor.named_parameters()
            if '.lora_' in n and f'.{role}.' in n) for role in ('editor', 'assessor')},
        'vision_projector_lora_layers': [n for n in injected if not n.startswith('model.language_model.layers.')],
        'non_language_trainable_parameters': sum(p.numel() for n, p in actor.named_parameters()
            if not n.startswith('base_model.model.model.language_model.') and p.requires_grad),
        'scope': 'Actual pinned model structure and PEFT matching only; no weight storage/loaded weights, forward, training, CUDA or throughput qualification'}
