"""Guard actual adapter activation and independent frozen-reference forwards.

Adopted design Learning/assessment; core §§3.5,15–16: editor and assessor
adapters are separate; the frozen reference computes its own Qwen states.
This inference-only bridge does not implement the action decoder or training.
"""
import copy
import hashlib
import importlib.metadata
import inspect
from pathlib import Path
import re
import threading

import torch
from peft import PeftModel
from peft.tuners.lora import LoraLayer
from action_units_v2 import digest

VERSION = 'qwen35-adapter-isolation/20261029-v1'
_LANGUAGE = re.compile(r'^model(?:\.language_model)?\.layers\.\d+\.(?:self_attn|linear_attn|mlp)\.[a-z0-9_]+$')


class BackendHeld(RuntimeError):
    pass


def _json_config(value):
    if isinstance(value, dict):
        if all(isinstance(k, str) for k in value):
            return {k: _json_config(v) for k, v in value.items()}
        return {'__typed_mapping__': sorted([[type(k).__name__, k, _json_config(v)]
            for k, v in value.items()], key=lambda x: (x[0], str(x[1])))}
    if isinstance(value, (set, frozenset)): return sorted(_json_config(v) for v in value)
    if isinstance(value, (tuple, list)): return [_json_config(v) for v in value]
    return value


def _entries(model):
    return [('parameter:'+n, t) for n, t in model.named_parameters()] + [
        ('buffer:'+n, t) for n, t in model.named_buffers()]


def checkpoint_sha256(model, *, max_tensor_bytes):
    """Hash actual loaded tensors within an explicitly bounded host-read budget.

    Caller must compare to an independently retained checkpoint receipt. This
    hash does not authenticate a checkpoint or grant any training/role admission.
    """
    if type(max_tensor_bytes) is not int or max_tensor_bytes <= 0:
        raise ValueError('explicit tensor fingerprint byte allowance required')
    entries = _entries(model)
    size = sum(t.numel()*t.element_size() for _, t in entries)
    if size > max_tensor_bytes or any(t.device.type == 'meta' for _, t in entries):
        raise ValueError('actual loaded weights must fit the declared fingerprint allowance')
    values = []
    for name, value in entries:
        raw = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        values.append({'name': name, 'shape': list(value.shape), 'dtype': str(value.dtype),
            'sha256': hashlib.sha256(raw).hexdigest()})
    return digest({'tensors': values, 'config': _json_config(model.config.to_dict()),
        'adapter_configs': {k: _json_config(v.to_dict()) for k, v in getattr(model, 'peft_config', {}).items()}})


def _versions(model):
    # Cheap per-call mutation detection. Not protection against a malicious
    # owner bypassing Torch with .data/raw-storage writes; see README limits.
    return [(n, id(t), t.data_ptr(), str(t.device), str(t.dtype), tuple(t.shape), t._version)
        for n, t in _entries(model)]


def _storage(model):
    return {(str(t.device), t.untyped_storage().data_ptr())
        for _, t in _entries(model) if t.numel()}


class AdapterRouter:
    def __init__(self, actor, reference, *, adapter_names, expected_checkpoint_sha256, max_tensor_bytes):
        if not isinstance(actor, PeftModel) or isinstance(reference, PeftModel):
            raise ValueError('actual PEFT actor and separate dense frozen reference required')
        if type(actor.get_base_model()) is not type(reference):
            raise ValueError('actor/reference backbone architectures differ')
        if reference.config.model_type not in {'qwen3_5_text', 'qwen3_5'}:
            raise ValueError('adopted Qwen3.5 architecture required')
        if (not isinstance(adapter_names, dict) or set(adapter_names) != {'editor', 'assessor'}
                or any(not isinstance(n, str) or not n for n in adapter_names.values())
                or len(set(adapter_names.values())) != 2
                or set(actor.peft_config) != set(adapter_names.values())):
            raise ValueError('exactly two separately named editor/assessor adapters required')
        if actor.get_base_model().config.to_dict() != reference.config.to_dict():
            raise ValueError('actor/reference Qwen configuration differs')
        if any(t.device.type == 'meta' for m in (actor, reference) for _, t in _entries(m)):
            raise ValueError('router needs actual loaded tensors; meta topology is diagnostic only')
        if actor is reference or _storage(actor) & _storage(reference):
            raise ValueError('reference tensors must not alias the actor')
        if any(isinstance(m, LoraLayer) for m in reference.modules()):
            raise ValueError('dense reference cannot borrow editor/assessor adapters')
        allowed = {n for n, m in reference.named_modules() if isinstance(m, torch.nn.Linear) and _LANGUAGE.fullmatch(n)}
        layers = {n.removeprefix('base_model.model.'): m for n, m in actor.named_modules() if isinstance(m, LoraLayer)}
        if not allowed or set(layers) != allowed or any(m.merged for m in layers.values()):
            raise ValueError('actual LoRA layers differ from complete language attention/MLP targets')
        role_storage = {name: set() for name in adapter_names.values()}
        base_storage = {(str(p.device), p.untyped_storage().data_ptr())
            for name, p in actor.named_parameters() if '.lora_' not in name and p.numel()}
        for layer in layers.values():
            if (set(layer.lora_A) != set(role_storage) or set(layer.lora_B) != set(role_storage)
                    or type(layer.get_base_layer()) is not torch.nn.Linear):
                raise ValueError('every language layer needs both independent ordinary LoRA adapters')
            for name in role_storage:
                for submodule in (layer.lora_A[name], layer.lora_B[name]):
                    for parameter in submodule.parameters():
                        storage = (str(parameter.device), parameter.untyped_storage().data_ptr())
                        if storage in role_storage[name] or storage in base_storage:
                            raise ValueError('adapter tensors alias another layer or the frozen base')
                        role_storage[name].add(storage)
        editor_storage = role_storage[adapter_names['editor']]
        assessor_storage = role_storage[adapter_names['assessor']]
        if not editor_storage or not assessor_storage or editor_storage & assessor_storage:
            raise ValueError('editor and assessor adapter tensors must not share storage')
        for config in actor.peft_config.values():
            if (set(config.target_modules) != allowed or config.modules_to_save or config.bias != 'none'
                    or config.lora_bias or config.fan_in_fan_out
                    or config.use_dora or config.use_rslora or config.target_parameters):
                raise ValueError('unqualified adapter targets/extra trainable modules or LoRA variant')
        actual = {role: checkpoint_sha256(m, max_tensor_bytes=max_tensor_bytes)
            for role, m in [('actor', actor), ('reference', reference)]}
        if actual != expected_checkpoint_sha256:
            raise ValueError('loaded weights/config differ from expected checkpoint receipt')
        self._actor = actor; self._reference = reference; self._layers = layers
        self._adapters = copy.deepcopy(adapter_names)
        self._lock = threading.RLock(); self._busy = None; self._owner_thread = None; self._held = None; self._closed = False
        actor.eval().requires_grad_(False); reference.eval().requires_grad_(False)
        self._configs = self._configuration()
        self._tensor_versions = (_versions(actor), _versions(reference))
        code = {n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
            for n in ('__init__.py', 'router.py')}
        library = {c.__module__+'.'+c.__name__: hashlib.sha256(Path(inspect.getfile(c)).read_bytes()).hexdigest()
            for c in (PeftModel, LoraLayer, type(reference))}
        self._identity = {'version': VERSION, 'checkpoint_sha256': actual, 'code_sha256': code,
            'runtime_source_sha256': library, 'adapter_names': copy.deepcopy(adapter_names),
            'language_targets': sorted(allowed), 'inference_only': True,
            'versions': {p: importlib.metadata.version(p) for p in ('torch', 'transformers', 'peft', 'accelerate')}}
        self._component_ids = {role: digest({'backend': self._identity, 'role': role})
            for role in ('editor', 'assessor', 'reference')}
        self._hooks = []
        for model, group in ((actor.get_base_model(), 'actor'), (reference, 'reference')):
            for module in (model, model.model):
                self._hooks.append(module.register_forward_pre_hook(
                    lambda module, args, group=group: self._forward_guard(group)))
        for layer in layers.values():
            self._hooks.append(layer.register_forward_pre_hook(self._layer_guard))
        self._park()

    @property
    def identity(self):
        return copy.deepcopy(self._identity)

    def component_identity(self, role):
        return self._component_ids[role]

    def _configuration(self):
        return digest(_json_config({'actor': self._actor.get_base_model().config.to_dict(),
            'reference': self._reference.config.to_dict(),
            'adapters': {k: _json_config(c.to_dict()) for k, c in self._actor.peft_config.items()}}))

    def _check(self):
        if self._closed or self._held:
            raise BackendHeld(self._held or 'backend closed')
        if (self._configuration() != self._configs
                or (_versions(self._actor), _versions(self._reference)) != self._tensor_versions):
            raise BackendHeld('loaded tensor topology/version/config changed')
        if any(p.requires_grad for m in (self._actor, self._reference) for p in m.parameters()):
            raise BackendHeld('inference backend has trainable parameters')
        if any(m.training for parent in (self._actor, self._reference) for m in parent.modules()):
            raise BackendHeld('inference backend entered training mode')

    def _refuse(self, reason):
        self._held = self._held or reason
        raise BackendHeld(self._held)

    def _layer_guard(self, module, args):
        role = self._busy
        if (threading.get_ident() != self._owner_thread or role not in self._adapters or module.disable_adapters or module.merged
                or list(module.active_adapters) != [self._adapters[role]]):
            self._refuse('LoRA layer does not exclusively match the active role/thread')

    def _forward_guard(self, group):
        self._check()
        if threading.get_ident() != self._owner_thread or not torch.is_inference_mode_enabled():
            self._refuse('backend forward outside its thread-owned inference-only lease')
        if (group == 'reference' and self._busy != 'reference'
                or group == 'actor' and self._busy not in self._adapters):
            self._refuse('wrong model accessed for this role')
        if group == 'actor':
            for layer in self._layers.values(): self._layer_guard(layer, ())

    def _park(self):
        self._actor.base_model.disable_adapter_layers()
        self._actor.requires_grad_(False); self._reference.requires_grad_(False)
        self._actor.eval(); self._reference.eval()

    def run(self, role, operation, *, component_identity_sha256):
        """Invoke one synchronous operation under exclusive actual-model access.

        The trusted operation owns fresh PreparedContext consumption, no-retry
        generation and cache-free/greedy call controls. No optimizer is exposed.
        The reference gets its own model, never actor hidden states.
        """
        with self._lock:
            if role not in self._component_ids or component_identity_sha256 != self._component_ids[role]:
                raise ValueError('role/component identity mismatch')
            if self._busy is not None:
                self._held = 'nested backend operation refused'
                raise BackendHeld(self._held)
            try:
                self._check()
                self._busy = role; self._owner_thread = threading.get_ident()
                if role in self._adapters:
                    self._actor.base_model.enable_adapter_layers()
                    # PEFT set_adapter can enable gradients by default. This
                    # inference-only route pins inference mode and freezes again.
                    self._actor.set_adapter(self._adapters[role], inference_mode=True)
                    self._actor.requires_grad_(False)
                self._check()
                model = self._reference if role == 'reference' else self._actor.get_base_model()
                with torch.inference_mode():
                    self._forward_guard('reference' if role == 'reference' else 'actor')
                    output = operation(model)
                    self._forward_guard('reference' if role == 'reference' else 'actor')
                return {'output': output, 'receipt': {'role': role,
                    'component_identity_sha256': self._component_ids[role],
                    'active_adapter': None if role == 'reference' else self._adapters[role],
                    'independent_reference': role == 'reference', 'inference_only': True}}
            except BaseException as error:
                self._held = self._held or type(error).__name__+': '+str(error)
                raise
            finally:
                self._busy = None; self._owner_thread = None
                try:
                    self._park()
                except BaseException as error:
                    self._held = 'failed to disable adapters after operation: '+str(error)
                    raise BackendHeld(self._held) from error

    def close(self):
        with self._lock:
            if self._busy is not None:
                raise BackendHeld('cannot close inside active operation')
            for hook in self._hooks: hook.remove()
            self._hooks = []; self._park(); self._closed = True
