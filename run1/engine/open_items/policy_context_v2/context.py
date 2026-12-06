"""Actual Qwen3.5 inputs bound to request, role and committed renderer state.

Adopted design Architecture/runtime and core §§13.3,15–16: editor backbone
inputs serve the structured decoder; assessment uses its distinct adapter.
This prepares inputs only. It loads no weights or original-action targets.
"""
import copy
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import threading

import numpy as np
import torch
from PIL import Image
from action_units_v2 import canonical, digest
from action_units_v2.contract import require_sha
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256, fit_shape, resize, CANONICAL_LONG_EDGE
from policy_replace_v1 import DurableReplacementEpisode
from .pin import ALLOWED, MODEL, REVISION

VERSION = 'qwen35-state-bound-context/20261029-v3'
REFERENCE_LIMIT = 24576  # Core §15.2 historical planning reference; no context-cap expansion.
_CONSTRUCT = object()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _files():
    return {name: _sha(Path(__file__).with_name(name).read_bytes())
        for name in ('__init__.py', 'context.py', 'pin.py')}


def _tensors(batch):
    result = {}
    for name, value in batch.items():
        if not isinstance(value, torch.Tensor) or value.requires_grad:
            raise ValueError('prepared inputs must be actual non-gradient torch tensors')
        raw = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        result[name] = {'shape': list(value.shape), 'dtype': str(value.dtype), 'sha256': _sha(raw)}
    return result


def _call_controls(assessor_generation_tokens):
    # Adopted architecture/runtime and assessment contract: no language action
    # generation for the editor; greedy assessment on its separate component.
    return {'editor': {'past_key_values': None, 'use_cache': False,
            'output_hidden_states': True, 'return_dict': True},
        'assessor': {'past_key_values': None, 'use_cache': True, 'cache_implementation': 'dynamic',
            'do_sample': False, 'num_beams': 1, 'num_return_sequences': 1,
            'max_new_tokens': assessor_generation_tokens, 'return_dict_in_generate': True}}


def _view(rgb, shape):
    # Explicit display encoding only. Renderer originals/program numbers remain
    # untouched; this view conversion is bound separately from native evidence.
    view = resize(rgb, shape)
    array = np.floor(np.clip(view, 0, 1)*255+.5).astype(np.uint8)
    return Image.fromarray(array), {'renderer_float32_sha256': pixel_sha256(rgb),
        'renderer_shape': list(rgb.shape), 'view_float32_sha256': pixel_sha256(view),
        'view_shape': list(view.shape), 'display_uint8_sha256': _sha(array.tobytes()),
        'encoding': 'source-aligned canonical512 view -> round-half-up uint8; no native source mutation'}


class ContextOverflow(ValueError):
    def __init__(self, receipt):
        self.receipt = copy.deepcopy(receipt)
        super().__init__('actual prepared input plus declared generation reserve exceeds context; no truncation')


class PreparedContext:
    def __init__(self, batch, receipt, owner, *, _construct=None):
        if _construct is not _CONSTRUCT:
            raise ValueError('prepare actual inputs through Qwen35Context')
        self._batch = batch
        self._receipt = copy.deepcopy(receipt)
        self._owner = owner
        self._consumed = False
        self._lock = threading.Lock()

    @property
    def receipt(self):
        return copy.deepcopy(self._receipt)

    def consume(self, episode, *, role, component_identity_sha256):
        """Return the exact counted batch once; never reformat or resize it."""
        with self._lock:
            return self._consume(episode, role=role, component_identity_sha256=component_identity_sha256)

    def _consume(self, episode, *, role, component_identity_sha256):
        self._owner._current()
        if type(episode) is not DurableReplacementEpisode:
            raise ValueError('exact actual durable episode required at context handoff')
        if self._consumed:
            raise ValueError('prepared model context already consumed')
        state = episode.snapshot()
        if (role != self._receipt['role'] or component_identity_sha256 != self._receipt['component_identity_sha256']
                or state['episode_id'] != self._receipt['episode_id']
                or state['durability']['head_sha256'] != self._receipt['journal_head_sha256']
                or _tensors(self._batch) != self._receipt['tensor_bindings']):
            raise ValueError('prepared role/state/component/tensors changed before model consumption')
        self._consumed = True
        return self._batch

    def backbone_inputs(self, episode, *, component_identity_sha256):
        """Counted editor tensors + fresh cache-free backbone controls.

        Consume with the multimodal backbone, not the language generation head.
        Actual adapter activation and structured-decoder execution are external.
        """
        batch = self.consume(episode, role='editor', component_identity_sha256=component_identity_sha256)
        return {**batch, **copy.deepcopy(self._receipt['context_identity']['runtime_call_controls']['editor'])}

    def assessment_inputs(self, episode, *, component_identity_sha256):
        """Greedy generate controls request a fresh whole hybrid cache per call."""
        batch = self.consume(episode, role='assessor', component_identity_sha256=component_identity_sha256)
        return {**batch, **copy.deepcopy(self._receipt['context_identity']['runtime_call_controls']['assessor'])}

    def reference_backbone_inputs(self, episode, *, component_identity_sha256):
        """Separate single-use reference tensors, identical editor conditioning.

        The qualified external router still must select its actual independent
        frozen backbone. A declared SHA here does not authenticate that model.
        """
        batch = self.consume(episode, role='reference', component_identity_sha256=component_identity_sha256)
        return {**batch, **copy.deepcopy(self._receipt['context_identity']['runtime_call_controls']['editor'])}


class Qwen35Context:
    def __init__(self, pin_directory, expected_pin_sha256, *, role_prompts,
                 context_limit, min_pixels, max_pixels, assessor_generation_tokens):
        if (type(context_limit) is not int or not 0 < context_limit <= REFERENCE_LIMIT
                or any(type(v) is not int or v <= 0 for v in (min_pixels, max_pixels, assessor_generation_tokens))
                or min_pixels > max_pixels):
            raise ValueError('explicit bounded context/view/assessor-generation allowances required')
        if (not isinstance(role_prompts, dict) or set(role_prompts) != {'editor', 'assessor'}
                or any(not isinstance(v, str) or not v for v in role_prompts.values())):
            raise ValueError('complete separately frozen editor and assessor prompts required')
        self._root = Path(pin_directory).resolve()
        self._pin_sha = expected_pin_sha256
        raw = (self._root/'pin_receipt.json').read_bytes()
        if _sha(raw) != expected_pin_sha256:
            raise ValueError('processor/tokenizer receipt differs')
        self._pin = json.loads(raw)
        if self._pin['model'] != MODEL or self._pin['revision'] != REVISION or set(self._pin['files']) != ALLOWED:
            raise ValueError('exact adopted-model processor/tokenizer pin required')
        self._verify_pin()
        from transformers import AutoProcessor
        self._processor = AutoProcessor.from_pretrained(self._root, local_files_only=True, trust_remote_code=False)
        self._config = json.loads((self._root/'config.json').read_bytes())
        if self._config['model_type'] != 'qwen3_5':
            raise ValueError('historical Qwen3-VL config is not the adopted model')
        self._prompts = copy.deepcopy(role_prompts)
        self.limit = context_limit
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.assessor_generation_tokens = assessor_generation_tokens
        self.identity = {'version': VERSION, 'model': MODEL, 'revision': REVISION,
            'pin_receipt_sha256': expected_pin_sha256, 'code_sha256': _files(),
            'role_prompt_sha256': {k: digest(v) for k, v in role_prompts.items()},
            'context_limit': context_limit, 'min_pixels': min_pixels, 'max_pixels': max_pixels,
            'assessor_generation_tokens': assessor_generation_tokens,
            'editor_language_generation_tokens': 0, 'editor_output': 'separate structured action decoder',
            'reference_public_prompt_role': 'editor', 'reference_output': 'separate frozen backbone; no actor hidden-state borrowing',
            'runtime_call_controls': _call_controls(assessor_generation_tokens),
            'observation_long_edge': CANONICAL_LONG_EDGE,
            'view_frame_code_sha256': _sha(Path(inspect.getfile(resize)).read_bytes()),
            'enable_thinking': False, 'truncation': False, 'weight_loading': False,
            'versions': {p: importlib.metadata.version(p) for p in ('transformers', 'tokenizers', 'torch', 'numpy', 'pillow')},
            'processor_runtime': self._processor_identity()}
        self._identity_sha = digest(self.identity)

    def _verify_pin(self):
        if _sha((self._root/'pin_receipt.json').read_bytes()) != self._pin_sha:
            raise ValueError('processor/tokenizer receipt changed')
        permitted = ALLOWED | {'pin_receipt.json', 'model_metadata_at_pin.json'}
        if {p.name for p in self._root.iterdir()} - permitted:
            raise ValueError('unbound files in processor directory')
        for name, binding in self._pin['files'].items():
            path = (self._root/name).resolve()
            if not path.is_relative_to(self._root):
                raise ValueError('processor pin escapes directory')
            raw = path.read_bytes()
            if len(raw) != binding['bytes'] or _sha(raw) != binding['sha256']:
                raise ValueError('processor/tokenizer bytes differ: '+name)

    def _processor_identity(self):
        processor = self._processor
        tokenizer = processor.tokenizer
        classes = [type(processor), type(processor.image_processor), type(tokenizer)]
        return {'classes': [c.__module__+'.'+c.__name__ for c in classes],
            'class_source_sha256': {c.__module__+'.'+c.__name__: _sha(Path(inspect.getfile(c)).read_bytes()) for c in classes},
            'chat_template_sha256': digest(processor.chat_template),
            'image_processor_sha256': digest(processor.image_processor.to_dict()),
            'tokenizer_backend_sha256': _sha(tokenizer.backend_tokenizer.to_str().encode()),
            'tokenizer_options_sha256': digest({'padding_side': tokenizer.padding_side,
                'truncation_side': tokenizer.truncation_side, 'special_tokens': tokenizer.special_tokens_map})}

    def _current(self):
        self._verify_pin()
        if (digest(self.identity) != self._identity_sha or _files() != self.identity['code_sha256']
                or _sha(Path(inspect.getfile(resize)).read_bytes()) != self.identity['view_frame_code_sha256']
                or self._processor_identity() != self.identity['processor_runtime']
                or {k: digest(v) for k, v in self._prompts.items()} != self.identity['role_prompt_sha256']
                or (self.limit, self.min_pixels, self.max_pixels, self.assessor_generation_tokens)
                != (self.identity['context_limit'], self.identity['min_pixels'], self.identity['max_pixels'], self.identity['assessor_generation_tokens'])):
            raise ValueError('context runtime/options/prompts changed')

    def prepare(self, episode, request, *, role, ticket=None, reference_identity_sha256=None):
        """Prepare input for an editor reservation or actual current assessment.

        Prompt wording is a caller-qualified pin, not a new production prompt.
        Only actual source/current images and public applied state are visible.
        """
        self._current()
        if type(episode) is not DurableReplacementEpisode or role not in ('editor', 'assessor', 'reference'):
            raise ValueError('exact durable episode and explicit editor/assessor/reference role required')
        public_role = 'editor' if role == 'reference' else role
        if role == 'reference': require_sha(reference_identity_sha256, 'frozen reference policy')
        elif reference_identity_sha256 is not None: raise ValueError('reference identity is only valid for the explicit reference role')
        packet = episode.observation_packet()
        state = packet['snapshot']; binding = state['binding']
        if digest(request) != binding['request_sha256']:
            raise ValueError('complete visible request differs from frozen request')
        if binding['policy_identity_sha256'] == binding['assessor_identity_sha256']:
            raise ValueError('editor and assessment components must be separately identified')
        if state['status'] in ('closed', 'infrastructure_hold'):
            raise ValueError('closed or held episode cannot prepare another model call')
        if role == 'reference':
            if reference_identity_sha256 in (binding['policy_identity_sha256'], binding['assessor_identity_sha256']):
                raise ValueError('reference policy must have its own independent component identity')
            component = reference_identity_sha256
        else: component = binding['policy_identity_sha256'] if role == 'editor' else binding['assessor_identity_sha256']
        body = {'request': copy.deepcopy(request)}
        images = []; observations = []
        view_shape = fit_shape(packet['original_rgb'].shape[:2], CANONICAL_LONG_EDGE)
        source, source_receipt = _view(packet['original_rgb'], view_shape)
        images.append(source); observations.append({'role': 'immutable_original', **source_receipt})
        if public_role == 'editor':
            core = None if not isinstance(ticket, dict) else {k: v for k, v in ticket.items() if k != 'checkpoint'}
            if state['status'] != 'generation_reserved' or core != state.get('pending_reservation'):
                raise ValueError('editor context requires its exact live pre-generation reservation')
            phase = 'initial' if ticket['ordinal'] == 1 else 'replacement'
            body['execution_semantics'] = 'complete program from immutable original; no inherited controls or masks'
            if phase == 'replacement':
                first = state['attempts'][0]
                if first['status'] == 'valid':
                    assessment = copy.deepcopy(ticket['repair_trigger'])
                    evidence_sha = assessment.pop('evidence_sha256', None)
                    if (not isinstance(assessment.get('text'), str) or not assessment['text']
                            or evidence_sha != digest(assessment)):
                        raise ValueError('repair needs exact self-hashed text from the bound assessment component')
                    body['own_assessment'] = assessment
                else:
                    body['policy_invalid_initial'] = {'stage': first['stage'], 'reason': first['reason']}
        else:
            phase = 'current_assessment'
            if ticket is not None or packet['observation_attempt_id'] == 'original':
                raise ValueError('assessment requires an actually executed current candidate, not a fabricated preview')
            if state['status'] == 'generation_reserved':
                raise ValueError('assessment cannot change the context of an already reserved editor generation')
        if public_role == 'assessor' or phase == 'replacement' and packet['observation_attempt_id'] != 'original':
            observed, observed_receipt = _view(packet['observation_rgb'], view_shape)
            images.append(observed); observations.append({'role': 'actual_current_render', **observed_receipt})
            body['applied_state'] = {'attempt_id': packet['observation_attempt_id'],
                'calls': packet['applied_calls'], 'program_sha256': packet['program_sha256'],
                'output_sha256': packet['output_sha256'], 'mask_readback': packet['mask_readback']}
        messages = [{'role': 'system', 'content': self._prompts[public_role]},
            {'role': 'user', 'content': [{'type': 'image'} for _ in images]
                + [{'type': 'text', 'text': canonical(body).decode()}]}]
        text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        batch = self._processor(text=[text], images=images, return_tensors='pt', truncation=False,
            min_pixels=self.min_pixels, max_pixels=self.max_pixels)
        ids = batch['input_ids']
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError('exactly one prepared context required')
        count = int(ids.shape[1])
        reserve = 0 if public_role == 'editor' else self.assessor_generation_tokens
        receipt = {'schema': VERSION, 'context_identity': copy.deepcopy(self.identity),
            'episode_id': state['episode_id'], 'journal_head_sha256': state['durability']['head_sha256'],
            'role': role, 'public_prompt_role': public_role, 'phase': phase, 'component_identity_sha256': component,
            'conditioning_policy_identity_sha256': binding['policy_identity_sha256'],
            'request_sha256': binding['request_sha256'], 'source_sha256': binding['source_sha256'],
            'observed_attempt_id': packet['observation_attempt_id'], 'observed_output_sha256': packet['output_sha256'],
            'tool_contract_sha256': binding['tool_contract_sha256'],
            'input_tokens': count, 'reserved_generation_tokens': reserve, 'context_limit': self.limit,
            'fits': count+reserve <= self.limit, 'remaining_after_reservation': self.limit-count-reserve,
            'image_pad_tokens': int(torch.count_nonzero(ids == self._config['image_token_id']).item()),
            'image_grid_thw': batch['image_grid_thw'].tolist(), 'observations': observations,
            'messages_sha256': digest(messages), 'formatted_text_sha256': _sha(text.encode()),
            'visible_body_sha256': digest(body), 'tensor_bindings': _tensors(batch),
            'messages_truncated': False, 'observations_dropped': False, 'tool_schema_in_language_prompt': False,
            'scope': 'prepared input binding only; not adapter activation, inference, label authority or training admission'}
        # Same public editor tensors/prompt -> same conditioning identity even
        # when a separate frozen reference is the executing policy component.
        receipt['conditioning_sha256'] = digest({k: receipt[k] for k in
            ('context_identity', 'episode_id', 'journal_head_sha256', 'public_prompt_role', 'phase',
             'conditioning_policy_identity_sha256', 'request_sha256', 'source_sha256',
             'observed_attempt_id', 'observed_output_sha256', 'tool_contract_sha256',
             'messages_sha256', 'formatted_text_sha256', 'visible_body_sha256', 'tensor_bindings')})
        self._current()
        if episode.snapshot()['durability']['head_sha256'] != receipt['journal_head_sha256']:
            raise ValueError('episode advanced during context preparation')
        if not receipt['fits']:
            raise ContextOverflow(receipt)
        return PreparedContext(batch, receipt, self, _construct=_CONSTRUCT)
