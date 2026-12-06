"""Actual compact development inputs; adopted runtime and core sections5,15--16.

Every eligible body is measured by the pinned actual image/text processor.
The winning tensor batch is retained, bound and consumed once. No weights load.
Existing providers/defaults and frozen native inputs remain unchanged.
"""
import copy
import inspect
from pathlib import Path

import torch
from action_units_v2 import canonical, digest
from action_units_v2.contract import require_sha
from policy_replace_v1 import DurableReplacementEpisode
import policy_context_v2.context as upstream
from policy_context_v2.context import (_sha, _tensors, _view, fit_shape,
                                      CANONICAL_LONG_EDGE, ContextOverflow)
from policy_state_compact_candidate_v1 import select_view, restore_view
from policy_state_compact_candidate_v1 import compact as state_source

VERSION = 'actual-compact-state-qwen35-development-context/2'
_CONSTRUCT = object()


def _code():
    return {**state_source._code(), **{
        'policy_context_compact_v1/'+name: _sha(Path(__file__).with_name(name).read_bytes())
        for name in ('__init__.py', 'context.py')}}


def _functions(processor):
    methods = {'chat_template': processor.apply_chat_template, 'processor': processor.__call__,
               'image_processor': processor.image_processor.__call__, 'tokenizer': processor.tokenizer.__call__}
    return {name: getattr(method, '__func__', method) for name, method in methods.items()}


def _function_bindings(functions):
    try:
        return {name: {'qualname': fn.__module__+'.'+fn.__qualname__,
                       'source_sha256': _sha(Path(inspect.getfile(fn)).read_bytes())}
                for name, fn in functions.items()}
    except (AttributeError, OSError, TypeError) as error:
        raise ValueError('actual source-bound processor callables required') from error


class CompactPreparedContext(upstream.PreparedContext):
    def __init__(self, batch, receipt, owner, *, state_view, measured_counts, native_body, _construct=None):
        if _construct is not _CONSTRUCT:
            raise ValueError('prepare through CompactQwen35Context')
        super().__init__(batch, receipt, owner, _construct=upstream._CONSTRUCT)
        self._state_view = copy.deepcopy(state_view)
        self._measured_counts = copy.deepcopy(measured_counts)
        # Core §§5,18.2: this owned cache is the exact result of prepare's full
        # bounded restore AND canonical all-format reselection, not an unchecked
        # replacement for that validation. Public access returns a fresh copy.
        self._native_body = copy.deepcopy(native_body)
        self._guard = digest({'receipt': self._receipt, 'view': self._state_view,
                              'counts': self._measured_counts, 'native': self._native_body})
        self._check_cached_native()

    @property
    def state_view(self):
        return copy.deepcopy(self._state_view)

    def _check_cached_native(self):
        self._owner._current()
        if digest({'receipt': self._receipt, 'view': self._state_view,
                   'counts': self._measured_counts, 'native': self._native_body}) != self._guard:
            raise ValueError('compact receipt/view/actual measurements/native cache changed')
        if (digest(self._native_body) != self._receipt['native_visible_body_sha256']
                or digest(self._state_view['visible_body']) != self._receipt['visible_body_sha256']
                or self._state_view['receipt'] != self._receipt['state_view_receipt']
                or self._measured_counts.get(self._receipt['visible_body_sha256']) != self._receipt['input_tokens']):
            raise ValueError('complete native state differs from actual processor binding')

    @property
    def native_body(self):
        self._check_cached_native()
        return copy.deepcopy(self._native_body)

    def _consume(self, episode, *, role, component_identity_sha256):
        self._check_cached_native()
        return super()._consume(episode, role=role, component_identity_sha256=component_identity_sha256)


class CompactQwen35Context(upstream.Qwen35Context):
    def __init__(self, pin_directory, expected_pin_sha256, *, state_limits, **options):
        if type(state_limits) is not dict or set(state_limits) != {
                'max_input_bytes','max_nodes','max_depth','max_visible_bytes','max_dag_bytes'}:
            raise ValueError('complete explicit native/visible/expanded state bounds required')
        self._state_limits = state_source._bounds(**state_limits)
        super().__init__(pin_directory, expected_pin_sha256, **options)
        self._processor_functions = _functions(self._processor)
        self.identity['version'] = VERSION
        self.identity['compact_state'] = {
            'code_sha256': _code(), 'state_limits': copy.deepcopy(self._state_limits),
            'processor_callables': _function_bindings(self._processor_functions),
            'selection_rule': 'minimum actual complete processor input tokens; fixed mode tie order',
            'candidate_measurements': 'actual pinned image/text processor, no recorded grids',
            'receipt_external_to_language_text': True, 'development_context_enabled': True,
            'production_context_activated': False, 'pretrained_comprehension_qualified': False,
            'native_cache': 'owned exact initially restored/reselected body; guarded copies and single-use consumption'}
        self._identity_sha = digest(self.identity)

    def _current(self):
        super()._current()
        actual = _functions(self._processor); expected = self.identity['compact_state']
        if (expected['code_sha256'] != _code() or self._state_limits != expected['state_limits']
                or any(actual[name] is not fn for name, fn in self._processor_functions.items())
                or _function_bindings(actual) != expected['processor_callables']):
            raise ValueError('compact provider/codec/limits/processor callables drifted')

    def _messages(self, body, public_role, image_count):
        return [{'role':'system','content':self._prompts[public_role]},
                {'role':'user','content':[{'type':'image'} for _ in range(image_count)]
                 + [{'type':'text','text':canonical(body).decode()}]}]

    def _actual_view(self, native, images, observations, public_role):
        measured_counts = {}; measurements = {}; best = {}; image_binding = None
        measurement_id = digest({'context_identity':self.identity, 'native_body_sha256':digest(native),
                                 'observations':observations, 'public_prompt_role':public_role,
                                 'method':'actual pinned processor for every eligible complete body'})
        def measure(body):
            nonlocal image_binding
            self._current(); key = digest(body)
            if key in measured_counts:
                return measured_counts[key]
            messages = self._messages(body, public_role, len(images))
            text = self._processor.apply_chat_template(messages, tokenize=False,
                        add_generation_prompt=True, enable_thinking=False)
            batch = self._processor(text=[text], images=images, return_tensors='pt', truncation=False,
                                    min_pixels=self.min_pixels, max_pixels=self.max_pixels)
            ids = batch['input_ids']
            if ids.ndim != 2 or ids.shape[0] != 1:
                raise ValueError('one complete actual processor input required')
            count = int(ids.shape[1]); bindings = _tensors(batch)
            observed_images = {name:value for name,value in bindings.items()
                               if name.startswith(('pixel_','image_'))}
            if image_binding is None:
                image_binding = observed_images
            elif observed_images != image_binding:
                raise ValueError('image tensors differ across state-format measurements')
            measured_counts[key] = count
            measurements[key] = {'input_tokens':count, 'tensor_bindings':bindings,
                                 'messages_sha256':digest(messages), 'formatted_text_sha256':_sha(text.encode())}
            # The selector visits its fixed tie order. Retain only the first
            # minimum, rather than storing five full multimodal tensor batches.
            if not best or count < best['count']:
                best.clear(); best.update(count=count,key=key,batch=batch)
            return count
        view = select_view(native, measure=measure, measurement_identity=measurement_id, **self._state_limits)
        def cached_measure(body):
            if digest(body) not in measured_counts:
                raise ValueError('restored alternative lacks actual processor provenance')
            return measured_counts[digest(body)]
        restored = restore_view(view, measure=cached_measure, measurement_identity=measurement_id,
                                **self._state_limits)
        if canonical(restored) != canonical(native) or best['key'] != digest(view['visible_body']):
            raise ValueError('actual selected tensors or exact native reconstruction differ')
        batch = best['batch']; selected = measurements[best['key']]
        if _tensors(batch) != selected['tensor_bindings']:
            raise ValueError('winning actual tensor batch changed during selection')
        return view, batch, measurement_id, measured_counts, measurements, selected, restored

    def prepare(self, episode, request, *, role, ticket=None, reference_identity_sha256=None):
        self._current()
        if type(episode) is not DurableReplacementEpisode or role not in ('editor','assessor','reference'):
            raise ValueError('exact durable episode and explicit component role required')
        public_role = 'editor' if role == 'reference' else role
        if role == 'reference':
            require_sha(reference_identity_sha256, 'frozen reference policy')
        elif reference_identity_sha256 is not None:
            raise ValueError('reference identity applies only to the reference role')
        packet = episode.observation_packet(); state = packet['snapshot']; binding = state['binding']
        if digest(request) != binding['request_sha256']:
            raise ValueError('complete request differs from frozen request')
        if binding['policy_identity_sha256'] == binding['assessor_identity_sha256']:
            raise ValueError('editor and assessor require independent identities')
        if state['status'] in ('closed','infrastructure_hold'):
            raise ValueError('closed or held episode cannot prepare another call')
        if role == 'reference':
            if reference_identity_sha256 in (binding['policy_identity_sha256'],binding['assessor_identity_sha256']):
                raise ValueError('reference requires its own independent component')
            component = reference_identity_sha256
        else:
            component = binding['policy_identity_sha256'] if role == 'editor' else binding['assessor_identity_sha256']
        body = {'request':copy.deepcopy(request)}; images = []; observations = []
        shape = fit_shape(packet['original_rgb'].shape[:2], CANONICAL_LONG_EDGE)
        source, source_receipt = _view(packet['original_rgb'], shape)
        images.append(source); observations.append({'role':'immutable_original',**source_receipt})
        if public_role == 'editor':
            core = None if not isinstance(ticket,dict) else {k:v for k,v in ticket.items() if k != 'checkpoint'}
            if state['status'] != 'generation_reserved' or core != state.get('pending_reservation'):
                raise ValueError('editor requires its exact live generation reservation')
            phase = 'initial' if ticket['ordinal'] == 1 else 'replacement'
            body['execution_semantics'] = 'complete program from immutable original; no inherited controls or masks'
            if phase == 'replacement':
                first = state['attempts'][0]
                if first['status'] == 'valid':
                    assessment = copy.deepcopy(ticket['repair_trigger']); evidence = assessment.pop('evidence_sha256',None)
                    if not isinstance(assessment.get('text'),str) or not assessment['text'] or evidence != digest(assessment):
                        raise ValueError('repair requires the exact bound assessment text')
                    body['own_assessment'] = assessment
                else:
                    body['policy_invalid_initial'] = {'stage':first['stage'],'reason':first['reason']}
        else:
            phase = 'current_assessment'
            if ticket is not None or packet['observation_attempt_id'] == 'original':
                raise ValueError('assessment requires an actually executed current candidate')
            if state['status'] == 'generation_reserved':
                raise ValueError('assessment cannot change an already reserved generation')
        if public_role == 'assessor' or phase == 'replacement' and packet['observation_attempt_id'] != 'original':
            current, current_receipt = _view(packet['observation_rgb'], shape)
            images.append(current); observations.append({'role':'actual_current_render',**current_receipt})
            body['applied_state'] = {'attempt_id':packet['observation_attempt_id'],'calls':packet['applied_calls'],
                                    'program_sha256':packet['program_sha256'],'output_sha256':packet['output_sha256'],
                                    'mask_readback':packet['mask_readback']}
        native_sha = digest(body)
        view,batch,measurement_id,counts,measurements,selected,restored = self._actual_view(body,images,observations,public_role)
        count = int(batch['input_ids'].shape[1]); reserve = 0 if public_role == 'editor' else self.assessor_generation_tokens
        receipt = {'schema':VERSION,'context_identity':copy.deepcopy(self.identity),
            'native_visible_body_sha256':native_sha,'state_view_receipt':copy.deepcopy(view['receipt']),
            'state_measurement_sha256':measurement_id,'actual_processor_measurements':measurements,
            'actual_processor_measurements_count':len(measurements),'all_candidate_image_tensor_bindings_equal':True,
            'state_view_receipt_external_to_language_text':True,'development_context_enabled':True,
            'production_context_activated':False,'episode_id':state['episode_id'],
            'journal_head_sha256':state['durability']['head_sha256'],'role':role,'public_prompt_role':public_role,
            'phase':phase,'component_identity_sha256':component,'conditioning_policy_identity_sha256':binding['policy_identity_sha256'],
            'request_sha256':binding['request_sha256'],'source_sha256':binding['source_sha256'],
            'observed_attempt_id':packet['observation_attempt_id'],'observed_output_sha256':packet['output_sha256'],
            'tool_contract_sha256':binding['tool_contract_sha256'],'input_tokens':count,'reserved_generation_tokens':reserve,
            'context_limit':self.limit,'fits':count+reserve<=self.limit,'remaining_after_reservation':self.limit-count-reserve,
            'image_pad_tokens':int(torch.count_nonzero(batch['input_ids']==self._config['image_token_id']).item()),
            'image_grid_thw':batch['image_grid_thw'].tolist(),'observations':observations,
            'messages_sha256':selected['messages_sha256'],'formatted_text_sha256':selected['formatted_text_sha256'],
            'visible_body_sha256':digest(view['visible_body']),'tensor_bindings':selected['tensor_bindings'],
            'messages_truncated':False,'observations_dropped':False,'tool_schema_in_language_prompt':False,
            'scope':'Actual compact processor input binding; not pretrained comprehension, training or production activation'}
        receipt['conditioning_sha256'] = digest({k:receipt[k] for k in (
            'context_identity','episode_id','journal_head_sha256','public_prompt_role','phase',
            'conditioning_policy_identity_sha256','request_sha256','source_sha256','observed_attempt_id',
            'observed_output_sha256','tool_contract_sha256','messages_sha256','formatted_text_sha256',
            'visible_body_sha256','tensor_bindings','native_visible_body_sha256','state_view_receipt',
            'state_measurement_sha256','actual_processor_measurements')})
        self._current()
        if episode.snapshot()['durability']['head_sha256'] != receipt['journal_head_sha256']:
            raise ValueError('episode advanced during actual compact preparation')
        if not receipt['fits']:
            raise ContextOverflow(receipt)
        return CompactPreparedContext(batch,receipt,self,state_view=view,measured_counts=counts,
                                      native_body=restored,_construct=_CONSTRUCT)
