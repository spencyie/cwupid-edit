"""Shared staged parallel decoder mechanics; adopted Round 13 §§2–4.

All dimensions/layer taps are explicit qualification inputs. No production
configuration, full schema compiler, pretrained model or optimizer is selected.
"""
import copy
from dataclasses import asdict, dataclass, fields
import hashlib
import math
from pathlib import Path
import torch
from torch import nn
from action_units_v2 import canonical, digest
from action_units_v2.contract import require_sha, _immutable_tuple
from policy_masks_v3 import MAX_MASKS, MAX_POINTS, MAX_DEPTH
from policy_probability_v1 import Bernoulli, Categorical, CardinalityBernoulli, UniformInteger, CensoredNormal
from policy_probability_v1.trace import STAGES
from .raster import RasterObservation, FEATURES
from policy_decoder_batch_identity_v1 import identity as _batch_identity
_BATCH_BINDING = _batch_identity.source_binding
_BATCH_BINDING_CODE = _BATCH_BINDING.__code__
_BATCH_API = _BATCH_BINDING()
_BATCH_SOURCE_PATH = Path(_batch_identity.__file__).resolve()
_BATCH_SOURCE_SHA = hashlib.sha256(_BATCH_SOURCE_PATH.read_bytes()).hexdigest()


@dataclass(frozen=True)
class HeadSpec:
    name: str
    kind: str
    stages: tuple
    values: tuple = ()
    low: float = 0.
    high: float = 1.
    defaults: tuple = ()
    size: int = 0
    minimum: int = 0
    maximum: int = 0

    def checked(self):
        if (type(self.name) is not str or not self.name or self.kind not in
                ('presence', 'categorical', 'normal', 'knot_vector', 'uniform_integer')
                or type(self.stages) is not tuple or not self.stages or len(set(self.stages)) != len(self.stages)
                or type(self.values) is not tuple or type(self.defaults) is not tuple
                or any(s not in STAGES for s in self.stages)):
            raise ValueError('named primitive with declared unique stages required')
        # Validation uses tiny temporary CPU values even when the model shell
        # itself is being built on meta. No full-model weights are allocated.
        with torch.device('cpu'):
            if self.kind == 'categorical': Categorical(self.values, torch.zeros(len(self.values)))
            if self.kind == 'normal':
                CensoredNormal(self.low, self.high, 0., 0., defaults=self.defaults,
                    atom_logits=torch.zeros(1+len(set(self.defaults))) if self.defaults else None)
            if self.kind == 'knot_vector': CardinalityBernoulli(torch.zeros(self.size), self.minimum, self.maximum)
            if self.kind == 'uniform_integer': UniformInteger(self.low, self.high)
        return self

    @property
    def output_width(self):
        return {'presence': 1, 'categorical': len(self.values), 'normal': 2+(1+len(set(self.defaults)) if self.defaults else 0),
            'knot_vector': self.size, 'uniform_integer': 0}[self.kind]

    @property
    def feature_width(self):
        return len(self.values) if self.kind == 'categorical' else self.size if self.kind == 'knot_vector' else 1

    def distribution(self, raw):
        if raw.ndim != 1 or len(raw) != self.output_width: raise ValueError('complete exact head output required')
        if self.kind == 'presence': return Bernoulli(raw[0])
        if self.kind == 'categorical': return Categorical(self.values, raw)
        if self.kind == 'normal': return CensoredNormal(self.low, self.high, raw[0], raw[1],
            defaults=self.defaults, atom_logits=raw[2:] if self.defaults else None)
        if self.kind == 'knot_vector': return CardinalityBernoulli(raw, self.minimum, self.maximum)
        return UniformInteger(self.low, self.high, device=raw.device)

    def value_features(self, value, anchor):
        # Validate literal support independently of any teacher-forced target
        # logit. These are only PREVIOUS decisions, not current-stage answers.
        raw = anchor.new_zeros(self.output_width)
        if not bool(torch.isfinite(self.distribution(raw).log_prob(value))):
            raise ValueError('committed prior decision has no declared primitive support')
        if self.kind == 'categorical':
            index = [canonical(v) for v in self.values].index(canonical(value))
            result = anchor.new_zeros(len(self.values)); result[index] = 1.; return result
        if self.kind == 'knot_vector': return anchor.new_tensor(value)
        if self.kind == 'presence': return anchor.new_tensor([int(value)])
        span = self.high-self.low
        return anchor.new_tensor([0. if span == 0 else (value-self.low)/span])


@dataclass(frozen=True)
class OperationSpec:
    name: str
    global_allowed: bool
    local_allowed: bool


@dataclass(frozen=True)
class DecoderConfig:
    memory_width: int
    memory_layers: tuple
    width: int
    layers: int
    attention_heads: int
    feedforward_width: int
    operations: tuple
    heads: tuple

    def checked(self):
        dimensions = (self.memory_width, self.width, self.layers, self.attention_heads, self.feedforward_width)
        if (any(type(n) is not int or n <= 0 for n in dimensions) or self.width % self.attention_heads
                or not self.memory_layers or any(type(i) is not int or i < 0 for i in self.memory_layers)
                or len(set(self.memory_layers)) != len(self.memory_layers)):
            raise ValueError('explicit valid model dimensions and distinct layer taps required')
        if (type(self.operations) is not tuple or not self.operations or any(type(op) is not OperationSpec or type(op.name) is not str or not op.name
                or type(op.global_allowed) is not bool or type(op.local_allowed) is not bool
                or not (op.global_allowed or op.local_allowed) for op in self.operations)
                or len({op.name for op in self.operations}) != len(self.operations)):
            raise ValueError('complete unique operation domains required')
        if not self.heads or len({h.name for h in self.heads}) != len(self.heads): raise ValueError('unique head registry required')
        for head in self.heads: head.checked()
        return self

    def to_dict(self):
        # 4 November handoff §Efficiency targets(1): avoid recursively copying
        # enormous immutable categorical tuples on every identity check. Fresh
        # dictionaries preserve asdict isolation; unexpected mutable/subclass
        # leaves retain the original full deepcopy behavior.
        def plain(value):
            return type(value) in (str, int, float, bool, type(None)) or _immutable_tuple(value)
        if (type(self) is DecoderConfig and type(self.operations) is tuple and type(self.heads) is tuple
                and all(type(op) is OperationSpec for op in self.operations)
                and all(type(head) is HeadSpec for head in self.heads)):
            outer = {field.name: getattr(self, field.name) for field in fields(self)
                     if field.name not in ('operations', 'heads')}
            operations = tuple({field.name: getattr(op, field.name) for field in fields(op)} for op in self.operations)
            heads = tuple({field.name: getattr(head, field.name) for field in fields(head)} for head in self.heads)
            if all(plain(value) for row in (outer, *operations, *heads) for value in row.values()):
                return {**outer, 'operations': operations, 'heads': heads}
        return asdict(self)


@dataclass(frozen=True)
class QueryKey:
    head: str
    operation: str
    target_slot: int  # -1 global; 0..15 actual mask slot, never a reserved name.
    tree_path: tuple = ()
    record_index: int = 0
    component_index: int = 0

    def event_path(self, stage): return 'query:'+digest({'stage': stage, **asdict(self)})


@dataclass(frozen=True)
class PrefixDecision:
    stage: str
    query: QueryKey
    value: object


class MemoryBank:
    """Own-backbone hidden states with explicit observation/component identity.

    Tensor versions detect ordinary mutation, not malicious raw storage writes.
    Inference tensors must be cloned outside their inference lease first.
    """
    def __init__(self, hidden_states, attention_mask, *, role, component_sha256, context_sha256, source_sha256):
        if role not in ('editor', 'reference'): raise ValueError('assessment cannot supply action-decoder memory')
        for name, value in (('component', component_sha256), ('context', context_sha256)):
            require_sha(value, name)
        self.hidden_states = tuple(hidden_states); self.attention_mask = attention_mask
        if (not self.hidden_states or not isinstance(self.hidden_states[0], torch.Tensor)
                or self.hidden_states[0].ndim != 3): raise ValueError('batched Qwen hidden states required')
        b = self.hidden_states[0].shape[0]
        sources = (source_sha256,)*b if type(source_sha256) is str else tuple(source_sha256)
        if len(sources) != b: raise ValueError('one source identity per memory record required')
        for value in sources: require_sha(value, 'source')
        self.role = role; self.component_sha256 = component_sha256; self.context_sha256 = context_sha256; self.source_sha256 = sources
        self._identity = (role, component_sha256, context_sha256, sources)
        self._versions = self._snapshot()

    def _snapshot(self):
        tensors = (*self.hidden_states, self.attention_mask)
        if not self.hidden_states or any(not isinstance(t, torch.Tensor) or t.device.type == 'meta' for t in tensors):
            raise ValueError('actual backbone tensors required')
        try: return tuple((id(t), t.data_ptr(), tuple(t.shape), str(t.device), str(t.dtype), t._version, t.requires_grad) for t in tensors)
        except RuntimeError as error: raise ValueError('clone inference outputs outside their lease before binding memory') from error

    def verify(self):
        if (self._snapshot() != self._versions
                or (self.role, self.component_sha256, self.context_sha256, self.source_sha256) != self._identity):
            raise ValueError('backbone memory, identity or attention mask changed')


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        # Round 13 §§2,3: stage-parallel shared weights and deterministic heads.
        self.norm1 = nn.LayerNorm(c.width); self.norm2 = nn.LayerNorm(c.width); self.norm3 = nn.LayerNorm(c.width)
        self.self_attention = nn.MultiheadAttention(c.width, c.attention_heads, dropout=0., batch_first=True)
        self.cross_attention = nn.MultiheadAttention(c.width, c.attention_heads, dropout=0., batch_first=True)
        self.feedforward = nn.Sequential(nn.Linear(c.width, c.feedforward_width), nn.GELU(), nn.Linear(c.feedforward_width, c.width))

    def forward(self, x, query_mask, memory, memory_mask):
        norm = self.norm1(x)
        x = x+self.self_attention(norm, norm, norm, key_padding_mask=~query_mask, need_weights=False)[0]
        x = x+self.cross_attention(self.norm2(x), memory, memory, key_padding_mask=~memory_mask, need_weights=False)[0]
        x = x+self.feedforward(self.norm3(x))
        return x.masked_fill(~query_mask.unsqueeze(-1), 0.)


class SharedDecoder(nn.Module):
    def __init__(self, config, *, role='editor'):
        super().__init__(); self.config = copy.deepcopy(config).checked()
        if role not in ('editor', 'reference'): raise ValueError('separate editor/reference decoder role required')
        self.role = role; c = self.config
        self._heads = {h.name: i for i, h in enumerate(c.heads)}
        self._operations = {op.name: i for i, op in enumerate(c.operations)}
        self.query_head = nn.Embedding(len(c.heads), c.width); self.query_operation = nn.Embedding(len(c.operations), c.width)
        self.query_target = nn.Embedding(MAX_MASKS+1, c.width); self.query_stage = nn.Embedding(len(STAGES), c.width)
        self.query_record = nn.Embedding(MAX_POINTS, c.width); self.query_component = nn.Embedding(4, c.width)
        self.query_tree_length = nn.Embedding(MAX_DEPTH+1, c.width)
        self.query_tree = nn.ModuleList(nn.Embedding(MAX_MASKS, c.width) for _ in range(MAX_DEPTH))
        self.memory_projection = nn.ModuleList(nn.Linear(c.memory_width, c.width) for _ in c.memory_layers)
        self.memory_layer = nn.Embedding(len(c.memory_layers), c.width)
        self.value_projection = nn.ModuleList(nn.Linear(h.feature_width, c.width, bias=False) for h in c.heads)
        self.raster_projection = nn.Linear(len(FEATURES), c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.final_norm = nn.LayerNorm(c.width)
        self.output_heads = nn.ModuleList(nn.Linear(c.width, h.output_width) if h.output_width else nn.Identity() for h in c.heads)
        if role == 'reference': self.requires_grad_(False); self.eval()

    def check_query(self, query, stage):
        if type(query) is not QueryKey or query.head not in self._heads or query.operation not in self._operations:
            raise ValueError('complete registered query key required')
        if stage not in self.config.heads[self._heads[query.head]].stages: raise ValueError('head assigned to the wrong stage')
        op = self.config.operations[self._operations[query.operation]]
        if (type(query.target_slot) is not int or not -1 <= query.target_slot < MAX_MASKS
                or query.target_slot == -1 and not op.global_allowed or query.target_slot >= 0 and not op.local_allowed
                or type(query.tree_path) is not tuple or len(query.tree_path) > MAX_DEPTH
                or any(type(i) is not int or not 0 <= i < MAX_MASKS for i in query.tree_path)
                or type(query.record_index) is not int or not 0 <= query.record_index < MAX_POINTS
                or type(query.component_index) is not int or not 0 <= query.component_index < 4):
            raise ValueError('query outside actual operation/target/tree/geometry domain; no truncation')
        if stage.startswith('T') and len(query.tree_path) != int(stage[1:]):
            raise ValueError('combine-tree query must use its actual T-level depth')
        if stage == 'S' and query.tree_path: raise ValueError('S cannot consume later tree descendants')

    def _query(self, query, stage):
        self.check_query(query, stage)
        anchor = self.query_head.weight
        idx = lambda i: torch.tensor(i, dtype=torch.long, device=anchor.device)
        x = (self.query_head(idx(self._heads[query.head]))+self.query_operation(idx(self._operations[query.operation]))
            +self.query_target(idx(query.target_slot+1))+self.query_stage(idx(STAGES.index(stage)))
            +self.query_record(idx(query.record_index))+self.query_component(idx(query.component_index))
            +self.query_tree_length(idx(len(query.tree_path))))
        for depth, child in enumerate(query.tree_path): x = x+self.query_tree[depth](idx(child))
        return x

    def _queries(self, queries, stage):
        """Round13 §2 parallel query features, preserving literal addition order.

        Embedding lookups are gathered once per feature and active tree depth.
        The scalar _query route is retained as an independent compatibility
        oracle. No current targets, probabilities or future prefixes enter.
        Output heads and attention kernels retain their existing execution.
        """
        for query in queries: self.check_query(query, stage)
        anchor = self.query_head.weight
        if not queries: return anchor.new_empty((0, self.config.width))
        def index(values): return torch.tensor(values, dtype=torch.long, device=anchor.device)
        x = (self.query_head(index([self._heads[q.head] for q in queries]))
            +self.query_operation(index([self._operations[q.operation] for q in queries]))
            +self.query_target(index([q.target_slot+1 for q in queries]))
            +self.query_stage(index([STAGES.index(stage)]*len(queries)))
            +self.query_record(index([q.record_index for q in queries]))
            +self.query_component(index([q.component_index for q in queries]))
            +self.query_tree_length(index([len(q.tree_path) for q in queries])))
        for depth in range(MAX_DEPTH):
            active = [i for i,q in enumerate(queries) if len(q.tree_path)>depth]
            if active:
                rows = index(active)
                x = x.index_copy(0, rows, x.index_select(0, rows)
                    +self.query_tree[depth](index([queries[i].tree_path[depth] for i in active])))
        return x

    def _prior(self, record, stage):
        if type(record) is not PrefixDecision or record.stage not in STAGES or STAGES.index(record.stage) >= STAGES.index(stage):
            raise ValueError('only already committed earlier-stage literal decisions may condition a pass')
        q = self._query(record.query, record.stage); index = self._heads[record.query.head]
        features = self.config.heads[index].value_features(record.value, q)
        return q+self.value_projection[index](features)

    def forward(self, stage, queries, memory, *, prefixes, rasters=None, structural_program_sha256=None):
        if stage not in STAGES or type(memory) is not MemoryBank or memory.role != self.role:
            raise ValueError('exact stage and own-role backbone memory required')
        memory.verify(); anchor = self.query_head.weight
        if self.role == 'reference' and (self.training or any(p.requires_grad for p in self.parameters())
                or any(t.requires_grad for t in memory.hidden_states)):
            raise ValueError('reference backbone/decoder must remain independently frozen')
        states = memory.hidden_states
        if max(self.config.memory_layers) >= len(states): raise ValueError('declared Qwen layer tap missing')
        selected = [states[i] for i in self.config.memory_layers]
        b, t, width = selected[0].shape if selected[0].ndim == 3 else (0, 0, 0)
        if (not b or not t or width != self.config.memory_width
                or any(tuple(v.shape) != (b, t, width) or v.device != anchor.device or v.dtype != anchor.dtype
                    or not bool(torch.isfinite(v).all()) for v in selected)
                or memory.attention_mask.dtype != torch.bool or memory.attention_mask.device != anchor.device
                or tuple(memory.attention_mask.shape) != (b, t) or not bool(memory.attention_mask.any(1).all())
                or len(queries) != b or len(prefixes) != b):
            raise ValueError('complete finite same-device/dtype backbone and ragged-query batch required')
        if stage != 'V' and (rasters is not None or structural_program_sha256 is not None):
            raise ValueError('future actual-raster information is restricted to V')
        if stage == 'V' and (rasters is None or structural_program_sha256 is None
                or len(rasters) != b or len(structural_program_sha256) != b):
            raise ValueError('V requires an actual sampled-geometry raster packet for every record')
        memories = []; query_rows = []
        projected = [p(value)+self.memory_layer.weight[i] for i, (p, value) in enumerate(zip(self.memory_projection, selected))]
        base = torch.cat(projected, dim=1); base_mask = memory.attention_mask.repeat(1, len(projected))
        for row in range(b):
            keys = [q.event_path(stage) for q in queries[row]]
            if len(set(keys)) != len(keys): raise ValueError('duplicate query cannot become a second probability event')
            query_rows.append(list(self._queries(queries[row], stage).unbind(0)))
            if any(type(p) is not PrefixDecision for p in prefixes[row]): raise ValueError('literal committed prefix records required')
            prior_keys = [p.query.event_path(p.stage) for p in prefixes[row]]
            if len(set(prior_keys)) != len(prior_keys): raise ValueError('duplicate committed prefix event')
            extra = [self._prior(p, stage) for p in prefixes[row]]
            if stage == 'V':
                if type(rasters[row]) is not RasterObservation: raise ValueError('actual renderer observation required')
                observation = rasters[row].verify(source_sha256=memory.source_sha256[row],
                    structural_program_sha256=structural_program_sha256[row])
                slots = {r['slot'] for r in observation['masks']}
                if any(q.target_slot >= 0 and q.target_slot not in slots for q in queries[row]):
                    raise ValueError('V target has no actual sampled mask raster')
                for observed in observation['masks']:
                    extra.append(self.raster_projection(anchor.new_tensor(observed['features']))
                        +self.query_target.weight[observed['slot']+1])
            memories.append((base[row], base_mask[row], extra))
        n = max(map(len, query_rows), default=0)
        if n == 0: return tuple(() for _ in range(b))  # No padding event or hidden neural pass.
        active = [i for i, rows in enumerate(query_rows) if rows]
        max_memory = max(len(memories[i][0])+len(memories[i][2]) for i in active)
        x = anchor.new_zeros((len(active), n, self.config.width)); qmask = torch.zeros((len(active), n), device=anchor.device, dtype=torch.bool)
        mem = anchor.new_zeros((len(active), max_memory, self.config.width)); mmask = torch.zeros((len(active), max_memory), device=anchor.device, dtype=torch.bool)
        for index, row in enumerate(active):
            values = torch.stack(query_rows[row]); x[index, :len(values)] = values; qmask[index, :len(values)] = True
            main, mask, extra = memories[row]
            combined = torch.cat((main, torch.stack(extra)), dim=0) if extra else main
            mem[index, :len(combined)] = combined; mmask[index, :len(main)] = mask
            mmask[index, len(main):len(combined)] = True
        for block in self.blocks: x = block(x, qmask, mem, mmask)
        x = self.final_norm(x)
        outputs = [() for _ in range(b)]
        for index, row in enumerate(active):
            outputs[row] = tuple(self.output_heads[self._heads[q.head]](x[index, j])
                if self.config.heads[self._heads[q.head]].output_width else x[index, j, :0]
                for j, q in enumerate(queries[row]))
        memory.verify()
        if any(not bool(torch.isfinite(raw).all()) for rows in outputs for raw in rows):
            raise ValueError('nonfinite decoder head; hold without dropping/resampling')
        return tuple(outputs)

    def _identity_api(self):
        if (_batch_identity.source_binding is not _BATCH_BINDING or _BATCH_BINDING.__code__ is not _BATCH_BINDING_CODE
                or _BATCH_BINDING.__globals__ is not _batch_identity.__dict__
                or hashlib.sha256(_BATCH_SOURCE_PATH.read_bytes()).hexdigest() != _BATCH_SOURCE_SHA):
            raise ValueError('source-authenticated original batch identity API changed')
        api = _BATCH_BINDING()
        if api != _BATCH_API: raise ValueError('closed original batch identity API tuple changed')
        return api

    def integrity_checkpoint(self):
        # Inactive unless an explicit diagnostic DecoderBatchIdentity owns us.
        SharedDecoder._identity_api(self)[2](self)

    def fingerprint(self, *, max_tensor_bytes):
        cached = SharedDecoder._identity_api(self)[0](self, max_tensor_bytes=max_tensor_bytes)
        if cached is not None: return cached
        from policy_branching_v1 import BranchPlan
        from policy_curve_events_v1 import ordered_integer_category
        import inspect
        total = sum(t.numel()*t.element_size() for t in self.state_dict().values())
        if type(max_tensor_bytes) is not int or total > max_tensor_bytes: raise ValueError('explicit decoder fingerprint host-read bound exceeded')
        entries = []
        for name, value in self.state_dict().items():
            if value.device.type == 'meta': raise ValueError('meta topology has no checkpoint weights')
            entries.append({'name': name, 'shape': list(value.shape), 'dtype': str(value.dtype),
                'sha256': hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()})
        code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}
        code.update({'branching/'+p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(inspect.getfile(BranchPlan)).parent.glob('*.py'))})
        code.update({'curve_events/'+p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(inspect.getfile(ordered_integer_category)).parent.glob('*.py'))})
        code.update({'batch_identity/'+p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(_BATCH_SOURCE_PATH.parent.glob('*.py'))})
        return digest({'config': self.config.to_dict(), 'parameters': entries, 'code': code})


def frozen_reference(actor):
    if type(actor) is not SharedDecoder or actor.role != 'editor': raise ValueError('exact editor decoder required')
    if any(p.device.type == 'meta' for p in actor.parameters()): raise ValueError('actual loaded decoder required for reference storage checks')
    result = copy.deepcopy(actor); result.role = 'reference'; result.requires_grad_(False); result.eval()
    actor_storage = {p.untyped_storage().data_ptr() for p in actor.parameters() if p.numel()}
    if any(p.untyped_storage().data_ptr() in actor_storage for p in result.parameters() if p.numel()):
        raise ValueError('reference shares actor decoder storage')
    return result
