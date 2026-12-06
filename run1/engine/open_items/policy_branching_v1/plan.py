"""Round 13 §§2–3: one neural pass, conditionally scored descendants.

This cursor only orders already computed head outputs. The owning grammar and
session must bind its plan identity, score actual observations and hold on any
failure. No network, RNG, probability, labels or retry is hidden here.
"""
import copy
from dataclasses import dataclass
from functools import wraps
from action_units_v2 import canonical, digest
from policy_decoder_v1.core import QueryKey, PrefixDecision, HeadSpec
from policy_probability_v1.trace import STAGES
from policy_curve_events_v1 import ordered_integer_category
from policy_probability_v1.conditional import LuminanceCensoring


@dataclass(frozen=True)
class Condition:
    parent: str
    operator: str
    value: object

    def checked(self):
        if type(self.parent) is not str or not self.parent or self.operator not in ('equals', 'contains', 'one_of'):
            raise ValueError('declared earlier event and qualified condition required')
        canonical(self.value)
        if self.operator == 'one_of' and (type(self.value) not in (tuple, list) or not self.value
                or len({canonical(v) for v in self.value}) != len(self.value)):
            raise ValueError('distinct nonempty legal condition values required')
        return self

    def matches(self, values):
        if self.parent not in values: return False  # An absent parent has no descendants.
        observed = values[self.parent]
        if self.operator == 'equals': return canonical(observed) == canonical(self.value)
        if self.operator == 'contains':
            if type(observed) not in (tuple, list): raise ValueError('contains condition needs an actual set/vector event')
            return any(canonical(v) == canonical(self.value) for v in observed)
        return any(canonical(observed) == canonical(v) for v in self.value)


@dataclass(frozen=True)
class IntegerChain:
    parent: object
    low: int
    high: int

    def checked(self):
        if (self.parent is not None and (type(self.parent) is not str or not self.parent)
                or type(self.low) is not int or type(self.high) is not int or self.low > self.high):
            raise ValueError('literal ordered integer interval and actual preceding event path required')
        return self

    def check_head(self, stage, head):
        self.checked()
        if (stage != 'V' or type(head) is not HeadSpec or head.kind != 'categorical'
                or len(head.values) != self.high-self.low+1
                or any(type(value) is not int or value != self.low+i for i, value in enumerate(head.values))):
            raise ValueError('ordered integer V rule must bind the complete actual integer categorical head')


@dataclass(frozen=True)
class LuminanceChain:
    parent: object = None

    def checked(self):
        if self.parent is not None and (type(self.parent) is not str or not self.parent):
            raise ValueError('literal actual preceding luminance event path required')
        return self

    def check_head(self, stage, head):
        self.checked()
        if (stage != 'G' or type(head) is not HeadSpec or head.kind != 'normal'
                or (head.low, head.high) != (0, 1) or head.defaults):
            raise ValueError('luminance G chain requires the original[0,1] normal head without default atoms')


@dataclass(frozen=True)
class Branch:
    query: QueryKey
    conditions: tuple = ()
    integer_chain: object = None
    luminance_chain: object = None


class BranchPlan:
    def __init__(self, stage, branches, *, previous_paths=()):
        if stage not in STAGES or type(previous_paths) is not tuple or any(type(p) is not str or not p for p in previous_paths):
            raise ValueError('exact stage and declared prior-event paths required')
        if len(set(previous_paths)) != len(previous_paths): raise ValueError('duplicate prior event')
        self.stage = stage; self.branches = tuple(copy.deepcopy(branches)); self.previous_paths = previous_paths
        known = set(previous_paths); current = set()
        for branch in self.branches:
            if type(branch) is not Branch or type(branch.query) is not QueryKey or type(branch.conditions) is not tuple:
                raise ValueError('complete immutable query/condition branch required')
            path = branch.query.event_path(stage)
            if path in known or path in current: raise ValueError('duplicate event query')
            for condition in branch.conditions:
                if type(condition) is not Condition: raise ValueError('typed declared condition required')
                condition.checked()
                if condition.parent not in known: raise ValueError('condition refers to a future/undeclared event')
            if branch.integer_chain is not None:
                if type(branch.integer_chain) is not IntegerChain or stage != 'V':
                    raise ValueError('qualified V integer-chain rule required')
                branch.integer_chain.checked()
                if branch.integer_chain.parent is not None and branch.integer_chain.parent not in known:
                    raise ValueError('integer chain refers to a future/undeclared observation')
            if branch.luminance_chain is not None:
                if branch.integer_chain is not None or type(branch.luminance_chain) is not LuminanceChain or stage != 'G':
                    raise ValueError('one qualified G luminance-chain rule required')
                branch.luminance_chain.checked()
                if branch.luminance_chain.parent is not None and branch.luminance_chain.parent not in known:
                    raise ValueError('luminance chain refers to a future/undeclared observation')
            current.add(path); known.add(path)
        self._identity = digest(self.packet)

    @property
    def packet(self):
        return {'schema': 'declared-same-pass-branch-plan/1', 'stage': self.stage, 'previous_paths': list(self.previous_paths),
            'branches': [{'path': b.query.event_path(self.stage),
                'query': dict(vars(b.query)), 'conditions': [dict(vars(c)) for c in b.conditions],
                'integer_chain': dict(vars(b.integer_chain)) if b.integer_chain is not None else None,
                'luminance_chain': dict(vars(b.luminance_chain)) if b.luminance_chain is not None else None} for b in self.branches]}

    @property
    def sha256(self): self.verify(); return self._identity

    def verify(self):
        if digest(self.packet) != self._identity: raise ValueError('declared same-pass plan changed')

    def cursor(self, *, previous_values=None): return BranchCursor(self, previous_values=previous_values)



@dataclass(frozen=True)
class _CursorCondition:
    parent: str
    operator: str
    value: bytes
    members: tuple

    def matches(self, values):
        if self.parent not in values: return False
        observed = values[self.parent]
        if self.operator == 'equals': return canonical(observed) == self.value
        if self.operator == 'contains':
            if type(observed) not in (tuple, list): raise ValueError('contains condition needs an actual set/vector event')
            return any(canonical(v) == self.value for v in observed)
        return canonical(observed) in self.members


@dataclass(frozen=True)
class _CursorBranch:
    query: QueryKey
    conditions: tuple
    integer_chain: object
    luminance_chain: object


@dataclass(frozen=True)
class _CursorPlan:
    stage: str
    branches: tuple
    sha256: str


def _compile_plan(plan):
    # The mutable authoring plan is fully verified before compilation. The
    # execution snapshot consists only of frozen dataclasses, tuples, bytes
    # and scalar literals, with no borrowed mutable JSON value. This replaces
    # repeated whole-plan hashing at each event, not the authoring/replay guard.
    branches = []
    for branch in plan.branches:
        q = branch.query
        if (type(q.head) is not str or type(q.operation) is not str or type(q.target_slot) is not int
                or type(q.tree_path) is not tuple or any(type(i) is not int for i in q.tree_path)
                or type(q.record_index) is not int or type(q.component_index) is not int):
            raise ValueError('execution query must contain only immutable typed scalar addresses')
        query = QueryKey(q.head, q.operation, q.target_slot, q.tree_path, q.record_index, q.component_index)
        conditions = tuple(_CursorCondition(c.parent, c.operator, canonical(c.value),
            tuple(canonical(v) for v in c.value) if c.operator == 'one_of' else ()) for c in branch.conditions)
        r = branch.integer_chain
        rule = None if r is None else IntegerChain(r.parent, r.low, r.high).checked()
        r = branch.luminance_chain
        luminance = None if r is None else LuminanceChain(r.parent).checked()
        branches.append(_CursorBranch(query, conditions, rule, luminance))
    return _CursorPlan(plan.stage, tuple(branches), plan.sha256)


def _guard(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        try:
            if self._status != 'open': raise ValueError('closed/held branch cursor cannot advance')
            if self._plan is not self._sealed_plan: raise ValueError('immutable execution plan was replaced')
            return method(self, *args, **kwargs)
        except BaseException:
            self._status = 'held'; raise
    return guarded


class BranchCursor:
    def __init__(self, plan, *, previous_values=None):
        if type(plan) is not BranchPlan: raise ValueError('actual declared branch plan required')
        plan.verify(); previous_values = {} if previous_values is None else previous_values
        if type(previous_values) is not dict or not set(previous_values) <= set(plan.previous_paths):
            raise ValueError('only declared actual prior observations may condition a pass')
        canonical(previous_values)
        self._plan = _compile_plan(plan); self._sealed_plan = self._plan; self._values = copy.deepcopy(previous_values)
        self._index = 0; self._pending = None; self._pending_branch = None
        self._records = []; self._inactive = []; self._status = 'open'

    @property
    def status(self): return self._status

    @_guard
    def next(self):
        if self._pending is not None: raise ValueError('score/accept the pending actual event before advancing')
        while self._index < len(self._plan.branches):
            branch = self._plan.branches[self._index]; self._index += 1
            if all(c.matches(self._values) for c in branch.conditions):
                self._pending = branch.query; self._pending_branch = branch; return branch.query
            self._inactive.append(branch.query.event_path(self._plan.stage))
        return None

    @_guard
    def distribution(self, query, head, raw):
        if self._pending is None or query != self._pending or type(head) is not HeadSpec:
            raise ValueError('only the actual pending event can construct its qualified distribution')
        luminance = self._pending_branch.luminance_chain
        if luminance is not None:
            luminance.check_head(self._plan.stage, head)
            previous = 0.
            if luminance.parent is not None:
                if luminance.parent not in self._values: raise ValueError('missing actual luminance predecessor; no default fallback')
                previous = self._values[luminance.parent]
            return LuminanceCensoring(previous, raw[0], raw[1])
        rule = self._pending_branch.integer_chain
        if rule is None: return head.distribution(raw)
        rule.check_head(self._plan.stage, head)
        previous = None
        if rule.parent is not None:
            if rule.parent not in self._values: raise ValueError('missing actual integer-chain predecessor; no implicit default')
            previous = self._values[rule.parent]
        return ordered_integer_category(raw, low=rule.low, high=rule.high, previous=previous)

    @_guard
    def accept(self, query, value):
        if self._pending is None or type(query) is not QueryKey or query != self._pending:
            raise ValueError('only the actual pending event can be committed')
        canonical(value)
        path = query.event_path(self._plan.stage); self._values[path] = copy.deepcopy(value)
        self._records.append(PrefixDecision(self._plan.stage, query, copy.deepcopy(value)))
        self._pending = None; self._pending_branch = None

    @_guard
    def finish(self):
        if self._pending is not None or self._index != len(self._plan.branches):
            raise ValueError('all declared queries must be visited; no silent suffix drop')
        self._status = 'complete'
        return {'plan_sha256': self._plan.sha256, 'records': copy.deepcopy(tuple(self._records)),
            'inactive_paths': copy.deepcopy(self._inactive), 'network_calls': 0, 'sampling_calls': 0}
