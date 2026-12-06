"""Versioned policy calls and execution actions; no native-slider conversion."""
from collections import OrderedDict
import hashlib
import json
import math
import numbers
import re
import sys
import threading

# README §1, owner direction 22 Oct 2026: exact schema, normalized amount,
# strength=100*amount, canonical512 context, and optional unitless haze color.
CONTRACT_VERSION = 'action_units_v2/1'
TOOLS = frozenset(('dehaze', 'clarity'))
NATIVE_NEW_KEYS = frozenset(('Dehaze', 'Clarity', 'Clarity2012', 'LocalDehaze', 'LocalClarity', 'LocalClarity2012'))
SHA = re.compile(r'[0-9a-f]{64}\Z')
IDENTITY_HASHES = ('executor_bundle_sha256', 'preprocess_sha256', 'action_order_sha256',
                   'resolution_policy_sha256', 'mask_policy_sha256', 'calibration_sha256')


class ContractError(ValueError): pass


# 4 November owner efficiency authority, handoff §Efficiency targets(1).
# PLACEHOLDER engineering cache bounds, not scientific settings. The cache
# retains only recursively immutable exact-builtin tuples, with strong refs
# guarding object-id reuse. Byte accounting is conservative across shared trees.
_TUPLE_PROOFS = OrderedDict()
_TUPLE_PROOF_BYTES = 0
_TUPLE_PROOF_MAX_BYTES = 4 * 2**20
_TUPLE_PROOF_MAX_ENTRIES = 256
_TUPLE_PROOF_MAX_NODES = 65536
_TUPLE_PROOF_MIN_BYTES = 4096
_TUPLE_PROOF_LOCK = threading.RLock()


def _immutable_tuple(value):
    """Prove exact builtin scalar/tuple leaves; mutable/subclass values never cache.

    This caches validation only. JSON encoding, including allow_nan=False,
    still runs on every call, and every mutable dict/list is still traversed.
    """
    global _TUPLE_PROOF_BYTES
    if type(value) is not tuple: return False
    key = id(value)
    with _TUPLE_PROOF_LOCK:
        found = _TUPLE_PROOFS.get(key)
        if found is not None and found[0] is value:
            _TUPLE_PROOFS.move_to_end(key)
            return True
    # Walk the candidate root once. Inserting every descendant thrashes the
    # entry bound for powerset categorical domains; a root proof already owns
    # all descendants. Count each retained object once within this proof.
    seen = set()
    size = 0
    def walk(item):
        nonlocal size
        kind = type(item)
        if kind not in (tuple, str, int, float, bool, type(None)): return False
        if id(item) in seen: return True
        if len(seen) >= _TUPLE_PROOF_MAX_NODES: return False
        seen.add(id(item)); size += sys.getsizeof(item)
        if size > _TUPLE_PROOF_MAX_BYTES: return False
        return kind is not tuple or all(walk(child) for child in item)
    if not walk(value): return False
    # Tiny event/path tuples are cheap to validate and must not evict the
    # expensive categorical trees while a collection advances many rows.
    if size < _TUPLE_PROOF_MIN_BYTES: return True
    with _TUPLE_PROOF_LOCK:
        found = _TUPLE_PROOFS.get(key)
        if found is not None and found[0] is value: return True
        while (_TUPLE_PROOFS and (len(_TUPLE_PROOFS) >= _TUPLE_PROOF_MAX_ENTRIES
                or _TUPLE_PROOF_BYTES + size > _TUPLE_PROOF_MAX_BYTES)):
            _, (_, old_size) = _TUPLE_PROOFS.popitem(last=False)
            _TUPLE_PROOF_BYTES -= old_size
        _TUPLE_PROOFS[key] = (value, size)
        _TUPLE_PROOF_BYTES += size
    return True


def canonical(value):
    def check(item):
        if type(item) is tuple and _immutable_tuple(item): return
        if isinstance(item, dict):
            if not all(isinstance(key, str) for key in item): raise ContractError('JSON object keys must be strings')
            for child in item.values(): check(child)
        elif isinstance(item, (list, tuple)):
            for child in item: check(child)
        elif item is not None and not isinstance(item, (str, int, float, bool)):
            raise ContractError('Identity/program must contain JSON values only')
    check(value)
    try: return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
    except (TypeError, ValueError) as error: raise ContractError('Nonfinite or invalid JSON value') from error


def digest(value): return hashlib.sha256(canonical(value)).hexdigest()
def clone(value): return json.loads(canonical(value))


def require_sha(value, name):
    if not isinstance(value, str) or not SHA.fullmatch(value): raise ContractError(name + ' requires an explicit SHA-256')
    return value


def number(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real): raise ContractError(name + ' must be numeric')
    result = float(value)
    if not math.isfinite(result) or not low <= result <= high: raise ContractError(name + f' must be finite in [{low},{high}]')
    return 0.0 if result == 0 else result


def validate_identity(identity, *, require_calibration=False):
    result = clone(identity)
    if not isinstance(result, dict) or result.get('contract_version') != CONTRACT_VERSION:
        raise ContractError('Exact action contract version required')
    if not set(IDENTITY_HASHES) <= set(result): raise ContractError('All executor identity dimensions must be explicit')
    for key in IDENTITY_HASHES:
        if key == 'calibration_sha256' and not require_calibration and result.get(key) is None: continue
        require_sha(result.get(key), key)
    if type(result.get('canonical_context_long_edge')) is not int or result['canonical_context_long_edge'] != 512:
        raise ContractError('This action contract requires canonical512 context')
    versions = result.get('tool_versions')
    if not isinstance(versions, dict) or any(not isinstance(versions.get(tool), str) or not versions[tool] for tool in TOOLS):
        raise ContractError('Exact registered versions required for both new tools')
    for name in ('legacy_op_order', 'new_tool_order'):
        order = result.get(name)
        if not isinstance(order, list) or any(not isinstance(op, str) or not op for op in order) or len(order) != len(set(order)):
            raise ContractError(name + ' must be a unique declared sequence')
    native_names = {name.casefold() for name in NATIVE_NEW_KEYS} | TOOLS
    if set(result['new_tool_order']) != TOOLS or any(op.casefold() in native_names for op in result['legacy_op_order']):
        raise ContractError('Declare each new tool once, outside the legacy prefix')
    targets = result.get('targets', {})
    if not isinstance(targets, dict): raise ContractError('targets must be a named mask registry')
    for name, target in targets.items():
        if not name or not isinstance(target, dict): raise ContractError('Invalid named mask target')
        require_sha(target.get('mask_sha256'), 'target mask_sha256')
        require_sha(target.get('geometry_sha256'), 'target geometry_sha256')
    if 'target_execution_order' in result and result['target_execution_order'] != [None,*sorted(targets)]:
        raise ContractError('target_execution_order must be global then sorted registered target names')
    return result


def execution_actions(actions, executor_identity, *, calibrated=False):
    identity = validate_identity(executor_identity, require_calibration=calibrated)
    if not isinstance(actions, (list, tuple)): raise ContractError('actions must be an ordered sequence')
    result = []; previous = -1; previous_target = -1; seen = set()
    for original in actions:
        if not isinstance(original, dict) or set(original) - {'tool','amount','version','target','color'}:
            raise ContractError('New actions require tool,amount,version,target?,color?')
        if not {'tool','amount','version'} <= set(original): raise ContractError('Exact tool version and normalized amount required')
        action = clone(original); tool = action['tool']
        if tool not in TOOLS or action['version'] != identity['tool_versions'][tool]:
            raise ContractError('Unknown tool or mismatched exact tool version')
        action['amount'] = number(action['amount'], -1, 1, 'amount')
        index = identity['new_tool_order'].index(tool)
        if index < previous: raise ContractError('New actions violate declared order; no implicit reordering')
        if index != previous: previous_target = -1
        previous = index
        target = action.get('target')
        if 'target' in action and (not isinstance(target, str) or not target or target not in identity.get('targets', {})):
            raise ContractError('target requires a registered named mask with hashes/geometry')
        if 'target_execution_order' in identity:
            target_index = identity['target_execution_order'].index(target)
            if target_index < previous_target: raise ContractError('Same-tool actions violate pinned target execution order')
            previous_target = target_index
        key = tool, target
        if key in seen: raise ContractError('Duplicate sparse tool/target action')
        seen.add(key)
        if tool == 'dehaze':
            if calibrated and 'color' not in action: raise ContractError('Calibrated Dehaze actions must store color explicitly')
            action['color'] = number(action.get('color', 1), 0, 1, 'color')
        elif 'color' in action: raise ContractError('color is supported only by dehaze')
        result.append(action)
    return result


def to_strength_actions(actions, executor_identity, *, contract_version):
    """The only normalized-amount→physical-strength conversion (README §1)."""
    if contract_version != CONTRACT_VERSION: raise ContractError('Exact action contract version required')
    result = []
    for action in execution_actions(actions, executor_identity):
        prepared = {key:value for key,value in action.items() if key != 'amount'}
        prepared['strength'] = 100.0 * action['amount']
        result.append(prepared)
    return result


def contains_native_new_keys(value):
    if isinstance(value, dict):
        return any(key in NATIVE_NEW_KEYS or contains_native_new_keys(child) for key, child in value.items())
    if isinstance(value, (list, tuple)): return any(contains_native_new_keys(child) for child in value)
    return False


def compile_model_actions(target, executor_identity):
    """Compile uniform {op,params} calls into explicit legacy/new execution lanes.

    The model emits target names and normalized values; the executor injects all
    versions. Legacy payloads, including supported local/mask structures, survive
    unchanged. Caller-owned scaffold preparation implements those old actions.
    """
    identity = validate_identity(executor_identity)
    if not isinstance(target, (list, tuple)): raise ContractError('Model target must be an ordered action list')
    legacy = []; new = []; new_started = False; previous = -1; seen = set()
    for call in target:
        if not isinstance(call, dict) or set(call) != {'op','params'} or not isinstance(call['params'], dict):
            raise ContractError('Model calls must have exactly op and params')
        op, params = call['op'], clone(call['params'])
        if not isinstance(op, str): raise ContractError('Model op must be a string')
        if op in TOOLS:
            new_started = True
            allowed = {'amount','target','color'} if op == 'dehaze' else {'amount','target'}
            if set(params) - allowed or 'amount' not in params:
                raise ContractError('New-tool model calls accept normalized params only; native values/versions are forbidden')
            new.append({'tool':op,'version':identity['tool_versions'][op],**params})
        else:
            if new_started: raise ContractError('Legacy actions must precede the declared new-tool sequence')
            if op not in identity['legacy_op_order']: raise ContractError('Unsupported legacy action family')
            index = identity['legacy_op_order'].index(op)
            if index < previous or op in seen: raise ContractError('Legacy actions violate sparse declared order')
            previous = index; seen.add(op)
            if contains_native_new_keys(params): raise ContractError('Native Dehaze/Clarity require explicit conversion, including local tools')
            legacy.append({'op':op,'params':params})
    return {'contract_version':CONTRACT_VERSION,'legacy_actions':legacy,
            'actions':execution_actions(new, identity)}
