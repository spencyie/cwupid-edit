"""Resolve original source fields without discarding active human adjustments.

Core 18.2: retain exact original NR subcontrol values, and record source-bound
proof for unchanged input settings or disabled controls. Unknowns fail closed.
"""
import copy
import hashlib
import html
import xml.etree.ElementTree as ET

from action_units_v2.contract import number
import local_xmp as lx

NR = {'LuminanceNoiseReductionDetail': ('nr_luminance', 'LuminanceSmoothing'),
      'LuminanceNoiseReductionContrast': ('nr_luminance', 'LuminanceSmoothing'),
      'ColorNoiseReductionDetail': ('nr_colour', 'ColorNoiseReduction'),
      'ColorNoiseReductionSmoothness': ('nr_colour', 'ColorNoiseReduction')}


def checked_native(row, role, raw):
    if not isinstance(raw, bytes) or hashlib.sha256(raw).hexdigest() != row['r2'][role]['sha256']:
        raise ValueError('original settings recovery requires hash-verified '+role)
    top = lx.top_description(ET.fromstring(raw))
    return lx._props(top) if top is not None else {}


def resolve(row, *, before_xmp=None, after_xmp=None):
    calls = copy.deepcopy(row['label']['action']); dispositions = {}
    unresolved = row['label'].get('unrendered') or {}
    if unresolved:
        before = checked_native(row, 'before_xmp', before_xmp)
        after = checked_native(row, 'after_xmp', after_xmp)
        by_op = {call['op']: call for call in calls}
        unknown = []
        for key, value in unresolved.items():
            if key == 'AutoLateralCA' and key in before and key in after and number(
                    float(before[key]), 0, 1, key) == number(float(after[key]), 0, 1, key) == value:
                # This is an unchanged source state, not an adjustment to remove.
                dispositions[key] = {'status': 'unchanged_in_before_and_final', 'value': value,
                                     'meaning': 'same lens setting already present in the input JPEG state'}
            elif key in NR:
                op, amount = NR[key]
                detail = number(value, 0, 100, key)
                if float(after.get(key, value)) != detail:
                    raise ValueError('Original NR field differs from native settings')
                disabled = str(after.get('EnableDetail', 'True')).lower() == 'false'
                original_amount = by_op.get(op, {}).get('params', {}).get(amount, 0)
                inactive = float(after.get(amount, original_amount)) == 0
                if original_amount > 0 and (disabled or inactive):
                    raise ValueError('Original NR action contradicts its disabled native amount/panel')
                if disabled or inactive:
                    dispositions[key] = {'status': 'original_inactive_subcontrol', 'value': detail,
                                         'panel_disabled': disabled, 'amount_zero': inactive}
                elif op in by_op:
                    by_op[op]['params'][key] = detail
                    dispositions[key] = {'status': 'original_control_serialized', 'op': op, 'value': detail}
                else: unknown.append(key)
            elif key == 'AutoWhiteVersion' and after.get('WhiteBalance') == 'Auto' and 'wb' in by_op and all(
                    float(after.get(k, 0)) == by_op['wb']['params'].get(k, 0)
                    for k in ('IncrementalTemperature', 'IncrementalTint')):
                dispositions[key] = {'status': 'auto_algorithm_version_metadata', 'value': value,
                                     'meaning': 'resolved original incremental WB values retained'}
            elif key == 'WhiteBalance' and value == 'Auto' and 'wb' in by_op and all(
                    float(after.get(k, 0)) == by_op['wb']['params'].get(k, 0)
                    for k in ('IncrementalTemperature', 'IncrementalTint')):
                dispositions[key] = {'status': 'resolved_auto_wb_mode', 'value': value}
            elif key == 'HDRMaxValue' and str(after.get('HDREditMode', '')).lower() in ('0', 'false'):
                # Core §18.2: only an explicitly disabled native HDR panel makes
                # this a dormant subcontrol. Missing/active HDR fails closed.
                native_value = number(float(after['HDRMaxValue']), 0, 10000, key)
                if native_value != number(value, 0, 10000, key):
                    raise ValueError('Original HDRMaxValue differs from native settings')
                dispositions[key] = {'status': 'original_inactive_subcontrol', 'value': native_value,
                    'HDREditMode': after['HDREditMode'], 'meaning': 'explicitly disabled native HDR editing'}
            else:
                unknown.append(key)
        if unknown:
            raise ValueError('unsupported active or unresolved original settings: '+','.join(sorted(unknown)))
    for call in calls:
        if call['op'] == 'look' and isinstance(call['params'].get('name'), str):
            raw = call['params']['name']; decoded = html.unescape(raw)
            if raw != decoded:
                call['params']['name'] = decoded
                dispositions['look_name_xml_entities'] = {'status': 'XML entity decoding', 'original': raw, 'decoded': decoded}
    return calls, dispositions
