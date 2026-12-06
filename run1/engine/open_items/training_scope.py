"""SFT/RL scope: owner direction 22 Oct 2026, no Heal/remove at any size.

This is an admission guard, not a Heal/remove implementation. It rejects the whole
pair/trajectory; dropping an operation or hiding its wording does not make it eligible.
"""
import xml.etree.ElementTree as ET

POLICY = 'non-generative-sft-rl/20261022'
HEAL_FIELDS = frozenset(('RetouchAreas', 'RemoveAreas', 'RetouchInfo'))
HEAL_OPS = frozenset(('heal', 'remove', 'retouch', 'healing', 'content_remove', 'generative_remove'))


def native_has_heal_remove(xmp):
    root = ET.fromstring(xmp)
    local = lambda name: name.rsplit('}', 1)[-1].split(':')[-1]
    for node in root.iter():
        for key, value in node.attrib.items():
            if local(key) in HEAL_FIELDS and str(value).strip() not in ('', '0', 'False', 'false'):
                return True
        if local(node.tag) in HEAL_FIELDS:
            if any(local(child.tag) == 'li' for child in node.iter()): return True
            if (node.text or '').strip(): return True
    return False


def exclusion_reason(row):
    flags = row.get('flags') or {}; label = row.get('label') or {}
    if 'heal_remove' in (flags.get('local_kinds') or ()) or flags.get('heal_remove'):
        return 'scope_excluded: heal_remove (owner 2026-10-22; SFT and RL)'
    if (flags.get('heal_coverage') or 0) > 0:
        return 'scope_excluded: heal_remove (owner 2026-10-22; SFT and RL)'
    for partition in ('elements', 'values', 'local_flags', 'unrendered'):
        if any(key in HEAL_FIELDS and value not in (None, 0, False, '', '0', 'False', 'false')
               for key, value in (label.get(partition) or {}).items()):
            return 'scope_excluded: heal_remove (owner 2026-10-22; SFT and RL)'
    for action in label.get('action') or ():
        if str(action.get('op', '')).lower() in HEAL_OPS:
            return 'scope_excluded: heal_remove (owner 2026-10-22; SFT and RL)'
    return None
