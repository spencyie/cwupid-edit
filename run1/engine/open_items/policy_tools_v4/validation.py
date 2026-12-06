"""Strict local validation for the standard JSON Schema subset we emit.

This is not a general-purpose JSON Schema library. Exported schemas are ordinary
Draft2020-12 JSON Schema; this offline validator supports their exact keywords.
The actual policy runtime retains all cross-field/cumulative validation.
"""
import math


class SchemaError(ValueError):
    pass


def validate(value, schema, root=None, path='$'):
    root = schema if root is None else root
    if schema is False:
        raise SchemaError(path+': value is not allowed')
    if schema is True:
        return
    if '$ref' in schema:
        reference = schema['$ref']
        if not reference.startswith('#/'):
            raise SchemaError('only local schema references are supported')
        target = root
        for key in reference[2:].split('/'):
            target = target[key.replace('~1', '/').replace('~0', '~')]
        return validate(value, target, root, path)
    for keyword in ['oneOf', 'anyOf']:
        if keyword in schema:
            valid = 0
            for option in schema[keyword]:
                try:
                    validate(value, option, root, path)
                except SchemaError:
                    pass
                else:
                    valid += 1
            if (keyword == 'oneOf' and valid != 1) or (keyword == 'anyOf' and valid == 0):
                raise SchemaError(path+': '+keyword+' alternatives do not match')
    if 'const' in schema and (type(value) is not type(schema['const']) or value != schema['const']):
        raise SchemaError(path+': constant differs')
    if 'enum' in schema and not any(type(value) is type(v) and value == v for v in schema['enum']):
        raise SchemaError(path+': value is not in the registered enum')
    kind = schema.get('type')
    checks = {'object': lambda v: type(v) is dict,
              'array': lambda v: type(v) is list,
              'string': lambda v: type(v) is str,
              'boolean': lambda v: type(v) is bool,
              'number': lambda v: type(v) in (float, int) and math.isfinite(v),
              'integer': lambda v: type(v) in (float, int) and math.isfinite(v) and v == int(v)}
    if kind and (kind not in checks or not checks[kind](value)):
        raise SchemaError(path+': expected '+str(kind))
    if kind in ('number', 'integer'):
        if value < schema.get('minimum', -math.inf) or value > schema.get('maximum', math.inf):
            raise SchemaError(path+': numeric value outside public bounds')
    if kind == 'string':
        if len(value) < schema.get('minLength', 0) or len(value) > schema.get('maxLength', math.inf):
            raise SchemaError(path+': string length outside bounds')
    if kind == 'array':
        if len(value) < schema.get('minItems', 0) or len(value) > schema.get('maxItems', math.inf):
            raise SchemaError(path+': array length outside bounds')
        prefix = schema.get('prefixItems', [])
        for i, child in enumerate(value):
            validate(child, prefix[i] if i < len(prefix) else schema.get('items', True), root, path+'['+str(i)+']')
    if kind == 'object' or (kind is None and type(value) is dict):
        if any(key not in value for key in schema.get('required', [])):
            raise SchemaError(path+': required field missing')
        if len(value) < schema.get('minProperties', 0) or len(value) > schema.get('maxProperties', math.inf):
            raise SchemaError(path+': object field count outside bounds')
        properties = schema.get('properties', {})
        for key, child in value.items():
            if type(key) is not str:
                raise SchemaError(path+': JSON object keys must be strings')
            validate(child, properties.get(key, schema.get('additionalProperties', True)), root, path+'.'+key)
