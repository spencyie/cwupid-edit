"""Unactivated lossless JSON state transport candidate; no context-provider patch.

Repeated object/list subtrees are stored once in a topologically ordered table.
Typed reference/literal escapes preserve adversarial marker-shaped dictionaries.
Canonical JSON retains number types, signed zero, string bytes and list order.
This changes visible syntax, so roundtrip/size success alone cannot release a
model prompt, context cap, truncation, state omission or training admission.
"""
import copy
import hashlib
from pathlib import Path
from action_units_v2 import canonical,digest

VERSION='lossless-json-state-DAG-candidate/1'
REF='$state_ref';LITERAL='$state_literal'


class CodecHeld(ValueError):pass


def _code():
    return {n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ('__init__.py','codec.py')}


def _limits(max_input_bytes,max_nodes,max_depth):
    if any(type(v) is not int or v<=0 for v in (max_input_bytes,max_nodes,max_depth)) or max_depth>64:
        raise CodecHeld('literal positive bounded bytes/nodes/depth required')


def _walk(value,*,max_nodes,max_depth):
    # Validate/count BEFORE canonical() or recursive encoding so unsupported
    # types, non-string keys and adversarial deep objects hold deterministically.
    stack=[(value,0)];count=0
    while stack:
        item,depth=stack.pop();count+=1
        if count>max_nodes or depth>max_depth:raise CodecHeld('complete state exceeds declared node/depth bound')
        if type(item) is dict:
            if any(type(k) is not str for k in item):raise CodecHeld('literal string JSON keys required')
            stack.extend((v,depth+1) for v in item.values())
        elif type(item) is list:stack.extend((v,depth+1) for v in item)
        elif item is not None and type(item) not in (str,int,float,bool):raise CodecHeld('exact JSON scalar/list/object types required')
    try:raw=canonical(value)
    except (ValueError,TypeError,OverflowError,UnicodeError) as error:raise CodecHeld('finite canonical JSON state required') from error
    return raw,count


def encode_state(state,*,max_input_bytes,max_nodes,max_depth,min_reference_bytes=96):
    _limits(max_input_bytes,max_nodes,max_depth)
    if type(min_reference_bytes) is not int or min_reference_bytes<1:raise CodecHeld('literal reference threshold required')
    raw,count=_walk(state,max_nodes=max_nodes,max_depth=max_depth)
    if len(raw)>max_input_bytes:raise CodecHeld('complete original bytes exceed bound; no truncation')
    before=hashlib.sha256(raw).hexdigest();code=_code();counts={};sizes={}
    def inventory(value):
        if type(value) is dict:
            for key in sorted(value):inventory(value[key])
        elif type(value) is list:
            for child in value:inventory(child)
        else:return
        b=canonical(value);key=hashlib.sha256(b).hexdigest();counts[key]=counts.get(key,0)+1;sizes[key]=len(b)
    inventory(state);chosen={k for k,n in counts.items() if n>1 and sizes[k]>=min_reference_bytes};table=[];indices={};hash_values={}
    def inline(value):
        if type(value) is dict:
            values={k:encode(value[k]) for k in sorted(value)}
            if set(values) in ({REF},{LITERAL}):return {LITERAL:[[k,v] for k,v in values.items()]}
            return values
        if type(value) is list:return [encode(child) for child in value]
        return copy.deepcopy(value)
    def encode(value):
        if type(value) not in (dict,list):return copy.deepcopy(value)
        b=canonical(value);key=hashlib.sha256(b).hexdigest()
        if key not in chosen:return inline(value)
        if key in indices:
            if hash_values[key]!=b:raise CodecHeld('subtree hash collision; no aliasing')
            return {REF:indices[key]}
        representation=inline(value);index=len(table);table.append(representation);indices[key]=index;hash_values[key]=b
        return {REF:index}
    root=encode(state)
    body={'schema':VERSION,'root':root,'definitions':table,'original_sha256':before,'original_bytes':len(raw),'original_nodes':count,
        'limits':{'max_input_bytes':max_input_bytes,'max_nodes':max_nodes,'max_depth':max_depth},
        'min_reference_bytes':min_reference_bytes,'encoder_code_sha256':code,'production_context_activated':False}
    result={**body,'packet_sha256':digest(body)}
    if canonical(state)!=raw or code!=_code():raise CodecHeld('source/codec changed during encoding')
    return result


def decode_state(packet,*,max_input_bytes,max_nodes,max_depth,max_encoded_bytes):
    _limits(max_input_bytes,max_nodes,max_depth)
    if type(max_encoded_bytes) is not int or max_encoded_bytes<=0:raise CodecHeld('literal encoded-packet byte bound required')
    # Encoded overhead can contain literal escapes/table wrappers. Bound the
    # transport separately, then enforce the original expansion count and bytes.
    encoded,_=_walk(packet,max_nodes=max_nodes*8,max_depth=min(256,3*max_depth+8))
    if len(encoded)>max_encoded_bytes:raise CodecHeld('encoded packet exceeds complete bound')
    fields={'schema','root','definitions','original_sha256','original_bytes','original_nodes','limits','min_reference_bytes',
        'encoder_code_sha256','production_context_activated','packet_sha256'}
    if type(packet) is not dict or set(packet)!=fields:raise CodecHeld('complete exact candidate envelope required')
    body={k:v for k,v in packet.items() if k!='packet_sha256'}
    if (packet['schema']!=VERSION or digest(body)!=packet['packet_sha256'] or packet['encoder_code_sha256']!=_code()
            or packet['production_context_activated'] is not False or type(packet['definitions']) is not list
            or type(packet['original_bytes']) is not int or not 0<packet['original_bytes']<=max_input_bytes
            or type(packet['original_nodes']) is not int or not 0<packet['original_nodes']<=max_nodes
            or packet['limits']!={'max_input_bytes':max_input_bytes,'max_nodes':max_nodes,'max_depth':max_depth}):
        raise CodecHeld('codec/source/integrity or declared original bounds differ')
    decoded=[];expanded_nodes=[];expanded_bytes=[];expanded_heights=[]
    def expand(value,ceiling,depth=0):
        if depth>max_depth:raise CodecHeld('expanded state depth exceeds bound')
        if type(value) is dict:
            if set(value)=={REF}:
                i=value[REF]
                if type(i) is not int or not 0<=i<ceiling:raise CodecHeld('only actual earlier definitions may be referenced')
                # Individual table expansion is checked before copying. Overall
                # combined sizes are checked by the caller before returning.
                if depth+expanded_heights[i]>max_depth:raise CodecHeld('referenced subtree exceeds expanded depth bound')
                return copy.deepcopy(decoded[i]),expanded_nodes[i],expanded_bytes[i],expanded_heights[i]
            if set(value)=={LITERAL}:
                rows=value[LITERAL]
                if (type(rows) is not list or any(type(row) is not list or len(row)!=2 or type(row[0]) is not str for row in rows)
                        or len({row[0] for row in rows})!=len(rows)):
                    raise CodecHeld('literal escape needs unique exact string/value pairs')
                items=rows
            else:items=list(value.items())
            result={};nodes=1;size=2;height=0
            for index,(key,child) in enumerate(items):
                expanded,n,b,h=expand(child,ceiling,depth+1);height=max(height,h+1);nodes+=n;size+=len(canonical(key))+1+b+int(index>0)
                if nodes>max_nodes or size>max_input_bytes:raise CodecHeld('combined expansion exceeds original bounds')
                result[key]=expanded
            return result,nodes,size,height
        if type(value) is list:
            result=[];nodes=1;size=2;height=0
            for index,child in enumerate(value):
                expanded,n,b,h=expand(child,ceiling,depth+1);height=max(height,h+1);nodes+=n;size+=b+int(index>0)
                if nodes>max_nodes or size>max_input_bytes:raise CodecHeld('combined expansion exceeds original bounds')
                result.append(expanded)
            return result,nodes,size,height
        return copy.deepcopy(value),1,len(canonical(value)),0
    work_nodes=work_bytes=0
    for i,definition in enumerate(packet['definitions']):
        value,n,b,h=expand(definition,i);work_nodes+=n;work_bytes+=b
        if work_nodes>max_nodes*max_depth or work_bytes>max_input_bytes*max_depth:raise CodecHeld('total table expansion exceeds declared work bound')
        decoded.append(value);expanded_nodes.append(n);expanded_bytes.append(b);expanded_heights.append(h)
    restored,n,b,h=expand(packet['root'],len(decoded));raw,checked_n=_walk(restored,max_nodes=max_nodes,max_depth=max_depth)
    if (n!=checked_n or n!=packet['original_nodes'] or b!=len(raw) or b!=packet['original_bytes']
            or hashlib.sha256(raw).hexdigest()!=packet['original_sha256']):raise CodecHeld('complete original expansion/hash differs')
    # Canonical re-encoding rejects unused/noncanonical tables, alternate escape
    # shapes and invented reference graphs even if their expansion is identical.
    if digest(encode_state(restored,max_input_bytes=max_input_bytes,max_nodes=max_nodes,max_depth=max_depth,
            min_reference_bytes=packet['min_reference_bytes']))!=digest(packet):raise CodecHeld('not the unique source-bound canonical candidate encoding')
    return restored
