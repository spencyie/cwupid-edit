"""Dedicated capacity/2 ledger candidate based on frozen v1 meter semantics.

No renderer callback or source admission lives here. Synthetic journal tests do
not establish actual native invocations. Legacy databases are never migrated.
"""
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import threading
import time

BASE_V1_SHA256 = 'ceda377f03e75b4a8f015318ccb03c60f04bf700624db393c5488c5b4c371f10'
VERSION = 'qualification-public-render-capacity/2'
_TOKEN = object()
_LOCK = threading.RLock
_LOCK_TYPE = type(_LOCK())
_PERMIT_LOCK = threading.Lock
_PERMIT_LOCK_TYPE = type(_PERMIT_LOCK())
_PURPOSES = ('structural', 'final_output', 'reference_structural', 'independent_baseline')
_CANCEL = ('empty_v', 'branch_not_taken', 'owner_abort', 'scope_failure')

class RenderMeterHeld(RuntimeError): pass
class AlreadyClaimed(RenderMeterHeld): pass

def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
def _shadow(value):
    return bool(set(value.__dict__) & {n for n,v in type(value).__dict__.items() if callable(v) or isinstance(v,property)})
def _digest(value): return hashlib.sha256(_canonical(value)).hexdigest()
def _sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _hash(value): return type(value) is str and len(value)==64 and all(c in '0123456789abcdef' for c in value)
def _positive(*values):
    if any(type(v) is not int or v<=0 for v in values): raise RenderMeterHeld('literal positive bounded integers required')

@dataclass(frozen=True)
class MeterLimits:
    max_bundle_slots: int
    max_total_slots: int
    max_bundles: int
    max_envelope_bytes: int
    max_total_metadata_bytes: int
    max_events: int
    max_db_bytes: int
    sqlite_busy_timeout_ms: int
    def checked(self):
        _positive(*asdict(self).values())
        if self.max_db_bytes<65536 or self.sqlite_busy_timeout_ms>5000:
            raise RenderMeterHeld('explicit database floor and bounded SQLite wait required')
        return self

@dataclass(frozen=True)
class SlotSpec:
    key: str
    episode_sha256: str
    original_source_sha256: str
    role: str
    component_sha256: str
    attempt_ordinal: int
    purpose: str
    def checked(self):
        if (type(self) is not SlotSpec or type(self.key) is not str or not 0<len(self.key)<=128
                or any(not _hash(v) for v in (self.episode_sha256,self.original_source_sha256,self.component_sha256))
                or self.role not in ('editor','reference') or type(self.role) is not str
                or type(self.attempt_ordinal) is not int or self.attempt_ordinal not in (0,1)
                or type(self.purpose) is not str or self.purpose not in _PURPOSES):
            raise RenderMeterHeld('exact bounded slot identity/domain required')
        if (self.role=='reference') != (self.purpose=='reference_structural'):
            raise RenderMeterHeld('reference and editor native purposes must remain distinct')
        return self

@dataclass(frozen=True)
class CallEnvelope:
    slot: SlotSpec
    physical_batch_sha256: str
    row_index: int
    request_sha256: str
    renderer_sha256: str
    context_sha256: str
    arguments_sha256: str
    def checked(self):
        if type(self) is not CallEnvelope or type(self.slot) is not SlotSpec:
            raise RenderMeterHeld('exact call envelope/spec required')
        SlotSpec.checked(self.slot)
        if (type(self.row_index) is not int or self.row_index<0
                or any(not _hash(v) for v in (self.physical_batch_sha256,self.request_sha256,
                    self.renderer_sha256,self.context_sha256,self.arguments_sha256))):
            raise RenderMeterHeld('exact original row and render envelope hashes required')
        return self

_TABLES = {
    'binding': 'CREATE TABLE binding(id INTEGER PRIMARY KEY CHECK(id=1), body BLOB NOT NULL)',
    'bundles': 'CREATE TABLE bundles(bundle_id TEXT PRIMARY KEY, owner_sha256 TEXT UNIQUE NOT NULL, body BLOB NOT NULL, created REAL NOT NULL)',
    'slots': 'CREATE TABLE slots(slot_id TEXT PRIMARY KEY, bundle_id TEXT NOT NULL REFERENCES bundles(bundle_id), slot_key TEXT NOT NULL, body BLOB NOT NULL, UNIQUE(bundle_id,slot_key))',
    'assignments': 'CREATE TABLE assignments(slot_id TEXT PRIMARY KEY REFERENCES slots(slot_id), body BLOB NOT NULL, assigned REAL NOT NULL)',
    'closures': "CREATE TABLE closures(slot_id TEXT PRIMARY KEY REFERENCES slots(slot_id), kind TEXT NOT NULL CHECK(kind IN ('consumed','cancelled')), reason TEXT NOT NULL, closed REAL NOT NULL)",
    'attempts': 'CREATE TABLE attempts(ordinal INTEGER PRIMARY KEY, utc_unix REAL NOT NULL, context_sha256 TEXT NOT NULL, arguments_sha256 TEXT, slot_id TEXT UNIQUE REFERENCES slots(slot_id))'
}

def _schema(db):
    return tuple(tuple(row) for row in db.execute("SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name"))

def _code():
    return {name:_sha(Path(__file__).with_name(name)) for name in ('__init__.py','meter.py')}

def _callable_stamp(value):
    if isinstance(value,(classmethod,staticmethod)):
        return (id(value),value,_callable_stamp(value.__func__))
    if isinstance(value,property):
        return (id(value),value,tuple(None if f is None else _callable_stamp(f) for f in (value.fget,value.fset,value.fdel)))
    code=getattr(value,'__code__',None);defaults=getattr(value,'__defaults__',None);kw=getattr(value,'__kwdefaults__',None)
    return (id(value),value,id(code),code,id(defaults),defaults,id(kw),kw,
        None if kw is None else tuple((k,id(v),v) for k,v in kw.items()))

def _binding():
    kinds=(RenderCallMeter,MeterLimits,SlotSpec,CallEnvelope,Bundle,Permission,RenderMeterHeld,AlreadyClaimed)
    names=('_callable_stamp','_canonical','_shadow','_digest','_sha','_hash','_positive','_schema','_code','_binding','_verify_module',
        '_read_header','_factory','create_meter','open_meter','read_journal','function_binding',
        '_METER_CLASS','_METER_NEW','_METER_INIT','_BUNDLE_CLASS','_BUNDLE_NEW','_BUNDLE_INIT',
        '_PERMISSION_CLASS','_PERMISSION_NEW','_PERMISSION_INIT','source_authority')
    return (tuple(id(k) for k in kinds),tuple((id(k),n,_callable_stamp(v))
        for k in kinds for n,v in k.__dict__.items() if callable(v) or isinstance(v,property)),
        tuple((id(k),id(k.__new__)) for k in kinds),tuple((n,_callable_stamp(globals()[n])) for n in names),
        id(_LOCK),_LOCK_TYPE,id(_PERMIT_LOCK),_PERMIT_LOCK_TYPE,_digest(_TABLES),_PURPOSES,_CANCEL)

def _verify_module():
    if _SOURCE_SHA!=_sha(__file__) or _FUNCTIONS!=_binding():
        raise RenderMeterHeld('capacity source/class/constructor/function binding changed')

def function_binding():
    _verify_module(); return _FUNCTIONS

def _read_header(path, limits, expected=None):
    """Read-only preflight rejects v1 before a writable connection is opened."""
    if type(limits) is not MeterLimits: raise RenderMeterHeld('exact limits required')
    MeterLimits.checked(limits); path=Path(path).resolve()
    if not path.is_file() or not 0<path.stat().st_size<=limits.max_db_bytes:
        raise RenderMeterHeld('bounded existing capacity journal required')
    try:
        with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=limits.sqlite_busy_timeout_ms/1000) as db:
            body=db.execute('SELECT body FROM binding WHERE id=1').fetchone()
            if body is None or len(body[0])>limits.max_total_metadata_bytes: raise RenderMeterHeld('bounded binding required')
            identity=json.loads(body[0])
            if (identity.get('schema')!=VERSION or identity.get('limits')!=asdict(limits)
                    or expected is not None and _digest(identity)!=expected
                    or _digest(_schema(db))!=identity.get('sqlite_schema_sha256')):
                raise RenderMeterHeld('v2 exact identity/limits/schema required; legacy migration forbidden')
            if db.execute('PRAGMA quick_check').fetchone()!=('ok',): raise RenderMeterHeld('capacity journal integrity failed')
            return identity
    except (sqlite3.Error,ValueError,TypeError) as error:
        if isinstance(error,RenderMeterHeld): raise
        raise RenderMeterHeld('read-only capacity preflight failed') from error

def _factory(path, identity, limits):
    _verify_module(); value=_METER_NEW(_METER_CLASS)
    _METER_INIT(value,path,identity,limits,_construct=_TOKEN)
    return value

def create_meter(path, *, run_id, renderer_sha256, max_calls, deadline_unix, limits):
    _verify_module()
    if type(limits) is not MeterLimits: raise RenderMeterHeld('exact explicit meter limits required')
    MeterLimits.checked(limits); _positive(max_calls,deadline_unix)
    if type(run_id) is not str or not 0<len(run_id)<=256 or not _hash(renderer_sha256):
        raise RenderMeterHeld('bounded run and renderer identity required')
    if time.time()>=deadline_unix: raise RenderMeterHeld('capacity creation deadline expired')
    path=Path(path).resolve(); fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
    try:
        with sqlite3.connect(path,timeout=limits.sqlite_busy_timeout_ms/1000,isolation_level=None) as db:
            db.execute('PRAGMA synchronous=FULL');db.execute('PRAGMA journal_mode=DELETE');db.execute('PRAGMA foreign_keys=ON')
            db.execute('BEGIN IMMEDIATE')
            for name,sql in _TABLES.items():
                db.execute(sql)
                for operation in ('UPDATE','DELETE'):
                    db.execute(f"CREATE TRIGGER no_{name}_{operation.lower()} BEFORE {operation} ON {name} BEGIN SELECT RAISE(ABORT,'append only capacity ledger'); END")
            identity={'schema':VERSION,'run_id':run_id,'renderer_sha256':renderer_sha256,'max_calls':max_calls,
                'deadline_unix':deadline_unix,'limits':asdict(limits),'code_sha256':_code(),
                'base_v1_sha256':BASE_V1_SHA256,'sqlite_schema_sha256':_digest(_schema(db)),
                'unit':'one durable actual public invocation acknowledgment','capacity_is_not_attempt':True,
                'failed_calls_refunded':False,'legacy_migration':False}
            db.execute('INSERT INTO binding VALUES(1,?)',(_canonical(identity),));db.execute('COMMIT')
        return _factory(path,identity,limits)
    except BaseException:
        # Keep an unsuccessful new journal for owner readback; never reset/reuse it.
        raise

def open_meter(path, *, expected_identity_sha256, limits):
    _verify_module()
    if not _hash(expected_identity_sha256): raise RenderMeterHeld('exact expected identity required')
    identity=_read_header(path,limits,expected_identity_sha256)
    return _factory(path,identity,limits)

def read_journal(path, *, expected_identity_sha256, limits):
    _verify_module();identity=_read_header(path,limits,expected_identity_sha256)
    with sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True) as db:
        counts={name:db.execute('SELECT COUNT(*) FROM '+name).fetchone()[0] for name in _TABLES}
    return {'identity':identity,'identity_sha256':_digest(identity),'counts':counts,
        'read_only':True,'usable_permissions_reconstructed':0}

class Bundle:
    def __init__(self,meter,bundle_id,owner_sha,specs,*,_construct=None):
        if _construct is not _TOKEN: raise RenderMeterHeld('closed bundle factory required')
        self._meter=meter;self._id=bundle_id;self._owner=owner_sha;self._specs=specs
        self._body=_canonical([asdict(s) for s in specs]);self._lock=_LOCK();self._state='open'
        self._receiver=(id(self),id(meter),id(self._lock),bundle_id,owner_sha)
    def verify(self):
        _verify_module()
        if (type(self) is not Bundle or _shadow(self) or type(self._lock) is not _LOCK_TYPE
                or self._receiver!=(id(self),id(self._meter),id(self._lock),self._id,self._owner)
                or self._body!=_canonical([asdict(s) for s in self._specs]) or self._state!='open'):
            raise RenderMeterHeld('exact open bundle/receiver/specs required')
        RenderCallMeter._guard(self._meter);return self
    def permission_for(self,key,*,envelope):
        Bundle.verify(self)
        with self._lock:
            if self._state!='open': raise AlreadyClaimed('bundle already cancelled')
            return RenderCallMeter._assign(self._meter,self,key,envelope)
    def cancel_unused(self,*,reason):
        Bundle.verify(self)
        with self._lock:
            result=RenderCallMeter.cancel_bundle(self._meter,self,reason=reason);self._state='closed';return result

class Permission:
    def __init__(self,meter,bundle,slot_id,envelope,*,_construct=None):
        if _construct is not _TOKEN: raise RenderMeterHeld('closed assignment factory required')
        self._meter=meter;self._bundle=bundle;self._slot_id=slot_id;self._envelope=envelope
        self._body=_canonical(asdict(envelope));self._lock=_PERMIT_LOCK();self._state='assigned'
        self._receiver=(id(self),id(meter),id(bundle),id(self._lock),slot_id)
    def verify(self):
        _verify_module()
        if (type(self) is not Permission or _shadow(self) or type(self._lock) is not _PERMIT_LOCK_TYPE
                or self._receiver!=(id(self),id(self._meter),id(self._bundle),id(self._lock),self._slot_id)
                or self._body!=_canonical(asdict(self._envelope)) or self._state not in ('assigned','consuming','consumed')):
            raise RenderMeterHeld('exact permission/receiver/envelope required')
        RenderCallMeter._guard(self._meter);return self
    @property
    def receipt(self):
        Permission.verify(self)
        return {'slot_id':self._slot_id,'bundle_id':self._bundle._id,'envelope':json.loads(self._body),'state':self._state}

class RenderCallMeter:
    def __init__(self,path,identity,limits,*,_construct=None):
        if _construct is not _TOKEN: raise RenderMeterHeld('use exact create/open factories')
        _verify_module();self.path=Path(path).resolve();self._limits=limits;self._identity=copy.deepcopy(identity)
        self._body=_canonical(identity);self._sha=_digest(identity);self._limits_body=_canonical(asdict(limits))
        self._lock=_LOCK();self._closed=False;self._held=False
        stat=self.path.stat();self._file_id=(stat.st_dev,stat.st_ino)
        self._receiver=None
        self._db=sqlite3.connect(self.path,timeout=limits.sqlite_busy_timeout_ms/1000,isolation_level=None,check_same_thread=False)
        self._owned_db=self._db;self._receiver=(id(self),id(self._lock),id(limits),str(self.path),self._file_id,id(self._db))
        self._db.execute('PRAGMA synchronous=FULL');self._db.execute('PRAGMA journal_mode=DELETE');self._db.execute('PRAGMA foreign_keys=ON')
        try:self.snapshot()
        except BaseException:self._db.close();self._closed=True;raise
    @property
    def identity(self):RenderCallMeter._guard(self);return copy.deepcopy(self._identity)
    @property
    def identity_sha256(self):RenderCallMeter._guard(self);return self._sha
    def _guard(self):
        try:_verify_module()
        except BaseException:self._held=True;raise
        if (type(self) is not RenderCallMeter or _shadow(self) or type(self._lock) is not _LOCK_TYPE or self._closed or self._held
                or type(self._limits) is not MeterLimits or self._db is not self._owned_db
                or self._receiver!=(id(self),id(self._lock),id(self._limits),str(self.path),self._file_id,id(self._db))
                or self._body!=_canonical(self._identity) or self._limits_body!=_canonical(asdict(self._limits))):
            self._held=True
            raise RenderMeterHeld('closed/held/rebound capacity meter or immutable limits changed')
    def _verify(self):
        try:return RenderCallMeter._verify_state(self)
        except BaseException:self._held=True;raise
    def _verify_state(self):
        RenderCallMeter._guard(self);stat=self.path.stat()
        if ((stat.st_dev,stat.st_ino)!=self._file_id or stat.st_size>self._limits.max_db_bytes
                or self._identity['code_sha256']!=_code() or self._identity['schema']!=VERSION
                or self._db.execute('PRAGMA synchronous').fetchone()!=(2,)
                or self._db.execute('PRAGMA foreign_keys').fetchone()!=(1,)
                or self._db.execute('PRAGMA journal_mode').fetchone()!=('delete',)
                or self._db.execute('PRAGMA page_count').fetchone()[0]*self._db.execute('PRAGMA page_size').fetchone()[0]>self._limits.max_db_bytes
                or self._db.execute('PRAGMA foreign_key_check').fetchone() is not None
                or self._db.execute('SELECT body FROM binding WHERE id=1').fetchone()!=(self._body,)
                or _digest(_schema(self._db))!=self._identity['sqlite_schema_sha256']):
            raise RenderMeterHeld('capacity file/source/binding/durability/schema changed')
        counts={name:self._db.execute('SELECT COUNT(*) FROM '+name).fetchone()[0] for name in _TABLES}
        if (counts['bundles']>self._limits.max_bundles or counts['slots']>self._limits.max_total_slots
                or sum(counts.values())>self._limits.max_events):raise RenderMeterHeld('complete ledger count bounds exceeded')
        metadata=0
        for name in ('binding','bundles','slots','assignments'):
            size,largest=self._db.execute('SELECT COALESCE(SUM(length(body)),0),COALESCE(MAX(length(body)),0) FROM '+name).fetchone()
            metadata+=size
            if name in ('slots','assignments') and largest>self._limits.max_envelope_bytes:raise RenderMeterHeld('envelope byte bound exceeded')
        unassigned=self._db.execute('SELECT COUNT(*) FROM slots s LEFT JOIN assignments a USING(slot_id) LEFT JOIN closures c USING(slot_id) WHERE a.slot_id IS NULL AND c.slot_id IS NULL').fetchone()[0]
        future_rows=self._db.execute('SELECT COALESCE(SUM(CASE WHEN c.slot_id IS NOT NULL THEN 0 WHEN a.slot_id IS NULL THEN 3 ELSE 2 END),0) FROM slots s LEFT JOIN assignments a USING(slot_id) LEFT JOIN closures c USING(slot_id)').fetchone()[0]
        if (metadata+unassigned*self._limits.max_envelope_bytes>self._limits.max_total_metadata_bytes
                or sum(counts.values())+future_rows>self._limits.max_events):
            raise RenderMeterHeld('complete metadata/remaining-bookkeeping reservation bound exceeded')
        used,low,high=self._db.execute('SELECT COUNT(*),MIN(ordinal),MAX(ordinal) FROM attempts').fetchone()
        outstanding=counts['slots']-counts['closures']
        if used+outstanding>self._identity['max_calls'] or outstanding<0 or used and (low!=1 or high!=used):
            raise RenderMeterHeld('actual plus reserved capacity invariant failed')
        # Every consumed slot joins exactly one attempt; cancellations never refund one.
        if self._db.execute("SELECT COUNT(*) FROM closures c LEFT JOIN attempts a ON a.slot_id=c.slot_id WHERE (c.kind='consumed' AND a.ordinal IS NULL) OR (c.kind='cancelled' AND a.ordinal IS NOT NULL)").fetchone()[0]:
            raise RenderMeterHeld('capacity/attempt closure mismatch')
        if self._db.execute("SELECT COUNT(*) FROM attempts a LEFT JOIN closures c ON c.slot_id=a.slot_id LEFT JOIN assignments x ON x.slot_id=a.slot_id WHERE a.slot_id IS NOT NULL AND (c.kind IS NOT 'consumed' OR x.slot_id IS NULL)").fetchone()[0]:
            raise RenderMeterHeld('attempt missing exact assigned consumed slot')
        return used,outstanding,counts
    def _transaction(self,fn,*,requires_deadline=True):
        RenderCallMeter._guard(self)
        with self._lock:
            try:
                self._db.execute('BEGIN IMMEDIATE');state=RenderCallMeter._verify(self)
                if requires_deadline and time.time()>=self._identity['deadline_unix']:raise RenderMeterHeld('absolute render deadline reached')
                result=fn(state)
                RenderCallMeter._verify(self);self._db.execute('COMMIT')
                if requires_deadline and time.time()>=self._identity['deadline_unix']:
                    raise RenderMeterHeld('durable acknowledgment crossed deadline; committed capacity/attempt remains charged')
                return result
            except BaseException:
                if self._db.in_transaction:self._db.execute('ROLLBACK')
                raise
    def reserve(self,*,context_sha256,arguments_sha256=None):
        if not _hash(context_sha256) or arguments_sha256 is not None and not _hash(arguments_sha256):raise RenderMeterHeld('exact call hashes required')
        def apply(state):
            used,reserved,_=state
            if used+reserved>=self._identity['max_calls']:raise RenderMeterHeld('fixed capacity exhausted including leases')
            self._db.execute('INSERT INTO attempts VALUES(?,?,?,?,NULL)',(used+1,time.time(),context_sha256,arguments_sha256))
            return used+1
        return RenderCallMeter._transaction(self,apply)
    def reserve_bundle(self,*,owner_sha256,slots):
        RenderCallMeter._guard(self)
        if not _hash(owner_sha256) or type(slots) is not tuple or not 0<len(slots)<=self._limits.max_bundle_slots or any(type(s) is not SlotSpec for s in slots):
            raise RenderMeterHeld('bounded exact nonempty native slot bundle required')
        for spec in slots:SlotSpec.checked(spec)
        if len({s.key for s in slots})!=len(slots):raise RenderMeterHeld('unique literal slot keys required')
        bodies=tuple(_canonical(asdict(s)) for s in slots)
        if any(len(b)>self._limits.max_envelope_bytes for b in bodies):raise RenderMeterHeld('slot payload too large before insertion')
        bundle_id=_digest({'meter':self._sha,'owner':owner_sha256,'slots':[asdict(s) for s in slots]})
        body=_canonical({'bundle_id':bundle_id,'owner_sha256':owner_sha256,'slot_keys':[s.key for s in slots]})
        def apply(state):
            used,reserved,counts=state
            if (used+reserved+len(slots)>self._identity['max_calls'] or counts['bundles']>=self._limits.max_bundles
                    or counts['slots']+len(slots)>self._limits.max_total_slots):raise RenderMeterHeld('whole bundle capacity/count exceeded')
            if self._db.execute('SELECT 1 FROM bundles WHERE owner_sha256=?',(owner_sha256,)).fetchone():raise AlreadyClaimed('owner bundle already reserved; never silently recreate')
            self._db.execute('INSERT INTO bundles VALUES(?,?,?,?)',(bundle_id,owner_sha256,body,time.time()))
            for spec,encoded in zip(slots,bodies):
                slot_id=_digest({'bundle':bundle_id,'key':spec.key})
                self._db.execute('INSERT INTO slots VALUES(?,?,?,?)',(slot_id,bundle_id,spec.key,encoded))
            return bundle_id
        RenderCallMeter._transaction(self,apply)
        value=_BUNDLE_NEW(_BUNDLE_CLASS);_BUNDLE_INIT(value,self,bundle_id,owner_sha256,slots,_construct=_TOKEN);return value
    def _assign(self,bundle,key,envelope):
        return RenderCallMeter.assign_collection(self,((bundle,key,envelope),))[0]
    def assign_collection(self,assignments):
        RenderCallMeter._guard(self)
        if (type(assignments) is not tuple or not 0<len(assignments)<=self._limits.max_bundle_slots
                or any(type(row) is not tuple or len(row)!=3 for row in assignments)):
            raise RenderMeterHeld('bounded exact complete assignment collection required')
        bindings=[];seen=set();bundles={}
        for bundle,key,envelope in assignments:
            if type(bundle) is not Bundle or bundle._meter is not self or type(key) is not str or type(envelope) is not CallEnvelope:
                raise RenderMeterHeld('exact same-meter owner bundle/key/envelope required')
            Bundle.verify(bundle);CallEnvelope.checked(envelope)
            spec=next((s for s in bundle._specs if s.key==key),None)
            if spec is None or asdict(spec)!=asdict(envelope.slot) or envelope.renderer_sha256!=self._identity['renderer_sha256']:
                raise RenderMeterHeld('actual envelope moved from registered source/role/purpose/renderer')
            encoded=_canonical(asdict(envelope));slot_id=_digest({'bundle':bundle._id,'key':key})
            if slot_id in seen or len(encoded)>self._limits.max_envelope_bytes:
                raise RenderMeterHeld('unique bounded complete collection slots required')
            seen.add(slot_id);bindings.append((bundle,slot_id,envelope,encoded));bundles[id(bundle)]=bundle
        locks=tuple(b._lock for b in sorted(bundles.values(),key=id));acquired=[]
        try:
            for lock in locks:lock.acquire();acquired.append(lock)
            for bundle in bundles.values():Bundle.verify(bundle)
            def apply(state):
                for bundle,slot_id,envelope,encoded in bindings:
                    if self._db.execute('SELECT 1 FROM assignments WHERE slot_id=?',(slot_id,)).fetchone() or self._db.execute('SELECT 1 FROM closures WHERE slot_id=?',(slot_id,)).fetchone():
                        raise AlreadyClaimed('whole collection contains assigned/closed slot; no partial assignment')
                now=time.time()
                for bundle,slot_id,envelope,encoded in bindings:
                    self._db.execute('INSERT INTO assignments VALUES(?,?,?)',(slot_id,encoded,now))
            RenderCallMeter._transaction(self,apply)
            values=[]
            for bundle,slot_id,envelope,encoded in bindings:
                value=_PERMISSION_NEW(_PERMISSION_CLASS);_PERMISSION_INIT(value,self,bundle,slot_id,envelope,_construct=_TOKEN);values.append(value)
            return tuple(values)
        finally:
            for lock in reversed(acquired):lock.release()
    def consume_permission(self,permission,*,context_sha256,arguments_sha256):
        RenderCallMeter._guard(self)
        if type(permission) is not Permission or permission._meter is not self:raise RenderMeterHeld('foreign permission cannot borrow this meter')
        Permission.verify(permission)
        with permission._lock:
            if permission._state!='assigned':raise AlreadyClaimed('permission already consuming/consumed/held')
            permission._state='consuming'
        try:
            envelope=permission._envelope
            if context_sha256!=envelope.context_sha256 or arguments_sha256!=envelope.arguments_sha256:
                raise RenderMeterHeld('actual context/arguments differ from exact native permission')
            def apply(state):
                used,_,_=state
                row=self._db.execute('SELECT body FROM assignments WHERE slot_id=?',(permission._slot_id,)).fetchone()
                if row!=(permission._body,) or self._db.execute('SELECT 1 FROM closures WHERE slot_id=?',(permission._slot_id,)).fetchone():
                    raise AlreadyClaimed('exact assigned slot already consumed/cancelled/missing')
                self._db.execute('INSERT INTO attempts VALUES(?,?,?,?,?)',(used+1,time.time(),context_sha256,arguments_sha256,permission._slot_id))
                self._db.execute("INSERT INTO closures VALUES(?,'consumed','actual_invocation',?)",(permission._slot_id,time.time()))
                return used+1
            result=RenderCallMeter._transaction(self,apply);permission._state='consumed';return result
        except BaseException:permission._state='held';raise
    def cancel_bundle(self,bundle,*,reason):
        Bundle.verify(bundle)
        return RenderCallMeter.cancel_slots(self,bundle,keys=tuple(s.key for s in bundle._specs),reason=reason)
    def cancel_slots(self,bundle,*,keys,reason):
        Bundle.verify(bundle)
        if (bundle._meter is not self or type(reason) is not str or reason not in _CANCEL
                or type(keys) is not tuple or any(type(k) is not str for k in keys) or len(set(keys))!=len(keys)
                or not set(keys)<=set(s.key for s in bundle._specs)):
            raise RenderMeterHeld('exact own slot subset/cancellation reason required')
        with bundle._lock:
            Bundle.verify(bundle)
            def apply(state):
                cancelled=0
                for key in keys:
                    slot_id=_digest({'bundle':bundle._id,'key':key})
                    if self._db.execute('SELECT 1 FROM closures WHERE slot_id=?',(slot_id,)).fetchone():continue
                    self._db.execute("INSERT INTO closures VALUES(?,'cancelled',?,?)",(slot_id,reason,time.time()));cancelled+=1
                return {'cancelled_unattempted_slots':cancelled,'actual_attempts_refunded':0}
            return RenderCallMeter._transaction(self,apply,requires_deadline=False)
    def snapshot(self):
        RenderCallMeter._guard(self)
        with self._lock:
            try:
                self._db.execute('BEGIN');used,reserved,counts=RenderCallMeter._verify(self)
                attempts=[{'ordinal':r[0],'utc_unix':r[1],'context_sha256':r[2],'arguments_sha256':r[3],'slot_id':r[4]}
                    for r in self._db.execute('SELECT * FROM attempts ORDER BY ordinal')]
                result={'identity':copy.deepcopy(self._identity),'identity_sha256':self._sha,'used_calls':used,'reserved_calls':reserved,
                    'available_calls':self._identity['max_calls']-used-reserved,'counts':counts,'attempts':attempts,
                    'native_execution_proven':False,'permissions_reconstructed':0}
                self._db.execute('COMMIT');return result
            except BaseException:
                if self._db.in_transaction:self._db.execute('ROLLBACK')
                raise
    def close(self):
        # Disposal remains available after deadline/source/guard failure. No new authority.
        if type(self._lock) is not _LOCK_TYPE or type(self._owned_db) is not sqlite3.Connection:
            raise RenderMeterHeld('exact owned cleanup resources required')
        with self._lock:
            if not self._closed:sqlite3.Connection.close(self._owned_db);self._closed=True

_METER_CLASS=RenderCallMeter;_METER_NEW=RenderCallMeter.__new__;_METER_INIT=RenderCallMeter.__init__
_BUNDLE_CLASS=Bundle;_BUNDLE_NEW=Bundle.__new__;_BUNDLE_INIT=Bundle.__init__
_PERMISSION_CLASS=Permission;_PERMISSION_NEW=Permission.__new__;_PERMISSION_INIT=Permission.__init__
def _make_source_authority():
    # Passive import: never imports a controller or accepts caller-supplied refs.
    guardian=_verify_module
    originals=(RenderCallMeter,MeterLimits,SlotSpec,CallEnvelope,Bundle,Permission,
        create_meter,open_meter,read_journal,function_binding)
    def authority():
        guardian()
        return originals
    return authority

# A first consumer must validate this getter's original source/code metadata
# before invoking it, then retain the returned originals. Current aliases alone
# are not a bootstrap trust anchor.
source_authority=_make_source_authority()
_SOURCE_SHA=_sha(__file__)
_FUNCTIONS=_binding()
