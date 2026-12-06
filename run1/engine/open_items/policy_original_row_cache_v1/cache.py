"""Adopted design §Specificity/remix: exact first-pass metadata random access.

One bounded source stream, immutable rows/offsets, atomic completion marker.
Full planner/index/source/cache checks belong to lease entry/final publication;
per-batch work touches only small seals and the exact requested original rows.
"""
from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
import threading
from _thread import LockType

from action_units_v2 import canonical, digest
from policy_original_batch_plan_v1 import planner

VERSION = 'exact-original-row-cache/1'
_TOKEN = object()
_INDEX_VERIFY = planner.ManifestIndex.verify
_PLAN_VERIFY = planner.BatchPlan.verify
_COLUMNS = ('line', 'offset', 'length', 'raw_sha', 'row_sha', 'pair_id', 'family_id', 'source_sha', 'program_sha', 'admitted')


class RowCacheHeld(ValueError): pass


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''): value.update(chunk)
    return value.hexdigest()


def _code():
    root = Path(__file__).parent.parent
    paths = [p for name in ('action_units_v2', 'policy_original_batch_plan_v1', 'policy_original_row_cache_v1')
        for p in (root/name).glob('*.py') if not p.name.startswith('test_')]
    return {str(p.relative_to(root)): _sha(p) for p in sorted(paths)}


def _stats(paths):
    result = {}
    for path in paths:
        stat = Path(path).stat()
        result[str(path)] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return result


def _record(record):
    if type(record) is not planner.Record: raise RowCacheHeld('exact frozen original index records required')
    if (type(record.line) is not int or record.line <= 0 or type(record.pair_id) is not str or not record.pair_id
            or type(record.family_id) is not str or not record.family_id or type(record.training_admitted) is not bool
            or any(type(value) is not str or len(value) != 64 or any(c not in '0123456789abcdef' for c in value)
                for value in (record.row_sha256, record.source_record_sha256, record.program_sha256))):
        raise RowCacheHeld('recursively immutable literal original record fields required')
    return (record.line, record.pair_id, record.family_id, record.row_sha256,
        record.source_record_sha256, record.program_sha256, record.training_admitted)


def _row(raw, record):
    value = json.loads(raw)
    if (type(value) is not dict or digest(value) != record[3] or value.get('pair_id') != record[1]
            or value.get('family_id') != record[2] or value.get('source_record_sha256') != record[4]
            or type(value.get('training_admitted')) is not bool or value['training_admitted'] is not record[6]
            or value['original_program']['program_sha256'] != record[5]
            or digest(value['original_program']['calls']) != record[5]):
        raise RowCacheHeld('complete original row/program/source/admission identity differs')
    return value


@dataclass(frozen=True)
class CacheLimits:
    max_compressed_bytes: int
    max_expanded_bytes: int
    max_row_bytes: int
    max_records: int
    max_index_bytes: int
    max_metadata_bytes: int
    max_cache_bytes: int
    max_record_metadata_bytes: int
    sqlite_cache_bytes: int
    max_batch_records: int
    max_batch_bytes: int
    max_requests: int
    max_total_read_bytes: int
    max_full_scan_bytes: int
    deadline_unix: int

    def checked(self):
        if any(type(value) is not int or value <= 0 for value in asdict(self).values()):
            raise RowCacheHeld('all literal positive row/disk/metadata/read/time limits are explicit')
        if self.sqlite_cache_bytes < 1024 or time.time() >= self.deadline_unix:
            raise RowCacheHeld('SQLite cache or absolute deadline bound unavailable')
        return self


def _index_shape(index, limits):
    CacheLimits.checked(limits)
    if (type(index) is not planner.ManifestIndex or type(index.records) is not tuple or not index.records
            or len(index.records) > limits.max_records or index.compressed_bytes > limits.max_compressed_bytes
            or index.expanded_bytes > limits.max_expanded_bytes
            or Path(index.path).stat().st_size != index.compressed_bytes
            or len(canonical([_record(record) for record in index.records])) > limits.max_record_metadata_bytes):
        raise RowCacheHeld('exact complete original index exceeds registered bounds')


def _index(index, limits):
    _index_shape(index, limits)
    _INDEX_VERIFY(index)


def _connect(path, limits, *, write):
    connection = sqlite3.connect(str(path) if write else Path(path).as_uri()+'?mode=ro&immutable=1', uri=not write)
    try:
        connection.execute('PRAGMA cache_size='+str(-(limits.sqlite_cache_bytes//1024)))
        if write:
            size = connection.execute('PRAGMA page_size').fetchone()[0]
            pages = limits.max_index_bytes//size
            if pages < 3: raise RowCacheHeld('closed SQLite schema requires at least three reserved pages before allocation')
            connection.execute('PRAGMA journal_mode=OFF'); connection.execute('PRAGMA synchronous=FULL')
            connection.execute('PRAGMA max_page_count='+str(pages))
        else: connection.execute('PRAGMA query_only=ON')
        return connection
    except BaseException:
        connection.close(); raise


def _build_row_cache(index, destination, *, limits):
    """Exclusive owned directory; only the final atomic marker makes it readable.

    Failed partial caches are left unpublished for inspection, never overwritten.
    No source file, record, mask or existing destination is modified.
    """
    if type(limits) is not CacheLimits: raise RowCacheHeld('exact explicit cache limits required')
    _index_shape(index, limits); code = _code(); destination = Path(destination).resolve()
    scan_reservation = 3*index.compressed_bytes+2*index.expanded_bytes+limits.max_index_bytes+limits.max_metadata_bytes
    if (not destination.parent.is_dir() or index.expanded_bytes+limits.max_index_bytes+limits.max_metadata_bytes > limits.max_cache_bytes
            or scan_reservation > limits.max_full_scan_bytes):
        raise RowCacheHeld('complete source/disk/serialized-record reservation does not fit')
    _INDEX_VERIFY(index)
    destination.mkdir(exist_ok=False)
    data_path = destination/'rows.bin'; db_path = destination/'offsets.sqlite'; partial = destination/'.completion.partial'
    connection = None; total = 0; count = 0
    try:
        connection = _connect(db_path, limits, write=True)
        connection.execute('CREATE TABLE rows(line INTEGER PRIMARY KEY, offset INTEGER NOT NULL, length INTEGER NOT NULL, raw_sha TEXT NOT NULL, row_sha TEXT NOT NULL, pair_id TEXT NOT NULL UNIQUE, family_id TEXT NOT NULL, source_sha TEXT NOT NULL, program_sha TEXT NOT NULL, admitted INTEGER NOT NULL CHECK(admitted IN (0,1)))')
        opener = gzip.open if Path(index.path).suffix == '.gz' else open
        with opener(index.path, 'rb') as source, data_path.open('xb') as target:
            while True:
                CacheLimits.checked(limits); raw = source.readline(limits.max_row_bytes+1)
                if not raw: break
                if len(raw) > limits.max_row_bytes or count >= len(index.records) or total+len(raw) > limits.max_expanded_bytes:
                    raise RowCacheHeld('complete source row/record/expanded-byte bound exceeded')
                record = _record(index.records[count])
                if record[0] != count+1: raise RowCacheHeld('source line order is not contiguous complete original order')
                _row(raw, record)
                connection.execute('INSERT INTO rows VALUES(?,?,?,?,?,?,?,?,?,?)',
                    (record[0], total, len(raw), hashlib.sha256(raw).hexdigest(), record[3], record[1], record[2], record[4], record[5], int(record[6])))
                target.write(raw); total += len(raw); count += 1
            target.flush(); os.fsync(target.fileno())
        connection.commit()
        integrity = connection.execute('PRAGMA integrity_check').fetchone()[0]
        connection.close(); connection = None
        if count != len(index.records) or total != index.expanded_bytes or integrity != 'ok':
            raise RowCacheHeld('incomplete, dropped or corrupted cache cannot publish completion')
        _index(index, limits)
        if code != _code() or db_path.stat().st_size > limits.max_index_bytes: raise RowCacheHeld('source/code/index limit changed')
        body = {'version': VERSION, 'complete': True, 'index_sha256': index.index_sha256,
            'source_manifest_sha256': index.manifest_sha256, 'source_manifest_path': index.path,
            'records': count, 'expanded_bytes': total, 'code_sha256': code,
            'files': {'rows.bin': {'bytes': total, 'sha256': _sha(data_path)},
                'offsets.sqlite': {'bytes': db_path.stat().st_size, 'sha256': _sha(db_path)}},
            'build_limits': asdict(limits), 'training_admitted': False}
        body['build_scan_reserved_bytes'] = scan_reservation
        metadata = canonical({**body, 'cache_sha256': digest(body)})
        if len(metadata) > limits.max_metadata_bytes or total+db_path.stat().st_size+len(metadata) > limits.max_cache_bytes:
            raise RowCacheHeld('complete cache metadata/disk reservation exceeded')
        with partial.open('xb') as stream: stream.write(metadata); stream.flush(); os.fsync(stream.fileno())
        # Hard-link publication is atomic and refuses an existing completion marker.
        os.link(partial, destination/'CACHE.json'); partial.unlink()
        for path in (data_path, db_path, destination/'CACHE.json'): path.chmod(0o444)
        directory_fd = os.open(destination, os.O_RDONLY)
        try: os.fsync(directory_fd)
        finally: os.close(directory_fd)
        return {**body, 'cache_sha256': digest(body), 'path': str(destination),
            'regular_file_allocated_bytes': sum(path.stat().st_blocks*512 for path in (data_path, db_path, destination/'CACHE.json')),
            'publication': 'atomic complete marker after whole-source/cache validation'}
    except BaseException:
        if connection is not None: connection.close()
        raise


def build_row_cache(index, destination, *, limits):
    if _functions() != _FUNCTIONS: raise RowCacheHeld('closed cache build method/function bindings changed')
    try: return _build_row_cache(index, destination, limits=limits)
    except (OSError, ValueError, TypeError, sqlite3.Error) as error:
        if isinstance(error, RowCacheHeld): raise
        raise RowCacheHeld('complete cache build held; existing/partial destinations are never overwritten') from error


class CacheLease:
    """Complete first-pass row delivery with O(requested rows) steady-state reads."""
    def __init__(self, directory, plan, limits, *, _construct=None):
        if _construct is not _TOKEN or type(limits) is not CacheLimits or type(plan) is not planner.BatchPlan:
            raise RowCacheHeld('open exact bounded lease through its factory')
        self._status = 'initializing'; self._connection = None; self._stream = None
        self._directory = Path(directory).resolve(); self._plan = plan; self._limits = limits; self._code = _code()
        CacheLimits.checked(limits); _index_shape(plan.index, limits)
        if (type(plan.physical_batch) is not int or plan.physical_batch <= 0
                or type(plan.accumulated_batch) is not int or plan.accumulated_batch <= 0
                or plan.accumulated_batch % plan.physical_batch or type(plan.order) is not tuple
                or len(plan.order) != len(plan.index.records)):
            raise RowCacheHeld('complete literal first-pass order and physical/accumulated shapes required before allocation')
        meta_path = self._directory/'CACHE.json'
        if not meta_path.is_file() or meta_path.stat().st_size > limits.max_metadata_bytes:
            raise RowCacheHeld('unpublished/partial cache has no bounded complete marker')
        raw_metadata = meta_path.read_bytes(); self._metadata_file_sha = hashlib.sha256(raw_metadata).hexdigest()
        self._metadata = json.loads(raw_metadata); body = {k:v for k,v in self._metadata.items() if k != 'cache_sha256'}
        if (body.get('version') != VERSION or body.get('complete') is not True or digest(body) != self._metadata.get('cache_sha256')
                or body['index_sha256'] != plan.index.index_sha256 or body['source_manifest_sha256'] != plan.index.manifest_sha256
                or body['source_manifest_path'] != plan.index.path or body['records'] != len(plan.index.records)
                or body['code_sha256'] != self._code or set(body['files']) != {'rows.bin', 'offsets.sqlite'}
                or body['training_admitted'] is not False):
            raise RowCacheHeld('cache/source/index/code identity differs; no cross-manifest reuse')
        self._records = tuple(_record(record) for record in plan.index.records)
        if any(type(index) is not int for index in plan.order): raise RowCacheHeld('literal immutable plan order indices required')
        self._order = tuple(list(plan.order)); self._physical = plan.physical_batch; self._plan_sha = plan.plan_sha256
        self._record_bytes = len(canonical({'records': self._records, 'order': self._order}))
        self._batches = (len(self._order)+self._physical-1)//self._physical
        required_scan = 2*(plan.index.compressed_bytes+len(raw_metadata)+sum(entry['bytes'] for entry in body['files'].values()))
        if (self._record_bytes > limits.max_record_metadata_bytes or self._batches > limits.max_requests
                or min(self._physical, len(self._order)) > limits.max_batch_records
                or body['expanded_bytes'] != plan.index.expanded_bytes or body['expanded_bytes'] > limits.max_total_read_bytes
                or sum(entry['bytes'] for entry in body['files'].values())+len(raw_metadata) > limits.max_cache_bytes
                or required_scan > limits.max_full_scan_bytes):
            raise RowCacheHeld('complete pass does not fit immutable-state/request/read reservation')
        self._paths = tuple(self._directory/name for name in ('CACHE.json', 'rows.bin', 'offsets.sqlite'))+(Path(plan.index.path),)
        self._scan_bytes = 0; self._full_checks = 0
        try:
            self._full_validate()
            self._connection = _connect(self._directory/'offsets.sqlite', limits, write=False)
            if tuple(row[1] for row in self._connection.execute('PRAGMA table_info(rows)')) != _COLUMNS:
                raise RowCacheHeld('closed offset schema differs')
            expected_offset = 0; lengths = []
            for number, entry in enumerate(self._connection.execute('SELECT * FROM rows ORDER BY line')):
                if number >= len(self._records): raise RowCacheHeld('extra cache record')
                self._entry(entry, self._records[number])
                if entry[1] != expected_offset: raise RowCacheHeld('offsets overlap, reorder or drop source bytes')
                expected_offset += entry[2]; lengths.append(entry[2])
            if len(lengths) != len(self._records) or expected_offset != body['expanded_bytes']:
                raise RowCacheHeld('complete ordered offsets/source population required')
            if any(sum(lengths[index] for index in self._order[start:start+self._physical]) > limits.max_batch_bytes
                    for start in range(0, len(self._order), self._physical)):
                raise RowCacheHeld('at least one complete planned batch exceeds its byte ceiling')
            self._stream = (self._directory/'rows.bin').open('rb'); self._stats = _stats(self._paths)
            self._containers = (id(self._records), id(self._order), id(self._metadata), id(self._plan), id(self._limits),
                id(self._paths), id(self._connection), id(self._stream))
            self._small_sha = digest(self._small()); self._cursor = 0; self._read_bytes = 0; self._delivered = 0
            self._chain = digest({'plan': self._plan_sha, 'cache': self._metadata['cache_sha256']}); self._pending = None
            self._progress_sha = digest(self._progress()); self._status = 'open'
        except BaseException:
            self.abort(); raise

    def _scan(self, path):
        size = Path(path).stat().st_size
        if self._scan_bytes+size > self._limits.max_full_scan_bytes: raise RowCacheHeld('owned full source/cache verification scan cap exhausted')
        self._scan_bytes += size; return _sha(path)

    def _full_validate(self):
        CacheLimits.checked(self._limits)
        source_size = Path(self._plan.index.path).stat().st_size
        if (source_size != self._plan.index.compressed_bytes or source_size > self._limits.max_compressed_bytes
                or self._scan_bytes+source_size > self._limits.max_full_scan_bytes):
            raise RowCacheHeld('full planner/source scan reservation exhausted or source size changed')
        self._scan_bytes += source_size
        _PLAN_VERIFY(self._plan)  # Includes exact full index and source hashing once.
        if self._plan.plan_sha256 != self._plan_sha: raise RowCacheHeld('owned plan identity changed')
        if self._scan(self._directory/'CACHE.json') != self._metadata_file_sha:
            raise RowCacheHeld('complete cache marker bytes changed')
        for name, entry in self._metadata['files'].items():
            path = self._directory/name
            cap = self._limits.max_index_bytes if name.endswith('.sqlite') else self._limits.max_expanded_bytes
            if path.stat().st_size != entry['bytes'] or entry['bytes'] > cap or self._scan(path) != entry['sha256']:
                raise RowCacheHeld('complete cache file hash/size differs')
        if self._plan.index.manifest_sha256 != self._metadata['source_manifest_sha256']:
            raise RowCacheHeld('original source manifest changed')
        if self._code != _code(): raise RowCacheHeld('source code changed during lease')
        self._full_checks += 1

    def _entry(self, entry, record):
        if (type(entry) is not tuple or len(entry) != 10 or entry[0] != record[0]
                or type(entry[1]) is not int or entry[1] < 0 or type(entry[2]) is not int or not 0 < entry[2] <= self._limits.max_row_bytes
                or type(entry[3]) is not str or len(entry[3]) != 64 or any(c not in '0123456789abcdef' for c in entry[3])
                or entry[1]+entry[2] > self._metadata['expanded_bytes']
                or (entry[4], entry[5], entry[6], entry[7], entry[8], entry[9]) != (record[3], record[1], record[2], record[4], record[5], int(record[6]))):
            raise RowCacheHeld('offset entry does not match privately owned exact original record')

    def _small(self):
        return {'metadata': self._metadata, 'metadata_file_sha256': self._metadata_file_sha,
            'limits': asdict(self._limits), 'stats': self._stats,
            'plan_sha': self._plan_sha, 'physical': self._physical, 'record_bytes': self._record_bytes,
            'batches': self._batches, 'containers': self._containers, 'directory': str(self._directory)}

    def _progress(self):
        return {'cursor': self._cursor, 'bytes': self._read_bytes, 'delivered': self._delivered,
            'chain': self._chain, 'pending': None if self._pending is None else id(self._pending),
            'scan_bytes': self._scan_bytes, 'full_checks': self._full_checks}

    def _verify(self):
        CacheLimits.checked(self._limits)
        if (type(self) is not CacheLease or self._status != 'open' or _functions() != _FUNCTIONS
                or self._code != _code() or _stats(self._paths) != self._stats
                or self._containers != (id(self._records), id(self._order), id(self._metadata), id(self._plan), id(self._limits),
                    id(self._paths), id(self._connection), id(self._stream))
                or digest(self._small()) != self._small_sha or digest(self._progress()) != self._progress_sha):
            raise RowCacheHeld('immutable cache lease source/stat/function/container/progress binding changed')

    def next_batch(self):
        try:
            CacheLease._verify(self)
            if self._pending is not None: raise RowCacheHeld('previous whole batch must be read back; no silent dropping')
            if self._cursor == self._batches: return None
            start = self._cursor*self._physical; indices = self._order[start:start+self._physical]; raws = []; pairs = []; flags = []
            for index in indices:
                record = self._records[index]; entry = self._connection.execute('SELECT * FROM rows WHERE line=?', (record[0],)).fetchone()
                self._entry(entry, record); self._stream.seek(entry[1]); raw = self._stream.read(entry[2])
                if len(raw) != entry[2] or hashlib.sha256(raw).hexdigest() != entry[3]: raise RowCacheHeld('requested exact row bytes corrupted')
                _row(raw, record); raws.append(raw); pairs.append(record[1]); flags.append(record[6])
            amount = sum(map(len, raws))
            if len(raws) > self._limits.max_batch_records or amount > self._limits.max_batch_bytes or self._read_bytes+amount > self._limits.max_total_read_bytes:
                raise RowCacheHeld('complete requested row batch exceeds reservation; no truncation')
            CacheLease._verify(self)
            receipt = {'version': VERSION, 'plan_sha256': self._plan_sha, 'cache_sha256': self._metadata['cache_sha256'],
                'ordinal': self._cursor, 'pair_ids': pairs, 'source_admission_flags': flags,
                'raw_sha256': [hashlib.sha256(raw).hexdigest() for raw in raws], 'bytes_read': amount,
                'full_validation_passes_so_far': self._full_checks, 'training_admitted': False, 'lease_finalized': False}
            result = CachedRows(tuple(raws), receipt, self, _construct=_TOKEN)
            self._cursor += 1; self._read_bytes += amount; self._pending = result; self._progress_sha = digest(self._progress())
            return result
        except BaseException:
            self.abort(); raise

    def _accept(self, result):
        CacheLease._verify(self)
        if type(result) is not CachedRows or result is not self._pending: raise RowCacheHeld('exact next owned whole-row readback required')
        self._delivered += len(result._raws); self._chain = digest({'previous': self._chain, 'batch': result._sha})
        self._pending = None; self._progress_sha = digest(self._progress())

    def finish(self):
        try:
            CacheLease._verify(self)
            if self._pending is not None or self._cursor != self._batches or self._delivered != len(self._records):
                raise RowCacheHeld('all planned whole originals must be delivered before complete-pass publication')
            self._full_validate(); self._progress_sha = digest(self._progress()); CacheLease._verify(self)
            receipt = {'version': VERSION, 'cache_sha256': self._metadata['cache_sha256'], 'plan_sha256': self._plan_sha,
                'complete_first_pass': True, 'records': self._delivered, 'batches': self._cursor, 'bytes_read': self._read_bytes,
                'full_validation_passes': self._full_checks, 'owned_full_scan_bytes': self._scan_bytes, 'readback_chain_sha256': self._chain,
                'padding_records': 0, 'dropped_records': 0, 'training_admitted': False, 'training_started': False}
            self.abort(); self._status = 'complete'; return {**receipt, 'receipt_sha256': digest(receipt)}
        except BaseException:
            self.abort(); raise

    def abort(self):
        if self._connection is not None: self._connection.close(); self._connection = None
        if self._stream is not None: self._stream.close(); self._stream = None
        self._status = 'closed'


class CachedRows:
    def __init__(self, raws, receipt, lease, *, _construct=None):
        if _construct is not _TOKEN: raise RowCacheHeld('read exact source rows through the owning lease')
        self._raws=raws; self._receipt=receipt; self._lease=lease; self._used=False
        self._consume_lock=threading.Lock(); self._lock_id=id(self._consume_lock)
        self._state='available'; self._state_sha=digest({'state':self._state,'used':False})
        self._sha=digest(CachedRows._body(self))

    def _body(self):
        return {'receipt':self._receipt,'rows':[hashlib.sha256(raw).hexdigest() for raw in self._raws],'lock_id':self._lock_id}

    def _reserve(self):
        if (type(self) is not CachedRows or _functions()!=_FUNCTIONS
                or type(self._consume_lock) is not LockType or id(self._consume_lock)!=self._lock_id):
            raise RowCacheHeld('exact result/consumer lock/function identity required')
        with self._consume_lock:
            if (type(self._used) is not bool or self._state!='available' or self._used
                    or self._state_sha!=digest({'state':self._state,'used':self._used})):
                raise RowCacheHeld('single-use unchanged available result required')
            # Reserve before any hash/JSON work. Competing callers cannot publish.
            self._used=True; self._state='reserved'; self._state_sha=digest({'state':self._state,'used':True})

    def pack_source(self):
        return _pack_source(self)

    def readback(self):
        CachedRows._reserve(self)
        try:
            if type(self._raws) is not tuple or digest(CachedRows._body(self))!=self._sha:
                raise RowCacheHeld('unchanged exact rows/receipt required')
            CacheLease._verify(self._lease); rows=tuple(json.loads(raw) for raw in self._raws)
            if digest(CachedRows._body(self))!=self._sha: raise RowCacheHeld('result changed during reserved readback')
            CacheLease._accept(self._lease,self)
            if digest(CachedRows._body(self))!=self._sha: raise RowCacheHeld('result changed before publication')
            with self._consume_lock:
                self._state='consumed'; self._state_sha=digest({'state':self._state,'used':True})
            return rows,json.loads(canonical(self._receipt))
        except BaseException:
            with self._consume_lock:
                self._state='held'; self._state_sha=digest({'state':self._state,'used':True})
            if type(self._lease) is CacheLease: self._lease._status='held'
            raise


class CacheBatchSource:
    """One owning source claim; full metadata-pass completion remains separate."""
    def __init__(self,raws,records,receipt,lease,*,_construct=None):
        if _construct is not _TOKEN: raise RowCacheHeld('exact cache factory required')
        self._raws=raws; self._records=records; self._receipt=json.loads(canonical(receipt))
        self._lease=lease; self._lease_id=id(lease); self._claimed=False
        self._claim_lock=threading.Lock(); self._lock_id=id(self._claim_lock)
        self._state='available'; self._claim_sha=digest({'state':self._state,'claimed':False})
        self._sha=digest(CacheBatchSource._body(self))

    def _body(self):
        return {'raw_sha256':[hashlib.sha256(raw).hexdigest() for raw in self._raws],
            'records':[asdict(record) for record in self._records],'receipt':self._receipt,
            'lease_id':self._lease_id,'lock_id':self._lock_id}

    def verify(self):
        if (type(self) is not CacheBatchSource or type(self._lease) is not CacheLease
                or id(self._lease)!=self._lease_id or _functions()!=_FUNCTIONS
                or type(self._claim_lock) is not LockType or id(self._claim_lock)!=self._lock_id
                or any(getattr(getattr(self,name,None),'__self__',None) is not self
                    or getattr(getattr(self,name,None),'__func__',None) is not function for name,function in _SOURCE_METHODS)
                or type(self._raws) is not tuple or any(type(raw) is not bytes for raw in self._raws)
                or type(self._records) is not tuple or any(type(record) is not planner.Record for record in self._records)):
            raise RowCacheHeld('exact closed source/receiver/lock/whole records required')
        with self._claim_lock:
            if (type(self._claimed) is not bool or self._state not in ('available','reserved','claimed')
                    or self._claimed is not (self._state!='available')
                    or self._claim_sha!=digest({'state':self._state,'claimed':self._claimed})):
                raise RowCacheHeld('source claim state changed or held')
        if digest(CacheBatchSource._body(self))!=self._sha: raise RowCacheHeld('source rows/records/receipt changed')
        CacheLease._verify(self._lease)
        receipt=self._receipt; ordinal=receipt['ordinal']
        if type(ordinal) is not int or not 0<=ordinal<self._lease._cursor:
            raise RowCacheHeld('source ordinal has not been delivered by this lease')
        begin=ordinal*self._lease._physical
        expected=tuple(self._lease._records[index] for index in self._lease._order[begin:begin+self._lease._physical])
        if (not expected or len(self._raws)!=len(expected) or tuple(_record(r) for r in self._records)!=expected
                or self._lease._delivered<begin+len(expected)
                or receipt['plan_sha256']!=self._lease._plan_sha
                or receipt['cache_sha256']!=self._lease._metadata['cache_sha256']
                or receipt['source_manifest_sha256']!=self._lease._metadata['source_manifest_sha256']
                or receipt['pair_ids']!=[r[1] for r in expected]
                or receipt['source_admission_flags']!=[r[6] for r in expected]
                or receipt['raw_sha256']!=[hashlib.sha256(raw).hexdigest() for raw in self._raws]
                or receipt['bytes_read']!=sum(map(len,self._raws))
                or receipt['training_admitted'] is not False or receipt['lease_finalized'] is not False):
            raise RowCacheHeld('exact lease-owned ordinal/count/order/row/source/admission differs')
        for raw,record in zip(self._raws,expected):_row(raw,record)
        return True

    def claim(self):
        CacheBatchSource.verify(self)
        with self._claim_lock:
            if self._state!='available': raise RowCacheHeld('one owning packer reservation per source capability')
            self._claimed=True; self._state='reserved'; self._claim_sha=digest({'state':self._state,'claimed':True})
        try:
            rows=tuple(_row(raw,_record(record)) for raw,record in zip(self._raws,self._records))
            CacheBatchSource.verify(self)
            with self._claim_lock:
                self._state='claimed'; self._claim_sha=digest({'state':self._state,'claimed':True})
            return rows,self._records,json.loads(canonical(self._receipt))
        except BaseException:
            with self._claim_lock:
                self._state='held'; self._claim_sha=digest({'state':self._state,'claimed':True})
            raise


_SOURCE_METHODS = tuple((name, getattr(CacheBatchSource, name)) for name in ('_body', 'verify', 'claim'))


def _pack_source(result):
    if type(result) is not CachedRows or _functions() != _FUNCTIONS:
        raise RowCacheHeld('exact closed cached result factory required')
    lease = result._lease; CacheLease._verify(lease)
    ordinal = result._receipt['ordinal']; start = ordinal*lease._physical
    records = tuple(planner.Record(*lease._records[index]) for index in lease._order[start:start+lease._physical])
    raws = result._raws
    _, receipt = CachedRows.readback(result)  # Exact pending one-shot delivery; no bypass token.
    receipt.update(source_manifest_sha256=lease._metadata['source_manifest_sha256'],
        compressed_manifest_bytes=lease._plan.index.compressed_bytes,
        cache_source_kind='approved_row_cache', source_batch_sha256=result._sha)
    source = CacheBatchSource(raws, records, receipt, lease, _construct=_TOKEN)
    CacheBatchSource.verify(source)
    return source


def _functions():
    return (CacheLease, CacheLease.__init__, CacheLease.__new__, CachedRows, CachedRows.__init__, CachedRows.__new__, CachedRows._body, CachedRows._reserve, CacheBatchSource, CacheBatchSource.__init__, CacheBatchSource.__new__, threading.Lock, LockType, _SOURCE_METHODS, _INDEX_VERIFY, _PLAN_VERIFY, planner.ManifestIndex.verify, planner.BatchPlan.verify,
        CacheLease._verify, CacheLease._full_validate, CacheLease._entry, CacheLease._accept,
        CacheLease.next_batch, CacheLease.finish, CachedRows.readback, CachedRows.pack_source, CacheBatchSource._body, CacheBatchSource.verify, CacheBatchSource.claim, _pack_source, _row, _record, _index_shape, _stats, _sha, _code,
        _build_row_cache, build_row_cache, _connect, CacheLimits.checked)


_FUNCTIONS = _functions()


def open_row_cache(directory, plan, *, limits):
    if _functions() != _FUNCTIONS: raise RowCacheHeld('closed cache method/function bindings changed')
    try: return CacheLease(directory, plan, limits, _construct=_TOKEN)
    except (OSError, ValueError, TypeError, sqlite3.Error) as error:
        if isinstance(error, RowCacheHeld): raise
        raise RowCacheHeld('complete cache/plan entry held') from error
