"""Local single-writer, lossless episode journal; core §§13.3,16.

SQLite FULL synchronous commits precede side effects. Hashes detect corruption,
not a malicious writer with access to the journal and all caller checkpoints.
"""
import copy
import fcntl
import json
import os
from pathlib import Path
import sqlite3

import numpy as np
from action_units_v2 import canonical, digest
from algorithmic_tools_20261022.resolution_v2.context import pixel_sha256
from .episode import ReplacementEpisode, EpisodePending, _sha

SCHEMA = 'durable-original-source-episode/1'


def _image_record(image):
    image = np.ascontiguousarray(image, dtype='<f4')
    if image.ndim != 3 or image.shape[2] != 3 or not np.isfinite(image).all():
        raise EpisodePending('journal requires finite HxWx3 float32 pixels')
    shape = list(image.shape)
    sha = pixel_sha256(image)
    key = digest({'shape': shape, 'pixel_sha256': sha})
    return key, shape, sha, image.tobytes()


class Journal:
    def __init__(self, path, *, create):
        self.path = Path(path).absolute()
        self._closed = False
        self._db = None
        self._lock = None
        flags = os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0)
        try:
            self._lock = os.open(str(self.path)+'.lock', flags, 0o600)
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.path.is_symlink():
                raise EpisodePending('journal symlinks are refused')
            if create:
                fd = os.open(self.path, flags | os.O_EXCL, 0o600)
                os.close(fd)
            elif not self.path.is_file():
                raise EpisodePending('existing journal required; resume never creates one')
            # DurableReplacementEpisode serializes every public operation with
            # its RLock; server request threads may share that owning writer.
            self._db = sqlite3.connect(self.path, timeout=0, isolation_level=None, check_same_thread=False)
            self._db.execute('PRAGMA synchronous=FULL')
            self._db.execute('PRAGMA journal_mode=DELETE')
            if create:
                self._db.executescript('''
                    CREATE TABLE events(seq INTEGER PRIMARY KEY, kind TEXT NOT NULL,
                        data BLOB NOT NULL, previous TEXT, sha256 TEXT NOT NULL UNIQUE);
                    CREATE TABLE images(key TEXT PRIMARY KEY, shape TEXT NOT NULL,
                        sha256 TEXT NOT NULL, data BLOB NOT NULL);
                    CREATE TRIGGER no_event_update BEFORE UPDATE ON events BEGIN
                        SELECT RAISE(ABORT,'episode events are append-only'); END;
                    CREATE TRIGGER no_event_delete BEFORE DELETE ON events BEGIN
                        SELECT RAISE(ABORT,'episode events are append-only'); END;
                    CREATE TRIGGER no_image_update BEFORE UPDATE ON images BEGIN
                        SELECT RAISE(ABORT,'episode images are immutable'); END;
                    CREATE TRIGGER no_image_delete BEFORE DELETE ON images BEGIN
                        SELECT RAISE(ABORT,'episode images are immutable'); END;
                ''')
                # Persist initial directory entry as well as SQLite's own commits.
                directory = os.open(self.path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            if self._db.execute('PRAGMA quick_check').fetchone() != ('ok',):
                raise EpisodePending('journal SQLite integrity check failed')
            last = self._db.execute('SELECT sha256 FROM events ORDER BY seq DESC LIMIT 1').fetchone()
            self.head = None if last is None else last[0]
        except Exception:
            self.close()
            raise

    def _open(self):
        if self._closed:
            raise EpisodePending('journal writer is closed')

    def append(self, kind, data, images=None):
        self._open()
        raw = canonical(data)
        db = self._db
        db.execute('BEGIN IMMEDIATE')
        try:
            last = db.execute('SELECT seq,sha256 FROM events ORDER BY seq DESC LIMIT 1').fetchone()
            previous = None if last is None else last[1]
            if previous != self.head:
                raise EpisodePending('journal changed outside its owning writer')
            seq = 1 if last is None else last[0]+1
            event_sha = digest({'seq': seq, 'kind': kind, 'data_sha256': digest(data), 'previous': previous})
            for image in (images or {}).values():
                key, shape, sha, pixels = _image_record(image)
                old = db.execute('SELECT shape,sha256,data FROM images WHERE key=?', (key,)).fetchone()
                value = (json.dumps(shape), sha, pixels)
                if old is not None and old != value:
                    raise EpisodePending('immutable journal image differs')
                if old is None:
                    db.execute('INSERT INTO images VALUES (?,?,?,?)', (key, *value))
            db.execute('INSERT INTO events VALUES (?,?,?,?,?)', (seq, kind, raw, previous, event_sha))
            db.execute('COMMIT')
            self.head = event_sha
            return event_sha
        except BaseException:
            if db.in_transaction:
                db.execute('ROLLBACK')
            raise

    @staticmethod
    def image_keys(images):
        return {key: _image_record(image)[0] for key, image in images.items()}

    def read(self, *, expected_head):
        try:
            return self._read(expected_head=expected_head)
        except EpisodePending:
            raise
        except Exception as error:
            raise EpisodePending('journal structure/storage verification failed: '+type(error).__name__) from error

    def _read(self, *, expected_head):
        """Verify whole event chain and exact pixels; never execute/replay edits."""
        self._open()
        if not _sha(expected_head):
            raise EpisodePending('caller checkpoint head is required for rollback detection')
        rows = self._db.execute('SELECT seq,kind,data,previous,sha256 FROM events ORDER BY seq').fetchall()
        previous = None
        events = []
        for number, (seq, kind, raw, prior, sha) in enumerate(rows, 1):
            data = json.loads(raw)
            if (seq != number or prior != previous or raw != canonical(data)
                    or sha != digest({'seq': seq, 'kind': kind, 'data_sha256': digest(data), 'previous': prior})):
                raise EpisodePending('journal event chain differs')
            events.append((kind, data, sha))
            previous = sha
        if previous != self.head or expected_head not in {item[2] for item in events}:
            raise EpisodePending('journal rolled back or changed outside its owner')
        if not events or events[0][0] != 'origin' or events[0][1].get('schema') != SCHEMA:
            raise EpisodePending('complete original episode checkpoint required')
        state = copy.deepcopy(events[0][1]['snapshot'])
        image_keys = dict(events[0][1]['images'])
        if state['attempts_used'] != 0 or state['attempts'] or state['status'] != 'ready':
            raise EpisodePending('origin checkpoint is not fresh')
        pending = None
        reservations = {}
        completed = {}
        for kind, data, sha in events[1:]:
            if state['status'] in ('closed', 'infrastructure_hold'):
                raise EpisodePending('journal continued after a terminal/held state')
            if kind == 'reserved':
                ticket = data['ticket']
                if (pending is not None or state['attempts_used'] >= 2
                        or set(ticket) != {'episode_id', 'ordinal', 'nonce', 'repair_trigger', 'export', 'reservation_id'}
                        or type(ticket['ordinal']) is not int or type(ticket['export']) is not bool
                        or ticket['ordinal'] != state['attempts_used']+1
                        or ticket['episode_id'] != state['episode_id']
                        or not _sha(ticket['reservation_id'])
                        or ticket['reservation_id'] != digest({k: v for k, v in ticket.items() if k != 'reservation_id'})
                        or ticket['reservation_id'] in reservations):
                    raise EpisodePending('invalid or duplicated attempt reservation')
                pending = copy.deepcopy(ticket)
                reservations[ticket['reservation_id']] = copy.deepcopy(ticket)
            elif kind == 'attempt_completed':
                updated = data['snapshot']
                if (pending is None or data['reservation_id'] != pending['reservation_id']
                        or updated['binding'] != state['binding'] or updated['episode_id'] != state['episode_id']
                        or updated['attempts_used'] != pending['ordinal']
                        or len(updated['attempts']) != pending['ordinal']
                        or updated['attempts'][:-1] != state['attempts']):
                    raise EpisodePending('completed attempt differs from its reservation/history')
                row = updated['attempts'][-1]
                expected_status = {'valid': 'initial_complete' if pending['ordinal'] == 1 else 'awaiting_comparison',
                    'invalid': 'invalid_initial' if pending['ordinal'] == 1 else 'repair_invalid',
                    'infrastructure_pending': 'infrastructure_hold'}.get(row['status'])
                if updated['status'] != expected_status or row['ordinal'] != pending['ordinal']:
                    raise EpisodePending('invalid completed attempt state')
                if 'scored_failure' in row:
                    try:
                        ReplacementEpisode._validate_scored_failure(row['scored_failure'],state['binding'],
                            state['episode_id'],pending['ordinal'])
                    except (ValueError,TypeError,KeyError) as error:
                        raise EpisodePending('stored scored policy failure differs') from error
                    if (row['status']!='invalid' or row.get('arguments_sha256') is not None
                            or row['scored_failure']['reservation_id']!=pending['reservation_id']
                            or row.get('scored_failure_receipt_sha256')!=row['scored_failure']['receipt_sha256']):
                        raise EpisodePending('scored failure completion is not its charged reservation')
                selected = row['attempt_id'] if row['status'] == 'valid' and row['ordinal'] == 1 else state['selected']
                current = row['attempt_id'] if row['status'] == 'valid' else state['current']
                if updated['selected'] != selected or updated['current'] != current:
                    raise EpisodePending('attempt completion silently changed incumbent/current')
                completed[pending['reservation_id']] = copy.deepcopy(row)
                state = copy.deepcopy(updated)
                image_keys = dict(data['images'])
                pending = None
            elif kind == 'decision':
                updated = data['snapshot']
                if (pending is not None or updated['status'] != 'closed'
                        or updated['binding'] != state['binding'] or updated['episode_id'] != state['episode_id']
                        or updated['attempts'] != state['attempts'] or updated['attempts_used'] != state['attempts_used']
                        or updated['current'] != state['current']):
                    raise EpisodePending('selection decision changed attempt history')
                valid = {state['selected']}
                if len(state['attempts']) == 2 and state['attempts'][1]['status'] == 'valid':
                    valid.add(state['attempts'][1]['attempt_id'])
                if updated['selected'] not in valid:
                    raise EpisodePending('selection refers to an unexecuted candidate')
                state = copy.deepcopy(updated)
            elif kind == 'hold':
                if pending is not None:
                    raise EpisodePending('hold cannot erase a pending reservation')
                state['status'] = 'infrastructure_hold'
                state['hold_reason'] = data['reason']
            else:
                raise EpisodePending('unregistered journal event')
        if pending is not None:
            # An interrupted generation/render consumes its reserved slot. No
            # candidate result is invented and the last incumbent is retained.
            state['attempts_used'] = pending['ordinal']
            state['status'] = 'infrastructure_hold'
            state['hold_reason'] = 'unfinished durable reservation; no automatic generation/render retry'
            state['pending_reservation'] = copy.deepcopy(pending)
        images = {}
        for key, shape_json, sha, raw in self._db.execute('SELECT key,shape,sha256,data FROM images'):
            shape = json.loads(shape_json)
            if (len(shape) != 3 or any(type(v) is not int or v < 1 for v in shape)
                    or shape[2] != 3 or len(raw) != int(np.prod(shape, dtype=object))*4):
                raise EpisodePending('journal image shape/bytes differ')
            image = np.frombuffer(raw, dtype='<f4').reshape(shape).copy()
            if not np.isfinite(image).all() or pixel_sha256(image) != sha or key != digest({'shape': shape, 'pixel_sha256': sha}):
                raise EpisodePending('journal lossless image hash differs')
            image.setflags(write=False)
            images[key] = image
        if set(image_keys.values()) != set(images):
            raise EpisodePending('journal image manifest differs')
        decoded = {name: images[key] for name, key in image_keys.items()}
        expected_images = {'original'} | {a['attempt_id'] for a in state['attempts'] if a['status'] == 'valid'}
        if set(decoded) != expected_images or pixel_sha256(decoded['original']) != state['binding']['source_sha256']:
            raise EpisodePending('original/candidate image binding differs')
        for row in state['attempts']:
            if row['status'] == 'valid':
                image = decoded[row['attempt_id']]
                if (list(image.shape) != row['output_shape'] or pixel_sha256(image) != row['output_sha256']
                        or digest(row['calls']) != row['program_sha256']
                        or row['receipt']['runtime'].get('model_calls') != row['calls']
                        or row['receipt']['runtime'].get('output_sha256') != row['output_sha256']
                        or row['receipt']['runtime'].get('program_sha256') != row['program_sha256']
                        or row['receipt']['tool_contract_sha256'] != state['binding']['tool_contract_sha256']):
                    raise EpisodePending('stored candidate applied-state/output receipt differs')
        if state['episode_id'] != digest(state['binding']):
            raise EpisodePending('episode identity differs from its bound origin')
        return {'snapshot': state, 'images': decoded, 'pending': pending,
                'reservations': reservations, 'completed': completed, 'head': self.head}

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._db is not None:
            self._db.close()
        if self._lock is not None:
            os.close(self._lock)  # Kernel releases flock, including on process death.
