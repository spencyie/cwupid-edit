"""Reserve before generation; recover completed state without rerendering.

Core §§13.3,16 and adopted 1+1 contract: interrupted work holds its attempt;
there is no automatic generation/render retry, budget reset or inferred score.
"""
import copy
import hashlib
from pathlib import Path
import threading
import types
import uuid

import numpy as np
from action_units_v2 import digest
from policy_tools_v4 import payload
from .episode import ReplacementEpisode, EpisodeClosed, EpisodePending, _sha
from .journal import Journal, SCHEMA


class DurableReplacementEpisode:
    def __init__(self, episode, journal, view):
        self._episode = episode
        self._journal = journal
        self._view = view
        self._live_reservation = None
        self._faulted = False
        self._lock = threading.RLock()
        _NATIVE_REGISTER(self)  # Eligibility only; raw legacy constructors stay usable.

    @classmethod
    def create(cls, path, session, *, policy_identity_sha256, **binding):
        """Exclusively create a new journal; existing files are never reset."""
        if not _sha(policy_identity_sha256):
            raise ValueError('frozen generating-policy identity required')
        journal = Journal(path, create=True)
        try:
            episode = ReplacementEpisode(session, **binding)
            episode._binding['policy_identity_sha256'] = policy_identity_sha256
            episode.episode_id = digest(episode._binding)
            images = {'original': episode.image('original')}
            journal.append('origin', {'schema': SCHEMA, 'snapshot': episode.snapshot(),
                'images': Journal.image_keys(images)}, images)
            return cls(episode, journal, journal.read(expected_head=journal.head))
        except BaseException:
            journal.close()
            raise

    @classmethod
    def resume(cls, path, session, *, checkpoint, policy_identity_sha256, **binding):
        """Require caller's last acknowledged checkpoint plus fresh source admission.

        The caller retains checkpoint receipts independently. A journal older
        than an acknowledged head is refused; a newer interrupted reservation
        is charged and held. Completed results are never automatically replayed.
        """
        if not _sha(policy_identity_sha256):
            raise ValueError('frozen generating-policy identity required')
        if (not isinstance(checkpoint, dict) or checkpoint.get('schema') != 'durable-episode-checkpoint/1'
                or not _sha(checkpoint.get('head_sha256'))):
            raise EpisodePending('explicit acknowledged caller checkpoint required')
        journal = Journal(path, create=False)
        try:
            view = journal.read(expected_head=checkpoint['head_sha256'])
            state = view['snapshot']
            if (checkpoint.get('episode_id') != state['episode_id']
                    or type(checkpoint.get('attempts_used')) is not int
                    or not 0 <= checkpoint['attempts_used'] <= state['attempts_used'] <= 2):
                raise EpisodePending('caller checkpoint/attempt budget differs')
            episode = ReplacementEpisode(session, **binding)
            episode._binding['policy_identity_sha256'] = policy_identity_sha256
            actual = {k: v for k, v in episode._binding.items() if k != 'episode_nonce'}
            expected = {k: v for k, v in state['binding'].items() if k != 'episode_nonce'}
            if actual != expected or not np.array_equal(episode.image('original'), view['images']['original']):
                raise EpisodePending('current request/source/admission/code/evidence binding differs')
            for row in state['attempts']:
                if row['status'] == 'valid':
                    calls = episode._seed._calls(payload(row['calls']))
                    if episode._seed._context.renderer.normalize(calls) != row['calls']:
                        raise EpisodePending('stored applied program differs from current exact runtime')
            episode._binding = copy.deepcopy(state['binding'])
            episode.episode_id = state['episode_id']
            episode._attempts = copy.deepcopy(state['attempts'])
            episode._selected = state['selected']
            episode._current = state['current']
            episode._status = state['status']
            episode._decision = copy.deepcopy(state['decision'])
            episode._images = {k: v for k, v in view['images'].items() if k != 'original'}
            # Do not manufacture a past ToolsSession by assigning saved calls.
            # Old receipts/images remain available; future repair uses origin.
            episode._executions = {}
            episode._snapshots = {}
            return cls(episode, journal, view)
        except BaseException:
            journal.close()
            raise

    def _read(self):
        self._view = self._journal.read(expected_head=self._journal.head)
        return self._view

    def _active(self):
        if self._faulted:
            raise EpisodePending('journal acknowledgement failed; close and explicitly resume')
        view = self._read()
        if view['pending'] is not None:
            raise EpisodePending('reserved generation/render is unfinished; no extra attempt allowed')
        if view['snapshot']['status'] in ('closed', 'infrastructure_hold'):
            raise EpisodeClosed(view['snapshot']['status'])
        try:
            self._episode._check()
        except EpisodePending as error:
            self._journal.append('hold', {'reason': str(error)[:500]})
            self._read()
            raise
        return view

    def checkpoint(self):
        with self._lock:
            state = self._read()['snapshot']
            return {'schema': 'durable-episode-checkpoint/1', 'episode_id': state['episode_id'],
                    'head_sha256': self._journal.head, 'attempts_used': state['attempts_used']}

    def reserve_attempt(self, *, repair_trigger=None, export=False):
        """Commit a budget slot BEFORE calling the policy generator.

        Return this exact ticket to execute_reserved(), once generation ends.
        Validation here precedes generation, so a bad controller binding never
        receives a ticket or permission to generate a candidate.
        """
        with self._lock:
            view = self._active()
            state = view['snapshot']
            if state['attempts_used'] >= 2:
                raise EpisodeClosed('two policy attempts exhausted')
            if type(export) is not bool:
                raise ValueError('export must be boolean')
            if state['attempts']:
                if export != state['attempts'][0]['export']:
                    raise ValueError('episode output mode must remain fixed')
                self._episode._trigger(repair_trigger)
            elif repair_trigger is not None:
                raise ValueError('initial attempt cannot have a repair trigger')
            ticket = {'episode_id': state['episode_id'], 'ordinal': state['attempts_used']+1,
                'nonce': str(uuid.uuid4()), 'repair_trigger': copy.deepcopy(repair_trigger), 'export': export}
            ticket['reservation_id'] = digest(ticket)
            try:
                self._journal.append('reserved', {'ticket': ticket})
            except Exception as error:
                self._faulted = True
                raise EpisodePending('attempt reservation was not acknowledged') from error
            self._live_reservation = ticket['reservation_id']
            return {**copy.deepcopy(ticket), 'checkpoint': self.checkpoint()}

    def _images(self):
        return {'original': self._episode.image('original'), **self._episode._images}

    def _completed(self, reservation_id):
        images = self._images()
        self._journal.append('attempt_completed', {'reservation_id': reservation_id,
            'snapshot': self._episode.snapshot(), 'images': Journal.image_keys(images)}, images)
        self._live_reservation = None
        self._read()

    def generate_and_execute(self, generate_once, *, policy_identity_sha256, repair_trigger=None, export=False):
        """Single caller-qualified generation after durable budget reservation.

        This invokes no model by itself. The caller's adapter owns actual
        processor/adapter selection, fresh model KV state and one generation.
        An exception leaves its reservation charged and held, without retries.
        """
        with self._lock:
            if not callable(generate_once):
                raise ValueError('qualified single-generation callback required')
            if policy_identity_sha256 != self._read()['snapshot']['binding']['policy_identity_sha256']:
                raise ValueError('generating-policy identity differs from frozen episode')
            ticket = self.reserve_attempt(repair_trigger=repair_trigger, export=export)
            try:
                arguments = generate_once(copy.deepcopy(ticket))
            except BaseException:
                self._faulted = True
                raise
            return self.execute_reserved(ticket, arguments)

    def execute_reserved(self, ticket, arguments):
        """Render once; duplicate acknowledged delivery returns the saved receipt.

        A restarted unfinished ticket is held, never executed automatically.
        The generator must not be called again to recreate a lost candidate.
        """
        with self._lock:
            if self._faulted:
                raise EpisodePending('journal acknowledgement failed; explicit resume required')
            view = self._read()
            if not isinstance(ticket, dict):
                raise ValueError('exact durable reservation ticket required')
            reservation_id = ticket.get('reservation_id')
            stored = view['reservations'].get(reservation_id)
            core = {k: v for k, v in ticket.items() if k != 'checkpoint'}
            if stored is None or core != stored:
                raise ValueError('reservation ticket differs from its durable binding')
            completed = view['completed'].get(reservation_id)
            if completed is not None:
                try:
                    args_sha = digest(arguments)
                except (TypeError, ValueError):
                    args_sha = None
                if args_sha is None or args_sha != completed['arguments_sha256']:
                    raise ValueError('duplicate ticket has different/unverifiable policy arguments')
                return {**copy.deepcopy(completed), 'checkpoint': self.checkpoint(), 'delivery': 'saved_receipt'}
            if (view['pending'] != stored or self._live_reservation != reservation_id
                    or view['snapshot'].get('status') != 'infrastructure_hold'):
                raise EpisodePending('unfinished prior-process reservation cannot regenerate or render')
            try:
                result = self._episode.submit(arguments, repair_trigger=stored['repair_trigger'], export=stored['export'])
            except Exception:
                if len(self._episode._attempts) == stored['ordinal']:
                    try:
                        self._completed(reservation_id)
                    except Exception as error:
                        self._faulted = True
                        raise EpisodePending('failed attempt completion was not acknowledged') from error
                else:
                    self._faulted = True  # Keep the durable reservation as the charged hold.
                raise
            except BaseException:
                self._faulted = True  # Process interruption leaves a durable charged reservation.
                raise
            try:
                self._completed(reservation_id)
            except Exception as error:
                self._faulted = True
                raise EpisodePending('render result was not durably acknowledged') from error
            return {**result, 'checkpoint': self.checkpoint(), 'delivery': 'executed_once'}

    def _scored_failure_proof(self, native_attempt):
        """Authenticate the original closed native getter before any callback."""
        _NATIVE_GUARDIAN()
        from policy_native_render_budget_v1 import budget as module
        import policy_native_render_budget_v1 as public
        path = Path(__file__).resolve().parents[1]/'policy_native_render_budget_v1/budget.py'
        if Path(module.__file__).resolve()!=path:
            raise EpisodePending('actual sibling native failure authority required')
        raw = path.read_bytes()
        if not 0<len(raw)<=2**20:raise EpisodePending('bounded native failure source required')
        compiled = compile(raw,str(path),'exec',dont_inherit=True)
        def codes(code,name):
            result=[]
            for value in code.co_consts:
                if type(value) is types.CodeType:
                    if value.co_name==name:result.append(value)
                    result.extend(codes(value,name))
            return result
        getter=module.__dict__.get('scored_failure_binding')
        guardian=module.__dict__.get('_module_verify')
        for function,name in ((getter,'scored_failure_binding'),(guardian,'_module_verify')):
            if (type(function) is not types.FunctionType or function.__globals__ is not module.__dict__
                    or function.__defaults__ is not None or function.__kwdefaults__ is not None
                    or function.__closure__ is not None or function.__code__.co_filename!=str(path)
                    or sum(function.__code__==code for code in codes(compiled,name))!=1):
                raise EpisodePending('source-defined native failure getter/guardian required')
        guardian()
        original = getter()
        if type(original) is not tuple or len(original)!=2:
            raise EpisodePending('closed native failure authority receipt required')
        kind,method = original
        if (module.NativeAttemptBudget is not kind or public.NativeAttemptBudget is not kind
                or type(native_attempt) is not kind or kind.__dict__.get('_failure_for_episode') is not method
                or type(method) is not types.FunctionType or method.__globals__ is not module.__dict__
                or method.__code__.co_filename!=str(path)
                or sum(method.__code__==code for code in codes(compiled,'_failure_for_episode'))!=1):
            raise EpisodePending('exact native attempt proof method/receiver required')
        return method(native_attempt,self)

    def record_scored_failure(self, ticket, native_attempt):
        """Acknowledge the actual sampled failure without invented tool calls.

        Native authority requires the exact scored actor and independent replay,
        a single-use owning busy lease, and this exact pre-generation ticket.
        Existing images are defensively copied by the normal journal path;
        no candidate image, model inference, RNG draw or render is introduced.
        """
        with self._lock:
            if self._faulted:
                raise EpisodePending('journal acknowledgement failed; explicit resume required')
            proof = self._scored_failure_proof(native_attempt)
            view = self._read()
            if type(ticket) is not dict:raise ValueError('exact durable reservation ticket required')
            key=ticket.get('reservation_id');stored=view['reservations'].get(key)
            if stored is None or {k:v for k,v in ticket.items() if k!='checkpoint'}!=stored:
                raise ValueError('failure ticket differs from its durable binding')
            if proof['reservation_id']!=key:
                raise ValueError('scored failure belongs to another reservation')
            completed=view['completed'].get(key)
            if completed is not None:
                return self.scored_failure_receipt(ticket,proof['receipt_sha256'])
            if (view['pending']!=stored or self._live_reservation!=key
                    or view['snapshot'].get('status')!='infrastructure_hold'):
                raise EpisodePending('unfinished prior-process failure cannot regenerate a sample')
            try:
                self._episode._record_scored_failure(proof,repair_trigger=stored['repair_trigger'],export=stored['export'])
                self._completed(key)
            except BaseException as error:
                self._faulted=True
                raise EpisodePending('scored policy failure was not durably acknowledged') from error
            row=self._read()['completed'][key]
            return {**copy.deepcopy(row),'checkpoint':self.checkpoint(),'delivery':'failure_recorded_once'}

    def scored_failure_receipt(self, ticket, expected_receipt_sha256):
        """Read an acknowledged failure after close/resume without a new sample."""
        with self._lock:
            view=self._read()
            if type(ticket) is not dict or not _sha(expected_receipt_sha256):
                raise ValueError('exact saved failure ticket/receipt hash required')
            key=ticket.get('reservation_id');stored=view['reservations'].get(key)
            if stored is None or {k:v for k,v in ticket.items() if k!='checkpoint'}!=stored:
                raise ValueError('saved failure ticket differs')
            row=view['completed'].get(key)
            if (type(row) is not dict or row.get('status')!='invalid'
                    or row.get('scored_failure_receipt_sha256')!=expected_receipt_sha256):
                raise EpisodePending('no matching acknowledged scored failure exists')
            return {**copy.deepcopy(row),'checkpoint':self.checkpoint(),'delivery':'saved_failure_receipt'}

    def _decision(self, method, value):
        self._active()
        result = method(value)
        try:
            self._journal.append('decision', {'snapshot': result})
        except Exception as error:
            self._faulted = True
            raise EpisodePending('selection decision was not durably acknowledged') from error
        return self.snapshot()

    def select_repair(self, evidence):
        with self._lock:
            return self._decision(self._episode.select_repair, evidence)

    def retain_incumbent(self, reason):
        with self._lock:
            return self._decision(self._episode.retain_incumbent, reason)

    def snapshot(self):
        with self._lock:
            view = self._read()
            state = copy.deepcopy(view['snapshot'])
            if view['pending'] is not None and self._live_reservation == view['pending']['reservation_id'] and not self._faulted:
                state['status'] = 'generation_reserved'
                state.pop('hold_reason', None)
            if self._faulted:
                state['status'] = 'infrastructure_hold'
                state['hold_reason'] = 'durable acknowledgement failed; explicit resume required'
            state['durability'] = {'head_sha256': self._journal.head, 'path': str(self._journal.path),
                'prior_process_execution_rehydrated': False}
            return state

    def image(self, which='selected'):
        with self._lock:
            if which not in ('original', 'current', 'selected'):
                raise ValueError('unknown image state')
            view = self._read()
            key = 'original' if which == 'original' else view['snapshot'][which]
            return view['images'][key].copy()

    def observation_packet(self, which='current'):
        """Atomically copy actual source, observed output and public applied state.

        No reference target, original SFT label or offline reward enters this
        packet. Input processors bind these copies to the same journal head.
        """
        with self._lock:
            if which not in ('current', 'selected'):
                raise ValueError('observation must be actual current or selected state')
            state = self.snapshot()
            view = self._read()
            key = state[which]
            row = next((a for a in state['attempts'] if a['attempt_id'] == key), None)
            return {'snapshot': state, 'original_rgb': view['images']['original'].copy(),
                'observation_rgb': view['images'][key].copy(), 'observation_attempt_id': key,
                'applied_calls': [] if row is None else copy.deepcopy(row['calls']),
                'program_sha256': digest([]) if row is None else row['program_sha256'],
                'output_sha256': state['binding']['source_sha256'] if row is None else row['output_sha256'],
                'mask_readback': {} if row is None else copy.deepcopy(row['receipt']['runtime']['masks'])}

    def execution(self, attempt_id):
        with self._lock:
            self._active()
            if attempt_id not in self._episode._executions:
                raise EpisodePending('prior-process result is receipt/pixels only; no fabricated ToolsSession replay')
            return self._episode.execution(attempt_id)

    def close(self):
        with self._lock:
            self._journal.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# Closed native-capacity consumer authority. Passive source metadata only;
# original episode semantics, journal state and execution body remain unchanged.
from hashlib import sha256 as _native_sha256
from pathlib import Path as _NativePath
import sys as _native_sys
import weakref as _native_weakref

def _authority_stamp(value):
    if isinstance(value,(classmethod,staticmethod)):
        return (id(value),value,_authority_stamp(value.__func__))
    if isinstance(value,property):
        return (id(value),value,tuple(None if f is None else _authority_stamp(f) for f in (value.fget,value.fset,value.fdel)))
    code=getattr(value,'__code__',None);defaults=getattr(value,'__defaults__',None);kw=getattr(value,'__kwdefaults__',None)
    return (id(value),value,id(code),code,id(defaults),defaults,id(kw),kw,
        None if kw is None else tuple((k,id(v),v) for k,v in kw.items()))

def native_binding():
    _NATIVE_GUARDIAN()
    return _NATIVE_ORIGINALS

def _make_native_binding():
    kind=DurableReplacementEpisode
    getter=native_binding
    names=tuple(name for name,value in kind.__dict__.items() if callable(value) or isinstance(value,(classmethod,staticmethod,property)))
    functions=tuple(kind.__dict__[name] for name in names)
    stamp=_authority_stamp;stamps=tuple(stamp(f) for f in functions)
    constructor=kind.__new__
    path=_NativePath(__file__).resolve();source_sha=_native_sha256(path.read_bytes()).hexdigest()
    episode_kind=ReplacementEpisode;journal_kind=Journal
    dependent=tuple((cls,tuple((name,value,stamp(value)) for name,value in cls.__dict__.items()
        if callable(value) or isinstance(value,(classmethod,staticmethod,property)))) for cls in (episode_kind,journal_kind))
    create_code=kind.__dict__['create'].__func__.__code__;resume_code=kind.__dict__['resume'].__func__.__code__
    init_code=kind.__init__.__code__;registry=_native_weakref.WeakKeyDictionary();lock=threading.RLock()
    instance_stamp=None
    def guardian():
        if (DurableReplacementEpisode is not kind or native_binding is not getter
                or kind.__new__ is not constructor or ReplacementEpisode is not episode_kind or Journal is not journal_kind
                or any(kind.__dict__.get(name) is not value or stamp(value)!=sealed for name,value,sealed in zip(names,functions,stamps))
                or any(cls.__dict__.get(name) is not value or stamp(value)!=sealed for cls,entries in dependent for name,value,sealed in entries)
                or stamp(verify_instance)!=instance_stamp
                or _native_sha256(path.read_bytes()).hexdigest()!=source_sha):
            raise EpisodePending('original durable native-authority class/function/source changed')
    def register(value):
        # No callback, token, class or boolean supplied by a caller. Enrollment
        # is possible only inside the exact original create/resume constructor.
        initializer=_native_sys._getframe(1);caller=_native_sys._getframe(2)
        if (initializer.f_code is not init_code or initializer.f_globals is not globals()
                or caller.f_code is not create_code and caller.f_code is not resume_code or caller.f_globals is not globals()
                or caller.f_locals.get('cls') is not kind):return
        guardian()
        if (type(value) is not kind or value._episode is not caller.f_locals.get('episode')
                or value._journal is not caller.f_locals.get('journal')
                or type(value._episode) is not episode_kind or type(value._journal) is not journal_kind):
            raise EpisodePending('actual original factory episode/journal receiver required')
        journal=value._journal;owned_path=journal.path;stat=owned_path.stat()
        receipt=(id(value),value._episode,journal,value._lock,journal._db,journal._lock,
            owned_path,(stat.st_dev,stat.st_ino))
        with lock:
            # Engineering metadata ceiling only. Legacy factory success is
            # preserved; overflow receives no native eligibility or hidden retry.
            if len(registry)>=4096:return
            registry[value]=receipt
    def verify_instance(value):
        guardian()
        if type(value) is not kind or set(value.__dict__)&set(names):
            raise EpisodePending('original factory-owned durable receiver required')
        with lock:receipt=registry.get(value)
        if receipt is None:raise EpisodePending('raw/unregistered durable constructor is not native authority')
        (value_id,owned_episode,owned_journal,owned_lock,owned_db,fd,owned_path,file_id)=receipt
        if (id(value)!=value_id or value._episode is not owned_episode or value._journal is not owned_journal
                or value._lock is not owned_lock or type(value._episode) is not episode_kind
                or type(value._journal) is not journal_kind or value._journal._db is not owned_db
                or value._journal._lock!=fd or value._journal.path is not owned_path):
            raise EpisodePending('factory-owned durable episode/journal/lock receiver changed')
        if any(set(obj.__dict__)&{n for n,v in cls.__dict__.items() if callable(v) or isinstance(v,(classmethod,staticmethod,property))}
                for obj,cls in ((owned_episode,episode_kind),(owned_journal,journal_kind))):
            raise EpisodePending('factory-owned episode/journal callback shadow changed')
        stat=owned_path.stat()
        if (stat.st_dev,stat.st_ino)!=file_id:raise EpisodePending('factory-owned durable journal file changed')
        return {'factory_owned':True,'journal_path':str(owned_path),'file_identity':file_id}
    instance_stamp=stamp(verify_instance)
    return guardian,(kind,constructor,names,functions,verify_instance),register

_NATIVE_GUARDIAN,_NATIVE_ORIGINALS,_NATIVE_REGISTER=_make_native_binding()
