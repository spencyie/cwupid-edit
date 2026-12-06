"""Synthetic capacity-journal tests; no actual renderer is constructed or invoked."""
import concurrent.futures
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time
import unittest

# Run this module in a FRESH process, separately from continuation test discovery.
# Output location/hash authority is supplied by the owning registered runner;
# no evidence directory is inferred inside a source checkout.
O=Path(os.environ.get('POLICY_NATIVE_TEST_SOURCE',str(Path(__file__).resolve().parents[1]))).resolve()
OUT=Path(os.environ['POLICY_NATIVE_TEST_EVIDENCE']).resolve()
HASHES_PATH=Path(os.environ['POLICY_NATIVE_TEST_HASHES']).resolve()
assert os.environ['POLICY_NATIVE_TEST_MODULE_SHA256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
SOURCE_HASHES=json.loads(HASHES_PATH.read_bytes())
assert not OUT.is_relative_to(O) and not O.is_relative_to(OUT)
OUT.mkdir(parents=True,exist_ok=True);(OUT/'journals').mkdir(exist_ok=True)
sys.path.insert(0,str(O))
import policy_render_meter_v2 as api
import policy_render_meter_v2.meter as implementation

def owning(module,relative):
    path=O/relative
    assert Path(module.__file__).resolve()==path and hashlib.sha256(path.read_bytes()).hexdigest()==SOURCE_HASHES[relative],relative
owning(api,'policy_render_meter_v2/__init__.py')
owning(implementation,'policy_render_meter_v2/meter.py')

H=lambda x:hashlib.sha256(str(x).encode()).hexdigest()
LIMITS=api.MeterLimits(16,128,64,4096,2**20,1024,2**21,1000)

def spec(key='s',ordinal=0):
    return api.SlotSpec(key,H('episode'),H('original'),'editor',H('component'),ordinal,'structural')

def envelope(s):
    return api.CallEnvelope(s,H('batch'),0,H('request'),H('renderer'),H('context'),H('arguments'))

class CapacityTests(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        errors=[]
        for child_process in cls.children:
            if child_process.poll() is None:
                child_process.terminate()
                try:child_process.communicate(timeout=3)
                except subprocess.TimeoutExpired:child_process.kill();child_process.communicate()
        for handle in cls.handles:
            try:handle.close()
            except Exception as error:errors.append({'resource':'own_meter','type':type(error).__name__,'message':str(error)[:500]})
        receipt={'children_closed':all(child_process.poll() is not None for child_process in cls.children),
            'recorded_handles':len(cls.handles),'recorded_journals':cls.journals,'errors':errors,
            'native_positive_or_NN_qualification':False}
        with (OUT/'TEST_CLEANUP.json').open('x') as stream:stream.write(json.dumps(receipt,indent=2)+'\n')
        if errors or not receipt['children_closed']:raise AssertionError('owned test cleanup failed')
    index=0
    journals=[]
    handles=[]
    children=[]
    def meter(self,cap=8,limits=LIMITS,deadline=None):
        CapacityTests.index+=1
        path=OUT/'journals'/f'case_{CapacityTests.index:03d}.sqlite'
        m=api.create_meter(path,run_id=f'bookkeeping-{CapacityTests.index}',renderer_sha256=H('renderer'),
            max_calls=cap,deadline_unix=deadline or int(time.time())+100,limits=limits)
        self.handles.append(m);self.journals.append((str(path),m.identity_sha256,asdict(limits)))
        return m
    def reopen(self,m,limits=LIMITS):
        h=api.open_meter(m.path,expected_identity_sha256=m.identity_sha256,limits=limits)
        self.handles.append(h);return h
    def reserve(self,m,owner='owner',n=1):
        return m.reserve_bundle(owner_sha256=H(owner),slots=tuple(spec(str(i)) for i in range(n)))
    def assign(self,b,key='0'):
        s=next(s for s in b._specs if s.key==key)
        return b.permission_for(key,envelope=envelope(s))
    def consume(self,m,p):
        return m.consume_permission(p,context_sha256=H('context'),arguments_sha256=H('arguments'))
    def state(self,m):
        s=m.snapshot();self.assertLessEqual(s['used_calls']+s['reserved_calls'],s['identity']['max_calls'])
        return s['used_calls'],s['reserved_calls'],s['available_calls']
    def test_01_capacity_not_attempt_and_consumption_exactly_once(self):
        m=self.meter(4);b=self.reserve(m,n=2)
        self.assertEqual(self.state(m),(0,2,2))
        p=self.assign(b);self.assertEqual(self.state(m),(0,2,2))
        self.assertEqual(self.consume(m,p),1);self.assertEqual(self.state(m),(1,1,2))
        with self.assertRaises(api.AlreadyClaimed):self.consume(m,p)
        self.assertEqual(b.cancel_unused(reason='empty_v')['actual_attempts_refunded'],0)
        self.assertEqual(self.state(m),(1,0,3))
    def test_02_unleased_second_handle_honors_capacity(self):
        m=self.meter(2);b=self.reserve(m,n=2);other=self.reopen(m)
        with self.assertRaises(api.RenderMeterHeld):other.reserve(context_sha256=H('unleased'))
        b.cancel_unused(reason='branch_not_taken')
        self.assertEqual(other.reserve(context_sha256=H('unleased')),1)
        self.assertEqual(self.state(m),(1,0,1))
    def test_03_threads_duplicate_permission_one_winner(self):
        m=self.meter(1);p=self.assign(self.reserve(m));barrier=threading.Barrier(2)
        def f():
            barrier.wait()
            try:return self.consume(m,p)
            except api.RenderMeterHeld:return 'held'
        with concurrent.futures.ThreadPoolExecutor(2) as pool:results=list(pool.map(lambda _:f(),range(2)))
        self.assertCountEqual(results,[1,'held']);self.assertEqual(p.receipt['state'],'consumed')
        self.assertEqual(self.state(m),(1,0,0))
    def test_04_foreign_handle_permission_rejected_without_poison(self):
        m=self.meter(1);other=self.reopen(m);p=self.assign(self.reserve(m))
        with self.assertRaises(api.RenderMeterHeld):self.consume(other,p)
        self.assertEqual(self.consume(m,p),1)
    def test_05_wrong_context_holds_permission_without_charge(self):
        m=self.meter(1);b=self.reserve(m);p=self.assign(b)
        with self.assertRaises(api.RenderMeterHeld):m.consume_permission(p,context_sha256=H('wrong'),arguments_sha256=H('arguments'))
        with self.assertRaises(api.RenderMeterHeld):self.consume(m,p)
        self.assertEqual(self.state(m),(0,1,0));b.cancel_unused(reason='scope_failure')
        self.assertEqual(self.state(m),(0,0,1))
    def test_06_exact_source_role_purpose_and_renderer(self):
        m=self.meter();b=self.reserve(m);s=spec('0')
        variants=[replace(envelope(s),renderer_sha256=H('other')),
            replace(envelope(s),slot=replace(s,original_source_sha256=H('other'))),
            replace(envelope(s),slot=replace(s,role='reference'))]
        for e in variants:
            with self.assertRaises(api.RenderMeterHeld):b.permission_for('0',envelope=e)
        self.assertEqual(self.state(m),(0,1,7));b.cancel_unused(reason='owner_abort')
    def test_07_assignment_is_not_reconstructed(self):
        m=self.meter();b=self.reserve(m);self.assign(b)
        with self.assertRaises(api.AlreadyClaimed):self.assign(b)
        r=api.read_journal(m.path,expected_identity_sha256=m.identity_sha256,limits=LIMITS)
        self.assertEqual(r['usable_permissions_reconstructed'],0)
        other=self.reopen(m)
        with self.assertRaises(api.AlreadyClaimed):self.reserve(other)
        b.cancel_unused(reason='owner_abort')
    def test_08_own_cancellation_never_refunds_attempt(self):
        m=self.meter(2);b=self.reserve(m,n=2);self.consume(m,self.assign(b))
        self.assertEqual(b.cancel_unused(reason='scope_failure')['cancelled_unattempted_slots'],1)
        self.assertEqual(self.state(m),(1,0,1))
        with self.assertRaises(api.RenderMeterHeld):b.cancel_unused(reason='owner_abort')
        with self.assertRaises(api.AlreadyClaimed):self.reserve(m)
    def test_09_cancel_consume_race_is_atomic(self):
        m=self.meter(1);b=self.reserve(m);p=self.assign(b);barrier=threading.Barrier(2)
        def consume():
            barrier.wait()
            try:return ('consume',self.consume(m,p))
            except api.RenderMeterHeld:return ('consume','held')
        def cancel():barrier.wait();return ('cancel',b.cancel_unused(reason='owner_abort'))
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            a=pool.submit(consume);c=pool.submit(cancel);a.result();c.result()
        used,reserved,_=self.state(m);self.assertIn(used,(0,1));self.assertEqual(reserved,0)
        with sqlite3.connect(m.path) as db:self.assertEqual(db.execute('SELECT COUNT(*) FROM closures').fetchone()[0],1)
    def _child(self,mode,m,extra=None):
        cfg={'path':str(m.path),'identity':m.identity_sha256,'limits':asdict(LIMITS),'extra':extra}
        child=subprocess.Popen([sys.executable,str(__file__),'--child',mode,json.dumps(cfg)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        self.children.append(child);return child
    def test_10_crossprocess_contenders_reserve_whole_bundle(self):
        m=self.meter(2);gate=OUT/'contender_gate'
        a=self._child('contend',m,{'owner':'process-a','gate':str(gate)})
        b=self._child('contend',m,{'owner':'process-b','gate':str(gate)})
        gate.write_text('go')
        results=[]
        for p in (a,b):
            out,err=p.communicate(timeout=15);self.assertEqual(p.returncode,0,err);results.append(json.loads(out))
        self.assertEqual(sum(r['reserved'] for r in results),1);self.assertEqual(self.state(m),(0,2,0))
    def test_11_crash_reservation_persists_no_freshopen_refund(self):
        m=self.meter(1);p=self._child('crash',m);out,err=p.communicate(timeout=15)
        self.assertEqual(p.returncode,23,err);other=self.reopen(m)
        self.assertEqual(self.state(other),(0,1,0))
        with self.assertRaises(api.RenderMeterHeld):other.reserve(context_sha256=H('postcrash'))
        r=api.read_journal(m.path,expected_identity_sha256=m.identity_sha256,limits=LIMITS)
        self.assertEqual(r['usable_permissions_reconstructed'],0)
    def test_12_crossprocess_unleased_cannot_steal_capacity(self):
        m=self.meter(1);b=self.reserve(m);p=self._child('unleased',m)
        out,err=p.communicate(timeout=15);self.assertEqual(p.returncode,0,err)
        self.assertEqual(json.loads(out),{'held':True});self.assertEqual(self.state(m),(0,1,0))
        b.cancel_unused(reason='owner_abort')
    def test_13_exhausted_capacity_and_immutable_attempts(self):
        m=self.meter(1);m.reserve(context_sha256=H('call'),arguments_sha256=H('args'))
        with self.assertRaises(api.RenderMeterHeld):self.reserve(m)
        with self.assertRaises(api.RenderMeterHeld):m.reserve(context_sha256=H('again'))
        for sql in ('DELETE FROM attempts','UPDATE attempts SET ordinal=2','DELETE FROM binding','UPDATE binding SET body=body'):
            with sqlite3.connect(m.path) as db:
                with self.assertRaises(sqlite3.IntegrityError):db.execute(sql)
        self.assertEqual(self.state(m),(1,0,0))
    def test_14_no_deadline_extension_and_postdeadline_cleanup(self):
        deadline=int(time.time())+1;m=self.meter(1,deadline=deadline);b=self.reserve(m)
        while time.time()<deadline:time.sleep(max(.001,min(.02,deadline-time.time())))
        with self.assertRaises(api.RenderMeterHeld):m.reserve(context_sha256=H('late'))
        self.assertEqual(b.cancel_unused(reason='owner_abort')['cancelled_unattempted_slots'],1)
        self.assertEqual(self.state(m),(0,0,1))
        with self.assertRaises(api.RenderMeterHeld):self.reserve(m,'lateowner')
    def test_15_no_reset_reopen_identity_limits_and_copy(self):
        m=self.meter();identity=m.identity;identity['max_calls']=999
        self.assertEqual(m.identity['max_calls'],8)
        with self.assertRaises(FileExistsError):api.create_meter(m.path,run_id='reset',renderer_sha256=H('renderer'),max_calls=8,deadline_unix=int(time.time())+100,limits=LIMITS)
        with self.assertRaises(api.RenderMeterHeld):api.open_meter(m.path,expected_identity_sha256=H('wrong'),limits=LIMITS)
        with self.assertRaises(api.RenderMeterHeld):api.open_meter(m.path,expected_identity_sha256=m.identity_sha256,limits=replace(LIMITS,max_events=1000))
    def test_16_closed_constructors_and_public_class_swap(self):
        with self.assertRaises(api.RenderMeterHeld):api.RenderCallMeter(None,None,None)
        with self.assertRaises(api.RenderMeterHeld):api.Bundle(None,None,None,())
        with self.assertRaises(api.RenderMeterHeld):api.Permission(None,None,None,None)
        original=implementation.Permission
        try:
            implementation.Permission=type('Permission',(),{})
            with self.assertRaises(api.RenderMeterHeld):api.function_binding()
        finally:implementation.Permission=original
        api.function_binding()
    def test_17_method_and_constructor_swaps_held(self):
        for cls,name in ((api.RenderCallMeter,'reserve'),(api.Permission,'__init__'),(api.Bundle,'__new__')):
            own=cls.__dict__.get(name);had=name in cls.__dict__
            try:
                setattr(cls,name,lambda *a,**kw:None)
                with self.assertRaises(api.RenderMeterHeld):api.function_binding()
            finally:
                if had:setattr(cls,name,own)
                else:delattr(cls,name)
        api.function_binding()
    def test_18_legacy_v1_rejected_readonly_no_migration(self):
        sys.path.append(str(O))
        from policy_render_meter_v1 import RenderCallMeter as Legacy
        path=OUT/'journals'/'legacy_v1.sqlite'
        old=Legacy(path,run_id='legacy-readonly',max_calls=1,deadline_unix=int(time.time())+100,renderer_sha256=H('renderer'),create=True)
        old.close();before=H(path.read_bytes())
        with self.assertRaises(api.RenderMeterHeld):api.open_meter(path,expected_identity_sha256=H('legacy'),limits=LIMITS)
        self.assertEqual(H(path.read_bytes()),before)
    def test_19_resource_bounds_before_usable_bundle(self):
        low=replace(LIMITS,max_events=4)
        m=self.meter(limits=low)
        with self.assertRaises(api.RenderMeterHeld):self.reserve(m,n=1)
        # Post-check failure rolls back but permanently holds the owned handle.
        fresh=api.open_meter(m.path,expected_identity_sha256=implementation._digest(m._identity),limits=low)
        self.handles.append(fresh);self.assertEqual(fresh.snapshot()['counts']['slots'],0)
    def test_20_complete_assignment_metadata_capacity_reserved(self):
        low=replace(LIMITS,max_total_metadata_bytes=5000)
        m=self.meter(limits=low)
        with self.assertRaises(api.RenderMeterHeld):self.reserve(m,n=1)
        with sqlite3.connect(m.path) as db:self.assertEqual(db.execute('SELECT COUNT(*) FROM slots').fetchone()[0],0)
    def test_21_duplicate_keys_and_bounded_literal_types(self):
        m=self.meter()
        for slots in ((spec(),spec()),[spec()],(replace(spec(),attempt_ordinal=True),), (replace(spec(),purpose='unknown'),)):
            with self.assertRaises(api.RenderMeterHeld):m.reserve_bundle(owner_sha256=H('bad'),slots=slots)
        self.assertEqual(self.state(m),(0,0,8))
    def test_22_source_authority_retains_originals(self):
        originals=api.source_authority();self.assertIs(originals[0],api.RenderCallMeter)
        previous=implementation.function_binding
        try:
            implementation.function_binding=lambda:()
            with self.assertRaises(api.RenderMeterHeld):api.source_authority()
        finally:implementation.function_binding=previous
        self.assertEqual(api.source_authority(),originals)
    def test_23_limits_mutation_is_held_before_ledger_change(self):
        local=replace(LIMITS);m=self.meter(limits=local);value=local.max_events
        object.__setattr__(local,'max_events',value+1)
        try:
            with self.assertRaises(api.RenderMeterHeld):m.reserve(context_sha256=H('mutated'))
        finally:object.__setattr__(local,'max_events',value)
        with self.assertRaises(api.RenderMeterHeld):m.snapshot()
        fresh=api.open_meter(m.path,expected_identity_sha256=implementation._digest(m._identity),limits=local)
        self.handles.append(fresh);self.assertEqual(self.state(fresh),(0,0,8))
    def test_24_wrong_arguments_preserves_zero_attempts(self):
        m=self.meter(1);b=self.reserve(m);p=self.assign(b)
        with self.assertRaises(api.RenderMeterHeld):m.consume_permission(p,context_sha256=H('context'),arguments_sha256=H('wrong'))
        self.assertEqual(self.state(m),(0,1,0));b.cancel_unused(reason='scope_failure')

    def test_25_atomic_collection_assignment_and_subset_cancel(self):
        m=self.meter(4);a=self.reserve(m,'a',2);b=self.reserve(m,'b',2)
        rows=((a,'0',envelope(a._specs[0])),(b,'0',envelope(b._specs[0])))
        ps=m.assign_collection(rows);self.assertEqual(len(ps),2)
        self.assertEqual(self.consume(m,ps[0]),1);self.assertEqual(self.consume(m,ps[1]),2)
        m.cancel_slots(a,keys=('1',),reason='empty_v')
        self.assertEqual(self.state(m),(2,1,1))
        # Completing one collection preserves the unrelated final/repair slot.
        m.cancel_slots(b,keys=('1',),reason='branch_not_taken');self.assertEqual(self.state(m),(2,0,2))
    def test_26_atomic_assignment_has_no_partial_receipt(self):
        m=self.meter(4);a=self.reserve(m,'a',2);b=self.reserve(m,'b',2)
        self.assign(a)
        with self.assertRaises(api.AlreadyClaimed):m.assign_collection(((b,'0',envelope(b._specs[0])),(a,'0',envelope(a._specs[0]))))
        with sqlite3.connect(m.path) as db:self.assertEqual(db.execute('SELECT COUNT(*) FROM assignments').fetchone()[0],1)
        a.cancel_unused(reason='scope_failure');b.cancel_unused(reason='scope_failure')
    def _cross_deadline(self,mode):
        deadline=int(time.time())+2;limits=replace(LIMITS,sqlite_busy_timeout_ms=3000)
        m=self.meter(2,limits=limits,deadline=deadline)
        p=self.assign(self.reserve(m)) if mode=='consume' else None
        reader=sqlite3.connect(m.path,isolation_level=None);reader.execute('BEGIN');reader.execute('SELECT * FROM binding').fetchall()
        def perform():
            try:
                if mode=='unleased':return m.reserve(context_sha256=H('late'))
                if mode=='bundle':return self.reserve(m,'late')
                return self.consume(m,p)
            except api.RenderMeterHeld:return 'held_after_commit'
        try:
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                future=pool.submit(perform)
                time.sleep(.03);self.assertFalse(future.done())
                while time.time()<deadline+.03:time.sleep(.01)
                reader.execute('ROLLBACK');result=future.result(timeout=5)
            self.assertEqual(result,'held_after_commit')
            with sqlite3.connect(m.path) as db:
                used=db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0]
                reserved=db.execute('SELECT COUNT(*) FROM slots').fetchone()[0]-db.execute('SELECT COUNT(*) FROM closures').fetchone()[0]
            self.assertEqual((used,reserved),(0,1) if mode=='bundle' else (1,0))
            if p is not None:self.assertEqual(p._state,'held')
        finally:
            if reader.in_transaction:reader.execute('ROLLBACK')
            reader.close()
    def test_27_unleased_commit_crossing_deadline_no_ordinal(self):self._cross_deadline('unleased')
    def test_28_bundle_commit_crossing_deadline_no_capability(self):self._cross_deadline('bundle')
    def test_29_leased_commit_crossing_deadline_no_ordinal(self):self._cross_deadline('consume')
    def test_30_receiver_callback_shadow_is_held(self):
        m=self.meter();m._transaction=lambda *a,**kw:999
        with self.assertRaises(api.RenderMeterHeld):m.reserve(context_sha256=H('shadow'))
        with sqlite3.connect(m.path) as db:self.assertEqual(db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0],0)
    def test_31_wrapper_passive_original_getter(self):
        import policy_native_render_budget_v1 as native
        from policy_native_render_budget_v1 import budget
        self.assertFalse(any(n.startswith('policy_joint_continuation_v1') for n in sys.modules))
        owning(native,'policy_native_render_budget_v1/__init__.py');owning(budget,'policy_native_render_budget_v1/budget.py')
        fixed,methods=native.continuation_binding();self.assertEqual(len(fixed),5);self.assertEqual(len(methods),8)
        self.assertIs(fixed[0],native.NativeAttemptBudget)
        self.assertFalse(any(n.startswith('policy_colour_v9') for n in sys.modules))
    def test_32_file_registration_separate_component_policy_identity(self):
        import policy_native_render_budget_v1 as native
        m=self.meter();limits=native.NativeBudgetLimits(65536,2**20,2,8,16,1)
        body={'schema':'native-budget-registration/1','meter_identity_sha256':m.identity_sha256,
            'renderer_sha256':H('renderer'),'max_calls':8,'deadline_unix':m.identity['deadline_unix'],
            'max_episodes':2,'reference_component_sha256':H('reference'),
            'editor_component_sha256':H('raw-component'),'policy_identity_sha256':H('complete-policy')}
        path=OUT/'registration_fixture.json';path.write_text(json.dumps(body))
        receipt=native.read_registration(path,hashlib.sha256(path.read_bytes()).hexdigest(),limits=limits)
        budget=native.NativeBudget.open_registered(m,receipt,limits=limits)
        self.assertEqual(budget.verify()['editor_component_sha256'],H('raw-component'))
        self.assertNotEqual(body['editor_component_sha256'],body['policy_identity_sha256'])
        self.assertEqual(budget.close()['actual_attempts_refunded'],0)
        with self.assertRaises(native.NativeBudgetHeld):budget.verify()
    def test_33_wrapper_public_alias_and_source_getter_negatives(self):
        import policy_native_render_budget_v1 as native
        from policy_native_render_budget_v1 import budget
        old=budget.NativeAttemptBudget
        try:
            budget.NativeAttemptBudget=type('NativeAttemptBudget',(),{})
            with self.assertRaises(native.NativeBudgetHeld):native.continuation_binding()
        finally:budget.NativeAttemptBudget=old
        old=budget.function_binding
        try:
            budget.function_binding=lambda:()
            with self.assertRaises(native.NativeBudgetHeld):native.continuation_binding()
        finally:budget.function_binding=old
        old=budget.continuation_binding
        try:
            budget.continuation_binding=lambda:None
            with self.assertRaises(native.NativeBudgetHeld):budget._source_getter(budget,'continuation_binding')
        finally:budget.continuation_binding=old
        native.continuation_binding()
    def test_34_backend_first_getter_cannot_certify_fake(self):
        from policy_native_render_budget_v1 import budget
        old=implementation.source_authority
        try:
            implementation.source_authority=lambda:()
            with self.assertRaises(budget.NativeBudgetHeld):budget._capture_backend()
        finally:implementation.source_authority=old
    def test_35_original_durable_pin_rejects_borrowed_method_class(self):
        # Select owning package paths before dependency bootstrap may prepend O.
        sys.path.insert(0,str(O))
        from policy_colour_v9 import runtime
        owning(runtime,'policy_colour_v9/runtime.py')
        sys.path.insert(0,str(O))
        from policy_replace_v1 import durable
        owning(durable,'policy_replace_v1/durable.py')
        original=durable.DurableReplacementEpisode
        value=durable.native_binding();self.assertIs(value[0],original)
        fake=type('DurableReplacementEpisode',(),{'__init__':original.__init__,
            'snapshot':original.snapshot,'execute_reserved':original.execute_reserved,'_read':original._read})
        try:
            durable.DurableReplacementEpisode=fake
            with self.assertRaises(Exception):durable.native_binding()
        finally:durable.DurableReplacementEpisode=original
        self.assertIs(durable.native_binding()[0],original)
    def test_36_original_native_pin_rejects_public_class_swap(self):
        from policy_colour_v9 import runtime
        original=runtime.ColourNativeRenderer;self.assertIs(runtime.native_meter_binding()[0],original)
        try:
            runtime.ColourNativeRenderer=type('ColourNativeRenderer',(),{})
            with self.assertRaises(ValueError):runtime.native_meter_binding()
        finally:runtime.ColourNativeRenderer=original
        self.assertIs(runtime.native_meter_binding()[0],original)

    def test_37_backend_public_method_code_mutation_held(self):
        function=api.RenderCallMeter.reserve;code=function.__code__
        try:
            function.__code__=(lambda self,**kw:999).__code__
            with self.assertRaises(api.RenderMeterHeld):api.source_authority()
        finally:function.__code__=code
        api.function_binding()
    def test_38_backend_kwdefault_inplace_mutation_held(self):
        function=api.RenderCallMeter.reserve;original=function.__kwdefaults__['arguments_sha256']
        try:
            function.__kwdefaults__['arguments_sha256']=False
            with self.assertRaises(api.RenderMeterHeld):api.source_authority()
        finally:function.__kwdefaults__['arguments_sha256']=original
        api.function_binding()
    def test_39_wrapper_binding_code_mutation_cannot_self_certify(self):
        import policy_native_render_budget_v1 as native
        from policy_native_render_budget_v1 import budget
        function=budget.function_binding;code=function.__code__
        try:
            function.__code__=(lambda:()).__code__
            with self.assertRaises(native.NativeBudgetHeld):native.continuation_binding()
        finally:function.__code__=code
        native.continuation_binding()
    def test_40_durable_owning_code_and_kwdefault_mutation_held(self):
        from policy_replace_v1 import durable
        function=durable.DurableReplacementEpisode.snapshot;code=function.__code__
        try:
            function.__code__=(lambda self:{}).__code__
            with self.assertRaises(Exception):durable.native_binding()
        finally:function.__code__=code
        function=durable.DurableReplacementEpisode.reserve_attempt
        original=function.__kwdefaults__['export']
        try:
            function.__kwdefaults__['export']=True
            with self.assertRaises(Exception):durable.native_binding()
        finally:function.__kwdefaults__['export']=original
        durable.native_binding()
    def test_41_native_owning_constructor_kwdefault_mutation_held(self):
        from policy_colour_v9 import runtime
        function=runtime.ColourNativeRenderer.__init__;original=function.__kwdefaults__['native_colour_model_dir']
        try:
            function.__kwdefaults__['native_colour_model_dir']='fake'
            with self.assertRaises(ValueError):runtime.native_meter_binding()
        finally:function.__kwdefaults__['native_colour_model_dir']=original
        runtime.native_meter_binding()

    def test_42_raw_durable_constructor_cannot_supply_native_journal_authority(self):
        from policy_replace_v1 import durable
        from policy_native_render_budget_v1 import budget
        callbacks=[]
        class FakeJournal:
            def read(self,*args,**kwargs):callbacks.append('read');return {}
        raw=durable.DurableReplacementEpisode(object(),FakeJournal(),{})
        raw.native_authorized=True  # This caller boolean is deliberately irrelevant.
        binding=durable.native_binding()
        with self.assertRaises(durable.EpisodePending):binding[4](raw)
        with self.assertRaises(durable.EpisodePending):budget._episode(raw)
        self.assertEqual(callbacks,[])

    def test_43_weak_registry_releases_unowned_renderer_cycle_metadata_only(self):
        import gc,weakref
        from types import SimpleNamespace
        from policy_native_render_budget_v1 import budget
        # Uninitialized exact binding tests retention only; never valid authority.
        binding=object.__new__(budget._RendererBinding);renderer=SimpleNamespace()
        binding.renderer=renderer
        def prepare(*args,_held=binding,**kwargs):raise AssertionError('metadata-only fixture cannot execute')
        renderer.prepare=prepare;key=id(renderer);budget._RENDERERS[key]=binding
        ref=weakref.ref(binding);self.assertIs(budget._RENDERERS[key],binding)
        del binding,renderer,prepare;gc.collect()
        self.assertIsNone(ref());self.assertNotIn(key,budget._RENDERERS)
    def test_44_live_renderer_capacity_holds_before_actual_constructor(self):
        import policy_native_render_budget_v1 as native
        from policy_native_render_budget_v1 import budget
        limits=native.NativeBudgetLimits(65536,2**20,2,8,16,1)
        token=object();old=budget._RENDERER_CAP
        # A synthetic in-flight reservation is bookkeeping, not renderer authority.
        with budget._RENDERER_LOCK:budget._RENDERER_PENDING.add(token);budget._RENDERER_CAP=1
        path=OUT/'preconstructor_cap.sqlite'
        try:
            with self.assertRaises(native.NativeBudgetHeld):native.metered_renderer(path,object(),run_id='held',max_calls=1,
                deadline_unix=int(time.time())+50,meter_limits=LIMITS,budget_limits=limits)
            self.assertFalse(path.exists())
        finally:
            with budget._RENDERER_LOCK:budget._RENDERER_PENDING.discard(token);budget._RENDERER_CAP=old
    def test_45_failed_native_authentication_releases_constructor_slot(self):
        import policy_native_render_budget_v1 as native
        from policy_native_render_budget_v1 import budget
        from policy_colour_v9 import runtime
        limits=native.NativeBudgetLimits(65536,2**20,2,8,16,1)
        original=runtime.ColourNativeRenderer;path=OUT/'failed_constructor_auth.sqlite'
        try:
            runtime.ColourNativeRenderer=type('ColourNativeRenderer',(),{})
            with self.assertRaises(ValueError):native.metered_renderer(path,object(),run_id='held',max_calls=1,
                deadline_unix=int(time.time())+50,meter_limits=LIMITS,budget_limits=limits)
        finally:runtime.ColourNativeRenderer=original
        self.assertEqual(len(budget._RENDERER_PENDING),0);self.assertEqual(len(budget._RENDERERS),0)
        self.assertFalse(path.exists())

def child(mode,cfg):
    # Exact candidate package paths are asserted before even opening a ledger.
    owning(api,'policy_render_meter_v2/__init__.py');owning(implementation,'policy_render_meter_v2/meter.py')
    limits=api.MeterLimits(**cfg['limits'])
    m=api.open_meter(cfg['path'],expected_identity_sha256=cfg['identity'],limits=limits)
    try:
        if mode=='contend':
            gate=Path(cfg['extra']['gate']);until=time.monotonic()+5
            while not gate.exists() and time.monotonic()<until:time.sleep(.005)
            try:
                m.reserve_bundle(owner_sha256=H(cfg['extra']['owner']),slots=(spec('0'),spec('1')))
                result={'reserved':True}
            except api.RenderMeterHeld:result={'reserved':False}
        elif mode=='crash':
            m.reserve_bundle(owner_sha256=H('crashed-owner'),slots=(spec('0'),))
            os._exit(23)
        elif mode=='unleased':
            try:m.reserve(context_sha256=H('foreign-unleased'));result={'held':False}
            except api.RenderMeterHeld:result={'held':True}
        else:raise AssertionError(mode)
        print(json.dumps(result),flush=True)
    finally:m.close()

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--child':child(sys.argv[2],json.loads(sys.argv[3]))
    else:unittest.main()
