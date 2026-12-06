"""Evidence-only patched-copy prototype; synthetic original metadata and tiny CPU."""
from dataclasses import replace
import copy, json, sys, time, types, unittest, threading
from pathlib import Path
import torch
from action_units_v2 import digest
from policy_original_row_cache_v1 import CacheLimits,build_row_cache,open_row_cache
from policy_original_row_cache_v1 import cache
from policy_original_batch_plan_v1 import planner
from policy_joint_batch_prepare_v1 import prepare
from policy_joint_batch_prepare_v1.test_prepare import BatchPreparationTests
from policy_decoder_v1 import SharedDecoder

OBSERVATIONS=[]
class CacheBatchSeamTests(unittest.TestCase):
 def setUp(self):
  self.h=BatchPreparationTests();self.h.setUp();self.addCleanup(self.h.doCleanups)
  self.leases=[];self.addCleanup(lambda:[lease.abort() for lease in self.leases])
 def fixture(self,n=3,physical=3,grad=False):
  rows=[self.h.row(i,admitted=i==1) for i in range(n)]
  original,plan=self.h.batch(rows=rows,physical=physical)
  limits=CacheLimits(max_compressed_bytes=2**20,max_expanded_bytes=2**20,max_row_bytes=2**16,max_records=100,
   max_index_bytes=2**20,max_metadata_bytes=2**16,max_cache_bytes=4*2**20,max_record_metadata_bytes=2**20,
   sqlite_cache_bytes=2**16,max_batch_records=8,max_batch_bytes=2**20,max_requests=100,max_total_read_bytes=2**20,
   max_full_scan_bytes=8*2**20,deadline_unix=int(time.time())+120)
  directory=Path(self.h.temp.name)/'cache';build_row_cache(plan.index,directory,limits=limits)
  lease=open_row_cache(directory,plan,limits=limits);self.leases.append(lease)
  result=lease.next_batch();source=result.pack_source()
  banks=tuple(self.h.bank(i,grad=grad) for i in range(len(source._records)))
  expected=tuple(prepare.ExpectedObservation(r.pair_id,r.row_sha256,r.program_sha256,r.source_record_sha256,
   bank.source_sha256[0],bank.context_sha256,bank.component_sha256,bank.role,digest(['independent upstream test receipt',i]))
   for i,(r,bank) in enumerate(zip(source._records,banks)))
  return plan,lease,result,source,banks,expected,directory,original
 def loaded(self,fixture,expected=None):
  _,_,_,source,_,exp,_,_=fixture
  return prepare.load_cached_physical_batch(source,exp if expected is None else expected,limits=self.h.limits)
 def works(self,batch,banks,mixed=False):
  works=self.h.works(batch,mixed=mixed)
  return tuple(replace(w,memory=bank,expected_source_sha256=bank.source_sha256[0],expected_context_sha256=bank.context_sha256)
   for w,bank in zip(works,banks))
 def forward_count(self,fn):
  count=0;code=SharedDecoder.forward.__code__
  def observe(frame,event,arg):
   nonlocal count
   if event=='call' and frame.f_code is code:count+=1
  prior=sys.getprofile();sys.setprofile(observe)
  try:return fn(),count
  finally:sys.setprofile(prior)
 def test_exact_cached_rows_preserve_original_order_types_masks_admission(self):
  f=self.fixture();batch=self.loaded(f);plan,lease,_,source,_,_,_,original=f
  self.assertEqual(batch.rows,original.rows);self.assertEqual(batch.pair_ids,original.pair_ids)
  receipt=batch.receipt();self.assertEqual(sum(receipt['source_admission_flags']),1)
  self.assertFalse(receipt['training_admitted']);self.assertFalse(receipt['cache_lease_finalized'])
  self.assertEqual(receipt['source_kind'],'approved_row_cache');self.assertEqual(receipt['loader_scan']['rows_scanned'],0)
  self.assertEqual(receipt['loader_scan']['expanded_bytes_scanned'],0)
  self.assertEqual(receipt['upstream_observation_receipt_sha256'],[e.upstream_receipt_sha256 for e in batch._expectations])
  copy_rows=batch.rows;copy_rows[0]['original_program']['calls'].clear();self.assertEqual(batch.rows,original.rows)
  self.assertEqual(lease.finish()['records'],3)
 def test_closed_factory_rejects_fake_subclass_and_rebound_receiver_without_callback(self):
  f=self.fixture();source=f[3]
  class Fake:
   def verify(self):raise AssertionError('untrusted callback must not run')
  with self.assertRaises(ValueError):prepare.load_cached_physical_batch(Fake(),f[5],limits=self.h.limits)
  class Sub(cache.CacheBatchSource):pass
  fake=object.__new__(Sub);fake.__dict__.update(source.__dict__)
  with self.assertRaises(ValueError):prepare.load_cached_physical_batch(fake,f[5],limits=self.h.limits)
  source.verify=types.MethodType(cache.CacheBatchSource.verify,f[3]._lease)
  with self.assertRaises(ValueError):self.loaded(f)
 def test_replaced_source_class_binding_cannot_self_certify_with_borrowed_methods(self):
  f=self.fixture();original=cache.CacheBatchSource
  class Replacement:pass
  for name in ('_body','verify','claim'):setattr(Replacement,name,getattr(original,name))
  cache.CacheBatchSource=Replacement
  try:
   with self.assertRaises(ValueError):original.verify(f[3])
  finally:cache.CacheBatchSource=original
 def race(self,first,second,should_pause):
  entered=threading.Event();release=threading.Event();values={};errors={};paused=False
  def profile(frame,event,arg):
   nonlocal paused
   if event=='call' and threading.current_thread().name=='seam-winner' and not paused and should_pause(frame):
    paused=True;entered.set()
    if not release.wait(3):raise TimeoutError('deterministic race scheduler timed out')
  def run(name,fn):
   try:values[name]=fn()
   except BaseException as error:errors[name]=error
  prior=threading.getprofile();threading.setprofile(profile)
  a=threading.Thread(target=run,args=('winner',first),name='seam-winner');b=threading.Thread(target=run,args=('contender',second),name='seam-contender')
  try:
   a.start();self.assertTrue(entered.wait(3));b.start();b.join(3);self.assertFalse(b.is_alive());release.set();a.join(3);self.assertFalse(a.is_alive())
  finally:release.set();a.join(3);threading.setprofile(prior)
  self.assertEqual(set(values),{'winner'});self.assertIsInstance(errors.get('contender'),ValueError)
  return values['winner']
 def test_atomic_source_claim_allows_exactly_one_concurrent_winner(self):
  f=self.fixture();source=f[3]
  self.race(source.claim,source.claim,lambda frame:frame.f_code is cache._row.__code__ and source._state=='reserved')
  self.assertEqual(source._state,'claimed')
  with self.assertRaises(ValueError):source.claim()
 def test_atomic_pack_source_vs_pack_and_plain_readback_cannot_multiply(self):
  for contender in ('pack','readback'):
   f=self.fixture(n=7,physical=4);result=f[1].next_batch()
   second=result.pack_source if contender=='pack' else result.readback
   source=self.race(result.pack_source,second,lambda frame:frame.f_code is cache.CacheLease._verify.__code__
    and frame.f_back is not None and frame.f_back.f_code is cache.CachedRows.readback.__code__ and result._state=='reserved')
   self.assertIs(type(source),cache.CacheBatchSource);self.assertEqual(result._state,'consumed')
   with self.assertRaises(ValueError):result.pack_source()
   self.assertEqual(f[1].finish()['records'],7)
   self.h.doCleanups();self.h=BatchPreparationTests();self.h.setUp();self.addCleanup(self.h.doCleanups)
 def test_failed_reserved_claim_remains_held_after_input_restoration(self):
  f=self.fixture();source=f[3];record=source._records[0];old=record.row_sha256;changed=False
  def profile(frame,event,arg):
   nonlocal changed
   if event=='call' and frame.f_code is cache._row.__code__ and source._state=='reserved' and not changed:
    changed=True;object.__setattr__(record,'row_sha256',digest('changed during reserved claim'))
  previous=sys.getprofile();sys.setprofile(profile)
  try:
   with self.assertRaises(ValueError):source.claim()
  finally:sys.setprofile(previous);object.__setattr__(record,'row_sha256',old)
  self.assertEqual(source._state,'held')
  with self.assertRaises(ValueError):source.claim()
 def test_exact_factory_constructors_are_sealed_before_private_token_use(self):
  f=self.fixture(n=7,physical=4)
  for kind in (cache.CacheLease,cache.CachedRows,cache.CacheBatchSource):
   original=kind.__init__;called=[]
   def replacement(*a,**kw):called.append(True);raise AssertionError('unbound constructor must never receive private authorization')
   kind.__init__=replacement
   try:
    with self.assertRaises(ValueError):cache.CacheBatchSource.verify(f[3])
    self.assertEqual(called,[])
   finally:kind.__init__=original
 def test_pack_source_and_packer_claim_are_each_single_use(self):
  f=self.fixture();self.loaded(f)
  with self.assertRaises(ValueError):f[2].pack_source()
  with self.assertRaises(ValueError):self.loaded(f)
 def test_already_consumed_cached_result_cannot_be_packed(self):
  f=self.fixture(n=7,physical=4);other=f[1].next_batch();other.readback()
  with self.assertRaises(ValueError):other.pack_source()
 def test_all_independent_expectation_lanes_validated_before_claim(self):
  f=self.fixture()
  for field,value in [('pair_id','wrong'),('row_sha256',digest('wrong')),('original_program_sha256',digest('wrong')),
   ('source_record_sha256',digest('wrong')),('context_sha256','bad'),('role','judge')]:
   changed=(*f[5][:1],replace(f[5][1],**{field:value}),*f[5][2:])
   with self.subTest(field=field),self.assertRaises(ValueError):self.loaded(f,changed)
   self.assertFalse(f[3]._claimed)
  batch=self.loaded(f);self.assertEqual(len(batch.rows),3)
 def test_expected_observations_are_owned_and_sealed_before_work(self):
  f=self.fixture();batch=self.loaded(f)
  object.__setattr__(f[5][0],'context_sha256',digest('changed external expected'))
  self.assertNotEqual(batch._expectations[0].context_sha256,f[5][0].context_sha256);batch.verify()
  object.__setattr__(batch._expectations[0],'context_sha256',digest('changed owned expected'))
  with self.assertRaises(ValueError):batch.verify()
 def test_wrong_bank_source_context_component_and_swapped_lane_hold_before_NN(self):
  f=self.fixture();batch=self.loaded(f);works=self.works(batch,f[4]);model=self.h.model()
  for field in ('expected_source_sha256','expected_context_sha256'):
   changed=(replace(works[0],**{field:digest('wrong')}),*works[1:])
   def call():
    with self.assertRaises(ValueError):prepare.prepare_stage_batch(batch,changed,self.h.cfg,limits=self.h.limits)
   _,count=self.forward_count(call);self.assertEqual(count,0)
  changed=(replace(works[0],memory=f[4][1],expected_source_sha256=f[4][1].source_sha256[0],expected_context_sha256=f[4][1].context_sha256),*works[1:])
  with self.assertRaises(ValueError):prepare.prepare_stage_batch(batch,changed,self.h.cfg,limits=self.h.limits)
  bad_bank=self.h.bank(0);bad_bank=type(bad_bank)(bad_bank.hidden_states,bad_bank.attention_mask,role=bad_bank.role,
   component_sha256=digest('foreign component'),context_sha256=bad_bank.context_sha256,source_sha256=bad_bank.source_sha256)
  with self.assertRaises(ValueError):prepare.prepare_stage_batch(batch,(replace(works[0],memory=bad_bank),*works[1:]),self.h.cfg,limits=self.h.limits)
 def test_held_or_bad_lane_prevents_all_neural_work_without_dropping(self):
  f=self.fixture();batch=self.loaded(f);works=self.works(batch,f[4]);model=self.h.model()
  for status in ('held','stopped','invalid'):
   held=replace(works[1],status=status,reason='synthetic whole-lane hold',queries=(),prefixes=(),memory=None)
   prepared=prepare.prepare_stage_batch(batch,(works[0],held,works[2]),self.h.cfg,limits=self.h.limits)
   self.assertEqual(prepared.receipt()['counts']['groups'],0)
   def call():
    with self.assertRaises(ValueError):prepared.execute(model)
   _,count=self.forward_count(call);self.assertEqual(count,0)
 def test_closed_or_finished_lease_holds_before_execution(self):
  for finish in (False,True):
   f=self.fixture();batch=self.loaded(f);prepared=prepare.prepare_stage_batch(batch,self.works(batch,f[4]),self.h.cfg,limits=self.h.limits)
   if finish:f[1].finish()
   else:f[1].abort()
   def call():
    with self.assertRaises(ValueError):prepared.execute(self.h.model())
   _,count=self.forward_count(call);self.assertEqual(count,0)
   # New fixture must have a fresh owned directory.
   self.h.doCleanups();self.h=BatchPreparationTests();self.h.setUp();self.addCleanup(self.h.doCleanups)
 def test_lease_source_cache_and_row_mutations_hold_before_NN(self):
  for where in ('lease','source','cache','row'):
   f=self.fixture();batch=self.loaded(f);prepared=prepare.prepare_stage_batch(batch,self.works(batch,f[4]),self.h.cfg,limits=self.h.limits)
   if where=='lease':f[1]._order=tuple(reversed(f[1]._order))
   elif where=='source':f[3]._receipt['ordinal']+=1
   elif where=='cache':
    path=f[6]/'rows.bin';path.chmod(0o644)
    with path.open('ab') as stream:stream.write(b'drift')
   else:batch._rows[0]['original_program']['calls'].clear()
   def call():
    with self.assertRaises(ValueError):prepared.execute(self.h.model())
   _,count=self.forward_count(call);self.assertEqual(count,0)
   self.h.doCleanups();self.h=BatchPreparationTests();self.h.setUp();self.addCleanup(self.h.doCleanups)
 def test_ragged_outputs_and_gradients_match_independent_rows_without_updates(self):
  f=self.fixture(grad=True);batch=self.loaded(f);works=self.works(batch,f[4],mixed=True);model=self.h.model()
  before=model.fingerprint(max_tensor_bytes=2**22)
  prepared=prepare.prepare_stage_batch(batch,works,self.h.cfg,limits=self.h.limits)
  result=prepared.execute(model);outputs,receipt=result.readback()
  singles=tuple(model(w.stage,(w.queries,),w.memory,prefixes=(w.prefixes,))[0] for w in works)
  self.h.assert_rows(outputs,singles)
  variables=(model.blocks[0].cross_attention.in_proj_weight,works[0].memory.hidden_states[0],works[2].memory.hidden_states[2])
  grads_a=torch.autograd.grad(sum(v.square().sum() for row in outputs for v in row),variables,retain_graph=True)
  grads_b=torch.autograd.grad(sum(v.square().sum() for row in singles for v in row),variables)
  for a,b in zip(grads_a,grads_b):torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-10)
  self.assertEqual(before,model.fingerprint(max_tensor_bytes=2**22));self.assertTrue(all(p.grad is None for p in model.parameters()))
  self.assertFalse(receipt['cache_lease_finalized']);self.assertFalse(receipt['training_admitted']);self.assertEqual(receipt['decoder_calls'],1)
  f[1].finish()
 def test_provisional_consumed_trace_receipt_is_not_silently_finalized(self):
  f=self.fixture();batch=self.loaded(f);prepared=prepare.prepare_stage_batch(batch,self.works(batch,f[4]),self.h.cfg,limits=self.h.limits)
  result=prepared.execute(self.h.model());final=f[1].finish();_,receipt=result.readback()
  self.assertTrue(final['complete_first_pass']);self.assertFalse(receipt['cache_lease_finalized']);self.assertFalse(receipt['training_admitted'])
  self.assertEqual(receipt['plan_sha256'],final['plan_sha256']);self.assertEqual(receipt['cache_sha256'],final['cache_sha256'])
 def test_final_three_record_tail_and_complete_finish(self):
  f=self.fixture(n=7,physical=4);first=self.loaded(f);self.assertEqual(len(first.rows),4)
  tail_source=f[1].next_batch().pack_source();banks=tuple(self.h.bank(i) for i in range(3))
  expected=tuple(prepare.ExpectedObservation(r.pair_id,r.row_sha256,r.program_sha256,r.source_record_sha256,
   b.source_sha256[0],b.context_sha256,b.component_sha256,b.role,digest(['tail receipt',i])) for i,(r,b) in enumerate(zip(tail_source._records,banks)))
  tail=prepare.load_cached_physical_batch(tail_source,expected,limits=self.h.limits);self.assertEqual(len(tail.rows),3)
  self.assertEqual(tail.pair_ids,tuple(f[0].index.records[i].pair_id for i in f[0].order[4:]));self.assertEqual(tail.receipt()['padding_records'],0)
  self.assertIsNone(f[1].next_batch());final=f[1].finish();self.assertEqual(final['records'],7);self.assertEqual(final['batches'],2)
 def test_no_full_manifest_plan_verify_in_steady_state_cache_path(self):
  f=self.fixture();counts={'plan':0,'index':0,'planner_manifest_sha':0,'cache_full_validation':0,'cache_whole_file_scan':0,
   'cache_guard_source_hash_calls':0,'cache_guard_source_bytes':0,'packer_guard_source_hash_calls':0,'packer_guard_source_bytes':0}
  codes={planner.BatchPlan.verify.__code__:'plan',planner.ManifestIndex.verify.__code__:'index',
   planner._sha.__code__:'planner_manifest_sha',cache.CacheLease._full_validate.__code__:'cache_full_validation',
   cache.CacheLease._scan.__code__:'cache_whole_file_scan'}
  forbidden={str(f[6]/name) for name in ('CACHE.json','rows.bin','offsets.sqlite')}|{str(self.h.path)}
  forbidden_calls=[]
  def profile(frame,event,arg):
   if event!='call':return
   if frame.f_code in codes:counts[codes[frame.f_code]]+=1
   for module,prefix in ((cache,'cache'),(prepare,'packer')):
    if frame.f_code is module._sha.__code__:
     path=Path(frame.f_locals['path'])
     if str(path) in forbidden:forbidden_calls.append(str(path))
     counts[prefix+'_guard_source_hash_calls']+=1;counts[prefix+'_guard_source_bytes']+=path.stat().st_size
  old=sys.getprofile();sys.setprofile(profile)
  try:
   batch=self.loaded(f);works=self.works(batch,f[4],mixed=True)
   prepare.prepare_stage_batch(batch,works,self.h.cfg,limits=self.h.limits).execute(self.h.model()).readback()
   batch.rows;batch.pair_ids;batch.receipt()
  finally:sys.setprofile(old)
  for key in ('plan','index','planner_manifest_sha','cache_full_validation','cache_whole_file_scan'):self.assertEqual(counts[key],0)
  self.assertEqual(forbidden_calls,[])
  final=f[1].finish();self.assertEqual(final['full_validation_passes'],2)
  OBSERVATIONS.append({'steady_state_calls':counts,'whole_cache_or_manifest_file_hashes':forbidden_calls,
   'lease_full_validations':final['full_validation_passes'],'rows':3,'renders':0,'training_admitted':False,
   'source_hash_scope':'bounded actual Python source-code files, not manifest/cache payloads; requested row bytes hash separately'})
 def test_resource_bounds_hold_entire_factory_before_claim(self):
  f=self.fixture()
  for key,value in [('max_batch_records',1),('max_batch_json_bytes',1),('max_program_calls',1),('max_row_bytes',1),('max_scan_bytes',1),('max_manifest_bytes',1)]:
   with self.subTest(key=key),self.assertRaises(ValueError):prepare.load_cached_physical_batch(f[3],f[5],limits=replace(self.h.limits,**{key:value}))
   self.assertFalse(f[3]._claimed)
  self.loaded(f)
