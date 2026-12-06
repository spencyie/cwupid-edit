"""Synthetic metadata fixtures only; no source/owner labels or training jobs."""
from dataclasses import replace
import gzip,hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from action_units_v2 import digest
from . import BatchPlanHeld,index_manifest,plan_first_pass
from . import planner


class FirstPassTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.path=Path(self.temp.name)/'originals.jsonl.gz'

 def row(self,i,family):
  calls=[{'op':'exposure','params':{'Exposure2012':i/100.}}]
  return {'pair_id':str(i),'family_id':family,'split':'train','source_record_sha256':digest(['synthetic',i]),'training_admitted':False,
   'original_program':{'pair_id':str(i),'family_id':family,'split':'train','calls':calls,'program_sha256':digest(calls),
    'original_provenance':{'label_semantics':'original_human_edits','conversion_status':'complete','optimization_performed':False,'target_pixels_used_for_action_selection':False}}}

 def index(self,rows,**limits):
  with gzip.open(self.path,'wt')as stream:
   for row in rows:stream.write(json.dumps(row)+'\n')
  self.sha=hashlib.sha256(self.path.read_bytes()).hexdigest()
  return index_manifest(self.path,self.sha,**{'max_compressed_bytes':2**20,'max_expanded_bytes':2**20,'max_row_bytes':2**16,'max_records':1000,**limits})

 def test_complete_first_pass_keeps_partial_batch_without_padding(self):
  index=self.index([self.row(i,str(i%9))for i in range(19)])
  plan=plan_first_pass(index,seed='mechanical',physical_batch=4,accumulated_batch=8)
  batches=plan.batches();self.assertEqual([len(b)for b in batches],[4,4,4,4,3])
  self.assertEqual(sorted(r.line for b in batches for r in b),list(range(1,20)))
  receipt=plan.receipt();self.assertEqual((receipt['repeat_presentations'],receipt['omitted_records'],receipt['padding_records']),(0,0,0))
  self.assertFalse(receipt['execution_ready']);self.assertEqual(receipt['source_flags_admitted'],0)

 def test_families_are_distinct_when_supply_can_fill_accumulated_batch(self):
  index=self.index([self.row(i,str(i%8))for i in range(32)])
  plan=plan_first_pass(index,seed='mechanical',physical_batch=2,accumulated_batch=8)
  self.assertEqual(plan.receipt()['batch_collisions']['8']['duplicate_family_presentations'],0)

 def test_unavoidable_collisions_never_drop_or_repeat_originals(self):
  index=self.index([self.row(i,'dominant' if i<17 else str(i))for i in range(20)])
  receipt=plan_first_pass(index,seed='mechanical',physical_batch=2,accumulated_batch=8).receipt()
  self.assertGreater(receipt['batch_collisions']['8']['duplicate_family_presentations'],0)
  self.assertEqual(receipt['unique_records'],20);self.assertTrue(receipt['complete_first_pass'])

 def test_stable_seed_and_source_order_bind_actual_plan(self):
  rows=[self.row(i,str(i%9))for i in range(27)];index=self.index(rows)
  a=plan_first_pass(index,seed='a',physical_batch=2,accumulated_batch=8)
  b=plan_first_pass(index,seed='a',physical_batch=2,accumulated_batch=8)
  c=plan_first_pass(index,seed='b',physical_batch=2,accumulated_batch=8)
  self.assertEqual(a.order,b.order);self.assertEqual(a.plan_sha256,b.plan_sha256);self.assertNotEqual(a.order,c.order)
  self.assertEqual(sorted(a.order),sorted(c.order))

 def test_admission_flags_cannot_self_release_training(self):
  row=self.row(1,'a');row['training_admitted']=True
  receipt=plan_first_pass(self.index([row]),seed='fixture',physical_batch=1,accumulated_batch=1).receipt()
  self.assertEqual(receipt['source_flags_admitted'],1);self.assertFalse(receipt['execution_ready']);self.assertFalse(receipt['training_started'])

 def test_duplicate_pair_or_validation_holds_entire_population(self):
  row=self.row(1,'a')
  with self.assertRaises(BatchPlanHeld):self.index([row,row])
  row['split']='validation';row['original_program']['split']='validation'
  with self.assertRaises(BatchPlanHeld):self.index([row])

 def test_program_identity_and_original_provenance_are_not_repaired(self):
  for change in ['hash','family','fit','incomplete','pixels']:
   row=self.row(1,'a');program=row['original_program']
   if change=='hash':program['calls'][0]['params']['Exposure2012']=10.
   if change=='family':program['family_id']='other'
   if change=='fit':program['original_provenance']['optimization_performed']=True
   if change=='incomplete':program['original_provenance']['conversion_status']='partial'
   if change=='pixels':program['original_provenance']['target_pixels_used_for_action_selection']=True
   with self.assertRaises(BatchPlanHeld):self.index([row])

 def test_each_explicit_resource_limit_holds_without_partial_plan(self):
  rows=[self.row(i,'a')for i in range(2)]
  for limits in [{'max_records':1},{'max_row_bytes':10},{'max_expanded_bytes':10},{'max_compressed_bytes':1}]:
   with self.assertRaises(BatchPlanHeld):self.index(rows,**limits)
  for value in [0,-1,True,1.5]:
   with self.assertRaises(BatchPlanHeld):self.index(rows,max_records=value)

 def test_missing_or_changed_expected_hash_is_held(self):
  self.index([self.row(1,'a')])
  with self.assertRaises(BatchPlanHeld):index_manifest(self.path,digest('wrong'),max_compressed_bytes=2**20,max_expanded_bytes=2**20,max_row_bytes=2**16,max_records=2)

 def test_manifest_or_source_drift_prevents_readback(self):
  index=self.index([self.row(1,'a')]);plan=plan_first_pass(index,seed='x',physical_batch=1,accumulated_batch=1)
  with patch.object(planner,'_code',return_value={'changed':'source'}):
   with self.assertRaises(BatchPlanHeld):plan.receipt()
  self.path.write_bytes(self.path.read_bytes()+b'changed')
  with self.assertRaises(BatchPlanHeld):plan.batches()

 def test_plan_and_index_tampering_cannot_publish_a_receipt(self):
  index=self.index([self.row(i,str(i))for i in range(3)]);plan=plan_first_pass(index,seed='x',physical_batch=1,accumulated_batch=2)
  with self.assertRaises(BatchPlanHeld):replace(plan,order=(0,0,2)).receipt()
  with self.assertRaises(BatchPlanHeld):replace(plan,index=replace(index,records=index.records[:-1])).receipt()

 def test_batch_shapes_and_inputs_are_literal_and_bounded(self):
  index=self.index([self.row(1,'a')])
  for options in [{'physical_batch':3,'accumulated_batch':8},{'physical_batch':True,'accumulated_batch':8},{'physical_batch':1,'accumulated_batch':0}]:
   with self.assertRaises(BatchPlanHeld):plan_first_pass(index,seed='x',**options)
  with self.assertRaises(BatchPlanHeld):plan_first_pass(index,seed='',physical_batch=1,accumulated_batch=1)


if __name__=='__main__':unittest.main()
