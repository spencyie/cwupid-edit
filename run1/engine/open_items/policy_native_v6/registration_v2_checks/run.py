from pathlib import Path
import hashlib,json,time,sys,resource
import cv2,torch,pytest
base=Path('/path/to/pt_renderer/research/jarvisevo_successor/units_translation_20261016/open_items');sys.path.insert(0,str(base))
from policy_native_v6.runtime import NativeGeometryContext
from policy_detail_v4.runtime import DetailContext
out=Path('/path/to/2026-10-22/can/work/native_v6_current_tests_1020');out.mkdir(exist_ok=False)
source=base/'policy_native_v6/test_runtime.py';raw=source.read_bytes();(out/'executed_test_runtime.py').write_bytes(raw)
cv2.setNumThreads(0);torch.set_num_threads(1);start=time.perf_counter();count=0
original_native=NativeGeometryContext.render;original_detail=DetailContext.render
# PLACEHOLDER bounded qualification allocation: no model training, photo data or
# native Lightroom client. Runtime registration remains separate from admission.
def charge(export):
 global count
 if export:
  count+=1
  if count>24 or time.perf_counter()-start>180:raise RuntimeError('generated qualification allocation exhausted')
def native(self,calls,export=False,output_shape=None):
 charge(export);return original_native(self,calls,export,output_shape)
def detail(self,calls,export=False,output_shape=None):
 if type(self) is DetailContext:charge(export)
 return original_detail(self,calls,export,output_shape)
NativeGeometryContext.render=native;DetailContext.render=detail
try:code=int(pytest.main(['-q',str(source),'--disable-warnings']))
finally:NativeGeometryContext.render=original_native;DetailContext.render=original_detail
assert source.read_bytes()==raw
report={'schema':'current-v6-registration-generated-suite/1','test_source_sha256':hashlib.sha256(raw).hexdigest(),'test_module':str(source),'pytest_exit_code':code,'actual_public_native_exports_including_v4_reference':count,'elapsed_seconds':time.perf_counter()-start,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'opencv_threads':cv2.getNumThreads(),'scope':'Existing generated native-v6 tests after explicit optional runtime registration; no source/target photos or training admission','budgets':{'native_exports':24,'seconds':180,'rss_bytes':1600000000},'old_frozen_snapshots_mutated':False}
(out/'report.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n');print(json.dumps(report),flush=True)
sys.exit(code or int(count>24 or report['elapsed_seconds']>180 or report['peak_rss_bytes']>1600000000))
